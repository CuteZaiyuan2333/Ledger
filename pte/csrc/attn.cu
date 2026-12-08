// PTE 注意力核,CUDA 实现(sm_80,bf16,head_dim=128):前向 fwd_kernel 与反向的 dq_kernel(dk/dv 见后续)。
// 前向语义与 kernel.py 的 _fwd 完全相同:
//   查询块 mb 的可读位置表 IDX/NE/CNT(build_index,块大小 BM),对表内位置做 QKᵀ、在线 softmax、PV;
//   查询 i 读位置 j ⟺ j ≤ i < ne(j);Q 先乘 scale·log2e 并按 bf16 取整(S 直接落在 log2 域,与 Triton 路径
//   只差这一次取整的位置),LSE 为自然对数。
// 结构照 FlashAttention-2 的 A100 hd128 配置:BM=128 查询 × BN=64 键,4 warp;Q 驻共享内存,
// K/V 按 IDX 逐行 gather(cp.async,任意源地址)进双缓冲共享内存,mma.sync m16n8k16 + ldmatrix,
// 共享内存行内 16 字节块做 XOR 交换避免 bank 冲突。独立编译成 .so,由 kernel_cuda.py 用 ctypes 调用。
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int D = 128;            // head_dim
constexpr int BN = 64;            // 键块
constexpr int NT = 128;           // 线程数(4 warp)
constexpr int ROWB = D * 2;       // 每行字节
constexpr int NCH = D / 8;        // 每行 16 字节块数
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;

__device__ __forceinline__ uint32_t sptr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int r, int c) { return r * ROWB + ((c ^ (r & 7)) << 4); }

__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    __nv_bfloat162 t = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&t);
}
__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}
__device__ __forceinline__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 1);
    return x + __shfl_xor_sync(0xffffffff, x, 2);
}

template <int BM, int NW>
__global__ void __launch_bounds__(NW * 32, (BM == 64 && NW == 4) ? 2 : 1)
fwd_kernel(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
           const int* __restrict__ IDX, const int* __restrict__ NE, const int* __restrict__ CNT,
           __nv_bfloat16* __restrict__ O, float* __restrict__ LSE,
           long sqb, long sql, long sqh, long skb, long skl, long skh, long sob, long sol, long soh,
           long sib, long sinb, long scb, long scnb, int H, int L, int QSTART, int QBLK0, int REP, float scale) {
    constexpr int NT_ = NW * 32;
    constexpr int MT = BM / (16 * NW);                // 每 warp 的 m16 tile 数
    constexpr int RW = BM / NW;                        // 每 warp 行数
    constexpr int CPT = BN * NCH / NT_;                // 每线程每块的 16 字节拷贝数
    static_assert(MT >= 1 && BM % (16 * NW) == 0 && (BN * NCH) % NT_ == 0 && BM % 64 == 0, "tile 配置");
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* sQ = smem;                          // BM×256 B
    unsigned char* sK = sQ + BM * ROWB;                // 2×64×256 B
    unsigned char* sV = sK + 2 * BN * ROWB;            // 2×64×256 B
    int* sIdx = reinterpret_cast<int*>(sV + 2 * BN * ROWB);   // 64
    int* sNe = sIdx + BN;                                      // 64

    const int mb = QBLK0 + (gridDim.x - 1 - blockIdx.x), bh = blockIdx.y, b = bh / H, h = bh % H, hk = h / REP;   // 倒序:重块先发,尾波由轻块填

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ref = mb * BM, LQ = L - QSTART;
    const float scale2 = scale * LOG2E;
    const int cnt = CNT[(long)b * scb + (long)mb * scnb];
    const int* idxp = IDX + (long)b * sib + (long)mb * sinb;
    const int* nep = NE + (long)b * sib + (long)mb * sinb;
    const __nv_bfloat16* Kb = K + (long)b * skb + (long)hk * skh;
    const __nv_bfloat16* Vb = V + (long)b * skb + (long)hk * skh;

    // ---- Q:乘 scale、按 bf16 取整、交换存入共享内存
    for (int i = tid; i < BM * NCH; i += NT_) {
        const int r = i / NCH, c = i % NCH, pos = ref + r;
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (pos >= QSTART && pos < L)
            raw = *reinterpret_cast<const uint4*>(Q + (long)b * sqb + (long)(pos - QSTART) * sql + (long)h * sqh + c * 8);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint32_t out[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float2 f = __bfloat1622float2(p2[t]);
            out[t] = pack2(f.x * scale2, f.y * scale2);
        }
        *reinterpret_cast<uint4*>(sQ + swz(r, c)) = make_uint4(out[0], out[1], out[2], out[3]);
    }

    // ---- K/V 块 gather。行下标提前一块取进寄存器(否则 cp.async 的地址要等全局读,长记分板停顿)
    const int ntiles = (cnt + BN - 1) / BN;
    int nidx[CPT];
    auto fetch_idx = [&](int jt) {
#pragma unroll
        for (int i = 0; i < CPT; ++i) {
            const int o = jt + (tid + i * NT_) / NCH;
            nidx[i] = (o < cnt) ? __ldg(idxp + o) : -1;
        }
    };
    auto issue = [&](int buf, bool isK) {                // 用 nidx 里的行号发起一块 K 或 V 的拷贝(各自一个 group)
        unsigned char* dst = (isK ? sK : sV) + buf * BN * ROWB;
        const __nv_bfloat16* base = isK ? Kb : Vb;
#pragma unroll
        for (int i = 0; i < CPT; ++i) {
            const int id = tid + i * NT_, r = id / NCH, c = id % NCH;
            const bool ok = nidx[i] >= 0;
            const __nv_bfloat16* src = base + (ok ? (long)nidx[i] : 0L) * skl + c * 8;
            cp16(sptr(dst + swz(r, c)), src, ok);
        }
        cp_commit();
    };

    float acc[MT][16][4];
    float m_r[MT][2], l_r[MT][2];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        m_r[mi][0] = m_r[mi][1] = -INFINITY; l_r[mi][0] = l_r[mi][1] = 0.f;
#pragma unroll
        for (int n = 0; n < 16; ++n) acc[mi][n][0] = acc[mi][n][1] = acc[mi][n][2] = acc[mi][n][3] = 0.f;
    }
    if (ntiles > 0) { fetch_idx(0); issue(0, true); issue(0, false); }
    if (ntiles > 1) fetch_idx(BN);
    __syncthreads();                                   // sQ 就绪

    for (int j = 0; j < ntiles; ++j) {
        const int jt = j * BN, buf = j & 1;
        const bool more = j + 1 < ntiles;
        if (more) { issue(buf ^ 1, true); issue(buf ^ 1, false); }
        if (j + 2 < ntiles) fetch_idx(jt + 2 * BN);     // 再下一块的行号,延迟藏在本块计算后面
        if (tid < BN) {
            const bool ok = jt + tid < cnt;
            sIdx[tid] = ok ? __ldg(idxp + jt + tid) : 0x7fffffff;
            sNe[tid] = ok ? __ldg(nep + jt + tid) : 0;
        }
        if (more) cp_wait<3>(); else cp_wait<1>();     // K_j 到齐(V_j、K_{j+1}、V_{j+1} 可仍在途)
        __syncthreads();
        const unsigned char* cK = sK + buf * BN * ROWB;
        const unsigned char* cV = sV + buf * BN * ROWB;

        // ---- S = Qs·Kᵀ:A 片段按 k 步双缓冲,B 片段按 (k, nj) 滚动预取一步(寄存器省 24 个,MT=2 时不溢出)
        float s[MT][8][4];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi)
#pragma unroll
            for (int n = 0; n < 8; ++n) s[mi][n][0] = s[mi][n][1] = s[mi][n][2] = s[mi][n][3] = 0.f;
        uint32_t a[2][MT][4], bk[2][4];
        auto load_a = [&](int kk, int slot) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
                ldsm4(a[slot][mi], sptr(sQ + swz(warp * RW + mi * 16 + (lane & 15), kk * 2 + (lane >> 4))));
        };
        auto load_b = [&](int kk, int nj, int slot) {
            ldsm4(bk[slot], sptr(cK + swz(nj * 16 + (lane & 15), kk * 2 + (lane >> 4))));
        };
        load_a(0, 0); load_b(0, 0, 0);
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
            const int cur = kk & 1;
            if (kk + 1 < D / 16) load_a(kk + 1, cur ^ 1);
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int bs = (kk * 4 + nj) & 1;
                if (nj + 1 < 4) load_b(kk, nj + 1, bs ^ 1);
                else if (kk + 1 < D / 16) load_b(kk + 1, 0, bs ^ 1);
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    mma16816(s[mi][2 * nj], a[cur][mi], bk[bs][0], bk[bs][2]);
                    mma16816(s[mi][2 * nj + 1], a[cur][mi], bk[bs][1], bk[bs][3]);
                }
            }
        }
        // ---- 本 warp 的行对这一块是否全部可见(是则免逐元素掩码)
        const int qlo_w = ref + warp * RW, qhi_w = qlo_w + RW - 1;
        const bool full = __all_sync(0xffffffff, (sIdx[lane] <= qlo_w) & (sNe[lane] > qhi_w) &
                                                 (sIdx[lane + 32] <= qlo_w) & (sNe[lane + 32] > qhi_w));
        // ---- 掩码(log2 域)与在线 softmax
        uint32_t pa[MT][4][4];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int q0 = ref + warp * RW + mi * 16 + (lane >> 2), q1 = q0 + 8;
            float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;   // 两路归约,缩短依赖链
            if (!full) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int c0 = n * 8 + 2 * (lane & 3), c1 = c0 + 1;
                    const int i0 = sIdx[c0], e0 = sNe[c0], i1 = sIdx[c1], e1 = sNe[c1];
                    s[mi][n][0] = (i0 <= q0 && e0 > q0) ? s[mi][n][0] : -INFINITY;
                    s[mi][n][1] = (i1 <= q0 && e1 > q0) ? s[mi][n][1] : -INFINITY;
                    s[mi][n][2] = (i0 <= q1 && e0 > q1) ? s[mi][n][2] : -INFINITY;
                    s[mi][n][3] = (i1 <= q1 && e1 > q1) ? s[mi][n][3] : -INFINITY;
                }
            }
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                mx0 = fmaxf(mx0, fmaxf(s[mi][n][0], s[mi][n][1])); mx2 = fmaxf(mx2, fmaxf(s[mi][n + 1][0], s[mi][n + 1][1]));
                mx1 = fmaxf(mx1, fmaxf(s[mi][n][2], s[mi][n][3])); mx3 = fmaxf(mx3, fmaxf(s[mi][n + 1][2], s[mi][n + 1][3]));
            }
            mx0 = fmaxf(mx0, mx2); mx1 = fmaxf(mx1, mx3);
            mx0 = quad_max(mx0); mx1 = quad_max(mx1);
            const float mn0 = fmaxf(m_r[mi][0], mx0), mn1 = fmaxf(m_r[mi][1], mx1);
            const float al0 = (mn0 == -INFINITY) ? 1.f : exp2f(m_r[mi][0] - mn0);
            const float al1 = (mn1 == -INFINITY) ? 1.f : exp2f(m_r[mi][1] - mn1);
            const float sb0 = (mn0 == -INFINITY) ? 0.f : mn0, sb1 = (mn1 == -INFINITY) ? 0.f : mn1;
            float rs0 = 0.f, rs1 = 0.f, rs2 = 0.f, rs3 = 0.f;
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                const float p0 = exp2f(s[mi][n][0] - sb0), p1 = exp2f(s[mi][n][1] - sb0);   // -inf → 0
                const float p2 = exp2f(s[mi][n][2] - sb1), p3 = exp2f(s[mi][n][3] - sb1);
                const float p4 = exp2f(s[mi][n + 1][0] - sb0), p5 = exp2f(s[mi][n + 1][1] - sb0);
                const float p6 = exp2f(s[mi][n + 1][2] - sb1), p7 = exp2f(s[mi][n + 1][3] - sb1);
                rs0 += p0 + p1; rs1 += p2 + p3; rs2 += p4 + p5; rs3 += p6 + p7;
                s[mi][n][0] = p0; s[mi][n][1] = p1; s[mi][n][2] = p2; s[mi][n][3] = p3;
                s[mi][n + 1][0] = p4; s[mi][n + 1][1] = p5; s[mi][n + 1][2] = p6; s[mi][n + 1][3] = p7;
            }
            rs0 += rs2; rs1 += rs3;
            l_r[mi][0] = l_r[mi][0] * al0 + rs0; l_r[mi][1] = l_r[mi][1] * al1 + rs1;
            m_r[mi][0] = mn0; m_r[mi][1] = mn1;
            if (!__all_sync(0xffffffff, (al0 == 1.f) & (al1 == 1.f))) {      // 行最大值有变的 warp 才缩放累加器
#pragma unroll
                for (int n = 0; n < 16; ++n) { acc[mi][n][0] *= al0; acc[mi][n][1] *= al0; acc[mi][n][2] *= al1; acc[mi][n][3] *= al1; }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                pa[mi][ks][0] = pack2(s[mi][2 * ks][0], s[mi][2 * ks][1]);
                pa[mi][ks][1] = pack2(s[mi][2 * ks][2], s[mi][2 * ks][3]);
                pa[mi][ks][2] = pack2(s[mi][2 * ks + 1][0], s[mi][2 * ks + 1][1]);
                pa[mi][ks][3] = pack2(s[mi][2 * ks + 1][2], s[mi][2 * ks + 1][3]);
            }
        }
        if (more) cp_wait<2>(); else cp_wait<0>();     // V_j 到齐
        __syncthreads();
        // ---- O += P·V:V 片段按 (ks, nd) 步双缓冲预取
        uint32_t bv[2][4];
        ldsm4t(bv[0], sptr(cV + swz(lane & 15, lane >> 4)));
#pragma unroll
        for (int st = 0; st < 32; ++st) {
            const int ks = st >> 3, nd = st & 7, cur = st & 1;
            if (st + 1 < 32) {
                const int ks2 = (st + 1) >> 3, nd2 = (st + 1) & 7;
                ldsm4t(bv[cur ^ 1], sptr(cV + swz(ks2 * 16 + (lane & 15), nd2 * 2 + (lane >> 4))));
            }
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                mma16816(acc[mi][2 * nd], pa[mi][ks], bv[cur][0], bv[cur][1]);
                mma16816(acc[mi][2 * nd + 1], pa[mi][ks], bv[cur][2], bv[cur][3]);
            }
        }
        __syncthreads();                               // 本块读完,下一轮才能覆盖该缓冲
    }

    // ---- 归一、写出 O 与 LSE
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        const float l0 = quad_sum(l_r[mi][0]), l1 = quad_sum(l_r[mi][1]);
        const float inv0 = (l0 == 0.f) ? 1.f : 1.f / l0, inv1 = (l1 == 0.f) ? 1.f : 1.f / l1;
        const int r0 = ref + warp * RW + mi * 16 + (lane >> 2), r1 = r0 + 8;
        const bool ok0 = r0 >= QSTART && r0 < L, ok1 = r1 >= QSTART && r1 < L;
        __nv_bfloat16* o0 = O + (long)b * sob + (long)(r0 - QSTART) * sol + (long)h * soh;
        __nv_bfloat16* o1 = O + (long)b * sob + (long)(r1 - QSTART) * sol + (long)h * soh;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int c = n * 8 + 2 * (lane & 3);
            if (ok0) *reinterpret_cast<uint32_t*>(o0 + c) = pack2(acc[mi][n][0] * inv0, acc[mi][n][1] * inv0);
            if (ok1) *reinterpret_cast<uint32_t*>(o1 + c) = pack2(acc[mi][n][2] * inv1, acc[mi][n][3] * inv1);
        }
        if ((lane & 3) == 0) {
            if (ok0) LSE[(long)bh * LQ + (r0 - QSTART)] = (l0 == 0.f) ? 0.f : (m_r[mi][0] * LN2 + logf(l0));
            if (ok1) LSE[(long)bh * LQ + (r1 - QSTART)] = (l1 == 0.f) ? 0.f : (m_r[mi][1] * LN2 + logf(l1));
        }
    }
}

// ------------------------------------------------------------------------------------- dq
// 语义同 kernel.py 的 _dq:查询块内对可读位置表重算 S = Qs·Kᵀ(log2 域)、P = exp2(S − lse·log2e),
// dP = dO·Vᵀ,dS = P∘(dP − δ),dQ += dS·K,最后乘 scale。Q(已乘 scale·log2e)与 dO 驻共享内存,K/V 双缓冲 gather。
template <int BM, int NW>
__global__ void __launch_bounds__(NW * 32, 1)
dq_kernel(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
          const __nv_bfloat16* __restrict__ DO, const int* __restrict__ IDX, const int* __restrict__ NE, const int* __restrict__ CNT,
          const float* __restrict__ LSE, const float* __restrict__ DELTA, __nv_bfloat16* __restrict__ DQ,
          long sqb, long sql, long sqh, long skb, long skl, long skh, long sdb, long sdl, long sdh,
          long sib, long sinb, long scb, long scnb, int H, int L, int QSTART, int QBLK0, int REP, float scale) {
    constexpr int NT_ = NW * 32;
    constexpr int MT = BM / (16 * NW);
    constexpr int RW = BM / NW;
    constexpr int CPT = BN * NCH / NT_;
    static_assert(MT == 1 && BM % (16 * NW) == 0 && (BN * NCH) % NT_ == 0, "dq tile 配置");
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* sQ = smem;                          // BM×256 B(q·scale·log2e)
    unsigned char* sDO = sQ + BM * ROWB;               // BM×256 B
    unsigned char* sK = sDO + BM * ROWB;               // 2×64×256 B
    unsigned char* sV = sK + 2 * BN * ROWB;            // 2×64×256 B
    int* sIdx = reinterpret_cast<int*>(sV + 2 * BN * ROWB);
    int* sNe = sIdx + BN;

    const int mb = QBLK0 + (gridDim.x - 1 - blockIdx.x), bh = blockIdx.y, b = bh / H, h = bh % H, hk = h / REP;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ref = mb * BM, LQ = L - QSTART;
    const float scale2 = scale * LOG2E;
    const int cnt = CNT[(long)b * scb + (long)mb * scnb];
    const int* idxp = IDX + (long)b * sib + (long)mb * sinb;
    const int* nep = NE + (long)b * sib + (long)mb * sinb;
    const __nv_bfloat16* Kb = K + (long)b * skb + (long)hk * skh;
    const __nv_bfloat16* Vb = V + (long)b * skb + (long)hk * skh;

    for (int i = tid; i < BM * NCH; i += NT_) {        // Q(缩放取整)与 dO(原样)入共享内存
        const int r = i / NCH, c = i % NCH, pos = ref + r;
        uint4 rq = make_uint4(0, 0, 0, 0), rd = make_uint4(0, 0, 0, 0);
        if (pos >= QSTART && pos < L) {
            rq = *reinterpret_cast<const uint4*>(Q + (long)b * sqb + (long)(pos - QSTART) * sql + (long)h * sqh + c * 8);
            rd = *reinterpret_cast<const uint4*>(DO + (long)b * sdb + (long)(pos - QSTART) * sdl + (long)h * sdh + c * 8);
        }
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&rq);
        uint32_t out[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) { float2 f = __bfloat1622float2(p2[t]); out[t] = pack2(f.x * scale2, f.y * scale2); }
        *reinterpret_cast<uint4*>(sQ + swz(r, c)) = make_uint4(out[0], out[1], out[2], out[3]);
        *reinterpret_cast<uint4*>(sDO + swz(r, c)) = rd;
    }
    const int q0 = ref + warp * RW + (lane >> 2), q1 = q0 + 8;      // 本线程持有的两行
    const bool ok0 = q0 >= QSTART && q0 < L, ok1 = q1 >= QSTART && q1 < L;
    const float lse0 = ok0 ? LSE[(long)bh * LQ + (q0 - QSTART)] * LOG2E : 0.f;
    const float lse1 = ok1 ? LSE[(long)bh * LQ + (q1 - QSTART)] * LOG2E : 0.f;
    const float dl0 = ok0 ? DELTA[(long)bh * LQ + (q0 - QSTART)] : 0.f;
    const float dl1 = ok1 ? DELTA[(long)bh * LQ + (q1 - QSTART)] : 0.f;

    const int ntiles = (cnt + BN - 1) / BN;
    int nidx[CPT];
    auto fetch_idx = [&](int jt) {
#pragma unroll
        for (int i = 0; i < CPT; ++i) { const int o = jt + (tid + i * NT_) / NCH; nidx[i] = (o < cnt) ? __ldg(idxp + o) : -1; }
    };
    auto issue = [&](int buf, bool isK) {
        unsigned char* dst = (isK ? sK : sV) + buf * BN * ROWB;
        const __nv_bfloat16* base = isK ? Kb : Vb;
#pragma unroll
        for (int i = 0; i < CPT; ++i) {
            const int id = tid + i * NT_, r = id / NCH, c = id % NCH;
            const bool ok = nidx[i] >= 0;
            cp16(sptr(dst + swz(r, c)), base + (ok ? (long)nidx[i] : 0L) * skl + c * 8, ok);
        }
        cp_commit();
    };
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    if (ntiles > 0) { fetch_idx(0); issue(0, true); issue(0, false); }
    if (ntiles > 1) fetch_idx(BN);
    __syncthreads();

    for (int j = 0; j < ntiles; ++j) {
        const int jt = j * BN, buf = j & 1;
        const bool more = j + 1 < ntiles;
        if (more) { issue(buf ^ 1, true); issue(buf ^ 1, false); }
        if (j + 2 < ntiles) fetch_idx(jt + 2 * BN);
        if (tid < BN) {
            const bool ok = jt + tid < cnt;
            sIdx[tid] = ok ? __ldg(idxp + jt + tid) : 0x7fffffff;
            sNe[tid] = ok ? __ldg(nep + jt + tid) : 0;
        }
        if (more) cp_wait<3>(); else cp_wait<1>();
        __syncthreads();
        const unsigned char* cK = sK + buf * BN * ROWB;
        const unsigned char* cV = sV + buf * BN * ROWB;

        // S = Qs·Kᵀ
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
        {
            uint32_t a[2][4], bk[2][4];
            auto load_a = [&](int kk, int slot) { ldsm4(a[slot], sptr(sQ + swz(warp * RW + (lane & 15), kk * 2 + (lane >> 4)))); };
            auto load_b = [&](int kk, int nj, int slot) { ldsm4(bk[slot], sptr(cK + swz(nj * 16 + (lane & 15), kk * 2 + (lane >> 4)))); };
            load_a(0, 0); load_b(0, 0, 0);
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                const int cur = kk & 1;
                if (kk + 1 < D / 16) load_a(kk + 1, cur ^ 1);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const int bs = (kk * 4 + nj) & 1;
                    if (nj + 1 < 4) load_b(kk, nj + 1, bs ^ 1); else if (kk + 1 < D / 16) load_b(kk + 1, 0, bs ^ 1);
                    mma16816(s[2 * nj], a[cur], bk[bs][0], bk[bs][2]);
                    mma16816(s[2 * nj + 1], a[cur], bk[bs][1], bk[bs][3]);
                }
            }
        }
        if (more) cp_wait<2>(); else cp_wait<0>();     // V_j 到齐
        __syncthreads();
        // dP = dO·Vᵀ
        float dp[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) dp[n][0] = dp[n][1] = dp[n][2] = dp[n][3] = 0.f;
        {
            uint32_t a[2][4], bv[2][4];
            auto load_a = [&](int kk, int slot) { ldsm4(a[slot], sptr(sDO + swz(warp * RW + (lane & 15), kk * 2 + (lane >> 4)))); };
            auto load_b = [&](int kk, int nj, int slot) { ldsm4(bv[slot], sptr(cV + swz(nj * 16 + (lane & 15), kk * 2 + (lane >> 4)))); };
            load_a(0, 0); load_b(0, 0, 0);
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                const int cur = kk & 1;
                if (kk + 1 < D / 16) load_a(kk + 1, cur ^ 1);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const int bs = (kk * 4 + nj) & 1;
                    if (nj + 1 < 4) load_b(kk, nj + 1, bs ^ 1); else if (kk + 1 < D / 16) load_b(kk + 1, 0, bs ^ 1);
                    mma16816(dp[2 * nj], a[cur], bv[bs][0], bv[bs][2]);
                    mma16816(dp[2 * nj + 1], a[cur], bv[bs][1], bv[bs][3]);
                }
            }
        }
        // dS = P ∘ (dP − δ),P = exp2(S − lse2)(掩码外为 0)
        const int qlo_w = ref + warp * RW, qhi_w = qlo_w + RW - 1;
        const bool full = __all_sync(0xffffffff, (sIdx[lane] <= qlo_w) & (sNe[lane] > qhi_w) &
                                                 (sIdx[lane + 32] <= qlo_w) & (sNe[lane + 32] > qhi_w));
        uint32_t pa[4][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            float p0 = exp2f(s[n][0] - lse0), p1 = exp2f(s[n][1] - lse0), p2 = exp2f(s[n][2] - lse1), p3 = exp2f(s[n][3] - lse1);
            if (!full) {
                const int c0 = n * 8 + 2 * (lane & 3), c1 = c0 + 1;
                const int i0 = sIdx[c0], e0 = sNe[c0], i1 = sIdx[c1], e1 = sNe[c1];
                p0 = (i0 <= q0 && e0 > q0) ? p0 : 0.f; p1 = (i1 <= q0 && e1 > q0) ? p1 : 0.f;
                p2 = (i0 <= q1 && e0 > q1) ? p2 : 0.f; p3 = (i1 <= q1 && e1 > q1) ? p3 : 0.f;
            }
            s[n][0] = p0 * (dp[n][0] - dl0); s[n][1] = p1 * (dp[n][1] - dl0);
            s[n][2] = p2 * (dp[n][2] - dl1); s[n][3] = p3 * (dp[n][3] - dl1);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            pa[ks][0] = pack2(s[2 * ks][0], s[2 * ks][1]); pa[ks][1] = pack2(s[2 * ks][2], s[2 * ks][3]);
            pa[ks][2] = pack2(s[2 * ks + 1][0], s[2 * ks + 1][1]); pa[ks][3] = pack2(s[2 * ks + 1][2], s[2 * ks + 1][3]);
        }
        // dQ += dS·K(K 作 B 操作数:k=键、n=d,ldmatrix.trans)
        {
            uint32_t bk[2][4];
            ldsm4t(bk[0], sptr(cK + swz(lane & 15, lane >> 4)));
#pragma unroll
            for (int st = 0; st < 32; ++st) {
                const int ks = st >> 3, nd = st & 7, cur = st & 1;
                if (st + 1 < 32) { const int ks2 = (st + 1) >> 3, nd2 = (st + 1) & 7; ldsm4t(bk[cur ^ 1], sptr(cK + swz(ks2 * 16 + (lane & 15), nd2 * 2 + (lane >> 4)))); }
                mma16816(acc[2 * nd], pa[ks], bk[cur][0], bk[cur][1]);
                mma16816(acc[2 * nd + 1], pa[ks], bk[cur][2], bk[cur][3]);
            }
        }
        __syncthreads();
    }
    // dq = acc·scale
    __nv_bfloat16* o0 = DQ + (long)b * sqb + (long)(q0 - QSTART) * sql + (long)h * sqh;
    __nv_bfloat16* o1 = DQ + (long)b * sqb + (long)(q1 - QSTART) * sql + (long)h * sqh;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        const int c = n * 8 + 2 * (lane & 3);
        if (ok0) *reinterpret_cast<uint32_t*>(o0 + c) = pack2(acc[n][0] * scale, acc[n][1] * scale);
        if (ok1) *reinterpret_cast<uint32_t*>(o1 + c) = pack2(acc[n][2] * scale, acc[n][3] * scale);
    }
}

template <int BM> size_t dq_smem_bytes() { return (size_t)2 * BM * ROWB + 4 * BN * ROWB + 2 * BN * sizeof(int); }

// ------------------------------------------------------------------------------------- dk/dv(FA2 式换布局)
// 键块 128(排序后的 kidx,gather 进共享内存驻留),沿可读查询区间逐 64 行 tile 扫描(Qs/dO 双缓冲 cp.async):
//   阶段一,warp 布局 2(查询 32 行)×4(键 32 列):Sᵀ→ 先算 S = Qs·Kᵀ、P = exp2(S − lse·log2e)(掩码 kidx ≤ q < nx),
//            再算 dP = dO·Vᵀ、dS = P∘(dP − δ);P、dS(bf16)写回共享内存 [64 查询][128 键];
//   阶段二,warp 布局 4(键 32 行)×2(d 64 列):dV += Pᵀ·dO、dK += dSᵀ·Qs(A 由共享内存转置读出);
//   阶段三(FUSE_DQ),warp 布局 2(查询)×4(d 32 列):dQ_tile = dS·K,fp32 原子加进 DQACC [B, LQ, H, D](调用方乘 scale)。
// warp tile 由 16×128 改成 32×64 / 32×32,ldmatrix 与 mma 之比从 0.56 降到 ~0.44;dK 最后除 log2e。
// 已试并否决(2026-09-27):① 键块按 qhi 降序发射 + 核内自顶向下扫(让原子加 dQ 落在 L2):融合仍持平,原子加的墙是 L2
// 原子单元吞吐(~140 G ops/s,FA2 反向在 A100 上同限);② 32 键一组逐组跳过无交 tile(离线模型执行对数 1.33→1.19):
// 数值正确但墙钟不变——四个组被 barrier 锁在同一节拍,不活跃组只是在栅栏上等,块的每 tile 时间由活跃组决定。
template <bool FUSE_DQ>
__global__ void __launch_bounds__(256, 1)
dkdv2_kernel(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
             const __nv_bfloat16* __restrict__ DO, const int* __restrict__ NX, const int* __restrict__ KIDX,
             const int* __restrict__ QLO, const int* __restrict__ QHI, const float* __restrict__ LSE, const float* __restrict__ DELTA,
             __nv_bfloat16* __restrict__ DK, __nv_bfloat16* __restrict__ DV, float* __restrict__ DQACC,
             long sqb, long sql, long sqh, long skb, long skl, long skh, long sdb, long sdl, long sdh, long sgb, long sgl, long sgh,
             long sxb, long sxl, long shb, long shn, long sab, long sal, long sah,
             int H, int L, int QSTART, int QBLK0, int REP) {
    constexpr int BLK = 128, BQ = 64, NT_ = 256;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* sK = smem;                          // 128×256
    unsigned char* sV = sK + BLK * ROWB;               // 128×256
    unsigned char* sQ = sV + BLK * ROWB;               // 2×64×256
    unsigned char* sDO = sQ + 2 * BQ * ROWB;           // 2×64×256
    unsigned char* sP = sDO + 2 * BQ * ROWB;           // 64×256(bf16,[查询][键])
    unsigned char* sS = sP + BQ * ROWB;                // 64×256(dS)
    float* sLse = reinterpret_cast<float*>(sS + BQ * ROWB);   // 2×64
    float* sDl = sLse + 2 * BQ;                                 // 2×64
    int* sKid = reinterpret_cast<int*>(sDl + 2 * BQ);           // 128:键位置(≥ L 为填充)
    int* sNx = sKid + BLK;                                      // 128:键的 nx

    const int kb = blockIdx.x, bhk = blockIdx.y;
    const int hkv = H / REP, b = bhk / hkv, hk = bhk % hkv;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int LQ = L - QSTART;
    const int qlo = QLO[(long)b * shb + (long)kb * shn], qhi = QHI[(long)b * shb + (long)kb * shn];
    const int mb_lo = max(qlo / BQ, QBLK0), mb_hi = (qhi - 1) / BQ;
    const int* kidxp = KIDX + (long)b * sxb + (long)kb * BLK * sxl;

    // ---- 键块 K/V(按 kidx gather)入共享内存
    const __nv_bfloat16* Kb = K + (long)b * skb + (long)hk * skh;
    const __nv_bfloat16* Vb = V + (long)b * skb + (long)hk * skh;
    for (int i = tid; i < BLK * NCH; i += NT_) {
        const int r = i / NCH, c = i % NCH, kr = __ldg(kidxp + (long)r * sxl);
        const bool ok = kr < L;
        cp16(sptr(sK + swz(r, c)), Kb + (ok ? (long)kr : 0L) * skl + c * 8, ok);
        cp16(sptr(sV + swz(r, c)), Vb + (ok ? (long)kr : 0L) * skl + c * 8, ok);
    }
    cp_commit();
    // 阶段一角色:wq(查询 32 行)、wk(键 32 列);阶段二:wk(键 32 行)、wd(d 64 列);阶段三:wq、wd3(d 32 列)
    const int wq = warp >> 2, wk = warp & 3, wd = warp >> 2, wd3 = warp & 3;
    if (tid < BLK) {                                                       // 键位置与 nx 进共享内存(掩码时按列读)
        const int kid = __ldg(kidxp + (long)tid * sxl);
        sKid[tid] = kid; sNx[tid] = (kid < L) ? __ldg(NX + (long)b * L + kid) : 0;
    }
    __syncthreads();
    // 本 warp 32 个键的位置最大值与 nx 最小值(整 tile 免掩码判据)
    int kmax = -1, nmin = 0x7fffffff;
    {
        const int kid = sKid[wk * 32 + lane];
        if (kid < L) { kmax = kid; nmin = sNx[wk * 32 + lane]; }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { kmax = max(kmax, __shfl_xor_sync(0xffffffff, kmax, o)); nmin = min(nmin, __shfl_xor_sync(0xffffffff, nmin, o)); }
    }

    float dk[2][8][4], dv[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int n = 0; n < 8; ++n) { dk[mi][n][0] = dk[mi][n][1] = dk[mi][n][2] = dk[mi][n][3] = 0.f; dv[mi][n][0] = dv[mi][n][1] = dv[mi][n][2] = dv[mi][n][3] = 0.f; }

    for (int r = 0; r < REP; ++r) {
        const int h = hk * REP + r, bh = b * H + h;
        const __nv_bfloat16* Qb = Q + (long)b * sqb + (long)h * sqh;
        const __nv_bfloat16* DOb = DO + (long)b * sdb + (long)h * sdh;
        const float* lsep = LSE + (long)bh * LQ;
        const float* dlp = DELTA + (long)bh * LQ;
        float* dqb = FUSE_DQ ? (DQACC + (long)b * sab + (long)h * sah) : nullptr;
        auto issue = [&](int mb, int buf) {
            const int base = mb * BQ;
            unsigned char* dQ_ = sQ + buf * BQ * ROWB;
            unsigned char* dD_ = sDO + buf * BQ * ROWB;
#pragma unroll
            for (int i = 0; i < BQ * NCH / NT_; ++i) {
                const int id = tid + i * NT_, rr = id / NCH, c = id % NCH, pos = base + rr;
                const bool ok = pos >= QSTART && pos < L;
                const long row = ok ? (long)(pos - QSTART) : 0L;
                cp16(sptr(dQ_ + swz(rr, c)), Qb + row * sql + c * 8, ok);
                cp16(sptr(dD_ + swz(rr, c)), DOb + row * sdl + c * 8, ok);
            }
            if (tid < BQ) {
                const int pos = base + tid;
                const bool ok = pos >= QSTART && pos < L;
                sLse[buf * BQ + tid] = ok ? lsep[pos - QSTART] * LOG2E : 0.f;
                sDl[buf * BQ + tid] = ok ? dlp[pos - QSTART] : 0.f;
            }
            cp_commit();
        };
        if (mb_lo <= mb_hi) issue(mb_lo, 0);
        for (int mb = mb_lo; mb <= mb_hi; ++mb) {
            const int buf = (mb - mb_lo) & 1;
            const bool more = mb + 1 <= mb_hi;
            if (more) issue(mb + 1, buf ^ 1);
            if (more) cp_wait<1>(); else cp_wait<0>();
            __syncthreads();
            const unsigned char* cQ = sQ + buf * BQ * ROWB;
            const unsigned char* cD = sDO + buf * BQ * ROWB;
            const float* cL = sLse + buf * BQ;
            const float* cDl = sDl + buf * BQ;
            const int qbase = mb * BQ;
            const bool full = __all_sync(0xffffffff, (kmax <= qbase) & (nmin > qbase + BQ - 1) & (qbase >= QSTART) & (qbase + BQ <= L));

            // ---- 阶段一 a:S = Qs·Kᵀ(warp:查询 32wq.. × 键 32wk..)
            float s[2][4][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int n = 0; n < 4; ++n) s[mi][n][0] = s[mi][n][1] = s[mi][n][2] = s[mi][n][3] = 0.f;
            {
                uint32_t a[2][2][4], bk[2][4];
                auto load_a = [&](int kk, int slot) {
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) ldsm4(a[slot][mi], sptr(cQ + swz(wq * 32 + mi * 16 + (lane & 15), kk * 2 + (lane >> 4))));
                };
                load_a(0, 0);
#pragma unroll
                for (int kk = 0; kk < D / 16; ++kk) {
                    const int cur = kk & 1;
                    if (kk + 1 < D / 16) load_a(kk + 1, cur ^ 1);
#pragma unroll
                    for (int p2 = 0; p2 < 2; ++p2) ldsm4(bk[p2], sptr(sK + swz(wk * 32 + p2 * 16 + (lane & 15), kk * 2 + (lane >> 4))));
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                        for (int p2 = 0; p2 < 2; ++p2) {
                            mma16816(s[mi][2 * p2], a[cur][mi], bk[p2][0], bk[p2][2]);
                            mma16816(s[mi][2 * p2 + 1], a[cur][mi], bk[p2][1], bk[p2][3]);
                        }
                }
            }
            // P = exp2(S − lse2)(掩码),写回 sP
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wq * 32 + mi * 16 + (lane >> 2), r1 = r0 + 8;       // tile 内行号
                const int q0 = qbase + r0, q1 = qbase + r1;
                const float l0 = cL[r0], l1 = cL[r1];
                const bool v0 = q0 >= QSTART && q0 < L, v1 = q1 >= QSTART && q1 < L;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float p0 = exp2f(s[mi][n][0] - l0), p1 = exp2f(s[mi][n][1] - l0);
                    float p2 = exp2f(s[mi][n][2] - l1), p3 = exp2f(s[mi][n][3] - l1);
                    const int col = wk * 32 + n * 8 + 2 * (lane & 3);
                    if (!full) {
                        const int ka = sKid[col], kb2 = sKid[col + 1], na = sNx[col], nb = sNx[col + 1];
                        p0 = (v0 && ka < L && ka <= q0 && na > q0) ? p0 : 0.f; p1 = (v0 && kb2 < L && kb2 <= q0 && nb > q0) ? p1 : 0.f;
                        p2 = (v1 && ka < L && ka <= q1 && na > q1) ? p2 : 0.f; p3 = (v1 && kb2 < L && kb2 <= q1 && nb > q1) ? p3 : 0.f;
                    }
                    s[mi][n][0] = p0; s[mi][n][1] = p1; s[mi][n][2] = p2; s[mi][n][3] = p3;
                    *reinterpret_cast<uint32_t*>(sP + swz(r0, col >> 3) + (col & 7) * 2) = pack2(p0, p1);
                    *reinterpret_cast<uint32_t*>(sP + swz(r1, col >> 3) + (col & 7) * 2) = pack2(p2, p3);
                }
            }
            // ---- 阶段一 b:dP = dO·Vᵀ,dS = P∘(dP − δ),写回 sS
            {
                float dp[2][4][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int n = 0; n < 4; ++n) dp[mi][n][0] = dp[mi][n][1] = dp[mi][n][2] = dp[mi][n][3] = 0.f;
                uint32_t a[2][2][4], bv[2][4];
                auto load_a = [&](int kk, int slot) {
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) ldsm4(a[slot][mi], sptr(cD + swz(wq * 32 + mi * 16 + (lane & 15), kk * 2 + (lane >> 4))));
                };
                load_a(0, 0);
#pragma unroll
                for (int kk = 0; kk < D / 16; ++kk) {
                    const int cur = kk & 1;
                    if (kk + 1 < D / 16) load_a(kk + 1, cur ^ 1);
#pragma unroll
                    for (int p2 = 0; p2 < 2; ++p2) ldsm4(bv[p2], sptr(sV + swz(wk * 32 + p2 * 16 + (lane & 15), kk * 2 + (lane >> 4))));
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                        for (int p2 = 0; p2 < 2; ++p2) {
                            mma16816(dp[mi][2 * p2], a[cur][mi], bv[p2][0], bv[p2][2]);
                            mma16816(dp[mi][2 * p2 + 1], a[cur][mi], bv[p2][1], bv[p2][3]);
                        }
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int r0 = wq * 32 + mi * 16 + (lane >> 2), r1 = r0 + 8;
                    const float d0 = cDl[r0], d1 = cDl[r1];
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const int col = wk * 32 + n * 8 + 2 * (lane & 3);
                        *reinterpret_cast<uint32_t*>(sS + swz(r0, col >> 3) + (col & 7) * 2) = pack2(s[mi][n][0] * (dp[mi][n][0] - d0), s[mi][n][1] * (dp[mi][n][1] - d0));
                        *reinterpret_cast<uint32_t*>(sS + swz(r1, col >> 3) + (col & 7) * 2) = pack2(s[mi][n][2] * (dp[mi][n][2] - d1), s[mi][n][3] * (dp[mi][n][3] - d1));
                    }
                }
            }
            __syncthreads();                           // sP/sS 就绪
            // ---- 阶段二:dV += Pᵀ·dO,dK += dSᵀ·Qs(warp:键 32wk.. 行 × d 64wd.. 列;A 从 sP/sS 转置读)
            {
                uint32_t ap[2][4], as[2][4], bd[2][4], bq[2][4];
                auto load_a = [&](int ks) {
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int row = ks * 16 + (lane & 7) + ((lane >> 4) << 3), ch = ((wk * 32 + mi * 16) >> 3) + ((lane >> 3) & 1);
                        ldsm4t(ap[mi], sptr(sP + swz(row, ch)));
                        ldsm4t(as[mi], sptr(sS + swz(row, ch)));
                    }
                };
                auto load_b = [&](int ks, int ndp, int slot) {
                    const int row = ks * 16 + (lane & 15), ch = ((wd * 64) >> 3) + ndp * 2 + (lane >> 4);
                    ldsm4t(bd[slot], sptr(cD + swz(row, ch)));
                    ldsm4t(bq[slot], sptr(cQ + swz(row, ch)));
                };
                load_a(0); load_b(0, 0, 0);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
                    for (int ndp = 0; ndp < 4; ++ndp) {
                        const int st = ks * 4 + ndp, cur = st & 1;
                        if (ndp + 1 < 4) load_b(ks, ndp + 1, cur ^ 1); else if (ks + 1 < 4) load_b(ks + 1, 0, cur ^ 1);
#pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            mma16816(dv[mi][2 * ndp], ap[mi], bd[cur][0], bd[cur][1]);
                            mma16816(dv[mi][2 * ndp + 1], ap[mi], bd[cur][2], bd[cur][3]);
                            mma16816(dk[mi][2 * ndp], as[mi], bq[cur][0], bq[cur][1]);
                            mma16816(dk[mi][2 * ndp + 1], as[mi], bq[cur][2], bq[cur][3]);
                        }
                    }
                    if (ks + 1 < 4) load_a(ks + 1);
                }
            }
            // ---- 阶段三:dQ_tile = dS·K(warp:查询 32wq.. 行 × d 32wd3.. 列)→ 原子加
            if (FUSE_DQ) {
                float acc[2][4][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int n = 0; n < 4; ++n) acc[mi][n][0] = acc[mi][n][1] = acc[mi][n][2] = acc[mi][n][3] = 0.f;
                uint32_t a[2][2][4], bk[2][2][4];
                auto load_a = [&](int ks, int slot) {
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) ldsm4(a[slot][mi], sptr(sS + swz(wq * 32 + mi * 16 + (lane & 15), ks * 2 + (lane >> 4))));
                };
                auto load_b = [&](int ks, int slot) {
#pragma unroll
                    for (int p2 = 0; p2 < 2; ++p2) ldsm4t(bk[slot][p2], sptr(sK + swz(ks * 16 + (lane & 15), ((wd3 * 32) >> 3) + p2 * 2 + (lane >> 4))));
                };
                load_a(0, 0); load_b(0, 0);
#pragma unroll
                for (int ks = 0; ks < BLK / 16; ++ks) {
                    const int cur = ks & 1;
                    if (ks + 1 < BLK / 16) { load_a(ks + 1, cur ^ 1); load_b(ks + 1, cur ^ 1); }
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                        for (int p2 = 0; p2 < 2; ++p2) {
                            mma16816(acc[mi][2 * p2], a[cur][mi], bk[cur][p2][0], bk[cur][p2][1]);
                            mma16816(acc[mi][2 * p2 + 1], a[cur][mi], bk[cur][p2][2], bk[cur][p2][3]);
                        }
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int q0 = qbase + wq * 32 + mi * 16 + (lane >> 2), q1 = q0 + 8;
                    const bool v0 = q0 >= QSTART && q0 < L, v1 = q1 >= QSTART && q1 < L;
                    float* p0 = dqb + (long)(q0 - QSTART) * sal + wd3 * 32 + 2 * (lane & 3);
                    float* p1 = dqb + (long)(q1 - QSTART) * sal + wd3 * 32 + 2 * (lane & 3);
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        if (v0) { atomicAdd(p0 + n * 8, acc[mi][n][0]); atomicAdd(p0 + n * 8 + 1, acc[mi][n][1]); }
                        if (v1) { atomicAdd(p1 + n * 8, acc[mi][n][2]); atomicAdd(p1 + n * 8 + 1, acc[mi][n][3]); }
                    }
                }
            }
            __syncthreads();                           // 下一 tile 才能覆盖 sP/sS 与当前 Q/dO 缓冲
        }
    }
    // ---- 写回 dK(÷log2e)、dV:键行 sKid[...],d 列 64wd + ...
    const float inv = 1.f / LOG2E;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int kid = sKid[wk * 32 + mi * 16 + (lane >> 2) + rr * 8];
            if (kid >= L) continue;
            __nv_bfloat16* gk = DK + (long)b * sgb + (long)hk * sgh + (long)kid * sgl + wd * 64;
            __nv_bfloat16* gv = DV + (long)b * sgb + (long)hk * sgh + (long)kid * sgl + wd * 64;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = n * 8 + 2 * (lane & 3);
                *reinterpret_cast<uint32_t*>(gk + c) = pack2(dk[mi][n][2 * rr] * inv, dk[mi][n][2 * rr + 1] * inv);
                *reinterpret_cast<uint32_t*>(gv + c) = pack2(dv[mi][n][2 * rr], dv[mi][n][2 * rr + 1]);
            }
        }
}

constexpr size_t DKDV2_SMEM = (size_t)2 * 128 * ROWB + 4 * 64 * ROWB + 2 * 64 * ROWB + 4 * 64 * sizeof(float) + 2 * 128 * sizeof(int);

template <int BM> size_t smem_bytes() { return (size_t)BM * ROWB + 4 * BN * ROWB + 2 * BN * sizeof(int); }

template <int BM, int NW>
int launch(const void* Q, const void* K, const void* V, const void* IDX, const void* NE, const void* CNT, void* O, void* LSE,
           long sqb, long sql, long sqh, long skb, long skl, long skh, long sob, long sol, long soh,
           long sib, long sinb, long scb, long scnb, int B, int H, int L, int QSTART, int QBLK0, int REP, float scale,
           int nblocks, cudaStream_t st) {
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(fwd_kernel<BM, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes<BM>()); attr = true; }
    fwd_kernel<BM, NW><<<dim3(nblocks, B * H), NW * 32, smem_bytes<BM>(), st>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V, (const int*)IDX, (const int*)NE, (const int*)CNT,
        (__nv_bfloat16*)O, (float*)LSE, sqb, sql, sqh, skb, skl, skh, sob, sol, soh, sib, sinb, scb, scnb, H, L, QSTART, QBLK0, REP, scale);
    return (int)cudaGetLastError();
}

template <int BM, int NW>
int launch_dq(const void* Q, const void* K, const void* V, const void* DO, const void* IDX, const void* NE, const void* CNT,
              const void* LSE, const void* DELTA, void* DQ, long sqb, long sql, long sqh, long skb, long skl, long skh,
              long sdb, long sdl, long sdh, long sib, long sinb, long scb, long scnb, int B, int H, int L, int QSTART, int QBLK0,
              int REP, float scale, int nblocks, cudaStream_t st) {
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(dq_kernel<BM, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dq_smem_bytes<BM>()); attr = true; }
    dq_kernel<BM, NW><<<dim3(nblocks, B * H), NW * 32, dq_smem_bytes<BM>(), st>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V, (const __nv_bfloat16*)DO,
        (const int*)IDX, (const int*)NE, (const int*)CNT, (const float*)LSE, (const float*)DELTA, (__nv_bfloat16*)DQ,
        sqb, sql, sqh, skb, skl, skh, sdb, sdl, sdh, sib, sinb, scb, scnb, H, L, QSTART, QBLK0, REP, scale);
    return (int)cudaGetLastError();
}

template <bool FUSE>
int launch_dkdv2(const void* Q, const void* K, const void* V, const void* DO, const void* NX, const void* KIDX, const void* QLO_,
                 const void* QHI_, const void* LSE, const void* DELTA, void* DK, void* DV, void* DQACC,
                 long sqb, long sql, long sqh, long skb, long skl, long skh, long sdb, long sdl, long sdh, long sgb, long sgl, long sgh,
                 long sxb, long sxl, long shb, long shn, long sab, long sal, long sah,
                 int B, int Hkv, int H, int L, int QSTART, int QBLK0, int REP, int nblocks, cudaStream_t st) {
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(dkdv2_kernel<FUSE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)DKDV2_SMEM); attr = true; }
    dkdv2_kernel<FUSE><<<dim3(nblocks, B * Hkv), 256, DKDV2_SMEM, st>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V, (const __nv_bfloat16*)DO,
        (const int*)NX, (const int*)KIDX, (const int*)QLO_, (const int*)QHI_, (const float*)LSE, (const float*)DELTA,
        (__nv_bfloat16*)DK, (__nv_bfloat16*)DV, (float*)DQACC, sqb, sql, sqh, skb, skl, skh, sdb, sdl, sdh, sgb, sgl, sgh,
        sxb, sxl, shb, shn, sab, sal, sah, H, L, QSTART, QBLK0, REP);
    return (int)cudaGetLastError();
}

}  // namespace

extern "C" int pte_set_device(int dev) { return (int)cudaSetDevice(dev); }

// dkdv:FA2 式换布局核;fuse=1 时同时把 dQ 以 fp32 原子加累加进 DQACC(须预清零,调用方乘 scale)
extern "C" int pte_attn_dkdv(const void* Q, const void* K, const void* V, const void* DO, const void* NX, const void* KIDX,
                             const void* QLO_, const void* QHI_, const void* LSE, const void* DELTA, void* DK, void* DV, void* DQACC,
                             long sqb, long sql, long sqh, long skb, long skl, long skh, long sdb, long sdl, long sdh,
                             long sgb, long sgl, long sgh, long sxb, long sxl, long shb, long shn, long sab, long sal, long sah,
                             int B, int Hkv, int H, int L, int QSTART, int QBLK0, int REP, int fuse, int nblocks, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    if (fuse) return launch_dkdv2<true>(Q, K, V, DO, NX, KIDX, QLO_, QHI_, LSE, DELTA, DK, DV, DQACC, sqb, sql, sqh, skb, skl, skh, sdb, sdl, sdh, sgb, sgl, sgh, sxb, sxl, shb, shn, sab, sal, sah, B, Hkv, H, L, QSTART, QBLK0, REP, nblocks, st);
    return launch_dkdv2<false>(Q, K, V, DO, NX, KIDX, QLO_, QHI_, LSE, DELTA, DK, DV, DQACC, sqb, sql, sqh, skb, skl, skh, sdb, sdl, sdh, sgb, sgl, sgh, sxb, sxl, shb, shn, sab, sal, sah, B, Hkv, H, L, QSTART, QBLK0, REP, nblocks, st);
}

// variant:0 = BM64/4 warp(2 块/SM),1 = BM128/8 warp,2 = BM128/4 warp(每 warp 32 行),3 = BM256/8 warp(每 warp 32 行)
extern "C" int pte_attn_fwd(const void* Q, const void* K, const void* V, const void* IDX, const void* NE, const void* CNT,
                            void* O, void* LSE, long sqb, long sql, long sqh, long skb, long skl, long skh,
                            long sob, long sol, long soh, long sib, long sinb, long scb, long scnb,
                            int B, int H, int L, int QSTART, int QBLK0, int REP, float scale, int variant, int nblocks, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    switch (variant) {
    case 0: return launch<64, 4>(Q, K, V, IDX, NE, CNT, O, LSE, sqb, sql, sqh, skb, skl, skh, sob, sol, soh, sib, sinb, scb, scnb, B, H, L, QSTART, QBLK0, REP, scale, nblocks, st);
    case 1: return launch<128, 8>(Q, K, V, IDX, NE, CNT, O, LSE, sqb, sql, sqh, skb, skl, skh, sob, sol, soh, sib, sinb, scb, scnb, B, H, L, QSTART, QBLK0, REP, scale, nblocks, st);
    case 2: return launch<128, 4>(Q, K, V, IDX, NE, CNT, O, LSE, sqb, sql, sqh, skb, skl, skh, sob, sol, soh, sib, sinb, scb, scnb, B, H, L, QSTART, QBLK0, REP, scale, nblocks, st);
    case 3: return launch<256, 8>(Q, K, V, IDX, NE, CNT, O, LSE, sqb, sql, sqh, skb, skl, skh, sob, sol, soh, sib, sinb, scb, scnb, B, H, L, QSTART, QBLK0, REP, scale, nblocks, st);
    default: return -1;
    }
}

// dq:variant 0 = BM128/8 warp
extern "C" int pte_attn_dq(const void* Q, const void* K, const void* V, const void* DO, const void* IDX, const void* NE, const void* CNT,
                           const void* LSE, const void* DELTA, void* DQ, long sqb, long sql, long sqh, long skb, long skl, long skh,
                           long sdb, long sdl, long sdh, long sib, long sinb, long scb, long scnb, int B, int H, int L, int QSTART,
                           int QBLK0, int REP, float scale, int variant, int nblocks, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    switch (variant) {
    case 0: return launch_dq<128, 8>(Q, K, V, DO, IDX, NE, CNT, LSE, DELTA, DQ, sqb, sql, sqh, skb, skl, skh, sdb, sdl, sdh, sib, sinb, scb, scnb, B, H, L, QSTART, QBLK0, REP, scale, nblocks, st);
    default: return -1;
    }
}
