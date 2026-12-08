// PTE 单行(B=1)解码的逐层融合核(sm_80,bf16 权重,head_dim=128)。每层 6 个核,替代逐算子路径的 13 个:
//   qkv_gemv : 无增益 RMS(块内重算)→ qkv GEMV(每 warp 一行,512 块)      qk_rope_slot: q/k RMS 归一(带增益)→ RoPE → q 写出、
//              k/v 入槽(bf16 槽表,或 int8 + 每槽尺度);block 0 顺带做本步开始的簿记(pos[new]=t, latest[new]=1)
//   attn     : split-K 注意力,可见性直接由 pos/latest 算,最后一个到达的块做归约(原子计数器),输出 o [H, hd]
//   oproj_res: h += bf16(Wo·o)                 gateup_silu: a = bf16(silu(bf16(Wg·x)) · bf16(Wu·x)), x = bf16(RMS(h)·g)
//   down_res : h += bf16(Wd·a)                 book_end   : latest[old]=0, pos[dead]=-1, latest[dead]=0
// 取整点与 pte/decode.py 的逐算子路径一致(GEMV 输出、归一化输出、旋转输出各取整一次为 bf16)。
// 第 7 节 step_kernel 把上述阶段合成一次启动的持久核(网格栅栏分隔阶段),并可选 int8 权重。
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <type_traits>
#ifndef PTE_DEC_U
#define PTE_DEC_U 2
#endif
#include <cstdint>
#include <cmath>

namespace {
constexpr int HD = 128;
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16(x)); }   // 取整到 bf16 再回 fp32

// 绕过 L1 且不可被编译器越过栅栏重排的载入(__ldcg 是无 memory 约束的非 volatile asm,实测被提到网格栅栏之前读到旧值)
__device__ __forceinline__ float ld_cg(const float* p) {
    float r; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ __nv_bfloat16 ld_cg(const __nv_bfloat16* p) {
    unsigned short r; asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(r) : "l"(p) : "memory"); return __ushort_as_bfloat16(r);
}

__device__ __forceinline__ uint2 ld_cg_v2(const void* p) {
    uint2 r; asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
// 把 bf16 向量 v[K](K ≤ 3072,256 线程)经 L2 装进共享内存 xs(fp32),可选 fp32 系数;返回本线程元素的平方和(供 RMS)
__device__ __forceinline__ float load_vec_smem(const __nv_bfloat16* __restrict__ v, int K, float* __restrict__ xs, int tid) {
    uint2 r[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) { const int i = (tid + c * 256) * 4; if (i < K) r[c] = ld_cg_v2(v + i); }
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int i = (tid + c * 256) * 4;
        if (i < K) {
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&r[c]);
            const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
            xs[i] = a.x; xs[i + 1] = a.y; xs[i + 2] = b.x; xs[i + 3] = b.y;
            ss = fmaf(a.x, a.x, ss); ss = fmaf(a.y, a.y, ss); ss = fmaf(b.x, b.x, ss); ss = fmaf(b.y, b.y, ss);
        }
    }
    return ss;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o));
    return x;
}
// 块内求和(≤ 32 个 warp),red 为 ≥ 32 个 float 的共享内存
__device__ __forceinline__ float block_sum(float x, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    x = warp_sum(x);
    __syncthreads();
    if (lane == 0) red[warp] = x;
    __syncthreads();
    float t = (threadIdx.x < nw) ? red[threadIdx.x] : 0.f;
    if (warp == 0) t = warp_sum(t);
    if (threadIdx.x == 0) red[0] = t;
    __syncthreads();
    return red[0];
}

// 一行 W[n](bf16,n 是 256 的倍数)与寄存器里的 x(每 lane 持有 n/256 组、每组 8 个 fp32)的点积;返回 lane 0 的和
template <int NIT>
__device__ __forceinline__ float row_dot(const __nv_bfloat16* __restrict__ w, const float (&x)[NIT][8], int lane) {
    float acc = 0.f;
    uint4 raw[NIT];
#pragma unroll
    for (int it = 0; it < NIT; ++it) raw[it] = __ldg(reinterpret_cast<const uint4*>(w + it * 256 + lane * 8));
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(p[k]);
            acc = fmaf(f.x, x[it][2 * k], acc); acc = fmaf(f.y, x[it][2 * k + 1], acc);
        }
    }
    return warp_sum(acc);
}
// 同 row_dot,权重行为 int8(每 lane 每次 8 字节),fp32 累加;尺度由调用方乘
template <int NIT>
__device__ __forceinline__ float row_dot8(const int8_t* __restrict__ w, const float (&x)[NIT][8], int lane) {
    float acc = 0.f;
    uint2 raw[NIT];
#pragma unroll
    for (int it = 0; it < NIT; ++it) raw[it] = __ldg(reinterpret_cast<const uint2*>(w + it * 256 + lane * 8));
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const unsigned u0 = raw[it].x, u1 = raw[it].y;
        acc = fmaf((float)(int)(signed char)(u0 & 0xffu), x[it][0], acc); acc = fmaf((float)(int)(signed char)((u0 >> 8) & 0xffu), x[it][1], acc);
        acc = fmaf((float)(int)(signed char)((u0 >> 16) & 0xffu), x[it][2], acc); acc = fmaf((float)(int)(signed char)(u0 >> 24), x[it][3], acc);
        acc = fmaf((float)(int)(signed char)(u1 & 0xffu), x[it][4], acc); acc = fmaf((float)(int)(signed char)((u1 >> 8) & 0xffu), x[it][5], acc);
        acc = fmaf((float)(int)(signed char)((u1 >> 16) & 0xffu), x[it][6], acc); acc = fmaf((float)(int)(signed char)(u1 >> 24), x[it][7], acc);
    }
    return warp_sum(acc);
}
template <int NIT, bool W8>
__device__ __forceinline__ float row_dot_w(const void* __restrict__ w, const float* __restrict__ sc, int r, const float (&x)[NIT][8], int lane) {
    if (W8) return row_dot8<NIT>(reinterpret_cast<const int8_t*>(w) + (long)r * (NIT * 256), x, lane) * sc[r];
    return row_dot<NIT>(reinterpret_cast<const __nv_bfloat16*>(w) + (long)r * (NIT * 256), x, lane);
}
// 把向量 v[n](bf16)按 row_dot 的布局装进寄存器,可选乘以每元素系数
template <int NIT>
__device__ __forceinline__ void load_x(const __nv_bfloat16* __restrict__ v, float (&x)[NIT][8], int lane) {
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const uint4 raw = *reinterpret_cast<const uint4*>(v + it * 256 + lane * 8);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float2 f = __bfloat1622float2(p[k]); x[it][2 * k] = f.x; x[it][2 * k + 1] = f.y; }
    }
}

// ------------------------------------------------------------------ 1a. 无增益 RMS + qkv GEMV:grid = N/8,block 256(每 warp 一行)
template <int NIT, bool W8>
__global__ void __launch_bounds__(256)
qkv_gemv_kernel(const __nv_bfloat16* __restrict__ h, const void* __restrict__ Wqkv, const float* __restrict__ sc, __nv_bfloat16* __restrict__ out, float eps) {
    constexpr int DM = NIT * 256;
    __shared__ float red[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < DM / 256; ++i) { const float v = bf2f(h[tid + i * 256]); ss += v * v; }
    const float rstd = rsqrtf(block_sum(ss, red) / DM + eps);
    float x[NIT][8];
    load_x<NIT>(h, x, lane);
#pragma unroll
    for (int it = 0; it < NIT; ++it)
#pragma unroll
        for (int k = 0; k < 8; ++k) x[it][k] = rbf(x[it][k] * rstd);                  // hn = bf16(rms(h))
    const int r = blockIdx.x * 8 + warp;
    const float d = row_dot_w<NIT, W8>(Wqkv, sc, r, x, lane);
    if (lane == 0) out[r] = f2bf(d);
}

// ------------------------------------------------------------------ 1b. q/k 归一(带增益)+ RoPE,q 写出、k/v 入槽:grid = H + 2·Hkv,block 128
template <bool INT8>
__global__ void __launch_bounds__(128)
qk_rope_slot_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ gq, const __nv_bfloat16* __restrict__ gk,
                    const float* __restrict__ cosT, const float* __restrict__ sinT, const long* __restrict__ in6,
                    void* __restrict__ Kt, void* __restrict__ Vt, float* __restrict__ Ks, float* __restrict__ Vs,
                    const float* __restrict__ ksm, __nv_bfloat16* __restrict__ q_out, long* __restrict__ pos, unsigned char* __restrict__ latest,
                    int H, int HKV, long sKs, long sKh, float eps, int book) {
    // ksm[HD]:int8 时的 K 通道平滑因子(k_norm 增益按 RoPE 配对取大):K 除以它再量化,q 乘上它,点积不变
    __shared__ float red[32];
    __shared__ float rowv[HD], tmp[HD];
    const int hb = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long t = in6[1], nw = in6[2];
    if (book && hb == 0 && tid == 0) { pos[nw] = t; latest[nw] = 1; }
    rowv[tid] = bf2f(qkv[hb * HD + tid]);
    const bool isq = hb < H, isk = !isq && hb < H + HKV;
    const int hk = isq ? 0 : (isk ? hb - H : hb - H - HKV);
    __syncthreads();
    if (isq || isk) {                                                                     // RMS 归一(带增益)→ RoPE
        const float r2 = rsqrtf(block_sum(rowv[tid] * rowv[tid], red) / HD + eps);
        tmp[tid] = rbf(rowv[tid] * r2 * bf2f((isq ? gq : gk)[tid]));
        __syncthreads();
        if (tid < HD / 2) {
            const float c = cosT[t * (HD / 2) + tid], s_ = sinT[t * (HD / 2) + tid];
            const float x1 = tmp[tid], x2 = tmp[tid + HD / 2];
            rowv[tid] = rbf(x1 * c - x2 * s_); rowv[tid + HD / 2] = rbf(x1 * s_ + x2 * c);
        }
        __syncthreads();
    }
    if (isq) { q_out[hb * HD + tid] = f2bf(INT8 ? rowv[tid] * ksm[tid] : rowv[tid]); return; }
    if (INT8) {
        const float val = isk ? rowv[tid] / ksm[tid] : rowv[tid];
        float am = warp_max(fabsf(val));
        if (lane == 0) red[warp] = am;
        __syncthreads();
        const float mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        const float inv = (mx > 0.f) ? 127.f / mx : 0.f;
        int8_t* dst = reinterpret_cast<int8_t*>(isk ? Kt : Vt) + nw * sKs + (long)hk * sKh + tid;
        *dst = (int8_t)__float2int_rn(val * inv);
        if (tid == 0) (isk ? Ks : Vs)[nw * HKV + hk] = mx / 127.f;
    } else {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(isk ? Kt : Vt) + nw * sKs + (long)hk * sKh + tid;
        *dst = f2bf(rowv[tid]);
    }
}

// ------------------------------------------------------------------ 2. 注意力(split-K + 末块归约)
// 注意力主体(块 = (hk, sp),槽段 [lo, hi)):qv 为本 lane 持有的 REP 个头的 q 分量(已旋转、未乘 scale);
// 由 attn_kernel(逐层多核路径)与 step_kernel(持久核)共用。末块归约读 part 一律绕过 L1(__ldcg)。
template <bool INT8, int REP>
__device__ __forceinline__ void attn_body(const float (&qv)[REP][8], const void* __restrict__ Kt, const void* __restrict__ Vt,
                                          const float* __restrict__ Ks, const float* __restrict__ Vs, const long* __restrict__ pos,
                                          const unsigned char* __restrict__ latest, long t, float* __restrict__ part, int* __restrict__ counter,
                                          __nv_bfloat16* __restrict__ o, int HKV, int hk, int sp, int lo, int hi, int ns, long sKs, long sKh,
                                          int W, float sc2, int tid, int lane, int warp) {
    constexpr int DPL = 8;                             // 每 lane 持有的维数(int8 也取 8:每 lane 8 字节载入,寄存器与 bf16 相同,占用翻倍)
    constexpr int LPR = HD / DPL;                      // 每行的 lane 数(16)
    constexpr int RPW = 32 / LPR;                      // 每 warp 同时处理的行数(2)
    typedef typename std::conditional<INT8, uint2, uint4>::type LoadT;
    constexpr int NWARP = 8;
    __shared__ float s_m[NWARP][REP], s_l[NWARP][REP];
    __shared__ float sacc[NWARP][REP][HD];             // 每 warp 一份(子 warp 先在寄存器里合并)
    __shared__ float smg[64 * REP];                    // 末块归约:各部分量的 m(ns ≤ 64)
    __shared__ int s_last;
    const int sub = lane / LPR, dl = lane % LPR;      // 子 warp 号、子 warp 内 lane
    float m[REP], l[REP], acc[REP][DPL];
#pragma unroll
    for (int r = 0; r < REP; ++r) { m[r] = -INFINITY; l[r] = 0.f;
#pragma unroll
        for (int d = 0; d < DPL; ++d) acc[r][d] = 0.f; }
    constexpr int U = PTE_DEC_U;                       // 每子 warp 一组在飞的槽数;两组寄存器交替(A/B):消费 A 时 B 的载入已在飞
    constexpr int STRIDE = NWARP * RPW * U;
    // pos/latest/K/V 全部无条件发出(槽号夹到有效范围),不可见的槽事后按掩码置零,避免"先读 pos 再分支再读 K"的串行延迟
    auto issue = [&](int s0, LoadT (&kr)[U], LoadT (&vr)[U], long (&pv)[U], unsigned char (&lv)[U], float (&ksc)[U], float (&vsc)[U]) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int sl = s0 + u * NWARP * RPW + sub;
            const int slot = (sl < hi) ? sl : (hi - 1);
            pv[u] = pos[slot]; lv[u] = latest[slot];
            if (INT8) {
                kr[u] = __ldg(reinterpret_cast<const LoadT*>(reinterpret_cast<const int8_t*>(Kt) + (long)slot * sKs + (long)hk * sKh + dl * DPL));
                vr[u] = __ldg(reinterpret_cast<const LoadT*>(reinterpret_cast<const int8_t*>(Vt) + (long)slot * sKs + (long)hk * sKh + dl * DPL));
                ksc[u] = Ks[(long)slot * HKV + hk]; vsc[u] = Vs[(long)slot * HKV + hk];
            } else {
                kr[u] = __ldg(reinterpret_cast<const LoadT*>(reinterpret_cast<const __nv_bfloat16*>(Kt) + (long)slot * sKs + (long)hk * sKh + dl * DPL));
                vr[u] = __ldg(reinterpret_cast<const LoadT*>(reinterpret_cast<const __nv_bfloat16*>(Vt) + (long)slot * sKs + (long)hk * sKh + dl * DPL));
            }
        }
    };
    auto consume = [&](int s0, const LoadT (&kr)[U], const LoadT (&vr)[U], const long (&pv)[U], const unsigned char (&lv)[U],
                       const float (&ksc)[U], const float (&vsc)[U]) {
        // 分块在线 softmax:先算 U 个槽的分数(U 条独立的归约链交错在飞),再对每头做一次 max/重标定,而不是逐槽串行更新
        float sc[U][REP];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int sl = s0 + u * NWARP * RPW + sub;
            const bool vis = (sl < hi) && (pv[u] >= 0) && ((pv[u] >= t - W) || lv[u]);
            float kv[DPL];
            if (INT8) {
                const int8_t* k8 = reinterpret_cast<const int8_t*>(&kr[u]);
#pragma unroll
                for (int d = 0; d < DPL; ++d) kv[d] = (float)k8[d] * ksc[u];
            } else {
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr[u]);
#pragma unroll
                for (int d = 0; d < DPL / 2; ++d) { const float2 a_ = __bfloat1622float2(k2[d]); kv[2 * d] = a_.x; kv[2 * d + 1] = a_.y; }
            }
#pragma unroll
            for (int r = 0; r < REP; ++r) {
                float s_ = 0.f;
#pragma unroll
                for (int d = 0; d < DPL; ++d) s_ = fmaf(qv[r][d], kv[d], s_);
#pragma unroll
                for (int off = LPR / 2; off > 0; off >>= 1) s_ += __shfl_xor_sync(0xffffffff, s_, off);   // 子 warp 内归约
                sc[u][r] = vis ? s_ * sc2 : -INFINITY;
            }
        }
#pragma unroll
        for (int r = 0; r < REP; ++r) {
            float mx = m[r];
#pragma unroll
            for (int u = 0; u < U; ++u) mx = fmaxf(mx, sc[u][r]);
            const float al = (mx == -INFINITY) ? 1.f : exp2f(m[r] - mx);
            l[r] *= al;
#pragma unroll
            for (int d = 0; d < DPL; ++d) acc[r][d] *= al;
            m[r] = mx;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float vv[DPL];
            if (INT8) {
                const int8_t* v8 = reinterpret_cast<const int8_t*>(&vr[u]);
#pragma unroll
                for (int d = 0; d < DPL; ++d) vv[d] = (float)v8[d] * vsc[u];
            } else {
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr[u]);
#pragma unroll
                for (int d = 0; d < DPL / 2; ++d) { const float2 b_ = __bfloat1622float2(v2[d]); vv[2 * d] = b_.x; vv[2 * d + 1] = b_.y; }
            }
#pragma unroll
            for (int r = 0; r < REP; ++r) {
                const float p = (sc[u][r] == -INFINITY) ? 0.f : exp2f(sc[u][r] - m[r]);
                l[r] += p;
#pragma unroll
                for (int d = 0; d < DPL; ++d) acc[r][d] = fmaf(p, vv[d], acc[r][d]);
            }
        }
    };
    LoadT krA[U], vrA[U], krB[U], vrB[U]; long pvA[U], pvB[U]; unsigned char lvA[U], lvB[U]; float kscA[U], vscA[U], kscB[U], vscB[U];
    int s0 = lo + warp * RPW;
    if (s0 < hi) {
        issue(s0, krA, vrA, pvA, lvA, kscA, vscA);
        while (true) {
            const int s1 = s0 + STRIDE;
            if (s1 < hi) issue(s1, krB, vrB, pvB, lvB, kscB, vscB);
            consume(s0, krA, vrA, pvA, lvA, kscA, vscA);
            if (s1 >= hi) break;
            s0 = s1 + STRIDE;
            if (s0 < hi) issue(s0, krA, vrA, pvA, lvA, kscA, vscA);
            consume(s1, krB, vrB, pvB, lvB, kscB, vscB);
            if (s0 >= hi) break;
        }
    }
    // 子 warp 之间先在寄存器里合并(同 dl 的 lane 持同一段维度):每 warp 只留一份部分量,共享内存只要 NWARP 份
#pragma unroll
    for (int off = LPR; off < 32; off <<= 1) {
#pragma unroll
        for (int r = 0; r < REP; ++r) {
            const float mo = __shfl_xor_sync(0xffffffff, m[r], off), lo_ = __shfl_xor_sync(0xffffffff, l[r], off);
            const float mn = fmaxf(m[r], mo);
            const float a = (m[r] == -INFINITY) ? 0.f : exp2f(m[r] - mn), b = (mo == -INFINITY) ? 0.f : exp2f(mo - mn);
            l[r] = l[r] * a + lo_ * b;
#pragma unroll
            for (int d = 0; d < DPL; ++d) acc[r][d] = acc[r][d] * a + __shfl_xor_sync(0xffffffff, acc[r][d], off) * b;
            m[r] = mn;
        }
    }
    if (sub == 0) {
#pragma unroll
        for (int r = 0; r < REP; ++r) {
            if (dl == 0) { s_m[warp][r] = m[r]; s_l[warp][r] = l[r]; }
#pragma unroll
            for (int d = 0; d < DPL; ++d) sacc[warp][r][dl * DPL + d] = acc[r][d];
        }
    }
    __syncthreads();
    // 块内合并 NWARP 份 → 写部分量;线程 (r, d) 处理一个分量
    float* pb = part + ((long)(hk * ns + sp) * REP) * (HD + 2);
    for (int idx = tid; idx < REP * HD; idx += 256) {
        const int r = idx / HD, d = idx % HD;
        float mg = -INFINITY;
        for (int w = 0; w < NWARP; ++w) mg = fmaxf(mg, s_m[w][r]);
        const float ms = (mg == -INFINITY) ? 0.f : mg;
        float lg = 0.f, ag = 0.f;
        for (int w = 0; w < NWARP; ++w) {
            const float wgt = (s_m[w][r] == -INFINITY) ? 0.f : exp2f(s_m[w][r] - ms);
            lg += s_l[w][r] * wgt; ag += sacc[w][r][d] * wgt;
        }
        pb[r * (HD + 2) + 2 + d] = ag;
        if (d == 0) { pb[r * (HD + 2)] = mg; pb[r * (HD + 2) + 1] = lg; }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(&counter[hk], 1) == ns - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // 末块:各部分量的 m 并行装入共享内存,算全局 m 与权重;acc 的 ns 次加载按 4 展开
    if (tid < ns * REP) { const int s_ = tid / REP, r = tid % REP; smg[tid] = ld_cg(part + ((long)(hk * ns + s_) * REP + r) * (HD + 2)); }
    __syncthreads();
    for (int idx = tid; idx < REP * HD; idx += 256) {
        const int r = idx / HD, d = idx % HD;
        float mg = -INFINITY;
        for (int s_ = 0; s_ < ns; ++s_) mg = fmaxf(mg, smg[s_ * REP + r]);
        const float ms = (mg == -INFINITY) ? 0.f : mg;
        float lg = 0.f, ag = 0.f;
        int s_ = 0;
        for (; s_ + 8 <= ns; s_ += 8) {                   // 8 份的载入一起在飞(L2 延迟只付一次)
            float lv[8], av[8], wv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float* ps = part + ((long)(hk * ns + s_ + j) * REP + r) * (HD + 2);
                lv[j] = ld_cg(ps + 1); av[j] = ld_cg(ps + 2 + d);
                const float mj = smg[(s_ + j) * REP + r];
                wv[j] = (mj == -INFINITY) ? 0.f : exp2f(mj - ms);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) { lg = fmaf(lv[j], wv[j], lg); ag = fmaf(av[j], wv[j], ag); }
        }
        for (; s_ < ns; ++s_) {
            const float* ps = part + ((long)(hk * ns + s_) * REP + r) * (HD + 2);
            const float wgt = (smg[s_ * REP + r] == -INFINITY) ? 0.f : exp2f(smg[s_ * REP + r] - ms);
            lg += ld_cg(ps + 1) * wgt; ag += ld_cg(ps + 2 + d) * wgt;
        }
        o[(hk * REP + r) * HD + d] = f2bf((lg == 0.f) ? 0.f : ag / lg);
    }
    if (tid == 0) counter[hk] = 0;
}

// grid = (Hkv, ns),block 256(8 warp);每 warp 一次处理 2 个槽(半 warp 一槽、每 lane 8 维)、预取 2 组双缓冲,半 warp 各自在线 softmax,
// 块内合并后写部分量 [Hkv, ns, REP, HD+2];最后到达的块归约 ns 份 → o[H, HD]。q 已含旋转,scale 在核内(log2 域)。
template <bool INT8, int REP>
__global__ void __launch_bounds__(256)
attn_kernel(const __nv_bfloat16* __restrict__ q, const void* __restrict__ Kt, const void* __restrict__ Vt,
            const float* __restrict__ Ks, const float* __restrict__ Vs, const long* __restrict__ pos,
            const unsigned char* __restrict__ latest, const long* __restrict__ in6, float* __restrict__ part,
            int* __restrict__ counter, __nv_bfloat16* __restrict__ o, int HKV, int cap, int seg, int ns, long sKs, long sKh,
            int W, float scale) {
    const int hk = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int dl = lane % 16;
    const long t = in6[1];
    const int lo = sp * seg, hi = min(cap, lo + seg);
    float qv[REP][8];
#pragma unroll
    for (int r = 0; r < REP; ++r) {
        const uint4 raw = *reinterpret_cast<const uint4*>(q + (hk * REP + r) * HD + dl * 8);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int d = 0; d < 4; ++d) { const float2 f = __bfloat1622float2(q2[d]); qv[r][2 * d] = f.x; qv[r][2 * d + 1] = f.y; }
    }
    attn_body<INT8, REP>(qv, Kt, Vt, Ks, Vs, pos, latest, t, part, counter, o, HKV, hk, sp, lo, hi, ns, sKs, sKh, W, scale * LOG2E, tid, lane, warp);
}

// ------------------------------------------------------------------ 3/5. GEMV + 残差(就地写 h):grid = DM/8,block 256(8 warp,每 warp 一行)
template <int NIT, bool W8>
__global__ void __launch_bounds__(256)
gemv_res_kernel(__nv_bfloat16* __restrict__ h, const void* __restrict__ W, const float* __restrict__ sc, const __nv_bfloat16* __restrict__ v, int DM) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = blockIdx.x * 8 + warp;
    float x[NIT][8];
    load_x<NIT>(v, x, lane);
    const float d = row_dot_w<NIT, W8>(W, sc, r, x, lane);
    if (lane == 0) h[r] = f2bf(rbf(d) + bf2f(h[r]));
}

// ------------------------------------------------------------------ 4. RMS(带增益) + gate_up GEMV + SiLU·mul:grid = DFF/8,block 256
template <int NIT, bool W8>
__global__ void __launch_bounds__(256)
gateup_silu_kernel(const __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ g, const void* __restrict__ Wgu, const float* __restrict__ sc,
                   __nv_bfloat16* __restrict__ a, int DFF, float eps) {
    constexpr int DM = NIT * 256;
    __shared__ float red[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < DM / 256; ++i) { const float v = bf2f(h[tid + i * 256]); ss += v * v; }
    const float rstd = rsqrtf(block_sum(ss, red) / DM + eps);
    float x[NIT][8];
    load_x<NIT>(h, x, lane);
#pragma unroll
    for (int it = 0; it < NIT; ++it)
#pragma unroll
        for (int k = 0; k < 8; ++k) x[it][k] = rbf(x[it][k] * rstd * bf2f(g[it * 256 + lane * 8 + k]));
    const int j = blockIdx.x * 8 + warp;
    float ag, au;
    if (W8) {                                                                            // 两行的加载一起发出
        const int8_t* wg = reinterpret_cast<const int8_t*>(Wgu) + (long)j * DM; const int8_t* wu = reinterpret_cast<const int8_t*>(Wgu) + (long)(j + DFF) * DM;
        uint2 rg[NIT], ru[NIT];
#pragma unroll
        for (int it = 0; it < NIT; ++it) { rg[it] = __ldg(reinterpret_cast<const uint2*>(wg + it * 256 + lane * 8)); ru[it] = __ldg(reinterpret_cast<const uint2*>(wu + it * 256 + lane * 8)); }
        ag = 0.f; au = 0.f;
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const unsigned g0 = rg[it].x, g1 = rg[it].y, u0 = ru[it].x, u1 = ru[it].y;
            ag = fmaf((float)(int)(signed char)(g0 & 0xffu), x[it][0], ag); ag = fmaf((float)(int)(signed char)((g0 >> 8) & 0xffu), x[it][1], ag);
            ag = fmaf((float)(int)(signed char)((g0 >> 16) & 0xffu), x[it][2], ag); ag = fmaf((float)(int)(signed char)(g0 >> 24), x[it][3], ag);
            ag = fmaf((float)(int)(signed char)(g1 & 0xffu), x[it][4], ag); ag = fmaf((float)(int)(signed char)((g1 >> 8) & 0xffu), x[it][5], ag);
            ag = fmaf((float)(int)(signed char)((g1 >> 16) & 0xffu), x[it][6], ag); ag = fmaf((float)(int)(signed char)(g1 >> 24), x[it][7], ag);
            au = fmaf((float)(int)(signed char)(u0 & 0xffu), x[it][0], au); au = fmaf((float)(int)(signed char)((u0 >> 8) & 0xffu), x[it][1], au);
            au = fmaf((float)(int)(signed char)((u0 >> 16) & 0xffu), x[it][2], au); au = fmaf((float)(int)(signed char)(u0 >> 24), x[it][3], au);
            au = fmaf((float)(int)(signed char)(u1 & 0xffu), x[it][4], au); au = fmaf((float)(int)(signed char)((u1 >> 8) & 0xffu), x[it][5], au);
            au = fmaf((float)(int)(signed char)((u1 >> 16) & 0xffu), x[it][6], au); au = fmaf((float)(int)(signed char)(u1 >> 24), x[it][7], au);
        }
        ag = warp_sum(ag) * sc[j]; au = warp_sum(au) * sc[j + DFF];
    } else {
        const __nv_bfloat16* wg = reinterpret_cast<const __nv_bfloat16*>(Wgu) + (long)j * DM; const __nv_bfloat16* wu = reinterpret_cast<const __nv_bfloat16*>(Wgu) + (long)(j + DFF) * DM;
        uint4 rg[NIT], ru[NIT];
#pragma unroll
        for (int it = 0; it < NIT; ++it) { rg[it] = __ldg(reinterpret_cast<const uint4*>(wg + it * 256 + lane * 8)); ru[it] = __ldg(reinterpret_cast<const uint4*>(wu + it * 256 + lane * 8)); }
        ag = 0.f; au = 0.f;
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&rg[it]); const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&ru[it]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fg = __bfloat1622float2(pg[k]), fu = __bfloat1622float2(pu[k]);
                ag = fmaf(fg.x, x[it][2 * k], ag); ag = fmaf(fg.y, x[it][2 * k + 1], ag);
                au = fmaf(fu.x, x[it][2 * k], au); au = fmaf(fu.y, x[it][2 * k + 1], au);
            }
        }
        ag = warp_sum(ag); au = warp_sum(au);
    }
    const float gg = rbf(ag), uu = rbf(au);
    if (lane == 0) { const float s_ = rbf(gg / (1.f + __expf(-gg))); a[j] = f2bf(s_ * uu); }
}

// ------------------------------------------------------------------ 6. 本步结束的簿记
__global__ void book_end_kernel(const long* __restrict__ in6, long* __restrict__ pos, unsigned char* __restrict__ latest) {
    if (threadIdx.x == 0) {
        latest[in6[3]] = 0;
        pos[in6[4]] = -1; latest[in6[4]] = 0;
        pos[in6[5]] = -1; latest[in6[5]] = 0;
    }
#undef STAMP
#undef SYNC
}

// ------------------------------------------------------------------ 7. 持久核:B=1 一步的全部层在一次启动里完成
// grid = NB = ns·Hkv 块(每 SM 两块、全部常驻,主机按占用率核对),块 256 线程;每层 5 个阶段,阶段之间网格栅栏
// (计数 bar[0] + 代号 bar[1],主机每步先清零);阶段内工作按 (块, warp) 静态切分,输入向量每块装进共享内存(fp32)。
//   S1 qkv GEMV(每块重算 h 的 RMS)   S2 q 归一+旋转(每块重算自己 REP 个头)、含 new 的块写 k/v 槽、注意力主体
//   S3 o_proj+残差   S4 gate_up+SiLU   S5 down+残差;层间数据只经 L2(读用 __ldcg,同一 SM 的旧 L1 行不可信)。
// 权重 bf16,或 int8 + 每行 fp32 尺度(W8:每 lane 每次 16 个 int8,fp32 累加后乘尺度)。
struct LayerW {
    const void* wqkv; const float* sqkv; const __nv_bfloat16* gq; const __nv_bfloat16* gk;
    const void* wo; const float* so; const __nv_bfloat16* gffn; const void* wgu; const float* sgu; const void* wd; const float* sd;
    void* K; void* V; float* Ks; float* Vs; const float* ksm;
};

// 网格栅栏(bar[16] 由主机每步清零):块 b 先 release-加到组计数 bar[b%8](同址原子只有 nb/8 次),组内最后一个再加到顶层计数 bar[8],
// 顶层最后一个清零 9 个计数并 release-写代号到 bar[9];等待方 acquire-读 bar[9]。不用 __threadfence(fence.sc 实测每次栅栏 7 µs 的大头)。
__device__ __forceinline__ void grid_sync(unsigned* bar, unsigned nb, unsigned& gen) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned target = gen + 1;
        const unsigned g = blockIdx.x & 7, gsz = (nb - g + 7) / 8;
        unsigned old;
        asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(bar + g) : "memory");
        if (old == gsz - 1) {
            asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(bar + 8) : "memory");
            if (old == 7) {
#pragma unroll
                for (int i = 0; i < 9; ++i) bar[i] = 0;
                asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(bar + 9), "r"(target) : "memory");
            }
        }
        unsigned v;
        while (true) {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(bar + 9) : "memory");
            if (v >= target) break;
            __nanosleep(32);
        }
    }
    gen += 1;
    __syncthreads();
}

// 一行权重与共享内存里的 x(fp32)的点积:bf16 行每 lane 每次 8 个元素(256/迭代),int8 行每 lane 每次 16 个(512/迭代);4 次载入一起在飞
template <bool W8>
__device__ __forceinline__ float row_dot_s(const void* __restrict__ w, const float* __restrict__ xs, int K, int lane) {
    // 一行最多 3072 个元素:bf16 12 块(每 lane 每块 8 个)、int8 6 块(每 lane 每块 16 个),全部载入先发出再算,只付一次延迟
    constexpr int CH = W8 ? 512 : 256, MAXC = 3072 / CH, PL = CH / 32;
    const int nit = K / CH;
    uint4 raw[MAXC];
#pragma unroll
    for (int j = 0; j < MAXC; ++j)
        if (j < nit) raw[j] = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(w) + ((long)j * CH + lane * PL) * (W8 ? 1 : 2)));
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < MAXC; ++j) {
        if (j < nit) {
            const float* xp = xs + j * CH + lane * PL;
            if (W8) {
                const unsigned u[4] = {raw[j].x, raw[j].y, raw[j].z, raw[j].w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 x4 = *reinterpret_cast<const float4*>(xp + 4 * q);
                    acc = fmaf((float)(int)(signed char)(u[q] & 0xffu), x4.x, acc);
                    acc = fmaf((float)(int)(signed char)((u[q] >> 8) & 0xffu), x4.y, acc);
                    acc = fmaf((float)(int)(signed char)((u[q] >> 16) & 0xffu), x4.z, acc);
                    acc = fmaf((float)(int)(signed char)(u[q] >> 24), x4.w, acc);
                }
            } else {
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw[j]);
                const float4 x0 = *reinterpret_cast<const float4*>(xp), x1 = *reinterpret_cast<const float4*>(xp + 4);
                float2 f;
                f = __bfloat1622float2(p[0]); acc = fmaf(f.x, x0.x, acc); acc = fmaf(f.y, x0.y, acc);
                f = __bfloat1622float2(p[1]); acc = fmaf(f.x, x0.z, acc); acc = fmaf(f.y, x0.w, acc);
                f = __bfloat1622float2(p[2]); acc = fmaf(f.x, x1.x, acc); acc = fmaf(f.y, x1.y, acc);
                f = __bfloat1622float2(p[3]); acc = fmaf(f.x, x1.z, acc); acc = fmaf(f.y, x1.w, acc);
            }
        }
    }
    return warp_sum(acc);
}
template <bool W8>
__device__ __forceinline__ const void* wrow(const void* w, int r, int K) {
    return W8 ? (const void*)(reinterpret_cast<const int8_t*>(w) + (long)r * K) : (const void*)(reinterpret_cast<const __nv_bfloat16*>(w) + (long)r * K);
}

// 一个 warp 做一个头(128 维)的 RMS 归一(带增益)+ RoPE(位置 t),每 lane 4 维,结果写共享内存 dst[128](fp32,已取整到 bf16)
__device__ __forceinline__ void warp_norm_rope(const __nv_bfloat16* __restrict__ src, const __nv_bfloat16* __restrict__ g,
                                               const float* __restrict__ cosT, const float* __restrict__ sinT, long t, float eps,
                                               float* __restrict__ dst, int lane) {
    float v[4];
    { const uint2 r = ld_cg_v2(src + lane * 4); const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&r);
      const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]); v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y; }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(v[k], v[k], ss);
    const float rstd = rsqrtf(warp_sum(ss) / HD + eps);
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = rbf(v[k] * rstd * bf2f(g[lane * 4 + k]));
    float o_[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float p = __shfl_xor_sync(0xffffffff, v[k], 16);            // 配对维:lane<16 持 x1,lane≥16 持 x2
        const int d = (lane & 15) * 4 + k;
        const float c = cosT[t * (HD / 2) + d], s_ = sinT[t * (HD / 2) + d];
        o_[k] = (lane < 16) ? rbf(v[k] * c - p * s_) : rbf(p * s_ + v[k] * c);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) dst[lane * 4 + k] = o_[k];
}

template <bool W8, bool INT8, int REP>
__global__ void __launch_bounds__(256, 2)
step_kernel(const LayerW* __restrict__ layers, int nl, __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ qkv,
            __nv_bfloat16* __restrict__ obuf, __nv_bfloat16* __restrict__ abuf, float* __restrict__ part, int* __restrict__ counter,
            unsigned* __restrict__ bar, const long* __restrict__ in6, long* __restrict__ pos, unsigned char* __restrict__ latest,
            const float* __restrict__ cosT, const float* __restrict__ sinT, int H, int HKV, int DM, int DFF, long sKs, long sKh,
            int cap, int ns, int W, float scale, float eps, int dbg, unsigned long long* __restrict__ ts) {
    __shared__ __align__(16) float xs[3072];
    const bool do_gemv = !(dbg & 1), do_attn = !(dbg & 2), timing = (dbg & 4) && ts != nullptr;
    // 时间线(dbg&4):ts[l*12 + i] = 块 0 在第 l 层第 i 个点的 globaltimer;ts[nl*12 + k*nb + b] = 第 0 层第 k 个栅栏块 b 的到达时刻
#define STAMP(i) do { if (timing && blockIdx.x == 0 && tid == 0) ts[l * 12 + (i)] = gtimer(); } while (0)
#define SYNC(i, k) do { if (timing && l == 0 && tid == 0) ts[nl * 12 + (k) * nb + blockIdx.x] = gtimer(); \
                        grid_sync(bar, nb, gen); STAMP(i); } while (0)
    __shared__ float red[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nb = gridDim.x, tw = nb * 8, gw = blockIdx.x * 8 + warp;
    const int hk = blockIdx.x % HKV, sp = blockIdx.x / HKV;
    const long t = in6[1], nw = in6[2];
    const int ns_eff = min(ns, max(1, (cap + 127) / 128));          // 每段至少 128 槽:段多则末块归约的部分量多(一条延迟链)
    const int seg = (cap + ns_eff - 1) / ns_eff, lo = sp * seg, hi = min(cap, lo + seg);
    const int NQ = H * HD + 2 * HKV * HD;
    const float sc2 = scale * LOG2E;
    unsigned gen = 0;
    if (blockIdx.x == 0 && tid == 0) { pos[nw] = t; latest[nw] = 1; }
    for (int l = 0; l < nl; ++l) {
        const LayerW L = layers[l];
        // ---- S1:x = bf16(rms(h));qkv 行
        {
            STAMP(0);
            const float ss = load_vec_smem(h, DM, xs, tid);
            const float rstd = rsqrtf(block_sum(ss, red) / DM + eps);
            for (int i = tid; i < DM; i += 256) xs[i] = rbf(xs[i] * rstd);
            __syncthreads();
            if (do_gemv) for (int r = gw; r < NQ; r += tw) {
                const float d = row_dot_s<W8>(wrow<W8>(L.wqkv, r, DM), xs, DM, lane);
                if (lane == 0) qkv[r] = f2bf(W8 ? d * L.sqkv[r] : d);
            }
        }
        SYNC(1, 0);
        // ---- S2:q(REP 个头)归一+旋转到共享内存;含 new 的块写 k/v 槽;注意力主体
        {
            STAMP(2);
            if (warp < REP) warp_norm_rope(qkv + (hk * REP + warp) * HD, L.gq, cosT, sinT, t, eps, xs + warp * HD, lane);
            const bool owner = (lo <= (int)nw) && ((int)nw < hi);
            if (owner && warp == REP) {                                                  // k
                warp_norm_rope(qkv + (H + hk) * HD, L.gk, cosT, sinT, t, eps, xs + REP * HD, lane);
                __syncwarp();
                float v[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) v[k] = xs[REP * HD + lane * 4 + k];
                if (INT8) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) v[k] /= L.ksm[lane * 4 + k];
                    float mx = 0.f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) mx = fmaxf(mx, fabsf(v[k]));
                    mx = warp_max(mx);
                    const float inv = (mx > 0.f) ? 127.f / mx : 0.f;
                    int8_t* dst = reinterpret_cast<int8_t*>(L.K) + nw * sKs + (long)hk * sKh + lane * 4;
#pragma unroll
                    for (int k = 0; k < 4; ++k) dst[k] = (int8_t)__float2int_rn(v[k] * inv);
                    if (lane == 0) L.Ks[nw * HKV + hk] = mx / 127.f;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(L.K) + nw * sKs + (long)hk * sKh + lane * 4;
#pragma unroll
                    for (int k = 0; k < 4; ++k) dst[k] = f2bf(v[k]);
                }
            }
            if (owner && warp == REP + 1) {                                              // v
                const __nv_bfloat16* src = qkv + (H + HKV + hk) * HD;
                float v[4];
                { const uint2 r = ld_cg_v2(src + lane * 4); const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&r);
                  const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]); v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y; }
                if (INT8) {
                    float mx = 0.f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) mx = fmaxf(mx, fabsf(v[k]));
                    mx = warp_max(mx);
                    const float inv = (mx > 0.f) ? 127.f / mx : 0.f;
                    int8_t* dst = reinterpret_cast<int8_t*>(L.V) + nw * sKs + (long)hk * sKh + lane * 4;
#pragma unroll
                    for (int k = 0; k < 4; ++k) dst[k] = (int8_t)__float2int_rn(v[k] * inv);
                    if (lane == 0) L.Vs[nw * HKV + hk] = mx / 127.f;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(L.V) + nw * sKs + (long)hk * sKh + lane * 4;
#pragma unroll
                    for (int k = 0; k < 4; ++k) dst[k] = f2bf(v[k]);
                }
            }
            __threadfence_block();
            __syncthreads();
            float qv[REP][8];
            const int dl = lane % 16;
#pragma unroll
            for (int r = 0; r < REP; ++r)
#pragma unroll
                for (int d = 0; d < 8; ++d) qv[r][d] = INT8 ? xs[r * HD + dl * 8 + d] * L.ksm[dl * 8 + d] : xs[r * HD + dl * 8 + d];
            if (do_attn && sp < ns_eff)
                attn_body<INT8, REP>(qv, L.K, L.V, L.Ks, L.Vs, pos, latest, t, part, counter, obuf, HKV, hk, sp, lo, hi, ns_eff, sKs, sKh, W, sc2, tid, lane, warp);
        }
        SYNC(3, 1);
        // ---- S3:h += bf16(Wo·o)
        {
            STAMP(4);
            const int KO = H * HD;
            load_vec_smem(obuf, KO, xs, tid);
            __syncthreads();
            if (do_gemv) for (int r = gw; r < DM; r += tw) {
                const float d = row_dot_s<W8>(wrow<W8>(L.wo, r, KO), xs, KO, lane);
                if (lane == 0) h[r] = f2bf(rbf(W8 ? d * L.so[r] : d) + bf2f(ld_cg(h + r)));
            }
        }
        SYNC(5, 2);
        // ---- S4:x = bf16(rms(h)·g);a = bf16(silu(bf16(Wg·x)) · bf16(Wu·x))
        {
            STAMP(6);
            const float ss = load_vec_smem(h, DM, xs, tid);
            const float rstd = rsqrtf(block_sum(ss, red) / DM + eps);
            for (int i = tid; i < DM; i += 256) xs[i] = rbf(xs[i] * rstd * bf2f(L.gffn[i]));
            __syncthreads();
            if (do_gemv) for (int j = gw; j < DFF; j += tw) {
                const float dg = row_dot_s<W8>(wrow<W8>(L.wgu, j, DM), xs, DM, lane);
                const float du = row_dot_s<W8>(wrow<W8>(L.wgu, j + DFF, DM), xs, DM, lane);
                if (lane == 0) {
                    const float gg = rbf(W8 ? dg * L.sgu[j] : dg), uu = rbf(W8 ? du * L.sgu[j + DFF] : du);
                    const float s_ = rbf(gg / (1.f + __expf(-gg)));
                    abuf[j] = f2bf(s_ * uu);
                }
            }
        }
        SYNC(7, 3);
        // ---- S5:h += bf16(Wd·a)
        {
            STAMP(8);
            load_vec_smem(abuf, DFF, xs, tid);
            __syncthreads();
            if (do_gemv) for (int r = gw; r < DM; r += tw) {
                const float d = row_dot_s<W8>(wrow<W8>(L.wd, r, DFF), xs, DFF, lane);
                if (lane == 0) h[r] = f2bf(rbf(W8 ? d * L.sd[r] : d) + bf2f(ld_cg(h + r)));
            }
        }
        SYNC(9, 4);
        STAMP(11);
    }
    if (blockIdx.x == 0 && tid == 0) {                                                   // 本步结束的簿记
        latest[in6[3]] = 0;
        pos[in6[4]] = -1; latest[in6[4]] = 0;
        pos[in6[5]] = -1; latest[in6[5]] = 0;
    }
}
}  // namespace

extern "C" int pte_dec_qkv_gemv(const void* h, const void* Wqkv, const void* sc, void* out, int DM, int N, float eps, int w8, void* stream) {
    if (DM != 1024 || N % 8) return -2;
    if (w8) qkv_gemv_kernel<4, true><<<N / 8, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)h, Wqkv, (const float*)sc, (__nv_bfloat16*)out, eps);
    else qkv_gemv_kernel<4, false><<<N / 8, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)h, Wqkv, (const float*)sc, (__nv_bfloat16*)out, eps);
    return (int)cudaGetLastError();
}

extern "C" int pte_dec_qk_rope_slot(const void* qkv, const void* gq, const void* gk, const void* cosT, const void* sinT, const void* in6,
                                    void* Kt, void* Vt, void* Ks, void* Vs, const void* ksm, void* q_out, void* pos, void* latest,
                                    int H, int HKV, long sKs, long sKh, float eps, int book, int int8, void* stream) {
    dim3 grid(H + 2 * HKV); cudaStream_t st = (cudaStream_t)stream;
    if (int8) qk_rope_slot_kernel<true><<<grid, 128, 0, st>>>((const __nv_bfloat16*)qkv, (const __nv_bfloat16*)gq, (const __nv_bfloat16*)gk, (const float*)cosT, (const float*)sinT,
        (const long*)in6, Kt, Vt, (float*)Ks, (float*)Vs, (const float*)ksm, (__nv_bfloat16*)q_out, (long*)pos, (unsigned char*)latest, H, HKV, sKs, sKh, eps, book);
    else qk_rope_slot_kernel<false><<<grid, 128, 0, st>>>((const __nv_bfloat16*)qkv, (const __nv_bfloat16*)gq, (const __nv_bfloat16*)gk, (const float*)cosT, (const float*)sinT,
        (const long*)in6, Kt, Vt, (float*)Ks, (float*)Vs, (const float*)ksm, (__nv_bfloat16*)q_out, (long*)pos, (unsigned char*)latest, H, HKV, sKs, sKh, eps, book);
    return (int)cudaGetLastError();
}

extern "C" int pte_dec_attn(const void* q, const void* Kt, const void* Vt, const void* Ks, const void* Vs, const void* pos, const void* latest,
                            const void* in6, void* part, void* counter, void* o, int HKV, int REP, int cap, int seg, int ns, long sKs, long sKh,
                            int W, float scale, int int8, void* stream) {
    cudaStream_t st = (cudaStream_t)stream; dim3 grid(HKV, ns);
    if (ns > 64) return -3;
#define LAUNCH(I8, R) attn_kernel<I8, R><<<grid, 256, 0, st>>>((const __nv_bfloat16*)q, Kt, Vt, (const float*)Ks, (const float*)Vs, (const long*)pos, \
        (const unsigned char*)latest, (const long*)in6, (float*)part, (int*)counter, (__nv_bfloat16*)o, HKV, cap, seg, ns, sKs, sKh, W, scale)
    if (REP == 2) { if (int8) LAUNCH(true, 2); else LAUNCH(false, 2); }
    else if (REP == 4) { if (int8) LAUNCH(true, 4); else LAUNCH(false, 4); }
    else if (REP == 1) { if (int8) LAUNCH(true, 1); else LAUNCH(false, 1); }
    else return -2;
#undef LAUNCH
    return (int)cudaGetLastError();
}

extern "C" int pte_dec_gemv_res(void* h, const void* W, const void* sc, const void* v, int DM, int N, int w8, void* stream) {
    // h[DM] += bf16(W[DM, N]·v[N]);N ∈ {1024, 2048, 3072}
    cudaStream_t st = (cudaStream_t)stream;
    if (DM % 8) return -2;
#define GR(NIT) do { if (w8) gemv_res_kernel<NIT, true><<<DM / 8, 256, 0, st>>>((__nv_bfloat16*)h, W, (const float*)sc, (const __nv_bfloat16*)v, DM); \
                     else gemv_res_kernel<NIT, false><<<DM / 8, 256, 0, st>>>((__nv_bfloat16*)h, W, (const float*)sc, (const __nv_bfloat16*)v, DM); } while (0)
    if (N == 1024) GR(4); else if (N == 2048) GR(8); else if (N == 3072) GR(12); else return -3;
#undef GR
    return (int)cudaGetLastError();
}

extern "C" int pte_dec_gateup_silu(const void* h, const void* g, const void* Wgu, const void* sc, void* a, int DM, int DFF, float eps, int w8, void* stream) {
    if (DM != 1024 || DFF % 8) return -2;
    if (w8) gateup_silu_kernel<4, true><<<DFF / 8, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)h, (const __nv_bfloat16*)g, Wgu, (const float*)sc, (__nv_bfloat16*)a, DFF, eps);
    else gateup_silu_kernel<4, false><<<DFF / 8, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)h, (const __nv_bfloat16*)g, Wgu, (const float*)sc, (__nv_bfloat16*)a, DFF, eps);
    return (int)cudaGetLastError();
}

extern "C" int pte_dec_book_end(const void* in6, void* pos, void* latest, void* stream) {
    book_end_kernel<<<1, 32, 0, (cudaStream_t)stream>>>((const long*)in6, (long*)pos, (unsigned char*)latest);
    return (int)cudaGetLastError();
}

extern "C" int pte_dec_step_blocks(int w8, int int8, int rep) {
    // 每 SM 可常驻的块数(用于主机按 2 块/SM 校核网格全常驻)
    int occ = 0; cudaError_t e = cudaSuccess;
#define OCC(W, I, R) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, step_kernel<W, I, R>, 256, 0)
    if (rep == 2) { if (w8) { if (int8) OCC(true, true, 2); else OCC(true, false, 2); } else { if (int8) OCC(false, true, 2); else OCC(false, false, 2); } }
    else if (rep == 4) { if (w8) { if (int8) OCC(true, true, 4); else OCC(true, false, 4); } else { if (int8) OCC(false, true, 4); else OCC(false, false, 4); } }
    else if (rep == 1) { if (w8) { if (int8) OCC(true, true, 1); else OCC(true, false, 1); } else { if (int8) OCC(false, true, 1); else OCC(false, false, 1); } }
    else return -1;
#undef OCC
    if (e != cudaSuccess) return -(int)e - 100;
    return occ;
}

extern "C" int pte_dec_step(const void* layers, int nl, void* h, void* qkv, void* obuf, void* abuf, void* part, void* counter, void* bar,
                            const void* in6, void* pos, void* latest, const void* cosT, const void* sinT,
                            int H, int HKV, int DM, int DFF, long sKs, long sKh, int cap, int ns, int W, float scale, float eps,
                            int w8, int int8, int nb, int dbg, void* ts, void* stream) {
    const int rep = H / HKV; cudaStream_t st = (cudaStream_t)stream;
    if (DM > 3072 || DFF > 3072 || DM % 512 || DFF % 512 || (H * HD) % 512 || nb != ns * HKV || ns > 64) return -2;
#define LAUNCH(Wq, I8, R) step_kernel<Wq, I8, R><<<nb, 256, 0, st>>>((const LayerW*)layers, nl, (__nv_bfloat16*)h, (__nv_bfloat16*)qkv, (__nv_bfloat16*)obuf, \
        (__nv_bfloat16*)abuf, (float*)part, (int*)counter, (unsigned*)bar, (const long*)in6, (long*)pos, (unsigned char*)latest, (const float*)cosT, (const float*)sinT, \
        H, HKV, DM, DFF, sKs, sKh, cap, ns, W, scale, eps, dbg, (unsigned long long*)ts)
    if (rep == 2) { if (w8) { if (int8) LAUNCH(true, true, 2); else LAUNCH(true, false, 2); } else { if (int8) LAUNCH(false, true, 2); else LAUNCH(false, false, 2); } }
    else if (rep == 4) { if (w8) { if (int8) LAUNCH(true, true, 4); else LAUNCH(true, false, 4); } else { if (int8) LAUNCH(false, true, 4); else LAUNCH(false, false, 4); } }
    else if (rep == 1) { if (w8) { if (int8) LAUNCH(true, true, 1); else LAUNCH(true, false, 1); } else { if (int8) LAUNCH(false, true, 1); else LAUNCH(false, false, 1); } }
    else return -1;
#undef LAUNCH
    return (int)cudaGetLastError();
}
