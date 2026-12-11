"""PTE 注意力核(Triton)。

可见性只以右开上界进入:查询 i 读取位置 j ⟺ j ≤ i < nocc_x(j),nocc_x = e(j)+1,
见 visibility.py。张量布局:q [B, L, H, hd],k/v [B, L, Hkv, hd](GQA:H 是 Hkv 的整数倍),
输出 [B, L, H, hd],全部 bf16;softmax 统计量 lse 为 fp32。

训练侧三个核共用同一套可见性,但按各自的并行方式组织:
    前向与 dq 按查询块(BM 个查询)并行。每块先把本块可读的位置压成一张索引表
    (IDX/NE/CNT,build_index),只对表内位置做点积;远端存活位置在出生序里稀疏,
    这一步压缩使每块的工作量与存活位置数成正比。
    dk/dv 按键块并行。位置 j 的可读查询是连续区间 [j, e(j)],键在固定长度的段内按
    区间长度排序(sorted_keys),使同一块内区间相近,块只扫描 [min j, max e(j)]。
索引表与排序只依赖 nocc_x,一次前向内各层共用。
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from . import kernel_cuda

__all__ = ["build_index", "sorted_keys", "attention", "attention_split", "decode_prepare", "decode_attention"]

BM = 64          # 查询块 / 键块基本单位(索引表、dq、dkdv 的块大小)
_LOG2E = 1.4426950408889634  # 三个核统一在 log2 域算 softmax:qs = bf16(q·scale·log2e),p = exp2(s − lse·log2e);LSE 仍是自然对数
LOG2E = tl.constexpr(_LOG2E)  # 核内用的常量(Triton 只允许 constexpr 全局量)
SEG = 2048       # dkdv 排序段长上限(L < 32768 时用 1024;须整除序列长,否则逐次减半直至整除;最终仍不整除则不排序)

# 所有块参数可用环境变量覆盖(扫参用):PTE_FWD_BM/BN/WARPS/STAGES、PTE_DQ_BM/BN/WARPS/STAGES、
# PTE_DKDV_BM/BQ/WARPS/STAGES。XPU 默认值来自 Arc B580 实测(2026-12,L=8192,H=8,Hkv=2):
#   前向 (256,32,8,2) 20.6 ms(默认 128,64,4,3 为 40.7);dq (64,32,8,2) 6.8 ms(64,64 为 37.4);
#   dkdv 键块 128、查询 tile 16、8 warp、3 段 67 ms(64,64,4,2 为 252)。窄 N tile 让 DPAS 满载,
#   宽 M 方向用满寄存器;键块 64 时旧默认在 Xe2 上慢 3–5 倍。
_XPU = (not torch.cuda.is_available()) and hasattr(torch, "xpu") and torch.xpu.is_available()


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v in (None, ""):
        return default
    try:
        return int(v)
    except ValueError:
        raise SystemExit("%s 需要整数,收到 %r" % (name, v))


# A100 扫参结果(2026-09-27,tests/sweep_attn.py,L=32768/131072):前向 128×64 tile、4 warp、3 段流水最快
# (131k:127.6→87.6 ms);dq 64×64、4 warp、3 段(109.0→91.3 ms);dkdv 64 块、2 段、排序段 2048(162.4→155.0 ms)。
# 前向与 dq 的查询块不同,索引表各建一份。
FWD_BM = _env_int("PTE_FWD_BM", 256 if _XPU else 128)
FWD_BN = _env_int("PTE_FWD_BN", 32 if _XPU else 64)
FWD_WARPS = _env_int("PTE_FWD_WARPS", 8 if _XPU else 4)
FWD_STAGES = _env_int("PTE_FWD_STAGES", 2 if _XPU else 3)
DQ_BN = _env_int("PTE_DQ_BN", 32 if _XPU else 64)
DQ_WARPS = _env_int("PTE_DQ_WARPS", 8 if _XPU else 4)
DQ_STAGES = _env_int("PTE_DQ_STAGES", 2 if _XPU else 3)
DKDV_WARPS = _env_int("PTE_DKDV_WARPS", 8 if _XPU else 4)
DKDV_STAGES = _env_int("PTE_DKDV_STAGES", 3 if _XPU else 2)
CUDA_FWD = True     # 前向优先用 CUDA 核(pte/csrc/attn_fwd.cu,sm_80、hd=128);不可用时退回 Triton
CUDA_FWD_WARPS = 8  # CUDA 前向的 warp 数:(FWD_BM, warps) ∈ kernel_cuda.VARIANTS;A100 实测 (256, 8) 最快
_fwd_resolved = False


CUDA_DQ = False     # CUDA dq(BM=128、8 warp)数值正确但比 Triton 慢(0.85×,每 warp 16 行、三段 mma 受共享内存带宽限制),默认关
DQ_BM = _env_int("PTE_DQ_BM", 64)          # dq 查询块
CUDA_DKDV = False   # CUDA dk/dv(FA2 式换布局:键块 128、查询 tile 64、8 warp,P/dS 经共享内存)与 Triton 持平(32k 0.99×,
                    # 131k 0.83×:128 键块的可见区间并集更宽),默认仍用 Triton;tests/test_cuda_dkdv.py 保持对拍
CUDA_FUSE_DQ = False  # CUDA dk/dv 核内以 fp32 原子加累加 dq(反向 5 个 GEMM):与 Triton dq+dkdv 持平(1.00×),且求和顺序不确定
DKDV_BM = _env_int("PTE_DKDV_BM", 128 if _XPU else 64)   # dk/dv 键块(排列表按此建)
DKDV_BQ = _env_int("PTE_DKDV_BQ", 16 if _XPU else 64)    # dk/dv 内层扫描的查询 tile


def fwd_block(cuda: bool = True) -> int:
    """前向查询块大小:CUDA 核可用(且调用方允许,如 head_dim=128)则 256(每 warp 32 行、8 warp),否则 Triton 的 128;
    dq 块同理 128/64,dk/dv 键块 128/64。只在首次调用时探测编译。"""
    global FWD_BM, DQ_BM, DKDV_BM, _fwd_resolved
    if not _fwd_resolved:
        _fwd_resolved = True
        if kernel_cuda.load() is not None:
            if CUDA_FWD and "PTE_FWD_BM" not in os.environ:
                FWD_BM = 256
            if CUDA_DQ and "PTE_DQ_BM" not in os.environ:
                DQ_BM = 128
            if CUDA_DKDV and "PTE_DKDV_BM" not in os.environ:
                DKDV_BM = 128
    return FWD_BM if cuda else 128
# 已试并否决(2026-10-08):分段形态(分支前向)的前向/dq 按可读位置表切段(split-K)补并行度——前缀 30k、4 行 × 256 查询时
# 不切 0.84 ms、切 2–16 段 1.00–1.26 ms(3k 前缀 0.18 → 0.28–0.59):瓶颈不是并行度,合并开销反而加时间。
# 同一形状上把前缀/分支两次互补掩码载入改成逐键选指针后一次载入:1.92 → 0.84 ms。
# 已试并否决(2026-09-27):dk/dv 核内以 fp32 原子加累加 dq(FA2 式 5 个矩阵乘)——Triton 的 64×64 tile 每次迭代要做 8192 次
# 标量原子加,L=32768 反向 30→58 ms(128 键块 8 warp 也要 49 ms);分开的 dq 重算(7 个矩阵乘)反而更快,故保留两核分开。


# ------------------------------------------------------------------------------------- 索引表
@triton.jit
def _fill_index(NX, IDX, NE, CNT, snb, snl, sib, sinb, scb, scnb, L, MAXV,
                BLK: tl.constexpr):
    """查询块 mb 的可读位置表:位置 t < ref+BLK 且 nocc_x(t) > ref,按 t 升序紧凑排列。"""
    mb = tl.program_id(0); b = tl.program_id(1); ref = mb * BLK; cnt = 0
    for c in range(0, mb + 1):
        t = c * BLK + tl.arange(0, BLK)
        valid = (t < ref + BLK) & (t < L)
        nx = tl.load(NX + b * snb + t * snl, mask=valid, other=0)
        active = valid & (nx > ref)
        ai = active.to(tl.int32); excl = tl.cumsum(ai) - ai; pos = cnt + excl
        wmask = active & (pos < MAXV)
        tl.store(IDX + b * sib + mb * sinb + pos, t.to(tl.int32), mask=wmask)
        tl.store(NE + b * sib + mb * sinb + pos, nx.to(tl.int32), mask=wmask)
        cnt += tl.sum(ai)
    tl.store(CNT + b * scb + mb * scnb, cnt)


def build_index(nocc_x: torch.Tensor, maxv: int | None = None, bm: int = BM):
    """nocc_x [B, L] int32 → (IDX, NE, CNT):每个查询块可读位置的紧凑表。

    maxv 为表宽上界。给定时不做设备同步(越界由设备端断言拦下);省略时取实际最大值(一次同步)。
    可证上界:块内可读位置 ≤ 前缀内各类型最近位置(≤ 类型数)+ 窗口(≤ W)+ 块内(< bm)+ sink。
    """
    B, L = nocc_x.shape; NB = (L + bm - 1) // bm; dev = nocc_x.device
    t = torch.arange(L, device=dev)
    lo = (t // bm).view(1, L).expand(B, L)
    hi = ((nocc_x.long() - 1) // bm).clamp(max=NB - 1)
    hi = torch.maximum(hi, lo - 1)
    bof = (torch.arange(B, device=dev) * (NB + 1)).view(B, 1)
    diff = torch.zeros(B * (NB + 1), device=dev, dtype=torch.int32)
    diff.scatter_add_(0, (bof + lo).flatten(), torch.ones(B * L, device=dev, dtype=torch.int32))
    diff.scatter_add_(0, (bof + hi + 1).flatten(), -torch.ones(B * L, device=dev, dtype=torch.int32))
    cnt = diff.view(B, NB + 1)[:, :NB].cumsum(1)
    if maxv is None:
        maxv = int(cnt.max().item())
    maxv = max(bm, (maxv + bm - 1) // bm * bm)
    IDX = torch.zeros(B, NB, maxv, device=dev, dtype=torch.int32)
    NE = torch.zeros(B, NB, maxv, device=dev, dtype=torch.int32)
    CNT = torch.empty(B, NB, device=dev, dtype=torch.int32)
    _fill_index[(NB, B)](nocc_x, IDX, NE, CNT, nocc_x.stride(0), nocc_x.stride(1),
                         IDX.stride(0), IDX.stride(1), CNT.stride(0), CNT.stride(1), L, maxv, bm)
    if maxv < L:                                             # 设备端断言:不同步主机(上界可证,只防调用方传错 n_types)
        torch._assert_async((cnt <= maxv).all(), "索引表上界小于实际可读位置数")
    return IDX, NE, CNT


def sorted_keys(nocc_x: torch.Tensor, seg: int = SEG, bm: int = BM):
    """dkdv 的键排列:段内按可读区间长度降序;返回 (kidx [B, NBK*bm], qlo, qhi [B, NBK])。

    qhi 为块内最大 nocc_x(右开),qlo 为块内最小位置。填充位置记为 L(核内屏蔽)。
    块保持段序发射:同时在跑的块来自同一段、扫相近的查询区间,Q/dO tile 在 L2 里复用
    (2026-09-27 试过按 qhi 降序重排 + 核内自顶向下扫以让融合 dq 的原子加落在 L2:融合仍持平,Triton 131k 反慢 7%,已退回)。"""
    B, L = nocc_x.shape; dev = nocc_x.device
    pos = torch.arange(L, device=dev)
    end = nocc_x.long().clamp(min=1)
    while seg > bm and L % seg:
        seg //= 2
    if L % seg:
        kidx = pos.view(1, L).expand(B, L).int().contiguous()
    else:
        nseg = L // seg
        order = torch.argsort((end - pos.view(1, L)).view(B, nseg, seg), dim=2, descending=True, stable=True)
        kidx = ((torch.arange(nseg, device=dev) * seg).view(1, -1, 1) + order).view(B, L).int().contiguous()
    end_sorted = torch.gather(end, 1, kidx.long())
    NBK = (L + bm - 1) // bm; pad = NBK * bm - L
    if pad:
        end_sorted = torch.nn.functional.pad(end_sorted, (0, pad), value=1)
        kidx = torch.nn.functional.pad(kidx, (0, pad), value=L)
    qhi = end_sorted.view(B, NBK, bm).max(2).values.int().contiguous()
    qlo = kidx.long().clamp(max=L).view(B, NBK, bm).min(2).values.int().contiguous()
    return kidx, qlo, qhi


# ------------------------------------------------------------------------------------- 前向
@triton.jit
def _fwd(Q, K, V, IDX, NE, CNT, O, LSE, SLOPE, KB, VB, sbb, sbl, sbh, sbd, KS,
         sqb, sql, sqh, sqd, skb, skl, skh, skd, sob, sol, soh, sod, sib, sinb, scb, scnb,
         H, L, QSTART, QBLK0, scale, BLK: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, REP: tl.constexpr,
         DECAY: tl.constexpr = False, SPLIT: tl.constexpr = False):
    mb = tl.program_id(0) + QBLK0; bh = tl.program_id(1); b = bh // H; h = bh % H
    ref = mb * BLK; offs_m = ref + tl.arange(0, BLK); offs_d = tl.arange(0, D)
    row = offs_m - QSTART; qmask = (offs_m >= QSTART) & (offs_m < L); LQ = L - QSTART
    q = tl.load(Q + b * sqb + h * sqh + row[:, None] * sql + offs_d[None, :] * sqd,
                mask=qmask[:, None], other=0.0)
    qs = (q.to(tl.float32) * (scale * LOG2E)).to(tl.bfloat16)
    kvb = b * skb + (h // REP) * skh                                   # SPLIT 时 K/V 是共享前缀(skb = 0),KB/VB 是本行分支段
    kbb = b * sbb + (h // REP) * sbh
    if DECAY:
        slope = tl.load(SLOPE + h).to(tl.float32)                     # 指数衰减(log2 域):打分 += slope·(i − j),slope = −1/半衰期
    cnt = tl.load(CNT + b * scb + mb * scnb); cnt_up = tl.cdiv(cnt, BN) * BN
    m_i = tl.full([BLK], -float("inf"), tl.float32); l_i = tl.zeros([BLK], tl.float32)
    acc = tl.zeros([BLK, D], tl.float32)
    for jt in range(0, cnt_up, BN):
        o = jt + tl.arange(0, BN)
        idx = tl.load(IDX + b * sib + mb * sinb + o, mask=o < cnt, other=0)
        nx = tl.load(NE + b * sib + mb * sinb + o, mask=o < cnt, other=0)
        if SPLIT:                                                       # 前缀键读共享张量,其余读本行分支段
            inp = idx < KS                                              # 逐键选指针后一次载入(两次互补掩码载入实测慢 2.8 倍)
            koff = tl.where(inp, kvb + idx * skl, kbb + (idx - KS) * sbl)
            kp_ = tl.where(inp[:, None], K + koff[:, None], KB + koff[:, None])
            kt = tl.load(kp_ + offs_d[None, :] * skd, mask=(o < cnt)[:, None], other=0.0)
        else:
            kt = tl.load(K + kvb + idx[:, None] * skl + offs_d[None, :] * skd, mask=o[:, None] < cnt, other=0.0)
        s = tl.dot(qs, tl.trans(kt), out_dtype=tl.float32)
        if DECAY:
            s += slope * (offs_m[:, None] - idx[None, :]).to(tl.float32)
        keep = (o[None, :] < cnt) & (idx[None, :] <= offs_m[:, None]) & (nx[None, :] > offs_m[:, None])
        s = tl.where(keep, s, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(s, 1))
        p = tl.where(s > -float("inf"), tl.exp2(s - m_ij[:, None]), 0.0)
        alpha = tl.where(m_ij > -float("inf"), tl.exp2(m_i - m_ij), 1.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        if SPLIT:
            vp_ = tl.where(inp[:, None], V + koff[:, None], VB + koff[:, None])
            vt = tl.load(vp_ + offs_d[None, :] * skd, mask=(o < cnt)[:, None], other=0.0)
        else:
            vt = tl.load(V + kvb + idx[:, None] * skl + offs_d[None, :] * skd, mask=o[:, None] < cnt, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vt, out_dtype=tl.float32)
        m_i = m_ij
    l_safe = tl.where(l_i == 0, 1.0, l_i); acc = acc / l_safe[:, None]
    tl.store(O + b * sob + row[:, None] * sol + h * soh + offs_d[None, :] * sod,
             acc.to(O.dtype.element_ty), mask=qmask[:, None])
    tl.store(LSE + bh * LQ + row, tl.where(l_i == 0, 0.0, m_i / LOG2E + tl.log(l_safe)), mask=qmask)


# ------------------------------------------------------------------------------------- 反向
@triton.jit
def _delta(O, DO, DELTA, sob, sol, soh, sod, H, L, D: tl.constexpr, BLK: tl.constexpr):
    m = tl.program_id(0); bh = tl.program_id(1); b = bh // H; h = bh % H
    offs = m * BLK + tl.arange(0, BLK); offs_d = tl.arange(0, D); base = b * sob + h * soh
    o = tl.load(O + base + offs[:, None] * sol + offs_d[None, :] * sod, mask=offs[:, None] < L, other=0.0).to(tl.float32)
    do = tl.load(DO + base + offs[:, None] * sol + offs_d[None, :] * sod, mask=offs[:, None] < L, other=0.0).to(tl.float32)
    tl.store(DELTA + bh * L + offs, tl.sum(o * do, 1), mask=offs < L)


@triton.jit
def _dq(Q, K, V, DO, IDX, NE, CNT, LSE, DELTA, DQ, SLOPE, KB, VB, sbb, sbl, sbh, sbd, KS,
        sqb, sql, sqh, sqd, skb, skl, skh, skd, sdb, sdl, sdh, sdd, sib, sinb, scb, scnb,
        H, L, QSTART, QBLK0, scale, BLK: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, REP: tl.constexpr,
        DECAY: tl.constexpr = False, SPLIT: tl.constexpr = False):
    mb = tl.program_id(0) + QBLK0; bh = tl.program_id(1); b = bh // H; h = bh % H
    ref = mb * BLK; offs_m = ref + tl.arange(0, BLK); offs_d = tl.arange(0, D)
    row = offs_m - QSTART; qmask = (offs_m >= QSTART) & (offs_m < L); LQ = L - QSTART
    q = tl.load(Q + b * sqb + h * sqh + row[:, None] * sql + offs_d[None, :] * sqd,
                mask=qmask[:, None], other=0.0)
    qs = (q.to(tl.float32) * (scale * LOG2E)).to(tl.bfloat16)
    kvb = b * skb + (h // REP) * skh
    kbb = b * sbb + (h // REP) * sbh
    do = tl.load(DO + b * sdb + h * sdh + row[:, None] * sdl + offs_d[None, :] * sdd,
                 mask=qmask[:, None], other=0.0)
    lse = tl.load(LSE + bh * LQ + row, mask=qmask, other=0.0) * LOG2E
    delta = tl.load(DELTA + bh * LQ + row, mask=qmask, other=0.0)
    if DECAY:
        slope = tl.load(SLOPE + h).to(tl.float32)
    cnt = tl.load(CNT + b * scb + mb * scnb); cnt_up = tl.cdiv(cnt, BN) * BN
    dq_acc = tl.zeros([BLK, D], tl.float32)
    for jt in range(0, cnt_up, BN):
        o = jt + tl.arange(0, BN)
        idx = tl.load(IDX + b * sib + mb * sinb + o, mask=o < cnt, other=0)
        nx = tl.load(NE + b * sib + mb * sinb + o, mask=o < cnt, other=0)
        if SPLIT:
            inp = idx < KS                                              # 逐键选指针后一次载入(两次互补掩码载入实测慢 2.8 倍)
            koff = tl.where(inp, kvb + idx * skl, kbb + (idx - KS) * sbl)
            kp_ = tl.where(inp[:, None], K + koff[:, None], KB + koff[:, None])
            kt = tl.load(kp_ + offs_d[None, :] * skd, mask=(o < cnt)[:, None], other=0.0)
        else:
            kt = tl.load(K + kvb + idx[:, None] * skl + offs_d[None, :] * skd, mask=o[:, None] < cnt, other=0.0)
        s = tl.dot(qs, tl.trans(kt), out_dtype=tl.float32)
        if DECAY:
            s += slope * (offs_m[:, None] - idx[None, :]).to(tl.float32)
        keep = (o[None, :] < cnt) & (idx[None, :] <= offs_m[:, None]) & (nx[None, :] > offs_m[:, None])
        p = tl.where(keep, tl.exp2(s - lse[:, None]), 0.0)
        if SPLIT:
            vp_ = tl.where(inp[:, None], V + koff[:, None], VB + koff[:, None])
            vt = tl.load(vp_ + offs_d[None, :] * skd, mask=(o < cnt)[:, None], other=0.0)
        else:
            vt = tl.load(V + kvb + idx[:, None] * skl + offs_d[None, :] * skd, mask=o[:, None] < cnt, other=0.0)
        dp = tl.dot(do, tl.trans(vt), out_dtype=tl.float32)
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        dq_acc += tl.dot(ds, kt, out_dtype=tl.float32)
    tl.store(DQ + b * sqb + h * sqh + row[:, None] * sql + offs_d[None, :] * sqd,
             (dq_acc * scale).to(DQ.dtype.element_ty), mask=qmask[:, None])


@triton.jit
def _dkdv(QS, K, V, DO, NX, KIDX, QLO, QHI, LSE, DELTA, DK, DV, SLOPE, KB, VB, sbb, sbl, sbh, sbd, KS, DKB, DVB,
          sqb, sql, sqh, sqd, skb, skl, skh, skd, sdb, sdl, sdh, sdd, sgb, sgl, sgh, sgd,
          sxb, sxl, shb, shn, H, L, QSTART, QBLK0, BLK: tl.constexpr, BQ: tl.constexpr, D: tl.constexpr,
          REP: tl.constexpr, DECAY: tl.constexpr = False, SPLIT: tl.constexpr = False):
    """按 K/V 头铺 grid:同组 REP 个查询头在寄存器里累加同一份 dk/dv,无原子加。
    BLK 为键块大小,BQ 为内层扫描的查询块大小(QBLK0 以 BQ 为单位)。"""
    kb = tl.program_id(0); bhk = tl.program_id(1)
    hkv = H // REP; b = bhk // hkv; hk = bhk % hkv
    lr = tl.arange(0, BLK); offs_d = tl.arange(0, D)
    kidx = tl.load(KIDX + b * sxb + (kb * BLK + lr) * sxl)
    kmask = kidx < L
    kvb = b * skb + hk * skh
    if SPLIT:                                                           # 前缀键读共享张量(skb = 0),dK/dV 写进逐行暂存 DK/DV,调用方按行求和
        kbb = b * sbb + hk * sbh
        inp = kidx < KS; mp = kmask & inp; mq = kmask & (kidx >= KS)
        koff = tl.where(inp, kvb + kidx * skl, kbb + (kidx - KS) * sbl)
        k = tl.load(tl.where(inp[:, None], K + koff[:, None], KB + koff[:, None]) + offs_d[None, :] * skd, mask=kmask[:, None], other=0.0)
        v = tl.load(tl.where(inp[:, None], V + koff[:, None], VB + koff[:, None]) + offs_d[None, :] * skd, mask=kmask[:, None], other=0.0)
    else:
        k = tl.load(K + kvb + kidx[:, None] * skl + offs_d[None, :] * skd, mask=kmask[:, None], other=0.0)
        v = tl.load(V + kvb + kidx[:, None] * skl + offs_d[None, :] * skd, mask=kmask[:, None], other=0.0)
    nx = tl.load(NX + b * L + kidx, mask=kmask, other=0)
    qlo = tl.load(QLO + b * shb + kb * shn); qhi = tl.load(QHI + b * shb + kb * shn)
    dk_acc = tl.zeros([BLK, D], tl.float32); dv_acc = tl.zeros([BLK, D], tl.float32)
    LQ = L - QSTART
    mb_lo = tl.maximum(qlo // BQ, QBLK0); mb_hi = (qhi - 1) // BQ
    for r in range(REP):
        h = hk * REP + r; bh = b * H + h
        if DECAY:
            slope = tl.load(SLOPE + h).to(tl.float32)
        for mb in range(mb_lo, mb_hi + 1):
            offs_m = mb * BQ + tl.arange(0, BQ)
            row = offs_m - QSTART; qmask = (offs_m >= QSTART) & (offs_m < L)
            qs = tl.load(QS + b * sqb + h * sqh + row[:, None] * sql + offs_d[None, :] * sqd,
                         mask=qmask[:, None], other=0.0)
            do = tl.load(DO + b * sdb + h * sdh + row[:, None] * sdl + offs_d[None, :] * sdd,
                         mask=qmask[:, None], other=0.0)
            lse = tl.load(LSE + bh * LQ + row, mask=qmask, other=0.0) * LOG2E
            delta = tl.load(DELTA + bh * LQ + row, mask=qmask, other=0.0)
            st = tl.dot(k, tl.trans(qs), out_dtype=tl.float32)
            if DECAY:
                st += slope * (offs_m[None, :] - kidx[:, None]).to(tl.float32)
            keep = (kidx[:, None] <= offs_m[None, :]) & kmask[:, None] & (nx[:, None] > offs_m[None, :]) & qmask[None, :]
            pt = tl.where(keep, tl.exp2(st - lse[None, :]), 0.0)
            dv_acc += tl.dot(pt.to(tl.bfloat16), do, out_dtype=tl.float32)
            dpt = tl.dot(v, tl.trans(do), out_dtype=tl.float32)
            dst = (pt * (dpt - delta[None, :])).to(tl.bfloat16)
            dk_acc += tl.dot(dst, qs, out_dtype=tl.float32)
    gvb = b * sgb + hk * sgh
    dk_acc = dk_acc / LOG2E                                            # qs 里多乘了 log2e
    if SPLIT:
        tl.store(DK + gvb + kidx[:, None] * sgl + offs_d[None, :] * sgd, dk_acc.to(DK.dtype.element_ty), mask=mp[:, None])
        tl.store(DV + gvb + kidx[:, None] * sgl + offs_d[None, :] * sgd, dv_acc.to(DV.dtype.element_ty), mask=mp[:, None])
        tl.store(DKB + kbb + (kidx - KS)[:, None] * sbl + offs_d[None, :] * sbd, dk_acc.to(DKB.dtype.element_ty), mask=mq[:, None])
        tl.store(DVB + kbb + (kidx - KS)[:, None] * sbl + offs_d[None, :] * sbd, dv_acc.to(DVB.dtype.element_ty), mask=mq[:, None])
    else:
        tl.store(DK + gvb + kidx[:, None] * sgl + offs_d[None, :] * sgd, dk_acc.to(DK.dtype.element_ty), mask=kmask[:, None])
        tl.store(DV + gvb + kidx[:, None] * sgl + offs_d[None, :] * sgd, dv_acc.to(DV.dtype.element_ty), mask=kmask[:, None])


# ------------------------------------------------------------------------------------- 入口
def live_keys(nocc_x: torch.Tensor, qlo: int, width: int, bm: int = BM):
    """分段形态的 dk/dv 键排列:只列到 qlo 时仍可读的键(nocc_x > qlo;其余键收不到分支查询的梯度),按位置升序紧凑排列。
    width 为每行活键数的上界(主机可知,不同步;越界由设备端断言拦下)。返回与 sorted_keys 同形的 (kidx, qlo, qhi)。
    不列死键的理由:L 不能被 bm 整除时 sorted_keys 不排序,活键(各类型最近位置)散在全部键块里,每块都要对分支查询块做满 tile。"""
    B, L = nocc_x.shape; dev = nocc_x.device
    NBK = max(1, -(-width // bm)); Wd = NBK * bm
    live = nocc_x > qlo
    torch._assert_async(live.sum(1).max() <= Wd, "活键数超过键表宽度上界")
    dst = torch.where(live, torch.cumsum(live, 1, dtype=torch.int32) - 1, Wd).long()
    kidx = torch.full((B, Wd + 1), L, dtype=torch.int32, device=dev)          # 第 Wd 列收死键,丢弃
    kidx.scatter_(1, dst, torch.arange(L, device=dev, dtype=torch.int32).expand(B, L))
    kidx = kidx[:, :Wd].contiguous()
    pad = kidx >= L
    end = torch.gather(nocc_x.long().clamp(min=1), 1, kidx.long().clamp(max=L - 1)).masked_fill(pad, 1)
    qhi = end.view(B, NBK, bm).max(2).values.int().contiguous()
    kqlo = kidx.view(B, NBK, bm).min(2).values.contiguous()
    return kidx, kqlo, qhi


class Index:
    """一次前向内各层共用的可见性索引:查询块表(前向 fbm 块与 dq dbm 块各一份)+ dkdv 键排列(kbm 键块)。
    cuda=False(如 head_dim≠128)时全部按 Triton 块大小建表。块大小随索引传入核,launch 按块大小选核。"""
    __slots__ = ("nocc_x", "idx", "ne", "cnt", "fidx", "fne", "fcnt", "kidx", "qlo", "qhi", "fbm", "dbm", "kbm")

    def __init__(self, nocc_x: torch.Tensor, maxv: int | None = None, seg: int = SEG, cuda: bool = True,
                 qlo: int = 0, live: int | None = None):
        """qlo > 0:分段形态(attention_split)的索引,dk/dv 键表只列到 qlo 时仍可读的键,live 为每行活键数上界
        (省略时取实际最大值,一次同步)。"""
        self.nocc_x = nocc_x.to(torch.int32).contiguous()
        self.fbm = fwd_block(cuda)
        self.dbm, self.kbm = (DQ_BM, DKDV_BM) if cuda else (BM, BM)
        self.idx, self.ne, self.cnt = build_index(self.nocc_x, None if maxv is None else maxv + self.dbm - BM, self.dbm)
        self.fidx, self.fne, self.fcnt = build_index(self.nocc_x, None if maxv is None else maxv + self.fbm - BM, self.fbm)
        if qlo > 0:
            assert not cuda, "分段形态只在 Triton 核里实现"
            if live is None:
                live = int((self.nocc_x > qlo).sum(1).max().item())
            self.kidx, self.qlo, self.qhi = live_keys(self.nocc_x, qlo, live, self.kbm)
        else:
            self.kidx, self.qlo, self.qhi = sorted_keys(self.nocc_x, min(seg, 1024) if nocc_x.shape[1] < 32768 else seg, self.kbm)


def _st4(x):
    return x.stride(0), x.stride(1), x.stride(2), x.stride(3)


def _launch_fwd(q, k, v, scale, idx, ne, cnt, qlo, fbm: int = 0, slope=None, kb=None, vb=None):
    """idx/ne/cnt 为 fbm 块的索引表(fbm=0 取 FWD_BM);qlo 任意(首块中 < qlo 的行由核内 QSTART 屏蔽)。
    fbm=256 走 CUDA 核(head_dim=128),其余走 Triton。
    kb/vb 给出时为分段形态:k/v [1, qlo, Hkv, hd] 是各行共享的前缀,kb/vb [B, LQ, Hkv, hd] 是各行自己的段(只走 Triton)。"""
    split = kb is not None
    B, LQ, H, D = q.shape; L = qlo + kb.shape[1] if split else k.shape[1]; Hkv = k.shape[2]; REP = H // Hkv; BH = B * H
    assert qlo + LQ == L and (not split or (k.shape[1] == qlo and kb.shape[1] == LQ and k.stride(3) == 1 and kb.stride(3) == 1))
    fbm = fbm or FWD_BM
    NB = (L + fbm - 1) // fbm; Q0 = qlo // fbm
    o = torch.empty_like(q); lse = torch.empty((BH, LQ), device=q.device, dtype=torch.float32)
    decay = slope is not None and slope.numel() > 0
    if fbm == 256 and kernel_cuda.load() is not None:                     # 256 块只有 sm_80 的 CUDA 核;XPU 走 Triton
        assert not decay and not split, "指数衰减与分段形态只在 Triton 核里实现:建索引时用 cuda=False"
        assert D == 128 and q.stride(3) == 1 and k.stride(3) == 1
        kernel_cuda.fwd(q, k, v, idx, ne, cnt, o, lse, H, L, qlo, Q0, REP, scale, fbm, NB - Q0, CUDA_FWD_WARPS)
        return o, lse
    sk = list(_st4(k)); kb_, vb_ = (kb, vb) if split else (k, v)
    if split:
        sk[0] = 0                                                           # 共享前缀:各行同一份
    _fwd[(NB - Q0, BH)](q, k, v, idx, ne, cnt, o, lse, slope if decay else lse, kb_, vb_, *_st4(kb_), qlo if split else 0,
                        *_st4(q), *sk, *_st4(o),
                        idx.stride(0), idx.stride(1), cnt.stride(0), cnt.stride(1),
                        H, L, qlo, Q0, scale, fbm, FWD_BN, D, REP, DECAY=decay, SPLIT=split,
                        num_warps=FWD_WARPS, num_stages=FWD_STAGES)
    return o, lse


def _launch_bwd(q, k, v, o, lse, do, scale, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, qlo, dbm: int = BM, kbm: int = BM,
                slope=None, kb=None, vb=None):
    """idx/ne/cnt 为 dbm 块的 dq 索引表,kidx/kqlo/kqhi 为 kbm 键块的排列表;128 走 CUDA 核,64 走 Triton。
    分段形态(kb/vb 给出)返回 (dq, dk 前缀, dv 前缀, dkb, dvb),前缀梯度已按行求和成 [1, qlo, Hkv, hd]。"""
    split = kb is not None
    B, LQ, H, D = q.shape; L = qlo + kb.shape[1] if split else k.shape[1]; Hkv = k.shape[2]; REP = H // Hkv; BH = B * H
    assert not split or (dbm == BM and kbm == BM and k.stride(3) == 1 and kb.stride(3) == 1), "分段形态只在 Triton 核里实现:建索引时用 cuda=False"
    BQk = DKDV_BQ
    Q0k = qlo // BQk
    NBq = (L + dbm - 1) // dbm; Q0q = qlo // dbm          # dq 按 dbm 分块
    do = do.contiguous()
    decay = slope is not None and slope.numel() > 0
    assert not decay or (dbm == BM and kbm == BM), "指数衰减只在 Triton 核里实现:建索引时用 cuda=False"
    delta = torch.empty((BH, LQ), device=q.device, dtype=torch.float32)
    _delta[((LQ + BM - 1) // BM, BH)](o, do, delta, *_st4(o), H, LQ, D, BM)
    qs = (q.float() * (scale * _LOG2E)).to(torch.bfloat16)               # 两条路径都吃 bf16(q·scale·log2e),与前向同一处取整
    if split:                                                              # 前缀 dK/dV 先逐行写暂存,核后按行求和;键表只列活键,暂存须清零
        dk = torch.zeros((B, qlo, Hkv, D), device=k.device, dtype=k.dtype); dv = torch.zeros_like(dk)
        dkb = torch.empty_like(kb); dvb = torch.empty_like(vb)
    else:
        dk = torch.empty_like(k); dv = torch.empty_like(v); dkb, dvb = dk, dv
    kb_, vb_ = (kb, vb) if split else (k, v)
    sk = list(_st4(k))
    if split:
        sk[0] = 0
    cuda_ok = kernel_cuda.load() is not None                              # XPU 上恒为 False,块大小不触发 CUDA 路径
    if kbm == 128 and cuda_ok and CUDA_FUSE_DQ:                                        # CUDA dk/dv + 融合 dq(原子加)
        dqacc = torch.zeros((B, LQ, H, D), device=q.device, dtype=torch.float32)
        kernel_cuda.dkdv(qs, k, v, do, nocc_x, kidx, kqlo, kqhi, lse, delta, dk, dv, H, L, qlo, qlo // 64, REP, dqacc)
        return (dqacc * scale).to(q.dtype), dk, dv
    dq = torch.empty_like(q)
    if dbm == 128 and cuda_ok:                                             # CUDA dq
        kernel_cuda.dq(q, k, v, do, idx, ne, cnt, lse, delta, dq, H, L, qlo, Q0q, REP, scale, dbm, NBq - Q0q)
    else:
        _dq[(NBq - Q0q, BH)](q, k, v, do, idx, ne, cnt, lse, delta, dq, slope if decay else lse,
                             kb_, vb_, *_st4(kb_), qlo if split else 0,
                             *_st4(q), *sk, *_st4(do), idx.stride(0), idx.stride(1),
                             cnt.stride(0), cnt.stride(1), H, L, qlo, Q0q, scale, dbm, DQ_BN, D, REP, DECAY=decay, SPLIT=split,
                             num_warps=DQ_WARPS, num_stages=DQ_STAGES)
    if kbm == 128 and cuda_ok:                                             # CUDA dk/dv
        kernel_cuda.dkdv(qs, k, v, do, nocc_x, kidx, kqlo, kqhi, lse, delta, dk, dv, H, L, qlo, qlo // 64, REP)
    else:
        NBK = kidx.shape[1] // kbm
        _dkdv[(NBK, B * Hkv)](qs, k, v, do, nocc_x, kidx, kqlo, kqhi, lse, delta, dk, dv, slope if decay else lse,
                              kb_, vb_, *_st4(kb_), qlo if split else 0, dkb, dvb,
                              *_st4(qs), *sk, *_st4(do), *_st4(dk),
                              kidx.stride(0), kidx.stride(1), kqhi.stride(0), kqhi.stride(1),
                              H, L, qlo, Q0k, kbm, BQk, D, REP, DECAY=decay, SPLIT=split,
                              num_warps=DKDV_WARPS, num_stages=DKDV_STAGES)
    if split:
        return (dq, dk.sum(0, keepdim=True), dv.sum(0, keepdim=True), dkb, dvb)   # bf16 求和在 fp32 里累加
    return dq, dk, dv


@torch.library.custom_op("pte::attn", mutates_args=())
def _attn_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
             fidx: torch.Tensor, fne: torch.Tensor, fcnt: torch.Tensor, idx: torch.Tensor, ne: torch.Tensor,
             cnt: torch.Tensor, nocc_x: torch.Tensor, kidx: torch.Tensor, kqlo: torch.Tensor, kqhi: torch.Tensor,
             qlo: int, fbm: int, dbm: int, kbm: int, slope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PTE 注意力自定义算子(前向返回 (o, lse));torch.compile 下作为不透明算子,反向由 _attn_backward 给出。
    f* 为前向查询块(fbm)的索引表,idx/ne/cnt 为 dq 查询块(dbm)的索引表,kidx/kqlo/kqhi 为 kbm 键块的排列。"""
    return _launch_fwd(q, k, v, scale, fidx, fne, fcnt, qlo, fbm, slope)


@_attn_op.register_fake
def _attn_fake(q, k, v, scale, fidx, fne, fcnt, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, qlo, fbm, dbm, kbm, slope):
    B, LQ, H, D = q.shape
    return torch.empty_like(q), q.new_empty((B * H, LQ), dtype=torch.float32)


@torch.library.custom_op("pte::attn_bwd", mutates_args=())
def _attn_bwd_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor,
                 do: torch.Tensor, scale: float, idx: torch.Tensor, ne: torch.Tensor, cnt: torch.Tensor,
                 nocc_x: torch.Tensor, kidx: torch.Tensor, kqlo: torch.Tensor, kqhi: torch.Tensor,
                 qlo: int, dbm: int, kbm: int, slope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """反向同样是不透明算子(torch.compile 会追踪 register_autograd 的反向函数,Triton 启动不可被追踪)。"""
    return _launch_bwd(q, k, v, o, lse, do, scale, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, qlo, dbm, kbm, slope)


@_attn_bwd_op.register_fake
def _attn_bwd_fake(q, k, v, o, lse, do, scale, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, qlo, dbm, kbm, slope):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _attn_setup(ctx, inputs, output):
    q, k, v, scale, fidx, fne, fcnt, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, qlo, fbm, dbm, kbm, slope = inputs
    o, lse = output
    ctx.save_for_backward(q, k, v, o, lse, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, slope)
    ctx.scale = scale; ctx.qlo = qlo; ctx.dbm = dbm; ctx.kbm = kbm


def _attn_backward(ctx, do, dlse):
    q, k, v, o, lse, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, slope = ctx.saved_tensors
    dq, dk, dv = torch.ops.pte.attn_bwd(q, k, v, o, lse, do, ctx.scale, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, ctx.qlo,
                                        ctx.dbm, ctx.kbm, slope)
    return (dq, dk, dv) + (None,) * 16


_attn_op.register_autograd(_attn_backward, setup_context=_attn_setup)


class _NoSlope(dict):
    """无衰减时传给算子的占位张量(0 元素;每设备一个)。"""
    def get(self, dev):
        if dev not in self:
            self[dev] = torch.zeros(0, device=dev, dtype=torch.float32)
        return self[dev]


_NO_SLOPE = _NoSlope()


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, index: Index,
              qlo: int = 0, slope: torch.Tensor | None = None) -> torch.Tensor:
    """PTE 注意力。k/v [B, L, Hkv, hd] 覆盖全部位置;q [B, L-qlo, H, hd] 只覆盖位置 ≥ qlo
    (前缀共享的分支前向用),返回 [B, L-qlo, H, hd]。全部 bf16。
    slope:可选按头指数衰减 [H] fp32(log2 域,打分 += slope·(i − j),slope = −1/半衰期);只走 Triton 核。"""
    assert q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
    assert q.shape[2] % k.shape[2] == 0 and q.shape[3] == k.shape[3]
    o, _ = torch.ops.pte.attn(q, k, v, float(scale), index.fidx, index.fne, index.fcnt, index.idx, index.ne, index.cnt,
                              index.nocc_x, index.kidx, index.qlo, index.qhi, int(qlo), index.fbm, index.dbm, index.kbm,
                              _NO_SLOPE.get(q.device) if slope is None else slope.float().contiguous())
    return o


# ------------------------------------------------------------------------------------- 解码
@triton.jit
def _dec_partial(Q, K, V, KS, VS, VIS, PM, PL, PACC,
                 sqb, sqh, sqd, skb, sks, skh, skd, svb, svs, svh, svd, sSb, sSs, sub, sus,
                 spb, sps, spn, sab, sas, san, sad,
                 HKV, CAP, seg, REP: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, INT8: tl.constexpr, I8BF: tl.constexpr):
    """split-K:程序 (b·Hkv+hk, sp) 处理行 b 的 K/V 头 hk、槽段 [sp·seg, (sp+1)·seg),
    同组 REP 个查询头一起算;写出该段的 (m, l, acc) 部分量。INT8 时 I8BF 选反量化走 bf16 乘(省一次 fp32 转换)。"""
    bhk = tl.program_id(0); sp = tl.program_id(1)
    b = bhk // HKV; hk = bhk % HKV
    offs_r = tl.arange(0, REP); offs_d = tl.arange(0, D)
    lo = sp * seg; hi = tl.minimum(CAP, lo + seg)
    q = tl.load(Q + bhk * sqb + offs_r[:, None] * sqh + offs_d[None, :] * sqd)          # [REP, D]
    kb = b * skb + hk * skh; vb = b * svb + hk * svh
    m_i = tl.full([REP], -float("inf"), tl.float32); l_i = tl.zeros([REP], tl.float32)
    acc = tl.zeros([REP, D], tl.float32)
    for jt in range(lo, hi, BN):
        o = jt + tl.arange(0, BN)
        msk = o < hi
        vis = tl.load(VIS + b * sub + o * sus, mask=msk, other=0)
        if INT8:
            ksc = tl.load(KS + b * sSb + o * sSs + hk, mask=msk, other=0.0)
            k8 = tl.load(K + kb + o[:, None] * sks + offs_d[None, :] * skd, mask=msk[:, None], other=0)
            if I8BF:
                kt = k8.to(tl.bfloat16) * ksc.to(tl.bfloat16)[:, None]
            else:
                kt = (k8.to(tl.float32) * ksc[:, None]).to(tl.bfloat16)
        else:
            kt = tl.load(K + kb + o[:, None] * sks + offs_d[None, :] * skd, mask=msk[:, None], other=0.0)
        s = tl.dot(q, tl.trans(kt), out_dtype=tl.float32)
        s = tl.where((vis != 0)[None, :], s, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        p = tl.where(s > -float("inf"), tl.exp(s - m_safe[:, None]), 0.0)
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - m_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        if INT8:
            vsc = tl.load(VS + b * sSb + o * sSs + hk, mask=msk, other=0.0)
            v8 = tl.load(V + vb + o[:, None] * svs + offs_d[None, :] * svd, mask=msk[:, None], other=0)
            if I8BF:
                vt = v8.to(tl.bfloat16) * vsc.to(tl.bfloat16)[:, None]
            else:
                vt = (v8.to(tl.float32) * vsc[:, None]).to(tl.bfloat16)
        else:
            vt = tl.load(V + vb + o[:, None] * svs + offs_d[None, :] * svd, mask=msk[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vt, out_dtype=tl.float32)
        m_i = m_ij
    tl.store(PACC + bhk * sab + sp * sas + offs_r[:, None] * san + offs_d[None, :] * sad, acc)
    tl.store(PM + bhk * spb + sp * sps + offs_r * spn, m_i)
    tl.store(PL + bhk * spb + sp * sps + offs_r * spn, l_i)


@triton.jit
def _dec_reduce(PM, PL, PACC, O, spb, sps, spn, sab, sas, san, sad, sob, sor, sod,
                NS: tl.constexpr, D: tl.constexpr):
    bhk = tl.program_id(0); r = tl.program_id(1)
    offs_d = tl.arange(0, D)
    m_g = -float("inf"); l_g = 0.0; acc = tl.zeros([D], tl.float32)
    for sp in range(NS):
        m_p = tl.load(PM + bhk * spb + sp * sps + r * spn)
        l_p = tl.load(PL + bhk * spb + sp * sps + r * spn)
        a_p = tl.load(PACC + bhk * sab + sp * sas + r * san + offs_d * sad)
        m_new = tl.maximum(m_g, m_p)
        m_safe = tl.where(m_new > -float("inf"), m_new, 0.0)
        w_g = tl.where(m_g > -float("inf"), tl.exp(m_g - m_safe), 0.0)
        w_p = tl.where(m_p > -float("inf"), tl.exp(m_p - m_safe), 0.0)
        l_g = l_g * w_g + l_p * w_p
        acc = acc * w_g + a_p * w_p
        m_g = m_new
    l_safe = tl.where(l_g == 0, 1.0, l_g)
    tl.store(O + bhk * sob + r * sor + offs_d * sod, (acc / l_safe).to(O.dtype.element_ty))


@triton.jit
def _round_i8(x):
    """四舍五入(离零)到整数,再转 int8。"""
    return tl.where(x >= 0, tl.math.floor(x + 0.5), -tl.math.floor(-x + 0.5)).to(tl.int8)


@triton.jit
def _dec_prep(QR, KR, VR, GQ, GK, COS, SIN, T, NEW, K, V, KS, VS, QM, KM, QS,
              sqb, sqh, skb, skh, svb, svh, stt, stn, scl, sKb, sKs, sKh, sVb, sVs, sVh, sob, soh, sSb, sSs,
              HKV, scale, eps, QKNORM: tl.constexpr, INT8: tl.constexpr, D: tl.constexpr):
    """解码步各层 GEMV 之后的整理,一个核替代逐算子路径的二十余次启动:
    q/k 的 RMS 归一(带增益)→ RoPE(逐行位置 t)→ q 乘 scale 写 QS;k/v 写入槽 new。
    数值按逐算子路径的舍入顺序逐段取整为 bf16(归一后、旋转后、乘 scale 后),仅平方和的归约顺序不同。
    INT8 时 K 乘每通道因子 KM 再按(槽, 头)absmax 量化,q 乘 QM = 1/KM(点积不变):K 的离群通道来自 k_norm 增益,
    平滑后每行动态范围回到正常量级,否则逐行 int8 把其余通道压到几个量化级(tests/int8_diag.py)。
    程序 (b, h):h < HKV 时同时处理 K/V 头 h。"""
    b = tl.program_id(0); h = tl.program_id(1)
    half: tl.constexpr = D // 2
    o1 = tl.arange(0, half); o2 = o1 + half
    t = tl.load(T + b * stt); new = tl.load(NEW + b * stn)
    c = tl.load(COS + t * scl + o1); s = tl.load(SIN + t * scl + o1)
    qa = tl.load(QR + b * sqb + h * sqh + o1).to(tl.float32); qb = tl.load(QR + b * sqb + h * sqh + o2).to(tl.float32)
    if QKNORM:
        r = tl.rsqrt((tl.sum(qa * qa) + tl.sum(qb * qb)) / D + eps)
        qa = (qa * r * tl.load(GQ + o1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        qb = (qb * r * tl.load(GQ + o2).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    ra = (qa * c - qb * s).to(tl.bfloat16).to(tl.float32); rb = (qa * s + qb * c).to(tl.bfloat16).to(tl.float32)
    if INT8:
        ra = ra * tl.load(QM + o1); rb = rb * tl.load(QM + o2)
    tl.store(QS + b * sob + h * soh + o1, (ra * scale).to(tl.bfloat16))
    tl.store(QS + b * sob + h * soh + o2, (rb * scale).to(tl.bfloat16))
    if h < HKV:
        ka = tl.load(KR + b * skb + h * skh + o1).to(tl.float32); kb = tl.load(KR + b * skb + h * skh + o2).to(tl.float32)
        if QKNORM:
            r = tl.rsqrt((tl.sum(ka * ka) + tl.sum(kb * kb)) / D + eps)
            ka = (ka * r * tl.load(GK + o1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            kb = (kb * r * tl.load(GK + o2).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        kslot = K + b * sKb + new * sKs + h * sKh
        vslot = V + b * sVb + new * sVs + h * sVh
        ra2 = (ka * c - kb * s).to(tl.bfloat16).to(tl.float32); rb2 = (ka * s + kb * c).to(tl.bfloat16).to(tl.float32)
        if INT8:                                                          # 每(槽, 头)一个 absmax 尺度,对称 int8
            ra2 = ra2 * tl.load(KM + o1); rb2 = rb2 * tl.load(KM + o2)
            va = tl.load(VR + b * svb + h * svh + o1).to(tl.float32); vb = tl.load(VR + b * svb + h * svh + o2).to(tl.float32)
            kmax = tl.maximum(tl.max(tl.abs(ra2)), tl.max(tl.abs(rb2))); vmax = tl.maximum(tl.max(tl.abs(va)), tl.max(tl.abs(vb)))
            kinv = tl.where(kmax > 0, 127.0 / kmax, 0.0); vinv = tl.where(vmax > 0, 127.0 / vmax, 0.0)
            tl.store(kslot + o1, _round_i8(ra2 * kinv)); tl.store(kslot + o2, _round_i8(rb2 * kinv))
            tl.store(vslot + o1, _round_i8(va * vinv)); tl.store(vslot + o2, _round_i8(vb * vinv))
            tl.store(KS + b * sSb + new * sSs + h, kmax / 127.0); tl.store(VS + b * sSb + new * sSs + h, vmax / 127.0)
        else:
            tl.store(kslot + o1, ra2.to(tl.bfloat16)); tl.store(kslot + o2, rb2.to(tl.bfloat16))
            tl.store(vslot + o1, tl.load(VR + b * svb + h * svh + o1)); tl.store(vslot + o2, tl.load(VR + b * svb + h * svh + o2))


def decode_prepare(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gq, gk, cos: torch.Tensor, sin: torch.Tensor,
                   t: torch.Tensor, new: torch.Tensor, K: torch.Tensor, V: torch.Tensor, qs: torch.Tensor,
                   scale: float, eps: float, Ks: torch.Tensor | None = None, Vs: torch.Tensor | None = None,
                   qm: torch.Tensor | None = None, km: torch.Tensor | None = None) -> None:
    """q [B, H, hd] / k, v [B, Hkv, hd](GEMV 输出,bf16);gq/gk 为 q/k 归一增益(None 表示无 QK 归一);
    cos/sin [max_pos, hd/2] fp32;t/new [B] long;K/V 槽表 [B, cap, Hkv, hd](bf16,或 int8 并给出尺度表 Ks/Vs [B, cap, Hkv] fp32
    与通道平滑因子 qm/km [hd] fp32,qm = 1/km);qs [B, H, hd] 输出(已乘 scale)。"""
    B, H, D = q.shape; Hkv = k.shape[1]
    qkn = gq is not None; int8 = K.dtype == torch.int8
    if int8:
        assert Ks is not None and Vs is not None and qm is not None and km is not None
    else:
        Ks = Vs = qm = km = q
    _dec_prep[(B, H)](q, k, v, gq if qkn else q, gk if qkn else k, cos, sin, t, new, K, V, Ks, Vs, qm, km, qs,
                      q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), t.stride(0), new.stride(0),
                      cos.stride(0), K.stride(0), K.stride(1), K.stride(2), V.stride(0), V.stride(1), V.stride(2),
                      qs.stride(0), qs.stride(1), Ks.stride(0), Ks.stride(1), Hkv, scale, eps, qkn, int8, D, num_warps=1)


class DecodeScratch:
    """split-K 的部分量缓冲(形状固定,可入 CUDA graph)。"""

    def __init__(self, B: int, Hkv: int, rep: int, hd: int, ns: int, device):
        self.ns = ns
        self.pm = torch.empty(B * Hkv, ns, rep, device=device, dtype=torch.float32)
        self.pl = torch.empty(B * Hkv, ns, rep, device=device, dtype=torch.float32)
        self.pacc = torch.empty(B * Hkv, ns, rep, hd, device=device, dtype=torch.float32)
        self.out = torch.empty(B * Hkv, rep, hd, device=device, dtype=torch.bfloat16)


def decode_attention(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, vis: torch.Tensor,
                     scale: float, scratch: DecodeScratch, bn: int | None = None, prescaled: bool = False,
                     Ks: torch.Tensor | None = None, Vs: torch.Tensor | None = None,
                     warps: int = 4, stages: int | None = None, i8bf: bool | None = None) -> torch.Tensor:
    """单步注意力。q [B, H, hd] bf16(prescaled=False 时为未乘 scale 的原值),K/V [B, cap, Hkv, hd] bf16
    (或 int8 并给出尺度表 Ks/Vs [B, cap, Hkv] fp32,核内反量化),vis [B, cap] bool/uint8;返回 [B, H, hd] bf16。
    缺省配置按整步实测定(bench decode --ns/--dec_cfg,B=8/64 × 4k/32k):bf16 BN64/4 warp/2 段;int8 BN64/4 warp/3 段且反量化走 bf16 乘;
    配 Decoder 的 split ns = max(6, 2·SM/(B·Hkv))(B=8 32k int8 5.42→4.90 ms)。核单测的最优与整步不一致,以整步为准。"""
    B, H, hd = q.shape; cap, Hkv = K.shape[1], K.shape[2]; rep = H // Hkv
    qs = (q if prescaled else (q.float() * scale).to(torch.bfloat16)).view(B * Hkv, rep, hd)
    Kf = K.view(B, cap, Hkv, hd); Vf = V.view(B, cap, Hkv, hd)
    int8 = K.dtype == torch.int8
    if bn is None:
        bn = 64
    if stages is None:
        stages = 3 if int8 else 2
    if i8bf is None:
        i8bf = int8
    if not int8:
        Ks = Vs = qs
    ns = scratch.ns
    seg = ((cap + ns - 1) // ns + bn - 1) // bn * bn
    vis8 = vis.view(torch.uint8) if vis.dtype == torch.bool else vis
    _dec_partial[(B * Hkv, ns)](
        qs, Kf, Vf, Ks, Vs, vis8, scratch.pm, scratch.pl, scratch.pacc,
        qs.stride(0), qs.stride(1), qs.stride(2),
        Kf.stride(0), Kf.stride(1), Kf.stride(2), Kf.stride(3), Vf.stride(0), Vf.stride(1), Vf.stride(2), Vf.stride(3),
        Ks.stride(0), Ks.stride(1), vis8.stride(0), vis8.stride(1),
        scratch.pm.stride(0), scratch.pm.stride(1), scratch.pm.stride(2),
        scratch.pacc.stride(0), scratch.pacc.stride(1), scratch.pacc.stride(2), scratch.pacc.stride(3),
        Hkv, cap, seg, rep, bn, hd, int8, i8bf, num_warps=warps, num_stages=stages)
    _dec_reduce[(B * Hkv, rep)](
        scratch.pm, scratch.pl, scratch.pacc, scratch.out,
        scratch.pm.stride(0), scratch.pm.stride(1), scratch.pm.stride(2),
        scratch.pacc.stride(0), scratch.pacc.stride(1), scratch.pacc.stride(2), scratch.pacc.stride(3),
        scratch.out.stride(0), scratch.out.stride(1), scratch.out.stride(2), ns, hd, num_warps=4)
    return scratch.out.view(B, H, hd)


# ------------------------------------------------------------------------------------- 分段形态(共享前缀 + 各行分支)
@torch.library.custom_op("pte::attn_split", mutates_args=())
def _attn_split_op(q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor, scale: float,
                   fidx: torch.Tensor, fne: torch.Tensor, fcnt: torch.Tensor, idx: torch.Tensor, ne: torch.Tensor,
                   cnt: torch.Tensor, nocc_x: torch.Tensor, kidx: torch.Tensor, kqlo: torch.Tensor, kqhi: torch.Tensor,
                   qlo: int, fbm: int, dbm: int, kbm: int, slope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_fwd(q, kp, vp, scale, fidx, fne, fcnt, qlo, fbm, slope, kb, vb)


@_attn_split_op.register_fake
def _attn_split_fake(q, kp, vp, kb, vb, scale, fidx, fne, fcnt, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, qlo, fbm, dbm, kbm, slope):
    B, LQ, H, D = q.shape
    return torch.empty_like(q), q.new_empty((B * H, LQ), dtype=torch.float32)


@torch.library.custom_op("pte::attn_split_bwd", mutates_args=())
def _attn_split_bwd_op(q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor,
                       o: torch.Tensor, lse: torch.Tensor, do: torch.Tensor, scale: float, idx: torch.Tensor,
                       ne: torch.Tensor, cnt: torch.Tensor, nocc_x: torch.Tensor, kidx: torch.Tensor, kqlo: torch.Tensor,
                       kqhi: torch.Tensor, qlo: int, dbm: int, kbm: int,
                       slope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_bwd(q, kp, vp, o, lse, do, scale, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, qlo, dbm, kbm, slope, kb, vb)


@_attn_split_bwd_op.register_fake
def _attn_split_bwd_fake(q, kp, vp, kb, vb, o, lse, do, scale, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, qlo, dbm, kbm, slope):
    return torch.empty_like(q), torch.empty_like(kp), torch.empty_like(vp), torch.empty_like(kb), torch.empty_like(vb)


def _attn_split_setup(ctx, inputs, output):
    q, kp, vp, kb, vb, scale, fidx, fne, fcnt, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, qlo, fbm, dbm, kbm, slope = inputs
    o, lse = output
    ctx.save_for_backward(q, kp, vp, kb, vb, o, lse, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, slope)
    ctx.scale = scale; ctx.qlo = qlo; ctx.dbm = dbm; ctx.kbm = kbm


def _attn_split_backward(ctx, do, dlse):
    q, kp, vp, kb, vb, o, lse, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, slope = ctx.saved_tensors
    dq, dkp, dvp, dkb, dvb = torch.ops.pte.attn_split_bwd(q, kp, vp, kb, vb, o, lse, do, ctx.scale, idx, ne, cnt, nocc_x,
                                                         kidx, kqlo, kqhi, ctx.qlo, ctx.dbm, ctx.kbm, slope)
    return (dq, dkp, dvp, dkb, dvb) + (None,) * 16


_attn_split_op.register_autograd(_attn_split_backward, setup_context=_attn_split_setup)


def attention_split(q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor, scale: float,
                    index: Index, qlo: int, slope: torch.Tensor | None = None) -> torch.Tensor:
    """前缀共享的分支注意力:q [B, n, H, hd] 只覆盖位置 qlo..qlo+n−1;kp/vp [1, qlo, Hkv, hd] 是各行共享的前缀 K/V(不按行复制),
    kb/vb [B, n, Hkv, hd] 是各行自己的分支 K/V;index 建在整行 [B, qlo+n] 上(须 cuda=False,即 Triton 块表)。
    前缀的 dK/dV 由核逐行写暂存后按行求和。全部 bf16。"""
    assert q.dtype == kp.dtype == kb.dtype == torch.bfloat16 and kp.shape[0] == 1
    o, _ = torch.ops.pte.attn_split(q.contiguous(), kp.contiguous(), vp.contiguous(), kb.contiguous(), vb.contiguous(), float(scale),
                                    index.fidx, index.fne, index.fcnt, index.idx, index.ne, index.cnt, index.nocc_x,
                                    index.kidx, index.qlo, index.qhi, int(qlo), index.fbm, index.dbm, index.kbm,
                                    _NO_SLOPE.get(q.device) if slope is None else slope.float().contiguous())
    return o
