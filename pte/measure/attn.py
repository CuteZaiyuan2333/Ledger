"""注意力核效率测量(单卡、bf16):按有效对数定义理论值,逐核报告与理论的差距。

    python -m pte.measure.attn --tokens ids.json --L 8192 --L 32768 --L 131072 [--H 16 --Hkv 8 --hd 128] [--W 512]

    CUDA 上默认用 FA2(SDPA flash 后端)做稠密基线;XPU 等后端默认不测基线,
    需要时加 --dense_baseline(稠密 SDPA 会物化 L×L 分数矩阵,长序列会 OOM)。

定义(B=1,真实词元序列):
    有效对数 U   = Σ_j (e(j)-j+1),即查询 i 读位置 j 的全部 (i,j);稠密因果为 L(L+1)/2。
    有效 FLOPs   前向 4·U·hd·H(QKᵀ 与 PV),反向 10·U·hd·H(FA2 的 5 个矩阵乘:S、dP、dV、dK、dQ)。
    理论耗时     = 有效 FLOPs ÷ 同卡稠密基线(同 H/hd/L)实测的 FLOP 速率:
                 CUDA 用 FA2(SDPA flash 后端);其他后端仅在给出 --dense_baseline 且显存足够时用稠密 SDPA。
    执行对数     tile 级、不计掩码:前向按 FWD_BM 查询块 Σ ceil(cnt/FWD_BN)·FWD_BN·FWD_BM,dq 按 DQ_BM 块同理;
                 dkdv 按键块 Σ (mb_hi-mb_lo+1)·DKDV_BQ·DKDV_BM。
    PTE 反向实际做 7 个矩阵乘(dq 3 + dkdv 4),报告时按 14·执行对数·hd·H 折算执行 FLOPs。
每核耗时来自 torch.profiler 的设备事件(Triton 核精确名 _fwd/_delta/_dq/_dkdv,CUDA 核子串 fwd_kernel/dq_kernel/dkdv_kernel,FA2 子串 flash*)。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import statistics

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .. import _accel
from .. import kernel as _k
from ..kernel import BM, DQ_BN, FWD_BN, Index, attention
from ..visibility import expiry


def _null():
    return contextlib.nullcontext()


def kernel_ms(fn, iters: int, names: dict[str, tuple[str, ...]], warm: int = 2) -> dict[str, float]:
    """跑 fn iters 次,返回各类核的每次设备毫秒(按名字子串归类,大小写不敏感)。"""
    for _ in range(warm):
        fn()
    _accel.synchronize()
    with torch.profiler.profile(activities=_accel.profile_activities()) as prof:
        for _ in range(iters):
            fn()
        _accel.synchronize()
    out = {k: 0.0 for k in names}; out["all"] = 0.0
    for ev in prof.key_averages():
        t = _accel.event_time_total(ev)
        key = ev.key.lower()
        out["all"] += t / 1000.0 / iters
        for k, subs in names.items():
            if any((key == s) if s.startswith("_") else (s in key) for s in subs):   # Triton 核精确匹配,其余子串
                out[k] += t / 1000.0 / iters
    return out


def wall_ms(fn, iters: int, warm: int = 2) -> float:
    """整步墙钟时间(设备事件计),含 Triton 启动与全部小核;取中位。"""
    for _ in range(warm):
        fn()
    _accel.synchronize()
    ms = []
    for _ in range(iters):
        e0, e1 = _accel.Event(enable_timing=True), _accel.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); _accel.synchronize(); ms.append(e0.elapsed_time(e1))
    return statistics.median(ms)


def measure(ids: torch.Tensor, W: int, H: int, Hkv: int, hd: int, iters: int, fa2: bool = True,
            dense_baseline: bool = False) -> dict:
    B, L = ids.shape; dev = ids.device
    nocc_x = (expiry(ids, W) + 1).to(torch.int32)
    index = Index(nocc_x)
    useful = int((nocc_x.long() - torch.arange(L, device=dev)[None, :]).sum())            # Σ (e-j+1)
    causal = L * (L + 1) // 2
    exec_q = int(((index.fcnt.long() + FWD_BN - 1) // FWD_BN * FWD_BN * _k.FWD_BM).sum())     # 前向(FWD_BM 块)
    exec_dq = int(((index.cnt.long() + DQ_BN - 1) // DQ_BN * DQ_BN * _k.DQ_BM).sum())        # dq(DQ_BM 块)
    BQ = _k.DKDV_BQ                                                                          # dkdv 内层查询 tile
    NQ = (L + BQ - 1) // BQ
    mb_lo = (index.qlo.long() // BQ).clamp(max=NQ); mb_hi = (index.qhi.long() - 1) // BQ
    exec_kv = int(((mb_hi - mb_lo + 1).clamp(min=0) * BQ * index.kbm).sum())                 # dkdv(键块 kbm)
    g = torch.Generator(device=dev).manual_seed(0)
    q = torch.randn(B, L, H, hd, device=dev, dtype=torch.bfloat16, generator=g, requires_grad=True)
    k = torch.randn(B, L, Hkv, hd, device=dev, dtype=torch.bfloat16, generator=g, requires_grad=True)
    v = torch.randn(B, L, Hkv, hd, device=dev, dtype=torch.bfloat16, generator=g, requires_grad=True)
    do = torch.randn(B, L, H, hd, device=dev, dtype=torch.bfloat16, generator=g)
    scale = hd ** -0.5

    def pte_step():
        o = attention(q, k, v, scale, index); o.backward(do)
    t = kernel_ms(pte_step, iters, dict(fwd=("_fwd", "fwd_kernel"), delta=("_delta",), dq=("_dq", "dq_kernel"), dkdv=("_dkdv", "dkdv_kernel")))
    t["step"] = wall_ms(pte_step, iters)
    t["bwd"] = t["step"] - t["fwd"]                                                         # 反向墙钟 = 整步 − 前向(含 autograd 与小核)
    r = dict(L=L, W=W, H=H, Hkv=Hkv, hd=hd, useful_pairs=useful, causal_pairs=causal,
             useful_frac=useful / causal, exec_pairs_fwd=exec_q, exec_pairs_dq=exec_dq, exec_pairs_dkdv=exec_kv,
             waste_fwd=exec_q / useful, waste_dq=exec_dq / useful, waste_dkdv=exec_kv / useful,
             pte_ms=dict(fwd=t["fwd"], delta=t["delta"], dq=t["dq"], dkdv=t["dkdv"], bwd=t["bwd"]))
    fl_fwd = 4 * useful * hd * H; fl_bwd = 10 * useful * hd * H
    r["pte_tflops_useful"] = dict(fwd=fl_fwd / t["fwd"] / 1e9, bwd=fl_bwd / t["bwd"] / 1e9)
    r["pte_tflops_exec"] = dict(fwd=4 * exec_q * hd * H / t["fwd"] / 1e9,
                                dq=6 * exec_dq * hd * H / t["dq"] / 1e9, dkdv=8 * exec_kv * hd * H / t["dkdv"] / 1e9)
    if fa2 and _accel.backend() != "cuda":
        # XPU 没有 flash 核;稠密 SDPA 会把 L×L 的分数矩阵整个物化,8k 以上直接把 12GB 卡打爆,
        # 所以默认不测基线(与上游 --no_fa2 等价),只有显式要求且显存足够时才跑。
        need = 12 * B * H * L * L                                                # 分数/softmax/反向保存的 fp32 缓冲
        free = _accel.mem_get_info()[0]
        if not dense_baseline:
            fa2 = False
        elif need > 0.7 * free:
            print("[skip] 稠密 SDPA 基线约需 %.1f GiB,当前空闲 %.1f GiB;去掉 --dense_baseline 或减小 --L"
                  % (need / 2**30, free / 2**30), flush=True)
            fa2 = False
    if fa2:
        qh = q.detach().transpose(1, 2).contiguous().requires_grad_(True)
        kh = k.detach().repeat_interleave(H // Hkv, dim=2).transpose(1, 2).contiguous().requires_grad_(True)
        vh = v.detach().repeat_interleave(H // Hkv, dim=2).transpose(1, 2).contiguous().requires_grad_(True)
        doh = do.transpose(1, 2).contiguous()
        is_cuda = _accel.backend() == "cuda"

        def fa_fwd():
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if is_cuda else _null():
                return F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)

        def fa2_step():
            o = fa_fwd()
            o.backward(doh)

        if is_cuda:
            tf = kernel_ms(fa2_step, iters, dict(fwd=("flash_fwd", "fmha_fwd", "flash_attention_fwd"), bwd=("flash_bwd", "fmha_bwd", "flash_attention_bwd")))
            tf["step"] = wall_ms(fa2_step, iters)
            tf["bwd"] = tf["step"] - tf["fwd"]
            base = "fa2"
        else:                                                              # XPU 没有 flash 核可归类:直接测稠密 SDPA 墙钟
            tf = dict(fwd=wall_ms(fa_fwd, iters), step=wall_ms(fa2_step, iters))
            tf["bwd"] = max(tf["step"] - tf["fwd"], 1e-9)
            base = "sdpa"
        rate_f = 4 * causal * hd * H / tf["fwd"] / 1e9; rate_b = 10 * causal * hd * H / tf["bwd"] / 1e9
        th_f = fl_fwd / rate_f / 1e9; th_b = fl_bwd / rate_b / 1e9
        r["baseline"] = base
        r[base + "_ms"] = dict(fwd=tf["fwd"], bwd=tf["bwd"]); r[base + "_tflops"] = dict(fwd=rate_f, bwd=rate_b)
        r["theory_ms"] = dict(fwd=th_f, bwd=th_b)
        r["frac_of_theory"] = dict(fwd=th_f / t["fwd"], bwd=th_b / t["bwd"])
        r["speedup_vs_" + base] = dict(fwd=tf["fwd"] / t["fwd"], bwd=tf["bwd"] / t["bwd"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True); ap.add_argument("--L", type=int, action="append", required=True)
    ap.add_argument("--W", type=int, default=512); ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--Hkv", type=int, default=8); ap.add_argument("--hd", type=int, default=128)
    ap.add_argument("--iters", type=int, default=5); ap.add_argument("--no_fa2", "--no-fa2", action="store_true", dest="no_fa2")
    ap.add_argument("--dense_baseline", "--dense-baseline", action="store_true", dest="dense_baseline",
                    help="非 CUDA 后端也测稠密 SDPA 基线(需足够显存;小 L 才有意义)")
    a = ap.parse_args()
    pool = json.load(open(a.tokens))
    for L in a.L:
        ids = torch.tensor([pool[:L]], device=_accel.DEV)
        r = measure(ids, a.W, a.H, a.Hkv, a.hd, a.iters, fa2=not a.no_fa2, dense_baseline=a.dense_baseline)
        print(json.dumps(r, ensure_ascii=False))
        p = r["pte_ms"]
        line = "L=%d 有效对数/因果 %.3f | 前向 %.2f ms(执行/有效 %.2f,有效 %.0f TF/s,执行 %.0f TF/s) | 反向 %.2f ms(delta %.2f + dq %.2f(执行 %.0f) + dkdv %.2f(执行/有效 %.2f,执行 %.0f) + 其余)" % (
            L, r["useful_frac"], p["fwd"], r["waste_fwd"], r["pte_tflops_useful"]["fwd"], r["pte_tflops_exec"]["fwd"],
            p["bwd"], p["delta"], p["dq"], r["pte_tflops_exec"]["dq"], p["dkdv"], r["waste_dkdv"], r["pte_tflops_exec"]["dkdv"])
        for base, label in (("fa2", "FA2"), ("sdpa", "稠密 SDPA")):
            if base + "_ms" not in r:
                continue
            line += " | %s %.2f/%.2f ms(%.0f/%.0f TF/s) 理论 %.2f/%.2f ms ⟹ 达理论 前向 %.1f%% 反向 %.1f%%;对 %s 提速 %.2f×/%.2f×" % (
                label, r[base + "_ms"]["fwd"], r[base + "_ms"]["bwd"], r[base + "_tflops"]["fwd"], r[base + "_tflops"]["bwd"],
                r["theory_ms"]["fwd"], r["theory_ms"]["bwd"],
                100 * r["frac_of_theory"]["fwd"], 100 * r["frac_of_theory"]["bwd"],
                label, r["speedup_vs_" + base]["fwd"], r["speedup_vs_" + base]["bwd"])
        print(line, flush=True)


if __name__ == "__main__":
    main()
