"""CUDA 版注意力核(pte/csrc/*.cu)的编译与装载。

nvcc 独立编译成共享库(cudart 静态链接,不走 torch 的扩展构建,与 torch 自带的 CUDA 运行时版本无关),
ctypes 调用、在 torch 当前流上启动,可入 CUDA graph;首次使用时编译,产物缓存在 ~/.cache/pte/(按源码哈希)。
目前只有 sm_80 的前向(head_dim=128);其它情况(含 Intel XPU)load() 返回 None,kernel.py 退回 Triton 核。
PTE_NO_CUDA_KERNELS=1 可强制走 Triton。
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import warnings

import torch

_lib = None
_tried = False
_dev = -1


def _nvcc() -> str | None:
    for c in (os.environ.get("CUDA_HOME"), "/usr/local/cuda"):
        if c and os.path.exists(os.path.join(c, "bin", "nvcc")):
            return os.path.join(c, "bin", "nvcc")
    return shutil.which("nvcc")


def build(srcs: list[str], arch: str) -> str:
    cache = os.path.join(os.path.expanduser("~"), ".cache", "pte")
    os.makedirs(cache, exist_ok=True)
    h = hashlib.sha1(b"".join(open(f, "rb").read() for f in srcs)).hexdigest()[:12]
    out = os.path.join(cache, "libpte_sm%s_%s.so" % (arch, h))
    if not os.path.exists(out):
        nvcc = _nvcc()
        if nvcc is None:
            raise RuntimeError("找不到 nvcc(设 CUDA_HOME)")
        cmd = [nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_%s,code=sm_%s" % (arch, arch),
               "-Xcompiler", "-fPIC", "-shared", "-cudart", "static", "-Xptxas", "-v", "-o", out + ".tmp"] + srcs
        r = subprocess.run(cmd, capture_output=True, text=True)
        with open(out + ".log", "w") as f:
            f.write(" ".join(cmd) + "\n" + r.stderr)
        if r.returncode != 0:
            raise RuntimeError("nvcc 失败:\n" + r.stderr[-4000:])
        os.replace(out + ".tmp", out)
    return out


def load():
    """返回已装载的库(或 None:无 CUDA / 非 sm_80 / 编译失败,失败只警告一次)。"""
    global _lib, _tried
    if _lib is not None or _tried:
        return _lib
    _tried = True
    if os.environ.get("PTE_NO_CUDA_KERNELS", "0") == "1":
        return None
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
        return None
    d = os.path.join(os.path.dirname(__file__), "csrc")
    try:
        lib = ctypes.CDLL(build([os.path.join(d, "attn.cu"), os.path.join(d, "decode.cu")], "80"))
    except Exception as e:                                             # noqa: BLE001
        warnings.warn("CUDA 注意力核不可用,退回 Triton:%s" % e)
        return None
    _bind(lib)
    _lib = lib
    return _lib


def _bind(lib) -> None:
    """给库里的入口设 ctypes 签名(sweep 脚本对临时编译的变体也用它)。"""
    f = lib.pte_attn_fwd
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_long] * 13 + [ctypes.c_int] * 6 + \
                 [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.pte_set_device.restype = ctypes.c_int
    lib.pte_set_device.argtypes = [ctypes.c_int]
    g = lib.pte_attn_dq
    g.restype = ctypes.c_int
    g.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_long] * 13 + [ctypes.c_int] * 6 + \
                 [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    d = lib.pte_attn_dkdv
    d.restype = ctypes.c_int
    d.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_long] * 19 + [ctypes.c_int] * 9 + [ctypes.c_void_p]
    for name, sig in (("pte_dec_qkv_gemv", [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]),
                      ("pte_dec_qk_rope_slot", [ctypes.c_void_p] * 14 + [ctypes.c_int] * 2 + [ctypes.c_long] * 2 + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]),
                      ("pte_dec_attn", [ctypes.c_void_p] * 11 + [ctypes.c_int] * 5 + [ctypes.c_long] * 2 + [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p]),
                      ("pte_dec_gemv_res", [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]),
                      ("pte_dec_gateup_silu", [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]),
                      ("pte_dec_book_end", [ctypes.c_void_p] * 4),
                      ("pte_dec_step_blocks", [ctypes.c_int] * 3),
                      ("pte_dec_step", [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 12 + [ctypes.c_int] * 4 + [ctypes.c_long] * 2
                                       + [ctypes.c_int] * 3 + [ctypes.c_float] * 2 + [ctypes.c_int] * 4 + [ctypes.c_void_p] * 2)):
        fn = getattr(lib, name); fn.restype = ctypes.c_int; fn.argtypes = sig


def _chk(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError("%s 返回错误 %d" % (name, rc))


class FusedDecode:
    """B=1 逐层融合解码核的调用封装(pte/csrc/decode.cu)。所有指针在构造后固定,可入 CUDA graph。"""

    def __init__(self, dev):
        self.lib = load()
        assert self.lib is not None, "CUDA 核不可用"
        self.dev = dev
        self._devset = -1

    def _st(self, x):
        di = x.device.index if x.device.index is not None else torch.cuda.current_device()
        if di != self._devset:
            self.lib.pte_set_device(di); self._devset = di
        return torch.cuda.current_stream(x.device).cuda_stream

    def qkv_gemv(self, h, wqkv, out, sc=None):
        """wqkv [N, DM] bf16,或 int8 并给出每行尺度 sc [N] fp32。"""
        _chk(self.lib.pte_dec_qkv_gemv(h.data_ptr(), wqkv.data_ptr(), (sc if sc is not None else wqkv).data_ptr(), out.data_ptr(), h.shape[-1], wqkv.shape[0], 1e-6,
                                       int(sc is not None), self._st(h)), "pte_dec_qkv_gemv")

    def qk_rope_slot(self, qkv, gq, gk, cos, sin, in6, K, V, Ks, Vs, ksm, q_out, pos, latest, H, Hkv, book, int8):
        """K/V 为单行槽表 [cap, Hkv, hd](bf16 或 int8),Ks/Vs 为 [cap, Hkv] fp32 尺度,ksm 为 [hd] fp32 的 K 通道平滑因子
        (K 除以它再量化、q 乘上它;bf16 时 Ks/Vs/ksm 任意占位)。"""
        _chk(self.lib.pte_dec_qk_rope_slot(qkv.data_ptr(), gq.data_ptr(), gk.data_ptr(), cos.data_ptr(), sin.data_ptr(), in6.data_ptr(),
                                           K.data_ptr(), V.data_ptr(), Ks.data_ptr(), Vs.data_ptr(), ksm.data_ptr(), q_out.data_ptr(), pos.data_ptr(), latest.data_ptr(),
                                           H, Hkv, K.stride(0), K.stride(1), 1e-6, int(book), int(int8), self._st(qkv)), "pte_dec_qk_rope_slot")

    def attn(self, q, K, V, Ks, Vs, pos, latest, in6, part, counter, o, Hkv, rep, cap, ns, W, scale, int8):
        seg = -(-cap // ns)
        _chk(self.lib.pte_dec_attn(q.data_ptr(), K.data_ptr(), V.data_ptr(), Ks.data_ptr(), Vs.data_ptr(), pos.data_ptr(), latest.data_ptr(),
                                   in6.data_ptr(), part.data_ptr(), counter.data_ptr(), o.data_ptr(), Hkv, rep, cap, seg, ns, K.stride(0), K.stride(1),
                                   W, float(scale), int(int8), self._st(q)), "pte_dec_attn")

    def gemv_res(self, h, W, v, sc=None):
        _chk(self.lib.pte_dec_gemv_res(h.data_ptr(), W.data_ptr(), (sc if sc is not None else W).data_ptr(), v.data_ptr(), h.shape[-1], W.shape[1],
                                       int(sc is not None), self._st(h)), "pte_dec_gemv_res")

    def gateup_silu(self, h, g, Wgu, a, sc=None):
        _chk(self.lib.pte_dec_gateup_silu(h.data_ptr(), g.data_ptr(), Wgu.data_ptr(), (sc if sc is not None else Wgu).data_ptr(), a.data_ptr(), h.shape[-1], a.shape[-1], 1e-6,
                                          int(sc is not None), self._st(h)), "pte_dec_gateup_silu")

    def book_end(self, in6, pos, latest):
        _chk(self.lib.pte_dec_book_end(in6.data_ptr(), pos.data_ptr(), latest.data_ptr(), self._st(pos)), "pte_dec_book_end")

    def step_blocks(self, w8: bool, int8: bool, rep: int) -> int:
        """持久核每 SM 可常驻块数(<0 为错误码)。"""
        return int(self.lib.pte_dec_step_blocks(int(w8), int(int8), rep))

    def step(self, layers, nl, h, qkv, obuf, abuf, part, counter, bar, in6, pos, latest, cos, sin, H, Hkv, DM, DFF, sKs, sKh, cap, ns, W, scale, eps, w8, int8, nb, dbg=0, ts=None):
        """持久核:一次启动完成 nl 层(layers 为 [nl, 16] int64 指针表,见 decode.cu 的 LayerW);bar [2] uint32 须先清零。
        dbg(计时分解用):1 跳过 GEMV 计算,2 跳过注意力,栅栏照走。"""
        _chk(self.lib.pte_dec_step(layers.data_ptr(), nl, h.data_ptr(), qkv.data_ptr(), obuf.data_ptr(), abuf.data_ptr(), part.data_ptr(), counter.data_ptr(),
                                   bar.data_ptr(), in6.data_ptr(), pos.data_ptr(), latest.data_ptr(), cos.data_ptr(), sin.data_ptr(),
                                   H, Hkv, DM, DFF, sKs, sKh, cap, ns, W, float(scale), float(eps), int(w8), int(int8), nb, int(dbg),
                                   (ts.data_ptr() if ts is not None else None), self._st(h)), "pte_dec_step")


VARIANTS = {(64, 4): 0, (128, 8): 1, (128, 4): 2, (256, 8): 3}     # (查询块, warp 数) → .cu 里的 variant 号


def fwd(q, k, v, idx, ne, cnt, o, lse, H: int, L: int, qstart: int, qblk0: int, rep: int, scale: float,
        bm: int, nblocks: int, warps: int = 4) -> None:
    """前向(语义同 kernel._fwd):q [B, LQ, H, D]、k/v [B, L, Hkv, D] bf16,idx/ne/cnt 为 bm 块的索引表。"""
    global _dev
    lib = load()
    di = q.device.index if q.device.index is not None else torch.cuda.current_device()
    if di != _dev:                                                     # 静态 cudart 有自己的"当前设备"
        lib.pte_set_device(di); _dev = di
    rc = lib.pte_attn_fwd(q.data_ptr(), k.data_ptr(), v.data_ptr(), idx.data_ptr(), ne.data_ptr(), cnt.data_ptr(),
                          o.data_ptr(), lse.data_ptr(),
                          q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                          o.stride(0), o.stride(1), o.stride(2), idx.stride(0), idx.stride(1), cnt.stride(0), cnt.stride(1),
                          q.shape[0], H, L, qstart, qblk0, rep, float(scale), VARIANTS[(bm, warps)], nblocks,
                          torch.cuda.current_stream(q.device).cuda_stream)
    if rc != 0:
        raise RuntimeError("pte_attn_fwd 返回 CUDA 错误 %d" % rc)


DQ_VARIANTS = {(128, 8): 0}


def dq(q, k, v, do, idx, ne, cnt, lse, delta, dq_out, H: int, L: int, qstart: int, qblk0: int, rep: int, scale: float,
       bm: int, nblocks: int, warps: int = 8) -> None:
    """dq(语义同 kernel._dq):idx/ne/cnt 为 bm 块的索引表;lse 自然对数,delta = rowsum(o∘do)。"""
    global _dev
    lib = load()
    di = q.device.index if q.device.index is not None else torch.cuda.current_device()
    if di != _dev:
        lib.pte_set_device(di); _dev = di
    rc = lib.pte_attn_dq(q.data_ptr(), k.data_ptr(), v.data_ptr(), do.data_ptr(), idx.data_ptr(), ne.data_ptr(), cnt.data_ptr(),
                         lse.data_ptr(), delta.data_ptr(), dq_out.data_ptr(),
                         q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                         do.stride(0), do.stride(1), do.stride(2), idx.stride(0), idx.stride(1), cnt.stride(0), cnt.stride(1),
                         q.shape[0], H, L, qstart, qblk0, rep, float(scale), DQ_VARIANTS[(bm, warps)], nblocks,
                         torch.cuda.current_stream(q.device).cuda_stream)
    if rc != 0:
        raise RuntimeError("pte_attn_dq 返回 CUDA 错误 %d" % rc)


def dkdv(qs, k, v, do, nocc_x, kidx, kqlo, kqhi, lse, delta, dk, dv, H: int, L: int, qstart: int, qblk0: int, rep: int,
         dqacc=None) -> None:
    """dk/dv(语义同 kernel._dkdv,FA2 式换布局,键块 128、查询 tile 64、8 warp):qs = bf16(q·scale·log2e)(与前向同一处取整;
    核内 dK 最后除 log2e);kidx/kqlo/kqhi 为 128 键块的排列表;qblk0 以 64 为单位。
    dqacc 给出([B, LQ, H, D] fp32,须预清零)时同时以原子加累加 dQ(未乘 scale)。"""
    global _dev
    lib = load()
    di = qs.device.index if qs.device.index is not None else torch.cuda.current_device()
    if di != _dev:
        lib.pte_set_device(di); _dev = di
    fuse = dqacc is not None
    acc = dqacc if fuse else qs
    rc = lib.pte_attn_dkdv(qs.data_ptr(), k.data_ptr(), v.data_ptr(), do.data_ptr(), nocc_x.data_ptr(), kidx.data_ptr(),
                           kqlo.data_ptr(), kqhi.data_ptr(), lse.data_ptr(), delta.data_ptr(), dk.data_ptr(), dv.data_ptr(), acc.data_ptr(),
                           qs.stride(0), qs.stride(1), qs.stride(2), k.stride(0), k.stride(1), k.stride(2),
                           do.stride(0), do.stride(1), do.stride(2), dk.stride(0), dk.stride(1), dk.stride(2),
                           kidx.stride(0), kidx.stride(1), kqhi.stride(0), kqhi.stride(1),
                           acc.stride(0), acc.stride(1), acc.stride(2),
                           qs.shape[0], k.shape[2], H, L, qstart, qblk0, rep, int(fuse), kidx.shape[1] // 128,
                           torch.cuda.current_stream(qs.device).cuda_stream)
    if rc != 0:
        raise RuntimeError("pte_attn_dkdv 返回 CUDA 错误 %d" % rc)
