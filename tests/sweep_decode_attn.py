"""融合解码注意力核的参数扫描(需要 A100):预取组数 U(编译期)× 每块槽数(运行期 ns),32k 上下文 B=1,每配置 64 步取中位。
第一阶段只编译(不建 CUDA 上下文),第二阶段装模型跑图。"""
import argparse, ctypes, json, os, re, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/home/lyy2/qwen3_0.6b_native.pt")
ap.add_argument("--tokens", default="/home/lyy2/pte_bench_20260914/tokens_262144.json")
ap.add_argument("--ctx", type=int, default=32768); ap.add_argument("--U", default="1,2,4"); ap.add_argument("--spb", default="128,256,512")
ap.add_argument("--int8", type=int, default=0)
a = ap.parse_args()
from pte import kernel_cuda
src = os.path.join(os.path.dirname(kernel_cuda.__file__), "csrc", "decode.cu")
text = open(src).read(); assert "#define PTE_DEC_U 2" in text
tmpdir = "/home/lyy2/.cache/pte_sweep"; os.makedirs(tmpdir, exist_ok=True)
libs = {}
for U in [int(x) for x in a.U.split(",")]:
    pth = os.path.join(tmpdir, "decode_U%d.cu" % U)
    open(pth, "w").write(text.replace("#define PTE_DEC_U 2", "#define PTE_DEC_U %d" % U))
    t0 = time.time(); so = kernel_cuda.build([pth], "80"); libs[U] = so
    regs = re.findall(r"attn_kernelILb0ELi2E.*?\n.*?\n.*?Used (\d+) registers", open(so + ".log").read(), re.S)
    print("U=%d 编译 %.0fs → %s  attn<bf16,REP2> 寄存器 %s" % (U, time.time() - t0, os.path.basename(so), regs[:1]), flush=True)
import torch
from pte.model import load_checkpoint
from pte.decode import Decoder
dev = "cuda"; pool = json.load(open(a.tokens))
m, cfg = load_checkpoint(a.ckpt, dev, torch.bfloat16, hidden_only=True); m.eval()
prompt = pool[:a.ctx]; toks = pool[a.ctx:a.ctx + 4096]
dec = Decoder(m, 1, Decoder.capacity([prompt], cfg.window, 4096), max_pos=a.ctx + 4200, fused=True, kv_int8=bool(a.int8)); dec.prefill([prompt])
Hkv, REP, hd = cfg.n_kv_heads, cfg.n_heads // cfg.n_kv_heads, cfg.head_dim
nc = dec.K[0].shape[1]
k = 0
for U, so in libs.items():
    lib = ctypes.CDLL(so)
    for name, sig in (("pte_dec_qkv_gemv", [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]),
                      ("pte_dec_qk_rope_slot", [ctypes.c_void_p] * 14 + [ctypes.c_int] * 2 + [ctypes.c_long] * 2 + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]),
                      ("pte_dec_attn", [ctypes.c_void_p] * 11 + [ctypes.c_int] * 5 + [ctypes.c_long] * 2 + [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p]),
                      ("pte_dec_gemv_res", [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]),
                      ("pte_dec_gateup_silu", [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]),
                      ("pte_dec_book_end", [ctypes.c_void_p] * 4)):
        fn = getattr(lib, name); fn.restype = ctypes.c_int; fn.argtypes = sig
    dec._fd.lib = lib; dec._fd._devset = 0          # 变体库只含解码核;静态 cudart 的当前设备默认 0(= CUDA_VISIBLE_DEVICES 里唯一那张)
    for spb in [int(x) for x in a.spb.split(",")]:
        dec.fns = max(1, min(64, -(-nc // spb)))
        dec.part = torch.zeros(Hkv, dec.fns, REP, hd + 2, device=dev, dtype=torch.float32)
        dec._graph = None
        for _ in range(8):
            dec.step([toks[k]]); k += 1
        torch.cuda.synchronize(); ms = []
        for _ in range(64):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); dec.step([toks[k]]); k += 1; e1.record(); torch.cuda.synchronize(); ms.append(e0.elapsed_time(e1))
        print("U=%d 每块槽 %4d(ns=%2d): 每步 %.3f ms" % (U, spb, dec.fns, statistics.median(ms)), flush=True)
print("SWEEP_DEC_DONE")
