# -*- coding: utf-8 -*-
"""PTE × vLLM:类型最近位置 + 窗口 以「紧凑 KV + 注意力替换」进 vLLM v1。可见性与 visibility 同一规则。

形态(v2,批式 paged 紧凑池):
  - 簿记在 CPU,驱逐次序与 pse/migrate/gptq_chat.py 的 admit 逐字同构(法庭
    已验证);每请求紧凑槽保持**连续 [0..nlive)**:驱逐 = swap-remove(末槽搬进
    空槽,层内行拷贝),decode 读连续前缀,没有 gather;
  - 所有请求的紧凑 K/V 合成**一个真 paged 池 [S, CAP, Hkv, D]**(每请求一页),
    整个 decode 批每层**一次** flash_attn_varlen 调用(block_table=各自页号,
    seqused_k=各自 nlive),python 开销与并发数无关;
  - 纯 decode 批跳过 stock 注意力(PSE 是唯一路径,token-exact 由 W=8192 判别
    臂背书);prefill/混合批仍先走原始 FlashAttention(全因果,hybrid 配方);
  - 调度器侧(_patch_scheduler):engaged 请求一进 decode 就释放全部 paged 块
    (换 null_block 回池),此后新 token 挂 null —— 稳态 paged 占用≈0,同一
    KV 池下驻留路数不再受上下文长度限制(显存收益的兑现点)。

0.26 有两代 GPU runner 并存(vllm/v1/worker/gpu/model_runner.py 与旧
vllm/v1/worker/gpu_model_runner.py),不同模型/并行形态选不同代(0.6B TP1/TP2
走新代,235B GPTQ MoE TP2 走旧代),attention 后端两代共用 —— 两代的 prepare
都要挂钩,漏一代 = 静默直通 stock(输出正确但根本没 PSE;验证一律看 worker 侧
pte.dbg 打印)。

CUDA graph:用 **PIECEWISE** 档(attention 是切分点留在 graph 外,本模块的
python 每步照跑;其余进 graph)。FULL 档会把 python 簿记冻结在捕获期,禁用。
prefix caching 必须关(缓存命中跳 token,簿记回放对不上)。

用法:
    from pte.serve import vllm as pte_vllm; pte_vllm.patch()          # 在 LLM(...) 之前
    PTE_VLLM_MODE=kv PTE_W=512 [PTE_SINK=0 PTE_CAP=4096 PTE_MAXSEQ=16] python ...
TP 多进程:pip install -e <PSE repo> 后由 vllm.general_plugins 入口加载
(register() 即 patch();实测 fork 链继承,driver 注册→EngineCore→worker)。
"""
from __future__ import annotations

import collections
import os
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


# ─────────────────────────── 配置 ───────────────────────────
@dataclass
class Cfg:
    on: bool = False
    W: int = 512
    sink: int = 0                                      # 对照项:起始若干位置恒可见
    cap: int = 4096
    maxseq: int = 16

    @staticmethod
    def from_env() -> "Cfg":
        return Cfg(
            on=os.environ.get("PTE_VLLM_MODE", "off") == "kv",
            W=int(os.environ.get("PTE_W", "512")),
            sink=int(os.environ.get("PTE_SINK", "0")),
            cap=int(os.environ.get("PTE_CAP", "4096")),
            maxseq=int(os.environ.get("PTE_MAXSEQ", "16")),
        )


CFG = Cfg.from_env()
REG: dict[str, "Book"] = {}          # req_id → Book
_CUR: dict[str, "Step"] = {}         # 本步 engaged 请求的工作表
_BATCH: "DecBatch | None" = None     # 本步 decode 行的批式工作表
_SKIP = False                        # 本步是否跳过 stock 注意力(纯 decode 批)
_PATCHED = False
_DBG = os.environ.get("PTE_DEBUG", "0") == "1"
_STAT = collections.Counter()

try:                                 # 融合 decode 核(紧凑池=真 paged cache)
    from vllm.vllm_flash_attn import flash_attn_varlen_func as _FA
except ImportError:
    _FA = None

# 紧凑池:单一大张量 [NL, S+1, CAP, Hkv, D],全层一体;每层一个静态视图,
# 每请求一页,末页 = scratch(padding 行与捕获期的安全空转目标)。
# 单张量的意义:整步的槽位搬移可以跨全层**一次批量执行**(prep 里、图外),
# 捕获的图内每层只剩「写入+FA」,搬移核清零。
_GEO: dict[str, tuple] = {}          # ln → (hkv, d, dtype, device),profiling 触达序
_RESERVE: list = []                  # profiling 期占位(让 vLLM 显存测量把池算进去)
_MEGA: tuple | None = None           # (K, V) 大张量
_VIEWS: dict[str, tuple] = {}        # ln → (K[li], V[li]) 静态视图
_LOFF: torch.Tensor | None = None    # [NL] 层展平偏移
_PAGES: list[int] = []               # 空闲页号栈
_CU: dict[int, torch.Tensor] = {}    # B → int32 arange(B+1)(varlen cu_seqlens_q)


def _cu(b: int, dev) -> torch.Tensor:
    t = _CU.get(b)
    if t is None or t.device != dev:
        t = _CU[b] = torch.arange(b + 1, dtype=torch.int32, device=dev)
    return t


def _geo_note(ln: str, k: torch.Tensor) -> None:
    """profiling 期:记层几何 + 占等量显存(计入 vLLM 的峰值测量,防止 paged
    池把我们要用的量也分掉)。"""
    if ln in _GEO:
        return
    hkv, d = k.shape[1], k.shape[2]
    _GEO[ln] = (hkv, d, k.dtype, k.device)
    n = (CFG.maxseq + 1) * CFG.cap * hkv * d
    _RESERVE.append(torch.empty(2 * n, dtype=k.dtype, device=k.device))


def _build_mega() -> None:
    """initialize_kv_cache 后、graph 捕获前调用:释放占位,建大张量与视图。"""
    global _MEGA, _LOFF
    if _MEGA is not None or not _GEO:
        return
    _RESERVE.clear()
    names = list(_GEO)                                 # 触达序 = 层序
    hkv, d, dt, dev = _GEO[names[0]]
    nl = len(names)
    s1 = CFG.maxseq + 1
    K = torch.empty(nl, s1, CFG.cap, hkv, d, dtype=dt, device=dev)
    V = torch.empty(nl, s1, CFG.cap, hkv, d, dtype=dt, device=dev)
    _MEGA = (K, V)
    _LOFF = torch.arange(nl, device=dev, dtype=torch.int64) * (s1 * CFG.cap)
    for li, ln in enumerate(names):
        _VIEWS[ln] = (K[li], V[li])
    print(f"[pte.serve] 紧凑池:{nl} 层 × {s1} 页 × {CFG.cap} 槽,"
          f"{(K.numel() + V.numel()) * K.element_size() / 1e9:.2f}GB", flush=True)


def _pool_get(layer_name: str, k=None):
    v = _VIEWS.get(layer_name)
    if v is None:
        raise RuntimeError(f"PTE 紧凑池未建或层未知:{layer_name}")
    return v


def _apply_relocs(steps) -> None:
    """整步的槽位搬移(swap-remove),跨全层一次批量执行(图外,prep 期)。
    两轮保持链式次序;每轮 = 层广播展平索引 + gather/scatter。"""
    r = ([], []), ([], [])
    for st in steps:
        if st.d_row < 0 or not st.d_relocs:
            continue
        base = st.book.page * CFG.cap
        for i, (s, d) in enumerate(st.d_relocs[:2]):
            r[i][0].append(base + s)
            r[i][1].append(base + d)
    if not r[0][0]:
        return
    K, V = _MEGA
    h, d = K.shape[-2], K.shape[-1]
    Kf = K.view(-1, h, d)
    Vf = V.view(-1, h, d)
    dev = K.device
    for ss, dd in r:
        if not ss:
            continue
        si = (torch.tensor(ss, dtype=torch.int64, device=dev)[None, :]
              + _LOFF[:, None]).view(-1)
        di = (torch.tensor(dd, dtype=torch.int64, device=dev)[None, :]
              + _LOFF[:, None]).view(-1)
        Kf.index_copy_(0, di, Kf.index_select(0, si))
        Vf.index_copy_(0, di, Vf.index_select(0, si))


class _Static:
    """FULL CUDA graph 的静态索引缓冲:捕获的图只认地址,逐步变化全走这里的
    内容更新(prep 每步 5 次小 H2D)。默认值指向 scratch 页 ⟹ 捕获期与
    padding 行安全空转。"""

    BMAX = 512                                       # 覆盖 vLLM 最大捕获桶

    def __init__(self, dev):
        B = self.BMAX
        self.scr_page = CFG.maxseq
        self.scr_flat = CFG.maxseq * CFG.cap
        pin = dict(pin_memory=True) if torch.cuda.is_available() else {}
        self.h_seq = torch.ones(B, dtype=torch.int32, **pin)
        self.h_bt = torch.full((B, 1), self.scr_page, dtype=torch.int32, **pin)
        self.h_wf = torch.full((B,), self.scr_flat, dtype=torch.int64, **pin)
        self.d_seq = self.h_seq.to(dev)
        self.d_bt = self.h_bt.to(dev)
        self.d_wf = self.h_wf.to(dev)
        self.d_cu = torch.arange(B + 1, dtype=torch.int32, device=dev)
        self.hi = 0

    def fill(self, steps) -> None:
        n = len(steps)
        for i, st in enumerate(steps):
            bk = st.book
            self.h_seq[i] = st.d_nlive
            self.h_bt[i, 0] = bk.page
            self.h_wf[i] = bk.page * bk.cfg.cap + st.d_wslot
        if self.hi > n:              # 清残留真实值,防 padding 行写坏活页
            self.h_seq[n:self.hi] = 1
            self.h_bt[n:self.hi] = self.scr_page
            self.h_wf[n:self.hi] = self.scr_flat
        self.hi = n
        self.d_seq.copy_(self.h_seq, non_blocking=True)
        self.d_bt.copy_(self.h_bt, non_blocking=True)
        self.d_wf.copy_(self.h_wf, non_blocking=True)


_SB: "_Static | None" = None


def _ensure_sb(dev) -> None:
    global _SB
    if _SB is None:
        _SB = _Static(dev)


# ─────────────────────────── 簿记 ───────────────────────────
class Book:
    """单请求的槽表簿记,紧凑槽恒为连续区间 [0..nlive),持有池中一页。

    admit(pos, tok) 之后页内位置集合恰为 S(pos):前缀内各类型最近位置 ∪ 最近 W 个位置 ∪ {pos}。
    被替代的旧位置若已出窗,本步查询仍读取它(它是前缀里的最近位置),下一步移除;
    若仍在窗内则留到出窗时移除。起始 sink 个位置(对照项)永不移除。"""

    def __init__(self, cfg: Cfg, prompt_len: int):
        self.cfg = cfg
        self.plen = prompt_len
        self.tok: list[int] = []
        self.latest: dict[int, int] = {}               # 类型 → 最近位置
        self.pending: dict[int, int] = {}              # 出窗即移除的位置
        self.carry: list[int] = []                     # 下一步移除的位置
        self.sink_pos = set(range(cfg.sink))
        self.alive: dict[int, int] = {}                # pos → 槽
        self.slot_pos: list[int] = []                  # 槽 → pos(len = nlive)
        self.reloc: list[tuple[int, int]] = []         # 本步 (src槽, dst槽),有序
        if not _PAGES and not REG:                     # 首个请求:初始化页栈
            _PAGES.extend(range(cfg.maxseq - 1, -1, -1))
        if not _PAGES:
            raise RuntimeError(f"PTE_MAXSEQ={cfg.maxseq} 页用尽,调大 PTE_MAXSEQ")
        self.page = _PAGES.pop()

    def release(self) -> None:
        _PAGES.append(self.page)

    @property
    def nlive(self) -> int:
        return len(self.slot_pos)

    def begin_step(self) -> None:
        self.reloc = []

    def _evict(self, pos: int) -> None:
        s = self.alive.pop(pos, None)
        if s is None:
            return
        t = len(self.slot_pos) - 1
        if s != t:                                     # 末槽搬进空位,保持连续
            moved = self.slot_pos[t]
            self.slot_pos[s] = moved
            self.alive[moved] = s
            self.reloc.append((t, s))
        self.slot_pos.pop()

    def admit(self, pos: int, tok: int) -> None:
        assert pos == len(self.tok), f"回放错位 pos={pos} len={len(self.tok)}"
        if len(self.slot_pos) >= self.cfg.cap:
            raise RuntimeError(f"PTE_CAP={self.cfg.cap} 不够(存活位置超上限),调大 PTE_CAP")
        for c in self.carry:                           # 上一步查询已读到,本步移除
            self._evict(c)
        self.carry = []
        self.tok.append(tok)
        self.slot_pos.append(pos)
        self.alive[pos] = len(self.slot_pos) - 1
        old = self.latest.get(tok)
        self.latest[tok] = pos
        W = self.cfg.W
        if old is not None and old not in self.sink_pos:
            if old <= pos - W - 1:                     # 已出窗:本步仍读(前缀最近位置),下一步移除
                self.carry.append(old)
            else:
                self.pending[old] = old                # 窗内:出窗时移除
        expire = pos - W - 1                           # 距离 > W 且非最近位置:本步起不可读
        if expire in self.pending:
            self._evict(self.pending.pop(expire))


@dataclass
class Step:
    """一个请求本步的工作。d_row≥0 = 单 token(decode 或 prefill 尾)。"""
    book: Book
    d_row: int = -1
    d_wslot: int = -1
    d_relocs: tuple = ()
    d_dec: bool = False
    d_nlive: int = 0
    # prefill 块批量路径
    p_rel: tuple | None = None
    p_rows: np.ndarray | None = None
    p_wslots: np.ndarray | None = None
    _t: tuple | None = field(default=None)

    def tensors(self, dev):
        if self._t is None:
            f = lambda a: (torch.from_numpy(a).to(dev) if a is not None and len(a) else None)
            rs = f(self.p_rel[0]) if self.p_rel else None
            rd = f(self.p_rel[1]) if self.p_rel else None
            self._t = (rs, rd, f(self.p_rows), f(self.p_wslots))
        return self._t


class DecBatch:
    """本步全部单 token 行的批式工作表(CPU 组装,首层触达时上卡)。
    展平索引把 (页, 槽) 折进 [S*CAP):flat = page*CAP + slot。"""

    def __init__(self):
        self.rows: list[int] = []          # 批内行号
        self.wflat: list[int] = []         # 写入展平槽
        self.rel1: list[tuple[int, int]] = []   # 第一轮搬移 (src_flat, dst_flat)
        self.rel2: list[tuple[int, int]] = []   # 第二轮(链式次序)
        self.dec_rows: list[int] = []      # 需要注意力覆写的行
        self.pages: list[int] = []
        self.nlives: list[int] = []
        self._t = None

    def add(self, st: Step) -> None:
        bk = st.book
        base = bk.page * bk.cfg.cap
        self.rows.append(st.d_row)
        self.wflat.append(base + st.d_wslot)
        for i, (s, d) in enumerate(st.d_relocs):
            (self.rel1 if i == 0 else self.rel2).append((base + s, base + d))
        if st.d_dec:
            self.dec_rows.append(st.d_row)
            self.pages.append(bk.page)
            self.nlives.append(st.d_nlive)

    def tensors(self, dev):
        if self._t is None:
            i32 = lambda a: torch.tensor(a, dtype=torch.int32, device=dev)
            i64 = lambda a: torch.tensor(a, dtype=torch.int64, device=dev)
            r1 = (i64([p[0] for p in self.rel1]), i64([p[1] for p in self.rel1])) \
                if self.rel1 else None
            r2 = (i64([p[0] for p in self.rel2]), i64([p[1] for p in self.rel2])) \
                if self.rel2 else None
            self._t = (
                i64(self.rows), i64(self.wflat), r1, r2,
                i64(self.dec_rows) if self.dec_rows else None,
                i32(self.pages).view(-1, 1) if self.dec_rows else None,
                i32(self.nlives) if self.dec_rows else None,
            )
        return self._t


def _process_req(bk: Book, n: int, p0: int, r0: int, toks: list[int]) -> Step:
    bk.begin_step()
    pre = dict(bk.alive) if n > 1 else None
    for j, t in enumerate(toks):
        bk.admit(p0 + j, int(t))
    if n == 1:
        return Step(book=bk, d_row=r0, d_wslot=bk.alive[p0],
                    d_relocs=tuple(bk.reloc), d_dec=p0 >= bk.plen,
                    d_nlive=bk.nlive)
    src, dst = [], []
    for pos, old in pre.items():
        new = bk.alive.get(pos)
        if new is not None and new != old:
            src.append(old)
            dst.append(new)
    rows, wsl = [], []
    for j in range(n):
        s = bk.alive.get(p0 + j)
        if s is not None:
            rows.append(r0 + j)
            wsl.append(s)
    return Step(book=bk,
                p_rel=(np.asarray(src, np.int64), np.asarray(dst, np.int64)),
                p_rows=np.asarray(rows, np.int64),
                p_wslots=np.asarray(wsl, np.int64))


def _finish_prepare() -> None:
    global _BATCH, _SKIP
    _BATCH = None
    _SKIP = False
    if not _CUR:
        return
    steps = list(_CUR.values())                    # 插入序 = 批内行序
    if (_SB is not None and _FA is not None and _MEGA is not None
            and all(st.d_row >= 0 for st in steps)):
        _apply_relocs(steps)                       # 搬移图外批量做,图内清零
        _SB.fill(steps)                            # 静态路径接管本步(全单 token)
        return
    db = DecBatch()
    all_dec = True
    for st in steps:
        if st.d_row >= 0:
            db.add(st)
            all_dec &= st.d_dec
        else:
            all_dec = False
    if db.rows:
        _BATCH = db
    _SKIP = all_dec


def _finish_step(rid, st: Step, n, p0, bk) -> None:
    _CUR[rid] = st
    _STAT["prep"] += 1
    _STAT["decode_rows"] += st.d_dec
    if _DBG and _STAT["prep"] <= 4:
        print(f"[pte.dbg] req={rid} n={n} p0={p0} plen={bk.plen} dec={st.d_dec} "
              f"nlive={bk.nlive} page={bk.page}", flush=True)


# ─────────────────────────── 注入 ───────────────────────────
def _gc(real: list[str]) -> None:
    for rid in [r for r in REG if r not in set(real)]:
        REG.pop(rid).release()                         # 请求结束/warmup 即回收页


def _on_prepare(ib) -> None:
    """新版 runner:拿 prepare_inputs 返回的 InputBatch。"""
    _CUR.clear()
    if not CFG.on:
        return
    real = [rid for rid in ib.req_ids[: ib.num_reqs] if not rid.startswith("_")]
    _gc(real)
    if not real:
        _finish_prepare()
        return
    qsl = ib.query_start_loc_np
    ncomp = ib.num_computed_tokens_np
    plen = ib.prefill_len_np
    ids_cpu = None
    for i, rid in enumerate(ib.req_ids[: ib.num_reqs]):
        if rid.startswith("_"):
            continue
        n = int(ib.num_scheduled_tokens[i])
        p0 = int(ncomp[i])
        r0 = int(qsl[i])
        bk = REG.get(rid)
        if bk is None:
            bk = REG[rid] = Book(CFG, int(plen[i]))
        if p0 != len(bk.tok):
            raise RuntimeError(
                f"PTE 簿记错位:req={rid} p0={p0} 已回放={len(bk.tok)}"
                "(prefix caching 或抢占?两者都必须关)")
        if n == 1 and ib.num_reqs == 1:
            toks = [int(ib.input_ids[r0].item())]      # 单请求:标量同步
        else:
            if ids_cpu is None:                        # 多请求:整批一次 D2H
                ids_cpu = ib.input_ids[: ib.num_tokens].tolist()
            toks = ids_cpu[r0:r0 + n]
        _finish_step(rid, _process_req(bk, n, p0, r0, toks), n, p0, bk)
    _finish_prepare()


def _on_prepare_legacy(runner, num_scheduled_tokens: np.ndarray) -> None:
    """旧版 runner:字段读 runner 自身,token id 走 CPU 镜像(零同步)。"""
    _CUR.clear()
    if not CFG.on:
        return
    ib = runner.input_batch
    nr = ib.num_reqs
    req_ids = [r for r in ib.req_ids[:nr]]
    real = [r for r in req_ids if not r.startswith("_")]
    _gc(real)
    if not real:
        _finish_prepare()
        return
    starts = np.concatenate([[0], np.cumsum(num_scheduled_tokens[:nr])]).astype(np.int64)
    ncomp = ib.num_computed_tokens_cpu[:nr]
    for i, rid in enumerate(req_ids):
        if rid.startswith("_"):
            continue
        n = int(num_scheduled_tokens[i])
        p0 = int(ncomp[i])
        r0 = int(starts[i])
        bk = REG.get(rid)
        if bk is None:
            req = runner.requests[rid]
            plen = (len(req.prompt_token_ids) if getattr(req, "prompt_token_ids", None)
                    is not None else int(req.num_prompt_tokens))
            bk = REG[rid] = Book(CFG, plen)
        if p0 != len(bk.tok):
            raise RuntimeError(
                f"PTE 簿记错位:req={rid} p0={p0} 已回放={len(bk.tok)}"
                "(prefix caching 或抢占?两者都必须关)")
        toks = ib.token_ids_cpu[i, p0:p0 + n].tolist()
        for j, t in enumerate(toks):
            if t < 0:
                toks[j] = int(runner.input_ids.gpu[r0 + j].item())
        _finish_step(rid, _process_req(bk, n, p0, r0, toks), n, p0, bk)
    _finish_prepare()


def _static_path(impl, ln: str, query, key, value, output) -> None:
    """全单 token 批的静态形状路径:一次写入 + 一次 FA(out 直写),搬移已在
    图外由 _apply_relocs 批量完成 ⟹ 图内每层只比 stock 多一个写核。
    形状只依赖 B=query.shape[0] 与 CAP,索引内容全在 _SB 缓冲里 ⟹ 可被
    FULL CUDA graph 捕获,回放由 prep 的缓冲更新驱动;捕获期/warmup 的
    默认缓冲指向 scratch 页,安全空转。"""
    sb = _SB
    K, V = _VIEWS[ln]
    S1, CAP, H, D = K.shape
    B = query.shape[0]
    K.view(S1 * CAP, H, D).index_copy_(0, sb.d_wf[:B], key)
    V.view(S1 * CAP, H, D).index_copy_(0, sb.d_wf[:B], value)
    _FA(query, K, V, max_seqlen_q=1, cu_seqlens_q=sb.d_cu[:B + 1],
        max_seqlen_k=CAP, seqused_k=sb.d_seq[:B], block_table=sb.d_bt[:B],
        softmax_scale=impl.scale, causal=False, fa_version=2, out=output)


def _dec_batch(impl, db: DecBatch, ln: str, query, key, value, output) -> None:
    """本步全部单 token 行:两轮批式搬移 + 一次批式写入 + 一次 FA 调用。"""
    K, V = _pool_get(ln, key)
    S, CAP, H, D = K.shape
    Kf = K.view(S * CAP, H, D)
    Vf = V.view(S * CAP, H, D)
    rows_t, wflat_t, r1, r2, dec_rows, bt, seq = db.tensors(key.device)
    for r in (r1, r2):
        if r is not None:
            Kf.index_copy_(0, r[1], Kf.index_select(0, r[0]))
            Vf.index_copy_(0, r[1], Vf.index_select(0, r[0]))
    Kf.index_copy_(0, wflat_t, key.index_select(0, rows_t))
    Vf.index_copy_(0, wflat_t, value.index_select(0, rows_t))
    if dec_rows is None:
        return
    if _FA is not None:
        o = _FA(query.index_select(0, dec_rows), K, V,
                max_seqlen_q=1, cu_seqlens_q=_cu(len(db.dec_rows), key.device),
                max_seqlen_k=max(db.nlives), seqused_k=seq,
                block_table=bt, softmax_scale=impl.scale,
                causal=False, fa_version=2)
        output.index_copy_(0, dec_rows, o)
    else:                                              # SDPA 逐请求兜底
        for i, row in enumerate(db.dec_rows):
            n = db.nlives[i]
            page = db.pages[i]
            ks = K[page, :n].permute(1, 0, 2).unsqueeze(0)
            vs = V[page, :n].permute(1, 0, 2).unsqueeze(0)
            qr = query[row].unsqueeze(0).unsqueeze(2)
            o = F.scaled_dot_product_attention(qr, ks, vs, scale=impl.scale,
                                               enable_gqa=True)
            output[row] = o[0, :, 0, :]
    _STAT["override"] += len(db.dec_rows)


def _patch_scheduler() -> None:
    """调度器侧(EngineCore 进程):engaged 请求一进 decode 就释放全部 paged 块
    (换 null_block,回池),此后新 token 一律挂 null —— 稳态 paged 占用≈0。
    时序安全:释放发生在「首个 decode 步的 allocate」时,此刻 prefill 的全因果
    注意力已算完;prefill 期间块全程活着,hybrid 配方不变。worker 侧安全性:
    decode 不读 paged(_SKIP 跳 stock FA),写落 null 块无害(SWA 同款先例)。"""
    try:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    except ImportError:
        return

    orig_rm = FullAttentionManager.remove_skipped_blocks

    def rm(self, request_id, processed_computed_tokens, num_prompt_tokens=None,
           **kw):
        if (CFG.on and num_prompt_tokens is not None
                and processed_computed_tokens >= num_prompt_tokens):
            frozen = getattr(self, "_pse_frozen", None)
            if frozen is None:
                frozen = set()
                self._pse_frozen = frozen
            if request_id not in frozen:
                frozen.add(request_id)
                blocks = self.req_to_blocks.get(request_id)
                if blocks:
                    self._remove_blocks_in_range(request_id, 0, len(blocks))
            return
        return orig_rm(self, request_id, processed_computed_tokens,
                       num_prompt_tokens=num_prompt_tokens, **kw)

    FullAttentionManager.remove_skipped_blocks = rm

    orig_alloc = FullAttentionManager.allocate_new_blocks

    def alloc(self, request_id, num_tokens, *a, **kw):
        frozen = getattr(self, "_pse_frozen", None)
        if frozen and request_id in frozen:
            req_blocks = self.req_to_blocks[request_id]
            need = -(-num_tokens // self.block_size) - len(req_blocks)
            if need > 0:
                req_blocks.extend([self._null_block] * need)
                if self._record_new_block_ids:
                    self.new_block_ids.extend([self._null_block.block_id] * need)
            return []
        return orig_alloc(self, request_id, num_tokens, *a, **kw)

    FullAttentionManager.allocate_new_blocks = alloc

    orig_need = FullAttentionManager.get_num_blocks_to_allocate

    def need(self, request_id, *a, **kw):
        frozen = getattr(self, "_pse_frozen", None)
        if frozen and request_id in frozen:
            return 0
        return orig_need(self, request_id, *a, **kw)

    FullAttentionManager.get_num_blocks_to_allocate = need

    orig_free = FullAttentionManager.free

    def free(self, request_id):
        frozen = getattr(self, "_pse_frozen", None)
        if frozen is not None:
            frozen.discard(request_id)
        return orig_free(self, request_id)

    FullAttentionManager.free = free


def patch() -> None:
    """装钩子。幂等;engaged 与否由 PSE_VLLM_MODE 决定,off 时零开销直通。"""
    global _PATCHED
    if _PATCHED:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("PTE 的 vLLM 接入依赖 vllm_flash_attn(CUDA);Intel XPU 暂不支持。"
                           "XPU 上请直接用 pte.decode.Decoder 或 pte.serve.arena。")
    _PATCHED = True

    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    # ── 新版 runner(vllm/v1/worker/gpu/model_runner.py) ──
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as _NR

        orig_prep = _NR.prepare_inputs

        def prep(self, scheduler_output, batch_desc, *a, **kw):
            ib = orig_prep(self, scheduler_output, batch_desc, *a, **kw)
            _on_prepare(ib)
            return ib

        _NR.prepare_inputs = prep
    except (ImportError, AttributeError):
        pass

    # ── 旧版 runner(vllm/v1/worker/gpu_model_runner.py,MoE/TP 等形态用) ──
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as _LR

        orig_lprep = _LR._prepare_inputs

        def lprep(self, scheduler_output, num_scheduled_tokens, *a, **kw):
            ret = orig_lprep(self, scheduler_output, num_scheduled_tokens, *a, **kw)
            _on_prepare_legacy(self, num_scheduled_tokens)
            return ret

        _LR._prepare_inputs = lprep
    except (ImportError, AttributeError):
        pass

    orig_fwd = FlashAttentionImpl.forward

    def fwd(self, layer, query, key, value, kv_cache, attn_metadata, output,
            **kw):
        if attn_metadata is None:        # profiling:记层几何+占位+静态缓冲
            if CFG.on and key is not None:            # (池在 initialize_kv_cache
                _geo_note(layer.layer_name, key)      #  后统一建,先于 graph 捕获)
                _ensure_sb(key.device)
            return orig_fwd(self, layer, query, key, value, kv_cache,
                            attn_metadata, output, **kw)
        if (CFG.on and _SB is not None and _FA is not None and key is not None
                and _MEGA is not None
                and getattr(attn_metadata, "max_query_len", 0) == 1):
            # 全单 token 批:捕获/回放/eager 三态同走静态路径,不碰 stock
            _static_path(self, layer.layer_name, query, key, value, output)
            return output
        if not _CUR or key is None:
            return orig_fwd(self, layer, query, key, value, kv_cache,
                            attn_metadata, output, **kw)
        if not _SKIP:                    # 含 prefill 的批仍走 stock(hybrid 配方)
            orig_fwd(self, layer, query, key, value, kv_cache, attn_metadata,
                     output, **kw)
        ln = layer.layer_name
        if _BATCH is not None:
            _dec_batch(self, _BATCH, ln, query, key, value, output)
        for st in _CUR.values():
            if st.d_row < 0:             # prefill 块:批量搬移 + 批量写入
                K, V = _pool_get(ln, key)
                page = st.book.page
                rs, rd, rows_t, wsl_t = st.tensors(key.device)
                if rs is not None:
                    K[page].index_copy_(0, rd, K[page].index_select(0, rs))
                    V[page].index_copy_(0, rd, V[page].index_select(0, rs))
                if rows_t is not None:
                    K[page].index_copy_(0, wsl_t, key.index_select(0, rows_t))
                    V[page].index_copy_(0, wsl_t, value.index_select(0, rows_t))
        return output

    FlashAttentionImpl.forward = fwd

    # decode 期的 paged 写全落 null 块(纯浪费):uniform-decode 语境下跳掉。
    # 判定用 forward context 的 metadata(捕获期同样成立 ⟹ 图里根本没这个核);
    # prefill(max_query_len>1)照写,hybrid 配方不受影响。
    orig_kvu = FlashAttentionImpl.do_kv_cache_update

    def kvu(self, layer, key, value, kv_cache, slot_mapping):
        if CFG.on:
            try:
                from vllm.forward_context import get_forward_context
                md = get_forward_context().attn_metadata
                if isinstance(md, dict):
                    md = md.get(layer.layer_name)
                if md is not None and getattr(md, "max_query_len", 0) == 1:
                    return
            except Exception:
                pass
        return orig_kvu(self, layer, key, value, kv_cache, slot_mapping)

    FlashAttentionImpl.do_kv_cache_update = kvu

    # profiling(几何+占位)与 graph 捕获之间的建池点:两代 runner 的
    # initialize_kv_cache 之后。
    def _hook_init_kv(cls):
        orig_init = cls.initialize_kv_cache

        def init_kv(self, *a, **kw):
            ret = orig_init(self, *a, **kw)
            if CFG.on:
                _build_mega()
            return ret

        cls.initialize_kv_cache = init_kv

    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as _NR2
        _hook_init_kv(_NR2)
    except (ImportError, AttributeError):
        pass
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as _LR2
        _hook_init_kv(_LR2)
    except (ImportError, AttributeError):
        pass

    _patch_scheduler()
    print(f"[pte.serve] vLLM 已注入:mode={'kv' if CFG.on else 'off'} "
          f"topk={CFG.topk} W={CFG.W} sink={CFG.sink} cap={CFG.cap} "
          f"maxseq={CFG.maxseq} fa={'y' if _FA is not None else 'n'}", flush=True)


def register() -> None:
    """vllm.general_plugins 入口(TP 多进程时随 fork/加载链到达每个 worker)。
    只在显式开启时注入,平时对宿主 vLLM 零影响。"""
    if _DBG:
        try:
            with open("/tmp/pte_probe.txt", "a") as f:
                f.write(f"register pid={os.getpid()} on={CFG.on}\n")
        except OSError:
            pass
    if CFG.on:
        patch()
