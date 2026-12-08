"""可见性规则(PTE 中文稿 v3 §2.1,补充材料 A.1)。

位置从 0 起,序列长 L,历史窗口 W。
    n(j)  位置 j 之后同类型词元的首次出现位置,不再出现记为 L
    e(j)  = min(L-1, max(n(j), j+W))      位置 j 最后一次被读取的查询位置(含)
    查询 i 可读取位置 j  ⟺  j ≤ i ≤ e(j)
所有层、所有头使用同一集合;当前位置恒可见。训练核以右开形式 e(j)+1 消费,
解码器由 Frontier 按同一规则增量维护槽表。

对照项(论文实验用,默认关闭)都表示为对 e 的算子:
    sink      前 sink 个位置对所有后续查询可见
    win_only  只保留窗口(去掉类型引用)
    seal      区间 [s0, s1) 内的位置只对自身可见(梯度零对照)
    doc_ids   打包训练:位置只对同一文档内的查询可见
"""
from __future__ import annotations

import torch

__all__ = ["next_occ", "expiry", "nocc_x", "dense_reference", "Frontier"]


def next_occ(ids: torch.Tensor) -> torch.Tensor:
    """n(j):[B, L] long,同类型下一次出现位置,无则 L。"""
    B, L = ids.shape
    out = torch.full((B, L), L, dtype=torch.long, device=ids.device)
    if L < 2:
        return out
    order = torch.argsort(ids, dim=1, stable=True)          # 同类型按位置升序相邻
    tok = torch.gather(ids, 1, order)
    same = tok[:, 1:] == tok[:, :-1]
    src = order[:, :-1]
    dst = torch.where(same, order[:, 1:], torch.full_like(src, L))
    out.scatter_(1, src, dst)
    return out


def expiry(ids: torch.Tensor, W: int, *, sink: int = 0, win_only: bool = False,
           seal: tuple[int, int] | None = None, doc_ids: torch.Tensor | None = None,
           n: torch.Tensor | None = None) -> torch.Tensor:
    """e(j):[B, L] long,含义见模块说明。n 可传入以免重算。"""
    B, L = ids.shape
    dev = ids.device
    j = torch.arange(L, device=dev)[None, :]
    if win_only:
        e = j + W
        e = e.expand(B, L).clone()
    else:
        if n is None:
            n = next_occ(ids)
        e = torch.maximum(n, j + W)
    if sink > 0:
        e[:, :sink] = L
    if seal is not None:
        s0, s1 = seal
        e[:, s0:s1] = j[:, s0:s1]
    if doc_ids is not None:
        # 每个位置所在文档的末位置:文档切换处取自身位置,其余取 L-1,再从右向左取最小
        d = doc_ids[:, :L]
        last = torch.full((B, L), L - 1, dtype=torch.long, device=dev)
        cut = d[:, 1:] != d[:, :-1]
        last[:, :-1] = torch.where(cut, j[:, :-1].expand(B, L - 1), last[:, :-1])
        doc_end = torch.flip(torch.cummin(torch.flip(last, [1]), dim=1).values, [1])
        e = torch.minimum(e, doc_end)
    return e.clamp_(max=L - 1)


def nocc_x(e: torch.Tensor) -> torch.Tensor:
    """核消费的右开上界:查询 i 可读取 j ⟺ j ≤ i < nocc_x(j)。值域 ≤ L。"""
    return e + 1


def dense_reference(ids: torch.Tensor, W: int, *, sink: int = 0, win_only: bool = False,
                    seal: tuple[int, int] | None = None,
                    doc_ids: torch.Tensor | None = None) -> torch.Tensor:
    """按定义逐字写出的可见矩阵 [B, L, L](行 = 查询,列 = 位置),只用于测试与对拍。

    B(t,j) = [j=t] ∨ ([j<t] ∧ ([n(j) ≥ t] ∨ [t-j ≤ W]))。不经 expiry,独立计算。
    """
    B, L = ids.shape
    dev = ids.device
    t = torch.arange(L, device=dev)[:, None]
    j = torch.arange(L, device=dev)[None, :]
    n = next_occ(ids)                                        # [B, L]
    hist = (j < t)
    by_type = n[:, None, :] >= t[None]                       # [B, L, L]
    by_win = (t - j) <= W
    vis = hist & (by_win if win_only else (by_type | by_win))
    if sink > 0:
        vis = vis | (hist & (j < sink))
    if seal is not None:
        s0, s1 = seal
        vis = vis & ~(hist & (j >= s0) & (j < s1))
    if doc_ids is not None:
        d = doc_ids[:, :L]
        vis = vis & (d[:, :, None] == d[:, None, :])
    return vis | (t == j)


class Frontier:
    """解码槽表簿记:每个存活的历史位置占一个槽,槽内 KV 由解码器持有。

    第 t 步读取的槽 = {已分配 ∧ (pos ≥ t-W ∨ 该位置是其类型在前缀中的最近位置)},
    另加当前位置(本步尚未入槽)。读取结束后调用 write(t, toks):当前位置入槽
    (复用已释放的槽),同类型旧位置不再是最近位置;位置 c 在 e(c) ≤ t 时释放,
    即既已出窗又不是最近位置。释放只需检查两个候选:刚出窗的 t-W 与刚被替代的旧位置。

    主机端只依赖词元序列,设备端 pos/latest 两个张量由索引写入维护,不做设备到主机的同步。
    """

    def __init__(self, B: int, cap: int, W: int, device, dummy: bool = False):
        """dummy=True 时多一列哑槽(下标 cap):永不可见,供固定形状的索引写入(CUDA graph)指向。"""
        self.B, self.cap, self.W, self.device = B, cap, W, device
        self.ncol = cap + int(dummy)
        self.dummy = cap if dummy else None
        self.pos = torch.full((B, self.ncol), -1, dtype=torch.long, device=device)   # 槽内位置,-1 空闲
        self.latest = torch.zeros((B, self.ncol), dtype=torch.bool, device=device)   # 是否为其类型最近位置
        self._slot_of_type = [dict() for _ in range(B)]                        # 类型 → 槽
        self._pos_of_slot = [dict() for _ in range(B)]                         # 槽 → 位置
        self._slot_of_pos = [dict() for _ in range(B)]                         # 位置 → 槽(仅存活)
        self._free = [list(range(cap - 1, -1, -1)) for _ in range(B)]          # 空闲槽栈,小号先出
        self._latest_pos = [set() for _ in range(B)]                           # 最近位置集合
        self._pending = None

    # ---- 查询 ----
    def visible(self, t: torch.Tensor) -> torch.Tensor:
        """[B, cap] bool:第 t 步(逐行 t:[B] long)读取的槽。"""
        return (self.pos >= 0) & ((self.pos >= (t[:, None] - self.W)) | self.latest)

    def alive_positions(self, b: int) -> list[int]:
        return sorted(self._pos_of_slot[b].values())

    # ---- 更新 ----
    def _alloc(self, b: int, pos: int, tok: int) -> int:
        assert self._free[b], "槽表已满:cap=%d" % self.cap
        s = self._free[b].pop()
        self._pos_of_slot[b][s] = pos
        self._slot_of_pos[b][pos] = s
        self._slot_of_type[b][tok] = s
        self._latest_pos[b].add(pos)
        return s

    def _release(self, b: int, pos: int) -> None:
        s = self._slot_of_pos[b].pop(pos)
        del self._pos_of_slot[b][s]
        self._free[b].append(s)

    def reset_row(self, b: int) -> None:
        """清空行 b 的全部簿记(续批:该行换新提示前调用)。"""
        self._slot_of_type[b] = {}; self._pos_of_slot[b] = {}; self._slot_of_pos[b] = {}
        self._free[b] = list(range(self.cap - 1, -1, -1)); self._latest_pos[b] = set()
        self.pos[b, :self.cap] = -1; self.latest[b, :self.cap] = False

    def copy_row(self, src: int, dst: int) -> None:
        """把行 src 的簿记整份复制到(空的)行 dst(组采样:同一提示复制 rep 份)。"""
        self._slot_of_type[dst] = dict(self._slot_of_type[src]); self._pos_of_slot[dst] = dict(self._pos_of_slot[src])
        self._slot_of_pos[dst] = dict(self._slot_of_pos[src]); self._free[dst] = list(self._free[src])
        self._latest_pos[dst] = set(self._latest_pos[src])
        self.pos[dst].copy_(self.pos[src]); self.latest[dst].copy_(self.latest[src])

    def seed(self, rows: list[list[int]], which: list[int] | None = None) -> list[list[tuple[int, int]]]:
        """用各行前缀(位置 0..Lp-1 的词元)初始化槽表,返回逐行 [(槽, 位置)] 供装填 KV;
        which 给出这些前缀对应的行号(缺省为 0..len(rows)-1),被播种的行须为空。

        存活位置 = 各类型最近位置 ∪ 最后 W 个位置,即 C(Lp-1)。"""
        out = []
        which = list(range(len(rows))) if which is None else list(which)
        for b, ids in zip(which, rows):
            assert not self._pos_of_slot[b], "行 %d 非空,播种前先 reset_row" % b
            Lp = len(ids)
            latest = {}
            for p, tok in enumerate(ids):
                latest[tok] = p
            alive = set(latest.values()) | set(range(max(0, Lp - self.W), Lp))
            self._latest_pos[b] = set(latest.values())
            pairs = []
            for p in sorted(alive):
                s = self._free[b].pop()
                self._pos_of_slot[b][s] = p
                self._slot_of_pos[b][p] = s
                pairs.append((s, p))
            self._slot_of_type[b] = {tok: self._slot_of_pos[b][p] for tok, p in latest.items()}
            out.append(pairs)
            if pairs:
                ss = torch.tensor([s for s, _ in pairs], device=self.device)
                ps = torch.tensor([p for _, p in pairs], device=self.device)
                self.pos[b, ss] = ps
                self.latest[b, ss] = torch.tensor([p in self._latest_pos[b] for _, p in pairs],
                                                  device=self.device)
        return out

    def _begin_host(self, t, toks):
        assert self._pending is None, "上一步尚未 end()"
        new_slot, old_slot = [], []
        for b, (tb, tok) in enumerate(zip(t, toks)):
            old = self._slot_of_type[b].get(tok)
            new_slot.append(self._alloc(b, tb, tok))
            old_slot.append(-1 if old is None else old)
        self._pending = (list(t), new_slot, old_slot)
        return new_slot, old_slot

    def _end_host(self):
        t, new_slot, old_slot = self._pending
        self._pending = None
        dead = []
        for b, tb in enumerate(t):
            old = old_slot[b]
            old_pos = self._pos_of_slot[b][old] if old >= 0 else None
            if old >= 0:
                self._latest_pos[b].discard(old_pos)
            d = []
            for c in {tb - self.W, old_pos} - {None}:
                if c in self._slot_of_pos[b] and c not in self._latest_pos[b] and c <= tb - self.W:
                    d.append(self._slot_of_pos[b][c])
                    self._release(b, c)
            dead.append(d)
        return old_slot, dead

    def plan(self, t: list[int], toks: list[int]):
        """整步的主机端簿记,不写设备张量:返回 (new_slot[B], old_slot[B](-1 无), dead[B](各 ≤2 个槽号))。
        设备侧须按同一顺序更新:先 new(pos=t, latest=True)→ 读取 → 再 old(latest=False)与 dead(pos=-1, latest=False)。"""
        new_slot, _ = self._begin_host(t, toks)
        old_slot, dead = self._end_host()
        return new_slot, old_slot, dead

    def begin(self, t: list[int], toks: list[int]) -> torch.Tensor:
        """第 t 步开始:为当前位置分配槽并写入 pos/latest,返回槽号 [B] long。

        此时同类型旧位置仍标记为最近位置,故 visible(t) 同时包含旧位置与当前位置;
        读取结束后调用 end() 完成替代与释放。"""
        new_slot, _ = self._begin_host(t, toks)
        dev = self.device
        rows = torch.arange(self.B, device=dev)
        ns = torch.tensor(new_slot, device=dev)
        self.pos[rows, ns] = torch.tensor(t, device=dev)
        self.latest[rows, ns] = True
        return ns

    def end(self) -> None:
        """第 t 步结束:同类型旧位置不再是最近位置;释放既出窗又非最近的位置。"""
        old_slot, dead = self._end_host()
        dev = self.device
        rb = [b for b, s in enumerate(old_slot) if s >= 0]
        if rb:
            self.latest[torch.tensor(rb, device=dev), torch.tensor([old_slot[b] for b in rb], device=dev)] = False
        fb = [b for b, d in enumerate(dead) for _ in d]
        if fb:
            fbt, fst = torch.tensor(fb, device=dev), torch.tensor([s for d in dead for s in d], device=dev)
            self.pos[fbt, fst] = -1
            self.latest[fbt, fst] = False

    def write(self, t: list[int], toks: list[int]) -> torch.Tensor:
        """第 t 步读取完成后写入当前位置(= begin + end),返回各行分配到的槽 [B] long。"""
        ns = self.begin(t, toks)
        self.end()
        return ns
