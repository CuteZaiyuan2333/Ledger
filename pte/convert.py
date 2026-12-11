"""权重转换:Qwen3(HF safetensors)与旧原生检查点 → PTE 检查点。

HF 侧只依赖 config.json 与 .safetensors 的文件格式,不依赖 transformers。
映射是恒等重写:
    K/V 的输入归一化增益折进权重列(W' = W ∘ g_i),使 K/V 的输入变为不带增益的归一化;
    GQA 原样保留;输出头是否共享以 config.json 为准并与权重逐位交叉验证。
RoPE 无需置换:两边都是半分旋转、inv = base^(-2i/hd)。

用法:python -m pte.convert --hf /path/qwen3 --out model.pt [--window 512] [--check 4 --L 2048 --tokens ids.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import mmap
import os
import re
import struct

import torch
import torch.nn.functional as F

from .model import PTEConfig, PTEModel, fuse_state_dict, legacy_key, save_checkpoint

__all__ = ["SafeTensorDir", "hf_to_pte", "legacy_native", "ref_logits"]

# ------------------------------------------------------------------------------------- safetensors
_DT = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
       "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}


class _Shard:
    def __init__(self, path):
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_COPY)
        (n,) = struct.unpack("<Q", self._mm[:8])
        self.header = json.loads(self._mm[8:8 + n].decode("utf-8"))
        self._base = 8 + n
        self.header.pop("__metadata__", None)

    def get(self, name):
        e = self.header[name]
        dt = _DT[e["dtype"]]
        a, _ = e["data_offsets"]
        shape = list(e["shape"])
        n = 1
        for s in shape:
            n *= s
        if n == 0:
            return torch.empty(shape, dtype=dt)
        return torch.frombuffer(self._mm, dtype=dt, count=n, offset=self._base + a).view(shape).clone()

    def close(self):
        self._mm.close(); self._f.close()


class SafeTensorDir:
    """HF 权重目录(单文件或分片)的惰性读取:取张量时才读盘。"""

    def __init__(self, path: str):
        self.path = path
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            self.config = json.load(f)
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise FileNotFoundError("%s 下没有 .safetensors" % path)
        self._shards = [_Shard(p) for p in files]
        self._where = {}
        for sh in self._shards:
            for k in sh.header:
                if k in self._where:
                    raise ValueError("张量 %s 在多个分片里重复" % k)
                self._where[k] = sh

    def keys(self):
        return self._where.keys()

    def __getitem__(self, k):
        return self._where[k].get(k)

    def close(self):
        for sh in self._shards:
            sh.close()


# ------------------------------------------------------------------------------------- HF → PTE
_HF_PAT = [(re.compile(p), r) for p, r in [
    (r"^(?:model\.)?embed_tokens\.weight$", "embed.weight"),
    (r"^(?:model\.)?norm\.weight$", "final_norm.weight"),
    (r"^lm_head\.weight$", "lm_head.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.input_layernorm\.weight$", "layers.{i}.attn_norm.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.post_attention_layernorm\.weight$", "layers.{i}.ffn_norm.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.self_attn\.q_proj\.weight$", "layers.{i}.q_proj.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.self_attn\.k_proj\.weight$", "layers.{i}.k_proj.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.self_attn\.v_proj\.weight$", "layers.{i}.v_proj.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.self_attn\.o_proj\.weight$", "layers.{i}.o_proj.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.self_attn\.q_norm\.weight$", "layers.{i}.q_norm.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.self_attn\.k_norm\.weight$", "layers.{i}.k_norm.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.mlp\.gate_proj\.weight$", "layers.{i}.ffn.gate.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.mlp\.up_proj\.weight$", "layers.{i}.ffn.up.weight"),
    (r"^(?:model\.)?layers\.(\d+)\.mlp\.down_proj\.weight$", "layers.{i}.ffn.down.weight"),
]]
_HF_IGNORE = re.compile(r"(rotary_emb\.inv_freq|\.(attn|masked)_bias|position_ids)$")


def _scan(st: SafeTensorDir) -> dict:
    """HF 张量名 → PTE 参数名;认不出的键报错。"""
    out = {}
    unknown = []
    for k in st.keys():
        if _HF_IGNORE.search(k):
            continue
        for pat, tpl in _HF_PAT:
            m = pat.match(k)
            if m:
                out[tpl.format(i=m.group(1)) if m.groups() else tpl] = k
                break
        else:
            unknown.append(k)
    if unknown:
        raise ValueError("HF 权重里有 %d 个未识别的键,例 %s" % (len(unknown), unknown[:5]))
    return out


def _tie(st: SafeTensorDir, names: dict) -> bool:
    declared = st.config.get("tie_word_embeddings")
    has = "lm_head.weight" in names
    if declared is None:
        return not has
    if declared and has and not torch.equal(st[names["lm_head.weight"]].float(), st[names["embed.weight"]].float()):
        raise ValueError("config 声明 tie_word_embeddings 但 lm_head 与 embed 不同")
    if not declared and not has:
        raise ValueError("config 声明不共享输出头但权重里没有 lm_head.weight")
    return bool(declared)


def hf_config(st: SafeTensorDir, window: int = 512) -> PTEConfig:
    c = st.config
    names = _scan(st)
    D = int(c["hidden_size"]); Hq = int(c["num_attention_heads"])
    if not c.get("rope_theta"):
        raise ValueError("config.json 缺 rope_theta")
    return PTEConfig(vocab_size=int(c["vocab_size"]), d_model=D, n_layers=int(c["num_hidden_layers"]),
                     n_heads=Hq, n_kv_heads=int(c.get("num_key_value_heads", Hq)),
                     head_dim=int(c.get("head_dim") or D // Hq), d_ff=int(c["intermediate_size"]),
                     rope_base=float(c["rope_theta"]), rms_eps=float(c.get("rms_norm_eps", 1e-6)),
                     qk_norm="layers.0.q_norm.weight" in names, tie_embeddings=_tie(st, names), window=window)


def hf_to_pte(hf_dir: str, window: int = 512) -> tuple[PTEConfig, dict]:
    """HF 权重目录 → (PTEConfig, state_dict)。"""
    st = hf_dir if isinstance(hf_dir, SafeTensorDir) else SafeTensorDir(hf_dir)
    cfg = hf_config(st, window)
    names = _scan(st)
    sd = {}
    for nk, hk in names.items():
        if nk == "lm_head.weight" and cfg.tie_embeddings:
            continue
        sd[nk] = st[hk].to(torch.bfloat16)
    return cfg, fuse_state_dict(sd, cfg.n_layers)                    # attn_norm 增益折进 qkv,gate/up 合成


# ------------------------------------------------------------------------------------- 旧原生检查点 → PTE
def legacy_native(ck: dict) -> tuple[PTEConfig, dict]:
    """旧 EMAModel 检查点({'cfg'|'args', 'model_state_dict'|'state_dict'})→ (PTEConfig, state_dict)。"""
    src = dict(ck["cfg"] if "cfg" in ck else ck["args"])
    sd0 = ck.get("model_state_dict") or ck.get("state_dict")
    for k in ("rope_gate", "gate_ident", "per_layer_kv"):
        if not src.get(k, True):
            raise ValueError("旧检查点 %s=False,不是 PTE 形态" % k)
    if int(src.get("kv_topk", 1)) != 1 or src.get("attn_res", False) or src.get("pos_v", False) or src.get("ngpt", False):
        raise ValueError("旧检查点含 PTE 之外的形态(kv_topk/attn_res/pos_v/ngpt)")
    vocab = int(src.get("vocab_size") or sd0["embed.weight"].shape[0])
    cfg = PTEConfig(vocab_size=vocab, d_model=int(src["d_model"]), n_layers=int(src["n_layers"]),
                    n_heads=int(src["n_heads"]), n_kv_heads=int(src.get("n_kv_heads") or src["n_heads"]),
                    head_dim=int(src["head_dim"]), d_ff=int(src["d_ff"]), rope_base=float(src.get("rope_base", 10000.0)),
                    qk_norm=bool(src.get("qk_norm", False)), tie_embeddings=bool(src.get("tie_embeddings", True)),
                    window=int(src.get("kv_window", 512)), sink=int(src.get("sink", 0)),
                    win_only=bool(src.get("win_only", False)))
    sd = {}
    g_kv = None
    for k, v in sd0.items():
        if k.startswith("rhos"):
            continue
        if k == "ln_kv.weight":
            g_kv = v.float()
            continue
        if ".res_alpha" in k or ".res_beta" in k:
            if not bool((v.float() == 1).all()):
                raise ValueError("旧检查点的残差系数 %s 不为 1,无法表示为标准残差" % k)
            continue
        sd[legacy_key(k)] = v
    # 旧模型 q 用 attn_norm(带增益)、k/v 用共享的 ln_kv(增益 g_kv,缺省 1):各自折进 qkv 的列
    gkv = [g_kv if g_kv is not None else torch.ones(cfg.d_model)] * cfg.n_layers
    return cfg, fuse_state_dict(sd, cfg.n_layers, gkv)


# ------------------------------------------------------------------------------------- 参考前向(对拍真值)
def _rms(x, g, eps):
    d = x.float()
    return (d * torch.rsqrt(d.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * g


@torch.no_grad()
def ref_logits(st: SafeTensorDir, ids, device=None, dtype=torch.bfloat16):
    """Qwen3 同族的独立纯 torch 因果前向,逐层流式取权重;与 PTEModel 不共享代码。"""
    from . import _accel
    device = device or _accel.DEV
    names = _scan(st); c = st.config
    D = int(c["hidden_size"]); Hq = int(c["num_attention_heads"]); Hkv = int(c.get("num_key_value_heads", Hq))
    hd = int(c.get("head_dim") or D // Hq); eps = float(c.get("rms_norm_eps", 1e-6)); T = len(ids)
    g = lambda n: st[names[n]].to(device, dtype)
    E = g("embed.weight")
    h = E[torch.tensor(ids, device=device)]
    hh = hd // 2
    inv = float(c["rope_theta"]) ** (-torch.arange(hh, device=device, dtype=torch.float32) / hh)
    ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    cos, sin = ang.cos().to(dtype)[:, None, :], ang.sin().to(dtype)[:, None, :]

    def rope(x):
        a, b = x[..., :hh], x[..., hh:]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    for i in range(int(c["num_hidden_layers"])):
        p = "layers.%d." % i
        x = _rms(h, g(p + "attn_norm.weight"), eps)
        q = F.linear(x, g(p + "q_proj.weight")).view(T, Hq, hd)
        k = F.linear(x, g(p + "k_proj.weight")).view(T, Hkv, hd)
        v = F.linear(x, g(p + "v_proj.weight")).view(T, Hkv, hd)
        if p + "q_norm.weight" in names:
            q = _rms(q, g(p + "q_norm.weight"), eps); k = _rms(k, g(p + "k_norm.weight"), eps)
        q, k = rope(q), rope(k)
        if Hq != Hkv:
            k = k.repeat_interleave(Hq // Hkv, dim=1); v = v.repeat_interleave(Hq // Hkv, dim=1)
        o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                           is_causal=True)[0].transpose(0, 1).reshape(T, Hq * hd)
        h = h + F.linear(o, g(p + "o_proj.weight"))
        y = _rms(h, g(p + "ffn_norm.weight"), eps)
        h = h + F.linear(F.silu(F.linear(y, g(p + "ffn.gate.weight"))) * F.linear(y, g(p + "ffn.up.weight")), g(p + "ffn.down.weight"))
    h = _rms(h, g("final_norm.weight"), eps)
    return F.linear(h, E if "lm_head.weight" not in names or st.config.get("tie_word_embeddings") else g("lm_head.weight")).float()


# ------------------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--check", type=int, default=2, help="对拍序列条数,0 跳过")
    ap.add_argument("--L", type=int, default=2048)
    ap.add_argument("--tokens", default="", help="json 词元 id 列表;缺省用词表内确定性伪随机序列")
    a = ap.parse_args()
    st = SafeTensorDir(a.hf)
    cfg, sd = hf_to_pte(st, a.window)
    m = PTEModel(cfg, init=False); m.load_state_dict(sd, strict=True)
    print("[转换] %d 个张量  层 %d  D %d  Hq/Hkv %d/%d  hd %d  词表 %d  共享输出头 %s"
          % (len(sd), cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size, cfg.tie_embeddings))
    if a.check:
        from . import _accel
        dev = _accel.DEV
        if a.tokens:
            pool = json.load(open(a.tokens))
            docs = [pool[i * a.L:(i + 1) * a.L] for i in range(a.check)]
        else:
            import random
            rng = random.Random(0)
            docs = [[rng.randrange(10, cfg.vocab_size) for _ in range(a.L)] for _ in range(a.check)]
        cfg.attention = "full"
        m2 = m.to(dev, torch.bfloat16).eval()
        for k, ids in enumerate(docs):
            with torch.no_grad():
                lr = ref_logits(st, ids, dev)
                ln = m2(torch.tensor([ids], device=dev))[0].float()
            cos = F.cosine_similarity(lr, ln, dim=-1)
            agree = (lr.argmax(-1) == ln.argmax(-1)).float().mean().item()
            print("  [%d] cos 均值 %.6f  1%%分位 %.6f  argmax 一致 %.4f" % (k, cos.mean(), cos.quantile(0.01), agree))
            if cos.quantile(0.01) < 0.99 or agree < 0.95:
                raise SystemExit("[对拍失败] 映射有错")
        cfg.attention = "pte"; m = m2.cpu()
    save_checkpoint(m, a.out)
    print("[存盘] %s" % a.out)
    st.close()


if __name__ == "__main__":
    main()
