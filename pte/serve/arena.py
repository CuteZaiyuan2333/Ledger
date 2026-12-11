"""对话测试台的模型进程:一个进程载入一个模型,经 HTTP 提供逐词流式对话。

    python -m pte.serve.arena --kind pte --adapter A.pt --port 19313 --log_dir /home/lyy2/arena/logs --name pte_qa

kind:
  full    Qwen3-8B 原始权重,PTE 解码器开到窗口 ≥ 提示长 + 生成上限(读取集合 = 全部历史,即全注意力);
  pte     Qwen3-8B + LoRA 合并,窗口 512、sink 0(论文与 1,400 题评测的同一配置);
  stream  Qwen3-8B 原始权重,StreamingLLM:4 个 sink + 最近窗口,缓存序 RoPE,分块 256 流式预填充
          (直接复用 /home/lyy2/pte_streaming_1400_20260929/bounded_reference.py 的 BoundedDecoder);
  rwkv    RWKV-7 7.2B(G1j),HF 实现 + FLA 内核(复用 finite_state_qa 的 rwkv_fla 适配与校验)。

每轮都按完整对话历史重新预填充(与 1,400 题评测、round3 对话评测的做法相同),不复用上一轮缓存。
接口(全部 JSON):
  GET  /info                         模型信息、就绪状态、自检结果
  POST /count  {messages}            按本模型模板计数词元
  POST /chat   {messages, max_new_tokens, temperature, top_p, req_id}
               → NDJSON 流:start / delta / done(或 error)
  POST /cancel {req_id}
"""
import argparse
import json
import math
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from .. import _accel
import torch.nn.functional as F

QWEN_DIR = "/home/lyy2/qwen3_8b"
QWEN_CKPT = "/home/lyy2/qwen3_8b_native.pt"
STREAM_DIR = "/home/lyy2/pte_streaming_1400_20260929"
RWKV_ROOT = "/home/lyy2/finite_state_qa_20260928"
RWKV_DIR = RWKV_ROOT + "/models/RWKV__RWKV7-G1j-7.2B-20260831"


def _ids(encoded):
    """apply_chat_template(tokenize=True) 在不同 transformers 版本下返回 list / BatchEncoding,统一成 list[int]。"""
    ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    if ids and isinstance(ids[0], list):
        assert len(ids) == 1
        ids = ids[0]
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    return ids


def pick(logits, temperature, top_p, gen):
    """temperature ≤ 0 为贪心(评测口径);否则温度 + nucleus 采样。"""
    if temperature <= 0:
        return int(logits.argmax(-1).item())
    p = torch.softmax(logits.float() / temperature, -1)
    if 0 < top_p < 1:
        sp, si = p.sort(descending=True)
        keep = sp.cumsum(-1) - sp < top_p
        sp = sp * keep
        return int(si[torch.multinomial(sp / sp.sum(), 1, generator=gen)].item())
    return int(torch.multinomial(p, 1, generator=gen).item())


class Engine:
    """所有模型共用的生成外壳:编码、逐词循环、流式增量文本、取消与计时。子类实现 _start / _next / _cache。"""
    eos: set
    stop_text: str | None = None

    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.cancel = set()
        self.validation = None
        self.gen = torch.Generator(device=_accel.DEV).manual_seed(20261004)

    def count(self, messages):
        return len(self.encode(messages))

    def chat(self, req, emit):
        messages = req["messages"]
        limit = int(req.get("max_new_tokens", 512))
        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 1.0))
        rid = req.get("req_id", "")
        ids = self.encode(messages)
        if len(ids) + limit > self.a.max_ctx:
            emit(dict(type="error", msg=f"上下文 {len(ids)} + 生成上限 {limit} 超过本模型上限 {self.a.max_ctx}"))
            return
        emit(dict(type="start", prompt_tokens=len(ids)))
        _accel.synchronize()
        t0 = time.monotonic()
        logits = self._start(ids, limit)
        _accel.synchronize()
        t1 = time.monotonic()
        cache0 = self._cache()
        toks, text, sent, stop = [], "", 0, "length"
        t_first = None
        for step in range(limit):
            if rid in self.cancel:
                stop = "cancel"
                break
            tok = pick(logits.reshape(-1), temperature, top_p, self.gen)
            if tok in self.eos:
                stop = "eos"
                break
            toks.append(tok)
            text = self.tk.decode(toks, skip_special_tokens=True)
            if self.stop_text and self.stop_text in text:
                text = text[:text.index(self.stop_text)]
                stop = "stop_text"
                break
            if not text.endswith("�") and len(text) > sent:
                emit(dict(type="delta", text=text[sent:]))
                sent = len(text)
            if step + 1 == limit:
                break
            logits = self._next(tok)
            if t_first is None:
                _accel.synchronize()
                t_first = time.monotonic()          # 第一步含捕获/首次执行开销,解码速率从第二步起算
        _accel.synchronize()
        t2 = time.monotonic()
        self.cancel.discard(rid)
        text = self.tk.decode(toks, skip_special_tokens=True)
        if self.stop_text and self.stop_text in text:
            text = text[:text.index(self.stop_text)]
        if len(text) > sent:
            emit(dict(type="delta", text=text[sent:]))
        n_dec = max(0, len(toks) - 2)
        emit(dict(type="done", text=text, prompt_tokens=len(ids), gen_tokens=len(toks), stop=stop,
                  context_tokens=len(ids) + len(toks), prefill_s=round(t1 - t0, 3),
                  decode_s=round(t2 - t1, 3),
                  decode_tok_s=round(n_dec / (t2 - t_first), 2) if t_first and t2 > t_first and n_dec > 0 else None,
                  cache_after_prefill=cache0, cache_end=self._cache()))
        self._release()

    def _release(self):
        _accel.empty_cache()                    # 与同卡其他模型进程共享显存


class QwenEngine(Engine):
    eos = {151643, 151645}

    def __init__(self, a):
        super().__init__(a)
        from transformers import AutoTokenizer
        from pte.model import load_checkpoint, load_lora_state_dict, merge_lora_
        self.tk = AutoTokenizer.from_pretrained(QWEN_DIR, local_files_only=True)
        kind = a.kind
        # 载入方式逐字取自 round3 评测(eval_after_kl_reference.load_model)与 StreamingLLM 评测(run_stream.main)
        attention = "full" if kind == "stream" else "pte"
        self.m, self.cfg = load_checkpoint(QWEN_CKPT, _accel.DEV, torch.bfloat16, hidden_only=True, attention=attention,
                                           window=512, sink=0, win_only=False, grad_ckpt=False)
        self.lora = 0
        if a.adapter:
            assert kind == "pte"
            state = torch.load(a.adapter, map_location="cpu", weights_only=False)
            count = load_lora_state_dict(self.m, state.get("state_dict", state))
            merged = merge_lora_(self.m)
            assert count == merged and count > 0, (count, merged)
            self.lora = count
            del state
        self.m.eval()
        c = self.cfg
        self.slot_bytes = c.n_layers * c.n_kv_heads * c.head_dim * 2 * 2          # 每个保留位置的 K+V 字节(bf16)
        if kind == "stream":
            sys.path.insert(0, STREAM_DIR)
            from bounded_reference import BoundedDecoder
            self.BD = BoundedDecoder
            self.scap = a.sink + a.window
            self.sdec = None
            self.graph_verified = False
        self.dec = None

    def encode(self, messages):
        return _ids(self.tk.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False))

    @torch.inference_mode()
    def _start(self, ids, limit):
        from pte.decode import Decoder
        kind = self.a.kind
        if kind == "stream":
            if self.sdec is None:
                self.sdec = self.BD(self.m, self.scap, sink=self.a.sink, shift=True, chunk=256)
            d = self.sdec
            d.n = 0; d.t = 0; d.positions = []; d.peak = 0                     # 与 run_stream 相同的逐题复位
            return d.prefill(ids)
        L = len(ids)
        if kind == "full":
            self.cfg.window = L + limit + 8
            cap = L + limit + 1
        else:
            self.cfg.window = self.a.window
            cap = Decoder.capacity([ids], self.cfg.window, limit, 0)
        self.dec = Decoder(self.m, 1, cap, max_pos=L + limit + 8)
        self.L = L
        return self.dec.prefill([ids])[0]

    @torch.inference_mode()
    def _next(self, tok):
        if self.a.kind == "stream":
            d = self.sdec
            if d.n == d.cap:
                if not hasattr(d, "_graph"):
                    check = d.enable_graph(verify=not self.graph_verified)
                    if not self.graph_verified:
                        self.graph_verified = True
                        self._record("graph_check", check)
                return d.step(tok)
            return d.feed([tok])[0]
        return self.dec.step([tok])[0]

    def _cache(self):
        kind = self.a.kind
        if kind == "stream":
            n = self.sdec.n
            return dict(slots=n, mib=round(n * self.slot_bytes / 2**20, 2), alloc_mib=round((self.scap + 1) * self.slot_bytes / 2**20, 2))
        if kind == "pte":
            n = len(self.dec.fr.alive_positions(0))
        else:
            n = self.dec.t[0]
        return dict(slots=n, mib=round(n * self.slot_bytes / 2**20, 2),
                    alloc_mib=round((self.dec.cap + 1) * self.slot_bytes / 2**20, 2))

    def _release(self):
        self.dec = None
        super()._release()

    def _record(self, key, value):
        self.validation = dict(self.validation or {}, **{key: value})
        Path(self.a.log_dir, f"{self.a.name}_validation.json").write_text(json.dumps(self.validation, ensure_ascii=False, indent=2))

    @torch.inference_mode()
    def self_check(self):
        """启动自检:解码路径对整段前向的末位分布(与 round3 评测的 validate、StreamingLLM 评测的无驱逐对拍同判据)。"""
        filler = "".join(f"第{i}段记录：编号B{i:04d}的样本已经核对，温度为{20 + i % 7}摄氏度，负责人是第{i % 5}组。\n" for i in range(160))
        msgs = [dict(role="user", content=filler + "\n请说出编号B0003样本的温度。")]
        ids = self.encode(msgs)
        kind = self.a.kind
        if kind == "stream":
            p = ids[:2048]
            ref = F.linear(self.m(torch.tensor([p], device=_accel.DEV), hidden_only=True)[:, -1], self.m.out_weight()).float()
            d = self.BD(self.m, 2304, sink=self.a.sink, shift=True, chunk=256)
            got = d.prefill(p)
            cos = F.cosine_similarity(ref, got).item()
            kl = (ref.softmax(-1) * (ref.log_softmax(-1) - got.log_softmax(-1))).sum().item()
            del d
            rec = dict(test="no_eviction_full_parity", length=len(p), cos=cos, kl=kl, passed=cos > .999 and kl < .02)
        else:
            n = 8
            logits = self._start(ids, n)
            seen, toks = [], []
            for s in range(n):
                seen.append(logits.float().reshape(-1).clone())
                tok = int(logits.argmax(-1).item()); toks.append(tok)
                if s + 1 < n:
                    logits = self._next(tok)
            self._release()
            x = torch.tensor([ids + toks[:-1]], device=_accel.DEV)
            self.cfg.attention = "full" if kind == "full" else "pte"
            self.cfg.window = self.a.window
            h = self.m(x, hidden_only=True)[0, len(ids) - 1:]
            self.cfg.attention = "pte"
            ref = F.linear(h, self.m.out_weight()).float()
            got = torch.stack(seen)
            kl = (ref.softmax(-1) * (ref.log_softmax(-1) - got.log_softmax(-1))).sum(-1)
            rec = dict(test="decoder_vs_forward", prompt_tokens=len(ids), steps=n, kl_max=kl.max().item(),
                       top1_equal=(ref.argmax(-1) == got.argmax(-1)).tolist(),
                       passed=bool(torch.isfinite(kl).all() and kl.max() < .05))
        _accel.empty_cache()
        self._record("startup", rec)
        return rec["passed"]


class RwkvEngine(Engine):
    stop_text = "\n\nUser:"                         # 模板的下一轮用户前缀;EOS(0)之外的兜底停止

    def __init__(self, a):
        super().__init__(a)
        sys.path.insert(0, RWKV_ROOT + "/scripts")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tk = AutoTokenizer.from_pretrained(RWKV_DIR, local_files_only=True, trust_remote_code=True)
        self.m, info = AutoModelForCausalLM.from_pretrained(RWKV_DIR, local_files_only=True, trust_remote_code=True,
                                                            dtype=torch.bfloat16, device_map={"": _accel.DEV},
                                                            output_loading_info=True)
        assert not info.get("missing_keys") and not info.get("unexpected_keys") and not info.get("mismatched_keys"), info
        self.m.eval()
        self.eos = {int(self.tk.eos_token_id)}
        self.state = None

    def encode(self, messages):
        text = self.tk.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, thinking=False)
        return self.tk(text, add_special_tokens=False)["input_ids"]

    @torch.inference_mode()
    def _start(self, ids, limit):
        x = torch.tensor([ids], device=_accel.DEV)
        out, chunk = None, 32768                      # 长输入分段预填充,状态接力(与逐段 state= 续写同一路径)
        for s in range(0, x.shape[1], chunk):
            out = self.m(x[:, s:s + chunk], state=None if out is None else out.state, use_cache=True, logits_to_keep=1)
        self.state = out.state
        return out.logits[0, -1].float()

    @torch.inference_mode()
    def _next(self, tok):
        out = self.m(torch.tensor([[tok]], device=_accel.DEV), state=self.state, use_cache=True, logits_to_keep=1)
        self.state = out.state
        return out.logits[0, -1].float()

    def _cache(self):
        total = 0
        try:
            for layer in self.state.layers:
                for v in layer.recurrent_states.values():
                    if torch.is_tensor(v):
                        total += v.numel() * v.element_size()
        except Exception:
            return dict(slots=None, mib=None)
        return dict(slots=None, mib=round(total / 2**20, 2), alloc_mib=round(total / 2**20, 2))

    def _release(self):
        self.state = None
        super()._release()

    def self_check(self):
        from rwkv_fla import install_and_validate
        path = Path(self.a.log_dir, f"{self.a.name}_fla_validation.json")
        install_and_validate(self.m, self.tk, path)      # 失败即抛异常,不提供服务
        self.validation = dict(startup=json.loads(path.read_text()))
        return bool(self.validation["startup"].get("passed"))


def serve(engine, a):
    info = dict(name=a.name, kind=a.kind, adapter=a.adapter, window=a.window if a.kind in ("pte", "stream") else None,
                sink=a.sink if a.kind == "stream" else None, max_ctx=a.max_ctx,
                gpu=os.environ.get("ARENA_GPU"), pid=os.getpid())

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path == "/info":
                self._json(200, dict(info, ready=True, busy=engine.lock.locked(), validation=engine.validation,
                                     mem_gib=round(_accel.memory_allocated() / 2**30, 2)))
            else:
                self._json(404, dict(error="not found"))

        def do_POST(self):
            try:
                req = self._body()
            except Exception as e:
                return self._json(400, dict(error=str(e)))
            if self.path == "/count":
                return self._json(200, dict(tokens=engine.count(req["messages"])))
            if self.path == "/cancel":
                engine.cancel.add(req.get("req_id", ""))
                return self._json(200, dict(ok=True))
            if self.path != "/chat":
                return self._json(404, dict(error="not found"))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            rid = req.get("req_id", "")

            def emit(ev):
                self.wfile.write((json.dumps(ev, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()

            if engine.lock.locked():
                emit(dict(type="queued"))
            with engine.lock:
                if rid in engine.cancel:
                    engine.cancel.discard(rid)
                    return emit(dict(type="error", msg="已取消"))
                try:
                    engine.chat(req, emit)
                except (BrokenPipeError, ConnectionResetError):
                    engine._release()
                except Exception as e:
                    traceback.print_exc()
                    engine._release()
                    try:
                        emit(dict(type="error", msg=f"{type(e).__name__}: {e}"))
                    except Exception:
                        pass

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print("SERVING", a.name, a.port, flush=True)
    srv.serve_forever()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["full", "pte", "stream", "rwkv"], required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--window", type=int, default=512, help="pte:类型索引外的固定窗口;stream:最近窗口")
    p.add_argument("--sink", type=int, default=4)
    p.add_argument("--max_ctx", type=int, default=131072)
    p.add_argument("--log_dir", default="/home/lyy2/arena/logs")
    a = p.parse_args()
    assert _accel.device_count() == 1
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    engine = RwkvEngine(a) if a.kind == "rwkv" else QwenEngine(a)
    print("LOADED", a.name, "seconds", round(time.monotonic() - t, 1), flush=True)
    ok = engine.self_check()
    print("SELF_CHECK", a.name, json.dumps(engine.validation, ensure_ascii=False), flush=True)
    if not ok:
        raise SystemExit(f"{a.name} 自检未通过,不提供服务")
    serve(engine, a)


if __name__ == "__main__":
    main()
