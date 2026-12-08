"""对话测试台的本地中转(Mac 上运行):网页 + 会话状态 + 到 School-A100 五个模型进程的 SSH 端口转发。

    python3 pte/serve/arena_relay.py            # 打开 http://127.0.0.1:8765

每个模型各自保存一份对话历史;一条消息可以同时发给所选的全部模型(并发或依次),也可以只发给其中一个。
每次完成的问答逐条追加到 <log_dir>/exchanges.jsonl,会话状态写 <log_dir>/sessions.json(重启中转后自动恢复)。
只依赖 aiohttp;不导入 torch。
"""
import argparse
import asyncio
import json
import socket
import subprocess
import time
import uuid
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web

HOST = "School-A100"
MODELS = [
    dict(key="full", port=19311, name="Qwen3-8B 全注意力", desc="原始权重 · 读取全部历史"),
    dict(key="stream", port=19312, name="StreamingLLM", desc="Qwen3-8B 原始权重 · 4 个 sink + 最近 2048"),
    dict(key="pte_kl", port=19313, name="PTE · KL 训练", desc="第三轮 KL+CE step7629 · 窗口 512 · 未做 QA 强化"),
    dict(key="pte_qa", port=19314, name="PTE · QA 强化", desc="论文版 SFT+GRPO(it50)· 窗口 512"),
    dict(key="rwkv", port=19315, name="RWKV-7 7.2B", desc="G1j 公开权重 · 固定大小状态"),
]
BY = {m["key"]: m for m in MODELS}
HERE = Path(__file__).resolve().parent


def listening(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


class Relay:
    def __init__(self, log_dir: Path, fresh: bool):
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = log_dir / "sessions.json"
        self.sessions = {m["key"]: dict(messages=[], context_tokens=0, processed_tokens=0) for m in MODELS}
        if self.state_path.exists() and not fresh:
            saved = json.loads(self.state_path.read_text())
            for k, v in saved.items():
                if k in self.sessions:
                    self.sessions[k].update(v)
        self.active = {}                  # 模型 → 正在进行的 req_id
        self.tunnel = None
        self.http = None

    # ---------- SSH 端口转发 ----------
    def ensure_tunnel(self):
        missing = [m["port"] for m in MODELS if not listening(m["port"])]
        if not missing:
            return
        if self.tunnel is not None and self.tunnel.poll() is None:
            return                        # 进程还在,端口可能正在建立
        args = ["ssh", "-N", "-o", "ExitOnForwardFailure=no", "-o", "ServerAliveInterval=30"]
        for p in missing:
            args += ["-L", f"{p}:127.0.0.1:{p}"]
        self.tunnel = subprocess.Popen(args + [HOST], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL)

    async def tunnel_loop(self):
        while True:
            try:
                self.ensure_tunnel()
            except Exception as e:
                print("tunnel:", e, flush=True)
            await asyncio.sleep(5)

    # ---------- 状态 ----------
    def save(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.sessions, ensure_ascii=False))
        tmp.replace(self.state_path)

    def log(self, rec):
        with (self.log_dir / "exchanges.jsonl").open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def info(self, m):
        try:
            async with self.http.get(f"http://127.0.0.1:{m['port']}/info", timeout=ClientTimeout(total=3)) as r:
                return dict(online=True, **(await r.json()))
        except Exception:
            return dict(online=False)

    # ---------- 一次问答 ----------
    async def run_one(self, key, text, opts, out):
        m, s = BY[key], self.sessions[key]
        rid = uuid.uuid4().hex
        self.active[key] = rid
        s["messages"].append(dict(role="user", content=text, ts=time.time()))
        msgs = [dict(role=x["role"], content=x["content"]) for x in s["messages"]]
        await out(dict(model=key, type="begin"))
        body = dict(messages=msgs, req_id=rid, **opts)
        done, reply = None, ""
        try:
            async with self.http.post(f"http://127.0.0.1:{m['port']}/chat", json=body,
                                      timeout=ClientTimeout(total=None, sock_connect=10)) as r:
                async for line in r.content:
                    if not line.strip():
                        continue
                    ev = json.loads(line)
                    if ev["type"] == "delta":
                        reply += ev["text"]
                    elif ev["type"] == "done":
                        done = ev
                    elif ev["type"] == "error":
                        raise RuntimeError(ev["msg"])
                    await out(dict(model=key, **ev))
        except Exception as e:
            if done is None:
                s["messages"].pop()               # 失败的一轮不进入历史
                self.save()
                await out(dict(model=key, type="error", msg=str(e) or type(e).__name__))
                self.active.pop(key, None)
                return
        finally:
            if done is None and self.active.get(key) == rid:
                await self.cancel_one(key)
        self.active.pop(key, None)
        meta = {k: done[k] for k in ("prompt_tokens", "gen_tokens", "context_tokens", "stop", "prefill_s", "decode_s",
                                     "decode_tok_s", "cache_after_prefill", "cache_end")}
        s["messages"].append(dict(role="assistant", content=done["text"], ts=time.time(), meta=meta, opts=opts))
        s["context_tokens"] = done["context_tokens"]
        s["processed_tokens"] += done["context_tokens"]
        self.save()
        self.log(dict(ts=time.time(), model=key, turn=sum(x["role"] == "user" for x in s["messages"]),
                      user=text, reply=done["text"], opts=opts, **meta))
        await out(dict(model=key, type="saved", context_tokens=s["context_tokens"],
                       processed_tokens=s["processed_tokens"]))

    async def cancel_one(self, key):
        rid = self.active.get(key)
        if not rid:
            return
        try:
            async with self.http.post(f"http://127.0.0.1:{BY[key]['port']}/cancel", json=dict(req_id=rid),
                                      timeout=ClientTimeout(total=5)) as r:
                await r.read()
        except Exception:
            pass


def build(relay: Relay):
    app = web.Application(client_max_size=64 * 2**20)

    async def index(_):
        return web.FileResponse(HERE / "arena.html")

    async def state(_):
        infos = await asyncio.gather(*(relay.info(m) for m in MODELS))
        models = [dict(m, **{k: v for k, v in i.items() if k != "name"}, generating=m["key"] in relay.active)
                  for m, i in zip(MODELS, infos)]
        return web.json_response(dict(models=models, sessions=relay.sessions))

    async def send(req):
        body = await req.json()
        text = body.get("text", "")
        targets = [k for k in body.get("targets", []) if k in BY and k not in relay.active]
        if not text.strip() or not targets:
            return web.json_response(dict(error="没有可发送的目标或内容为空"), status=400)
        opts = dict(max_new_tokens=int(body.get("max_new_tokens", 512)),
                    temperature=float(body.get("temperature", 0)), top_p=float(body.get("top_p", 1)))
        resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await resp.prepare(req)
        wlock = asyncio.Lock()

        async def out(ev):
            async with wlock:
                try:
                    await resp.write((json.dumps(ev, ensure_ascii=False) + "\n").encode())
                except Exception:
                    pass                          # 浏览器断开:生成照常完成并写入历史

        jobs = [relay.run_one(k, text, opts, out) for k in targets]
        if body.get("mode") == "sequential":
            for j in jobs:
                await j
        else:
            await asyncio.gather(*jobs)
        await out(dict(type="all_done"))
        return resp

    async def cancel(req):
        body = await req.json()
        await asyncio.gather(*(relay.cancel_one(k) for k in body.get("targets", list(BY))))
        return web.json_response(dict(ok=True))

    async def clear(req):
        body = await req.json()
        for k in body.get("targets", []):
            if k in BY and k not in relay.active:
                relay.sessions[k] = dict(messages=[], context_tokens=0, processed_tokens=0)
        relay.save()
        return web.json_response(dict(ok=True))

    async def undo(req):
        body = await req.json()
        for k in body.get("targets", []):
            s = relay.sessions.get(k)
            if not s or k in relay.active or not s["messages"]:
                continue
            if s["messages"][-1]["role"] == "assistant":
                s["messages"].pop()
            if s["messages"] and s["messages"][-1]["role"] == "user":
                s["messages"].pop()
            last = next((x for x in reversed(s["messages"]) if x["role"] == "assistant"), None)
            s["context_tokens"] = last["meta"]["context_tokens"] if last else 0
        relay.save()
        return web.json_response(dict(ok=True))

    async def export(_):
        name = time.strftime("arena_%Y%m%d_%H%M%S.json")
        return web.Response(text=json.dumps(dict(models=MODELS, sessions=relay.sessions), ensure_ascii=False, indent=1),
                            content_type="application/json",
                            headers={"Content-Disposition": f'attachment; filename="{name}"'})

    async def startup(app):
        relay.http = ClientSession()
        app["tunnel"] = asyncio.create_task(relay.tunnel_loop())

    async def cleanup(app):
        app["tunnel"].cancel()
        await relay.http.close()
        if relay.tunnel is not None and relay.tunnel.poll() is None:
            relay.tunnel.terminate()

    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    app.router.add_get("/", index)
    app.router.add_get("/api/state", state)
    app.router.add_post("/api/send", send)
    app.router.add_post("/api/cancel", cancel)
    app.router.add_post("/api/clear", clear)
    app.router.add_post("/api/undo", undo)
    app.router.add_get("/api/export", export)
    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--log_dir", default=str(Path.home() / "pte_arena_logs"))
    p.add_argument("--fresh", action="store_true", help="不恢复上次的会话")
    a = p.parse_args()
    relay = Relay(Path(a.log_dir), a.fresh)
    print(f"对话测试台:http://127.0.0.1:{a.port}  记录目录 {a.log_dir}", flush=True)
    web.run_app(build(relay), host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
