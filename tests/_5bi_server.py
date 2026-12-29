"""§5BI: a local HTTP server that answers /v1/chat/completions with the bytes the two engines really send.

Taken from their sources. Splash 1.9.3 (server/dialects/openai.py, server.py): ``Connection: close`` without a length,
the role chunk, deltas, the chunk with ``finish_reason``, the usage chunk with no choices, ``[DONE]``; a keep-alive
comment before the start and an empty delta after it; a failure after the headers as an ``error`` event and ``[DONE]``.
llama-server: ``Transfer-Encoding: chunked``, the same order, and 503 ``Loading model`` while it starts."""
import asyncio
import json
import time


def ch(delta, fin=None, **rest):
    d = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1, "model": "m",
         "choices": [] if "usage" in rest else [{"index": 0, "delta": delta, "finish_reason": fin}], **rest}
    return b"data: " + json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode() + b"\n\n"


ROLE = ch({"role": "assistant", "content": ""})
KEEPALIVE = b": splash-keepalive\n\n"
DONE = b"data: [DONE]\n\n"


def think(t):
    return ch({"reasoning_content": t})


def text(t):
    return ch({"content": t})


def tool(i, name=None, args=None, cid=None):
    f = {k: v for k, v in (("name", name), ("arguments", args)) if v is not None}
    return ch({"tool_calls": [{"index": i, "function": f, **({"id": cid, "type": "function"} if cid else {})}]})


def end(fin="stop", out=10, thought=None):
    usage = {"prompt_tokens": 100, "completion_tokens": out}
    if thought is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": thought}
    return ch({}, fin, timings={"cache_n": 0}) + ch({}, usage=usage) + DONE


def error(msg, typ="server_error", code="runtime_unavailable"):
    return b"data: " + json.dumps({"error": {"message": msg, "type": typ, "code": code}}).encode() + b"\n\n" + DONE


def call(name, args, cid="c1"):
    return [ROLE, think("t\n"), tool(0, name, "", cid), tool(0, None, json.dumps(args)), end("tool_calls")]


class Status:
    """A plain JSON answer."""

    def __init__(self, code, body, headers=()):
        self.code, self.body, self.headers = code, body, dict(headers)


def refused(msg, code, status=503):
    return Status(status, {"error": {"message": msg, "type": "server_error" if status >= 500 else "invalid_request_error",
                                     "code": code}}, {"Retry-After": "1"} if status == 503 else {})


LOADING = Status(503, {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}})


def answer(content, fin="stop"):
    return Status(200, {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": fin}],
                        "usage": {"prompt_tokens": 7, "completion_tokens": 3}})


class Pause:
    def __init__(self, s):
        self.s = s


class Reset:
    """The connection is reset here."""


class Chunked:
    """llama-server's framing; ``whole=False``: it dies before the last chunk."""

    def __init__(self, parts, whole=True):
        self.parts, self.whole = parts, whole


class Down:
    """This request takes the server down; it listens again after ``secs`` (None: never)."""

    def __init__(self, secs, step):
        self.secs, self.step = secs, step


class Loading:
    """This request takes the server down and it is loading again: from now on it takes connections (as Splash does,
    which listens before it loads) and answers nothing for ``secs`` (None: never)."""

    def __init__(self, secs, step):
        self.secs, self.step = secs, step


class Server:
    """``streams`` answer the streamed requests in order, ``plain`` the others; then ``rest``."""

    def __init__(self, streams=(), plain=(), rest=None):
        self.streams, self.plain = list(streams), list(plain)
        self.rest = rest or [ROLE, think("d\n"), text("All done."), end()]
        self.asked = []             # (streamed, body)
        self.pinged, self.loaded = 0, asyncio.Event()
        self.loaded.set()
        self.health = Status(200, {"status": "ok"})
        self.health_after = []      # seconds before each answer to /health, then 0

    async def start(self):
        self.srv = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self.srv.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        return self

    def stop(self):
        self.srv.close()

    async def _up(self, secs):
        await asyncio.sleep(secs)
        self.srv = await asyncio.start_server(self._serve, "127.0.0.1", self.port)

    async def _serve(self, r, w):
        try:
            await self.loaded.wait()
            head = (await r.readuntil(b"\r\n\r\n")).decode()
            size = [int(x.split(":")[1]) for x in head.split("\r\n") if x.lower().startswith("content-length")]
            body = json.loads(await r.readexactly(size[0])) if size and size[0] else {}
            if head.split()[1] not in ("/v1/chat/completions", "/health"):
                w.write(b"HTTP/1.1 404 x\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                await w.drain()
                return
            if head.startswith("GET /health "):
                self.pinged += 1
                await asyncio.sleep(self.health_after.pop(0) if self.health_after else 0)
                w.write(f"HTTP/1.1 {self.health.code} x\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}".encode())
                await w.drain()
                return
            streamed = bool(body.get("stream"))
            self.asked.append((streamed, body))
            steps = self.streams if streamed else self.plain
            step = steps.pop(0) if steps else self.rest if streamed else answer("helper")
            if isinstance(step, Down):
                self.stop()
                if step.secs is not None:
                    self._task = asyncio.ensure_future(self._up(step.secs))
                step = step.step
            if isinstance(step, Loading):
                self.loaded.clear()
                if step.secs is not None:
                    asyncio.get_running_loop().call_later(step.secs, self.loaded.set)
                step = step.step
            if isinstance(step, Pause):
                await asyncio.sleep(step.s)
            elif isinstance(step, Status):
                b = json.dumps(step.body).encode()
                extra = "".join(f"{k}: {v}\r\n" for k, v in step.headers.items())
                w.write(f"HTTP/1.1 {step.code} x\r\nContent-Type: application/json\r\n{extra}"
                        f"Content-Length: {len(b)}\r\nConnection: close\r\n\r\n".encode() + b)
            elif isinstance(step, Chunked):
                w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                for p in step.parts:
                    w.write(f"{len(p):x}\r\n".encode() + p + b"\r\n")
                    await w.drain()
                if step.whole:
                    w.write(b"0\r\n\r\n")
            else:
                begun = False
                for p in step:
                    if isinstance(p, Pause):
                        await asyncio.sleep(p.s)
                        continue
                    if isinstance(p, Reset):
                        await asyncio.sleep(0.05)
                        w.transport.abort()
                        return
                    if not begun:
                        begun = True
                        w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                b"Connection: close\r\n\r\n")
                    w.write(p)
                    await w.drain()
            await w.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            w.close()


class Fast:
    """The waiting's clock, for pauses that do not really take their time: ``ahead`` is what they left out."""
    ahead = 0.0

    def monotonic(self):
        return time.monotonic() + self.ahead


def unslept(monkeypatch):
    """The pauses of `ServerWait`, not slept but on its clock. Returns the list they are written to."""
    from ghost_agent.core import server_wait as SW
    waits, clock = [], Fast()
    monkeypatch.setattr(SW, "time", clock)

    async def wait(self, seconds, label=""):
        waits.append(seconds)
        clock.ahead += seconds
    monkeypatch.setattr(SW.ServerWait, "sleep", wait)
    return waits
