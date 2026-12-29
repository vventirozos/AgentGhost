"""§5BD stand-ins for the browser tests: an invented site on 127.0.0.1, a SOCKS proxy in the place of Tor that knows
only `*.example.org`, and a sandbox manager that runs the real runner with the Chromium of this machine. No network."""
import asyncio
import contextlib
import os
import subprocess
import sys
import threading

PAGES = {}
HITS = []
ASKED_OF_TOR = []


def page(path, body="", status=200, ctype="text/html; charset=utf-8", delay=0.0, headers=None, stream=None):
    PAGES[path] = {"body": body if isinstance(body, bytes) else body.encode(), "status": status, "ctype": ctype,
                   "delay": delay, "headers": headers or {}, "stream": stream}


async def _http(reader, writer):
    try:
        head = await reader.readuntil(b"\r\n\r\n")
        line, _, rest = head.decode("latin1").partition("\r\n")
        path = line.split()[1]
        HITS.append((path, rest))
        p = PAGES.get(path) or PAGES.get(path.split("?")[0]) or {
            "body": b"<title>none</title>nothing here", "status": 404, "ctype": "text/html", "delay": 0, "headers": {},
            "stream": None}
        await asyncio.sleep(p["delay"])
        if p["stream"]:
            await p["stream"](writer)
            return
        h = {"Content-Type": p["ctype"], "Content-Length": str(len(p["body"])), "Connection": "close", **p["headers"]}
        writer.write((f"HTTP/1.1 {p['status']} X\r\n" + "".join(f"{k}: {v}\r\n" for k, v in h.items()) + "\r\n").encode()
                     + p["body"])
        await writer.drain()
    except Exception:  # noqa: BLE001 — a client that left
        pass
    finally:
        with contextlib.suppress(Exception):
            writer.close()


async def _socks(reader, writer, web_port):
    try:
        _v, n = await reader.readexactly(2)
        if 2 in await reader.readexactly(n):                 # a retry names its circuit by user and password
            writer.write(b"\5\2")
            await reader.readexactly(1)
            for _ in range(2):
                await reader.readexactly((await reader.readexactly(1))[0])
            writer.write(b"\1\0")
        else:
            writer.write(b"\5\0")
        _a, _b, _c, kind = await reader.readexactly(4)
        if kind == 3:
            host = (await reader.readexactly((await reader.readexactly(1))[0])).decode()
        else:
            host = ".".join(map(str, await reader.readexactly(4 if kind == 1 else 16)))
        port = int.from_bytes(await reader.readexactly(2), "big")
        ASKED_OF_TOR.append((host, port))
        if not host.endswith("example.org") or port != 80:
            writer.write(b"\5\1\0\1\0\0\0\0\0\0")
            await writer.drain()
            writer.close()
            return
        r2, w2 = await asyncio.open_connection("127.0.0.1", web_port)
        writer.write(b"\5\0\0\1\0\0\0\0\0\0")

        async def pump(a, b):
            with contextlib.suppress(Exception):
                while data := await a.read(65536):
                    b.write(data)
                    await b.drain()
            with contextlib.suppress(Exception):
                b.close()
        await asyncio.gather(pump(reader, w2), pump(r2, writer))
    except Exception:  # noqa: BLE001
        with contextlib.suppress(Exception):
            writer.close()


class Net:
    """The servers, on a thread of their own."""

    def __enter__(self):
        self.loop, ready = asyncio.new_event_loop(), threading.Event()

        async def up():
            web = await asyncio.start_server(_http, "127.0.0.1", 0)
            self.web = web.sockets[0].getsockname()[1]
            tor = await asyncio.start_server(lambda r, w: _socks(r, w, self.web), "127.0.0.1", 0)
            self.tor = f"socks5://127.0.0.1:{tor.sockets[0].getsockname()[1]}"
            ready.set()

        def run():
            asyncio.set_event_loop(self.loop)
            self.loop.create_task(up())
            self.loop.run_forever()
        threading.Thread(target=run, daemon=True).start()
        assert ready.wait(10)
        return self

    def __exit__(self, *_a):
        async def down():
            left = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for t in left:
                t.cancel()
            await asyncio.gather(*left, return_exceptions=True)
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(down(), self.loop).result(5)
        self.loop.call_soon_threadsafe(self.loop.stop)


class Box:
    """The sandbox manager: `/workspace` is a temp folder, commands run here."""
    last = None

    def __init__(self, ws):
        self.ws = str(ws)
        self.said = []

    def execute(self, cmd, timeout=60, workdir=None, **_k):
        cwd = (workdir or "/workspace").replace("/workspace", self.ws, 1)
        cmd = cmd.replace("/workspace", self.ws).replace("python3 ", sys.executable + " ", 1)
        p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, timeout=timeout,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        out = (p.stdout + p.stderr).decode()
        self.said.append(out)
        return out.replace(self.ws, "/workspace"), p.returncode


def have_chromium() -> bool:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            return os.path.exists(p.chromium.executable_path)
    except Exception:  # noqa: BLE001
        return False
