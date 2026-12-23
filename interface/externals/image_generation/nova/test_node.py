#!/usr/bin/env python3
"""Checks the image node on nova (Qwen-Image-2.1 Turbo Heretic). Standard library only.

  GHOST_API_KEY=... python test_node.py [--url http://127.0.0.1:8000] [--out DIR] [--only a,b] [--busy-503]

The key comes from GHOST_API_KEY or --key-file (default ~/Data/AI/.ghost_api_key); it is never printed.
Each line: name, HTTP status, wall seconds, then the server's own figures for that render
(peak footprint of the server process, swap before/after) read from /health.
Pictures are written to --out. Neutral prompts only.
"""
import argparse, base64, json, os, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://100.64.0.2:8000")   # the installed service binds the tailnet address
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "test-out"))
ap.add_argument("--key-file", default=str(Path.home() / "Data/AI/.ghost_api_key"))
ap.add_argument("--only", default="")
ap.add_argument("--busy-503", action="store_true",
                help="the server was started with a short IMAGE_NODE_BUSY_WAIT_S: expect 503 for the second request")
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
KEY = os.environ.get("GHOST_API_KEY")
if KEY is None:
    try:
        KEY = Path(args.key_file).read_text().strip()
    except OSError:
        KEY = ""
only = {x for x in args.only.split(",") if x}
rows = []


def call(method, path, body=None, key=KEY, timeout=1500, raw=None, headers=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    h = {"Content-Type": "application/json"} if data is not None else {}
    if key:
        h["X-Ghost-Key"] = key
    h.update(headers or {})
    req = urllib.request.Request(args.url + path, data=data, method=method, headers=h)
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, text = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read()
    except Exception as e:  # noqa: BLE001
        status, text = 0, json.dumps({"detail": f"{type(e).__name__}: {e}"}).encode()
    try:
        js = json.loads(text)
    except ValueError:
        js = {"detail": text[:200].decode("utf-8", "replace")}
    return status, time.time() - t, js


def health():
    return call("GET", "/health", key="")[2]


def record(name, status, wall, js, render=True, note=""):
    lr = (health().get("last_render") or {}) if render else {}
    detail = "" if status == 200 else str(js.get("detail", ""))[:110]
    extra = ""
    if status == 200 and "data" in js:
        png = base64.b64decode(js["data"][0]["b64_json"])
        p = OUT / f"{name}.png"
        p.write_bytes(png)
        mode = {2: "RGB", 6: "RGBA"}.get(png[25], f"colour-type {png[25]}")
        extra = (f"{js.get('width')}x{js.get('height')} steps={js.get('steps')} seed={js.get('seed')} {len(png) // 1024} kB "
                 f"{mode} see-through share {lr.get('see_through_share')}")
    row = (name, status, f"{wall:.1f}", str(lr.get("peak_footprint_gib", "-")), str(lr.get("swap_before_mb", "-")),
           str(lr.get("swap_after_mb", "-")), str(lr.get("swap_max_mb", "-")), str(lr.get("text_encoder_load_s", "-")),
           " ".join(x for x in (extra, detail, note) if x))
    rows.append(row)
    print("\t".join(str(x) for x in row), flush=True)


def want(name):
    return not only or name in only


def b64(name):
    return base64.b64encode((OUT / f"{name}.png").read_bytes()).decode()


print("name\tstatus\twall_s\tpeak_GiB\tswap_before\tswap_after\tswap_max\tte_load_s\tnotes", flush=True)
if want("health"):
    s, w, js = call("GET", "/health", key="")
    record("health", s, w, js, render=False, note=f"ready={js.get('ready')} idle footprint {js.get('footprint_gib')} GiB swap {js.get('swap_used_mb')} MB")
    s, w, js = call("GET", "/props", key="")
    record("props", s, w, js, render=False, note=json.dumps(js))
    s, w, js = call("GET", "/ready", key="")
    record("ready", s, w, js, render=False, note=json.dumps(js))
if want("badkey"):
    s, w, js = call("POST", "/v1/images/generations", {"prompt": "a grey pebble"}, key="not-the-key")
    record("badkey", s, w, js, render=False)
    s, w, js = call("POST", "/v1/images/generations", {"prompt": "a grey pebble"}, key="")
    record("nokey", s, w, js, render=False)
if want("oversize"):
    # declared length over the cap: refused from the header, before the body is read. Sent by
    # hand (headers + the first kilobyte): a client still writing 48 MB sees a broken pipe instead.
    import http.client, urllib.parse
    u = urllib.parse.urlparse(args.url)
    declared = 48 * 1024 * 1024
    t = time.time()
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    c.putrequest("POST", "/v1/images/generations")
    c.putheader("Content-Type", "application/json")
    c.putheader("Content-Length", str(declared))
    if KEY:
        c.putheader("X-Ghost-Key", KEY)
    c.endheaders()
    c.send(b'{"prompt": "' + b"a" * 1024)
    r = c.getresponse()
    js = json.loads(r.read() or b"{}")
    record("oversize", r.status, time.time() - t, js, render=False, note=f"declared {declared // 2**20} MB")
    c.close()
if want("badreq"):
    s, w, js = call("POST", "/v1/images/generations", {"prompt": "x", "reference_images": ["bm90IGFuIGltYWdl"]})
    record("badref", s, w, js, render=False)
    s, w, js = call("POST", "/v1/images/generations", {"prompt": "  "})
    record("emptyprompt", s, w, js, render=False)
if want("new"):
    s, w, js = call("POST", "/v1/images/generations", {
        "prompt": "A wooden rowing boat pulled up on a pebble beach at sunrise, calm sea, a red lighthouse far away, landscape photograph",
        "seed": 4101})
    record("new", s, w, js)
if want("new2"):
    s, w, js = call("POST", "/generate", {
        "prompt": "A ceramic teapot with a blue glaze and two small cups on a light wooden table by a window, soft daylight, product photograph",
        "seed": 4102, "width": 768, "height": 512, "transparent": True, "negative_prompt": "blurry", "guidance_scale": 4.0})
    record("new2", s, w, js, note="asked 768x512 + transparent + cfg 4")
if want("sticker"):
    s, w, js = call("POST", "/v1/images/generations", {
        "prompt": "A cute cartoon red fox sticker with a thick white outline",
        "seed": 4103, "width": 768, "height": 768, "transparent": True})
    record("sticker", s, w, js, note="transparent sticker")
if want("edit1"):
    s, w, js = call("POST", "/v1/images/generations", {
        "prompt": "Paint the rowing boat bright yellow. Keep the beach, the sea, the lighthouse and the light exactly the same.",
        "seed": 4201, "reference_images": [b64("new")]})
    record("edit1", s, w, js, note="1 reference")
if want("edit2"):
    s, w, js = call("POST", "/v1/images/generations", {
        "prompt": "Put the blue teapot from the second picture on the pebbles next to the rowing boat of the first picture, with matching morning light.",
        "seed": 4301, "reference_images": [b64("new"), b64("new2")]})
    record("edit2", s, w, js, note="2 references, each read at 512 (since 2026-12-24)")
if want("largest"):
    s, w, js = call("POST", "/v1/images/generations", {
        "prompt": "A tall stone clock tower in an old town square, pigeons on the cobblestones, clear blue sky, portrait photograph",
        "seed": 4401, "width": 3000, "height": 4500})
    record("largest", s, w, js, note="asked 3000x4500")
    s, w, js = call("POST", "/v1/images/generations", {
        "prompt": "A bowl of lemons on a dark slate counter, one lemon cut in half, top view, studio photograph",
        "seed": 4402, "size": "4096x4096"})
    record("largest-square", s, w, js, note="asked size=4096x4096")
if want("busy"):
    res = {}

    def first():
        res["a"] = call("POST", "/v1/images/generations", {
            "prompt": "A green glass bottle on a windowsill with a single daisy in it, soft morning light, photograph", "seed": 4501})
    th = threading.Thread(target=first); th.start()
    time.sleep(6)
    s, w, js = call("POST", "/v1/images/generations", {
        "prompt": "A stack of three old books with a pair of reading glasses on top, warm lamp light, photograph", "seed": 4502})
    if args.busy_503:
        record("busy-second", s, w, js, render=False, note="sent 6 s into another render")
        th.join()
        record("busy-first", res["a"][0], res["a"][1], res["a"][2])
    else:
        record("busy-second", s, w, js, note="sent 6 s into another render; queued, then rendered")
        th.join()
        rows.append(("busy-first", res["a"][0], f"{res['a'][1]:.1f}", "-", "-", "-", "-", "-", ""))
        print("\t".join(str(x) for x in rows[-1]), flush=True)
        if res["a"][0] == 200:
            (OUT / "busy-first.png").write_bytes(base64.b64decode(res["a"][2]["data"][0]["b64_json"]))
if want("disconnect"):
    # a client that gives up after 8 s: the render must stop at its next step and free the node
    s, w, js = call("POST", "/v1/images/generations", {
        "prompt": "A paper kite in a cloudy sky, photograph", "seed": 4601, "steps": 8}, timeout=8)
    time.sleep(1)
    t = time.time()
    while health().get("busy") and time.time() - t < 120:
        time.sleep(1)
    lr = health().get("last_render") or {}
    record("disconnect", s, w, js, note=f"node free again {time.time() - t + 1:.0f} s after the client left; server booked status {lr.get('status')}")
h = health()
print(f"end: ready={h.get('ready')} busy={h.get('busy')} idle footprint {h.get('footprint_gib')} GiB swap {h.get('swap_used_mb')} MB")
