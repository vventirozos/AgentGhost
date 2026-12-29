from ..core.model_profile import no_think_kwargs as _no_think_kwargs   # §4VM
import re
import asyncio
import base64
import mimetypes
import os
import httpx  # pylint: disable=unused-import  # tests patch `vision.httpx.AsyncClient`
from pathlib import Path
from ..utils.logging import Icons, pretty_log
from .file_system import _get_safe_path, _download_redirect_target, _MAX_DOWNLOAD_REDIRECTS

# Thinking suppression for EVERY vision action. The same env knob as the
# verifier's visual gate: on a thinking vision model the <think> prelude can
# consume the whole token budget and the content never appears. This used
# to cover only the verdict-shaped `verify_ui`; `describe_picture` kept
# thinking and, live on 2026-09-24, five of six captions came back EMPTY —
# each one a ~410-token prompt that generated exactly `max_tokens` (4096)
# tokens of reasoning in 44 s (llama-server timing lines), while the
# verifier's own no-think visual call on the same node answered in 3.4 s.
# A caption is prose about pixels; it does not need a reasoning prelude
# either. GHOST_VISUAL_NO_THINK=0 restores thinking for every path.
def find_verdict(text: str):
    """§4XO run 4: the LAST JSON object in a verify_ui answer that carries a verdict key ("answer" or
    "shows_problem"), or None. Each `{` is decoded on its own (raw_decode), so prose before or after it — a
    `{maybe}` in the reasoning, a `{a,b}` after the verdict — does not hide it. Shared with
    `core.code_claims._vision_verdict`."""
    import json as _json
    t = str(text or "")
    dec, found, i = _json.JSONDecoder(), None, t.find("{")
    while i >= 0:
        try:
            v, end = dec.raw_decode(t, i)
        except ValueError:
            i = t.find("{", i + 1)
            continue
        if isinstance(v, dict) and ("answer" in v or "shows_problem" in v):
            found = v
        i = t.find("{", max(end, i + 1))
    return found


#: §4XQ-6: from this many problem-seeing looks in one request, the result says to measure instead
REPEAT_NO_LOOKS = 3
_PROBLEM_LOOKS: dict = {}
_PROBLEM_LOOKS_MAX = 256


def _count_problem_look() -> int:
    """How many verify_ui looks of THIS request saw a problem, this one included (0 with no request id)."""
    try:
        from ..utils.logging import request_id_context as _ridc
        rid = str(_ridc.get() or "")
    except Exception:  # noqa: BLE001
        rid = ""
    if not rid or rid == "SYSTEM":                    # the context's default: no request
        return 0
    if rid not in _PROBLEM_LOOKS and len(_PROBLEM_LOOKS) >= _PROBLEM_LOOKS_MAX:
        _PROBLEM_LOOKS.pop(next(iter(_PROBLEM_LOOKS)))
    _PROBLEM_LOOKS[rid] = _PROBLEM_LOOKS.get(rid, 0) + 1
    return _PROBLEM_LOOKS[rid]


def _log_verdict(target, text: str) -> None:
    """§4XQ-8 (reviews of 12-15: only the question and a progress line reached the log — a reply quoting vision
    could not be checked): the verdict's answer, problem flag and evidence, one INFO line."""
    try:
        v = find_verdict(text) or {}
        pretty_log("Vision", f"verify_ui answer — {str(v.get('answer', '?'))[:40]} · problem "
                             f"{v.get('shows_problem', '?')} · {' '.join(str(v.get('evidence') or '').split())[:240]}"
                             f" · {str(target)[:60]}", icon=Icons.TOOL_DEEP)
    except Exception:  # noqa: BLE001
        pass


def _shows_problem(text: str) -> bool:
    """§4XO run 4: the verify_ui verdict says `shows_problem: true` (or "true")."""
    v = find_verdict(text)
    sp = v.get("shows_problem") if v else None
    return sp is True or (isinstance(sp, str) and sp.strip().lower() == "true")


def _has_verdict(text: str) -> bool:
    """§4XO run 4: does a verify_ui answer carry its JSON verdict?"""
    return find_verdict(text) is not None


_VISION_NO_THINK = os.getenv("GHOST_VISUAL_NO_THINK", "1").strip().lower() not in ("0", "false", "no")

from ..utils.helpers import env_positive
_VISION_TIMEOUT_S = env_positive("GHOST_VISION_TIMEOUT", 300.0)


def _hit_token_cap(resp_data) -> bool:
    """True iff the first choice stopped on the generation cap. Read
    defensively: a stub or an odd server shape is "no" (contention path),
    never an exception in a tool result."""
    try:
        choice = (resp_data.get("choices") or [{}])[0]
        return str(choice.get("finish_reason") or "").strip().lower() == "length"
    except Exception:  # noqa: BLE001
        return False


# Magic-byte signatures for the formats vision servers actually accept.
# Used to (a) type local files that lack a useful extension and (b) refuse
# non-image files early — a .txt/.bin used to be guessed as image/jpeg and
# shipped to the vision model to hallucinate over.
_IMAGE_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)


def _sniff_image_mime(head: bytes):
    """Return the image mime type from magic bytes, or None if `head` does
    not start with a known image signature."""
    try:
        for magic, mime in _IMAGE_MAGIC:
            if head.startswith(magic):
                return mime
        if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            return "image/webp"
    except Exception:
        pass
    return None


# Types the sniffer CAN detect: a server header claiming one of these while
# the bytes carry no matching signature is mislabeled (error page served as
# image/jpeg) and must be refused, while sniff-blind types (SVG, AVIF, ICO)
# still pass on the header alone.
_SNIFFABLE_MIMES = frozenset(
    {mime for _, mime in _IMAGE_MAGIC} | {"image/webp"}
)

# Formats every deployed vision server decodes natively. llama.cpp-based
# nodes decode images with stb_image, which has NO webp/tiff support — a
# webp shipped as-is makes the node reject the request with an HTTP error
# and the whole path reads as "vision node offline". Anything outside this
# set is re-encoded to PNG before shipping.
_NODE_SAFE_MIMES = frozenset({"image/png", "image/jpeg", "image/gif", "image/bmp"})


def _has_alpha(img) -> bool:
    """Does this decoded image carry transparency (alpha band, or a tRNS /
    GIF transparency index)?"""
    return (img.mode in ("RGBA", "LA", "PA")
            or (img.mode in ("P", "L", "RGB", "1") and "transparency" in img.info))


def _alpha_may_matter(mime_type, file_bytes) -> bool:
    """Header-only check (PIL opens lazily) for the node-safe formats that can
    carry transparency. Anything unreadable is "no" — it ships as before."""
    if mime_type not in ("image/png", "image/gif"):
        return False
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(file_bytes)) as img:
            return _has_alpha(img)
    except Exception:  # noqa: BLE001
        return False


def _flatten_alpha(img):
    """Composite a transparent image onto an opaque background that CONTRASTS
    with its visible pixels. llama.cpp decodes with stb_image at 3 channels,
    which drops alpha WITHOUT compositing: transparent pixels become their
    stored RGB — usually black — so black text on a transparent PNG arrived
    as "a completely solid black rectangle" (§4LM live probe V5). Light
    content (white text/logo) gets a dark background, everything else white."""
    from PIL import Image, ImageStat
    rgba = img.convert("RGBA")
    alpha = rgba.getchannel("A")
    try:
        lum = ImageStat.Stat(rgba.convert("L"), mask=alpha).mean[0]
    except Exception:  # noqa: BLE001 — a fully transparent image has no opaque pixels
        lum = 0.0
    bg = Image.new("RGB", rgba.size, (32, 32, 32) if lum > 160 else (255, 255, 255))
    bg.paste(rgba, mask=alpha)
    return bg


def _normalize_for_node(mime_type, file_bytes):
    """Return (mime, bytes) the vision node can decode natively.

    Node-safe formats pass through untouched — unless they carry
    transparency, which the node would drop (see `_flatten_alpha`).
    Everything else (webp, tiff, ...) is re-encoded to PNG — first frame
    only for animations. If Pillow is missing or cannot decode the bytes
    (e.g. SVG), the original data ships unchanged with a warning, so the
    request behaves exactly as it did before this guard existed instead of
    dying here.
    """
    if mime_type in _NODE_SAFE_MIMES and not _alpha_may_matter(mime_type, file_bytes):
        return mime_type, file_bytes
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(file_bytes)) as img:
            if (mime_type in _NODE_SAFE_MIMES and img.mode in ("RGBA", "LA")
                    and img.getchannel("A").getextrema()[0] == 255):
                # an alpha band that is fully opaque (most RGBA screenshots):
                # nothing to composite — ship the original, untouched (review)
                return mime_type, file_bytes
            # Bound the OUTPUT, not just the input: a 10 MB webp can decode
            # to a 100+ MB PNG. Same pixel budget as PDF rasterisation —
            # far above what vision models sample at. Resized BEFORE the
            # flatten, so the RGBA copies are made at the bounded size.
            w, h = img.size
            if w * h > _MAX_PDF_PAGE_PIXELS:
                scale = (_MAX_PDF_PAGE_PIXELS / (w * h)) ** 0.5
                # §4XC: a JPEG decodes straight at a reduced scale (draft)
                # instead of full size first; other formats are bounded by
                # the process-wide pixel cap (utils.host_paths)
                try:
                    img.draft(img.mode, (max(1, int(w * scale)), max(1, int(h * scale))))
                except Exception:  # noqa: BLE001 — not a JPEG / already loaded
                    pass
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
            if _has_alpha(img):
                img = _flatten_alpha(img)
            elif img.mode not in ("RGB", "L", "1"):
                # PNG cannot hold CMYK/YCbCr/etc.; palette and exotic modes
                # are flattened to RGB.
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
        pretty_log("Vision Transcode", f"{mime_type} → image/png (node-safe, opaque)", icon=Icons.TOOL_DEEP)
        return "image/png", buf.getvalue()
    except Exception as e:
        pretty_log("Vision Transcode",
                   f"cannot convert {mime_type} to PNG ({type(e).__name__}) — sending original bytes",
                   level="WARNING", icon=Icons.WARN)
        return mime_type, file_bytes


def _undecodable(mime_type, target) -> str:
    """The deterministic refusal for bytes the node cannot decode (SVG, HEIC,
    AVIF … after a failed transcode), or "". Shipping them anyway made the
    node answer 4xx and the tool say "the vision node is offline" — a false
    cause that invited a retry (§4LM)."""
    if mime_type in _NODE_SAFE_MIMES:
        return ""
    return (f"Error: '{target}' is {mime_type or 'an unknown image type'}, which the vision "
            "model cannot decode and which could not be converted. Do NOT retry; convert it "
            "to PNG first (e.g. execute: `convert in.svg out.png`, or cairosvg) and analyse that.")


#: §4QE (slack-55bbb388): hosts whose links are posts or pages, never the image
#: itself (their images live on CDN hosts — pbs.twimg.com, *.cdninstagram.com,
#: *.fbcdn.net). A Threads share link was fetched twice: 429, and the HTML it
#: would have returned is refused anyway.
_POST_HOSTS = ("threads.com", "threads.net", "x.com", "twitter.com", "instagram.com",
               "facebook.com", "fb.com", "fb.watch", "tiktok.com")
_FILE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff",
                  ".heic", ".avif", ".svg", ".pdf")
_PAGE_LINK_ADVICE = ("vision_analysis reads image or PDF files only — it cannot open a web "
                     "page or a social-media post. If your tools include `browser`, take "
                     "browser(operation='screenshot', url=…, out_path='shot.png') and run "
                     "vision_analysis on that file; otherwise ask the user to paste the post's "
                     "text or attach a screenshot.")


def _host(url) -> str:
    from urllib.parse import urlparse
    try:
        return (urlparse(str(url)).hostname or "").lower()
    except ValueError:
        return ""


def is_post_link(url) -> bool:
    """True for a post/page link on a known social host — never an image file."""
    from urllib.parse import urlparse
    host = _host(url)
    if not any(host == h or host.endswith("." + h) for h in _POST_HOSTS):
        return False
    try:
        path = urlparse(str(url)).path.lower()
    except ValueError:
        path = ""
    return not path.endswith(_FILE_SUFFIXES)


def _page_link_refusal(url) -> str:
    """The refusal for a post/page link on a known social host, or "" — said
    BEFORE the fetch, so no request leaves for a page vision can never read."""
    if not is_post_link(url):
        return ""
    host = _host(url)
    return (f"Error: '{url}' is a {host} post/page link, not an image file — nothing was "
            f"downloaded. Do NOT retry it or search for it. {_PAGE_LINK_ADVICE}")


def _site_refused(url, status: int) -> str:
    """A 4xx/5xx from the REMOTE site (§4QE): it used to surface as
    `Vision API Error: Client error '429 …'` — the vision model blamed for a
    download it never saw, and "too many requests" booked as transient, so the
    model retried. Only a REFUSAL gets the `STATUS: BLOCKED` head (no strike):
    a 404/410 is usually a URL the model guessed (§4PC), and a 5xx is a server
    fault that may clear — both stay ordinary failures."""
    host = _host(url) or "the site"
    never = "the vision model was never reached"
    if status in (404, 410):
        return (f"Error (HTTP {status}): there is no file at this URL on {host}; {never}. "
                f"Do not try variants — find the image's real URL or ask the user for the file.")
    if status >= 500:
        return (f"Error (HTTP {status}): {host} failed to serve the file (a server fault, which "
                f"may clear); {never}.")
    return (f"STATUS: BLOCKED (HTTP {status}) — {host} refused the download; {never}. "
            f"A retry from here will not pass. If the link is a web page or a post rather "
            f"than the image itself, {_PAGE_LINK_ADVICE}")


async def _normalize_for_node_async(mime_type, file_bytes):
    """Thread-dispatching wrapper: node-safe, opaque images skip the hop (the
    transparency check reads only the header); only an actual transcode
    (PIL decode+encode is CPU-bound) leaves the event loop."""
    if mime_type in _NODE_SAFE_MIMES and not _alpha_may_matter(mime_type, file_bytes):
        return mime_type, file_bytes
    return await asyncio.to_thread(_normalize_for_node, mime_type, file_bytes)

# Raster budget for PDF pages: the 50 MB *file* cap cannot bound get_pixmap —
# a KB-sized vector PDF declaring a 10000x10000pt page allocates
# (w*zoom)·(h*zoom)·3 bytes (1.2 GB at 2x) per page. Cap pixels instead and
# derive the zoom per page; A4 at 2x is ~2M px, so normal documents keep the
# full 2x quality.
_MAX_PDF_PAGE_PIXELS = 4_000_000


_ACTIONS = frozenset({"describe_picture", "verify_ui", "graph_analysis",
                      "extract_text_picture", "extract_text_pdf"})
# The short names the model reaches for, mapped to the action they mean (the
# old fall-through answered them all with a generic caption — `ocr` got no
# transcription, `verify` no verdict).
_ACTION_ALIASES = {
    "describe": "describe_picture", "describe_image": "describe_picture", "caption": "describe_picture",
    "analyze": "describe_picture", "analyse": "describe_picture",
    "ocr": "extract_text_picture", "extract_text": "extract_text_picture", "read_text": "extract_text_picture",
    "verify": "verify_ui", "check_ui": "verify_ui",
    "graph": "graph_analysis", "chart": "graph_analysis", "chart_analysis": "graph_analysis",
    "pdf": "extract_text_pdf", "extract_pdf": "extract_text_pdf",
}


async def tool_vision_analysis(action: str = None, target: str = None, llm_client=None, sandbox_dir: Path = None, tor_proxy: str = None, prompt: str = None, **kwargs):
    if not action or not target:
        return "SYSTEM ERROR: The 'action' and 'target' parameters are MANDATORY."
    # Normalize the action the same way prompt aliases are healed below:
    # "Verify_UI" / "verify-ui" must not silently fall into the generic
    # else-branch and return a caption where a verdict was asked for.
    action = str(action).strip().lower().replace("-", "_")
    action = _ACTION_ALIASES.get(action, action)
    # §4LM: an unknown action used to fall through to "Analyze the image."
    # and return a normal caption — `ocr` / `verify` got a description where
    # text or a verdict was asked for, and it still counted as a look.
    if action not in _ACTIONS:
        return ("SYSTEM ERROR: unknown vision_analysis action "
                f"'{action}'. Use one of: {', '.join(sorted(_ACTIONS))}.")
    # 72, not 30: the old cap cut real filenames mid-word in the operator
    # stream ("pinball_render_chec") — the target IS the signal here.
    pretty_log("Vision", f"{action} -> {str(target)[:72]}", icon=Icons.TOOL_DEEP)

    # Accept the aliases the model reaches for (same healing policy as
    # file_system): the custom instruction usually lands in one of these.
    if not prompt:
        prompt = (kwargs.get("question") or kwargs.get("query")
                  or kwargs.get("text") or kwargs.get("instruction") or None)

    # verify_ui is a targeted claim-check, not a caption — without the
    # question there is nothing to verify. Fail fast, before any file I/O.
    if action == "verify_ui" and not prompt:
        return (
            "SYSTEM ERROR: action='verify_ui' requires 'prompt' — the specific "
            "question or claim to check against the image. Example: "
            "prompt='Is the ball inside the main play area (left of the "
            "launcher channel), or still inside the channel? Give its "
            "approximate position.'"
        )

    # Strip these ONLY as a leading prefix — str.replace() would also clobber
    # the substring mid-path (e.g. "assets/sandbox/logo.png").
    _t = str(target)
    if _t.startswith("/api/download/"):
        _t = _t[len("/api/download/"):]
    if _t.startswith("/sandbox/"):
        _t = _t[len("/sandbox"):]  # keep the leading slash: /sandbox/x → /x
    target = _t

    # Fallback to native multimodal execution if no dedicated vision clients are configured

    is_url = str(target).lower().startswith("http://") or str(target).lower().startswith("https://")
    b64_images = []
    is_pdf = False
    pdf_total_pages = 0
    pdf_pages_analyzed = 0

    try:
        if is_url:
            # SSRF guard (shared): block internal/metadata hosts before fetch.
            from ..utils.helpers import url_ssrf_reason
            from ..utils.egress_guard import resolve_egress_proxy, socks5h as _eg_socks5h, async_client as _eg_client
            # Fail-closed like the download (§4P), and the guard WITHOUT a
            # host-side DNS lookup over Tor (§4LM): resolving first sent the
            # target's name to the local resolver in cleartext.
            proxy_url = resolve_egress_proxy(tor_proxy, target)
            proxy_url = _eg_socks5h(proxy_url)       # §4XC: any case of the scheme (SOCKS5:// slipped past)
            _ssrf_resolve = not bool(proxy_url)

            def _url_ssrf_reason(u):
                return url_ssrf_reason(u, resolve=_ssrf_resolve)
            _ssrf = _url_ssrf_reason(target)
            if _ssrf:
                return f"Error: {_ssrf}"
            _page = _page_link_refusal(target)
            if _page:
                return _page

            # Same 50 MB ceiling as the local-file branch — STREAM with a byte
            # cap so a multi-GB URL can't OOM the host before the cap is seen
            # (resp.content buffers the whole body regardless of size).
            MAX_VISION_BYTES = 50 * 1024 * 1024
            file_bytes = None
            content_type = ""
            # follow_redirects OFF + manual hop loop: every redirect Location
            # is re-validated against the SSRF guard before it is fetched. The
            # previous auto-follow meant a public URL 302-redirecting to
            # 127.0.0.1 / 169.254.169.254 / a LAN host bypassed the original-
            # URL check above — the exact hole closed in tool_download_file
            # (2026-07-07); vision never got that fix until now.
            async with _eg_client(proxy=proxy_url, follow_redirects=False, timeout=60.0) as client:   # §4XC
                cur_url = target
                for _hop in range(_MAX_DOWNLOAD_REDIRECTS + 1):
                    async with client.stream("GET", cur_url) as resp:
                        _next, _rerr = _download_redirect_target(
                            resp.status_code, resp.headers, cur_url, _url_ssrf_reason)
                        if _rerr:
                            return _rerr
                        if _next is not None:
                            cur_url = _next
                            # a short link (t.co, bit.ly) landing on a post host
                            _page = _page_link_refusal(cur_url)
                            if _page:
                                return _page
                            continue  # closes this stream, fetches the validated hop
                        if resp.status_code >= 400:
                            from .outcome import ToolOutcome
                            return ToolOutcome.failed(_site_refused(cur_url, resp.status_code),
                                                      world_changed=False,
                                                      reason_code="vision_site_refused")
                        _cl = resp.headers.get("content-length")
                        try:
                            if _cl and int(_cl) > MAX_VISION_BYTES:
                                return f"Error: '{target}' is {int(_cl)//(1024*1024)} MB; vision refuses files >{MAX_VISION_BYTES//(1024*1024)} MB to avoid host OOM."
                        except (TypeError, ValueError):
                            pass  # garbage Content-Length — the streamed cap below still applies
                        _buf = bytearray()
                        async for _chunk in resp.aiter_bytes():
                            _buf.extend(_chunk)
                            if len(_buf) > MAX_VISION_BYTES:
                                return f"Error: '{target}' exceeds the {MAX_VISION_BYTES//(1024*1024)} MB vision cap (server omitted/exceeded Content-Length)."
                        file_bytes = bytes(_buf)
                        content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                        break
                else:
                    return "Error: too many redirects while fetching the image (possible redirect loop)."
            is_pdf = (content_type == "application/pdf"
                      or target.lower().split('?')[0].endswith('.pdf')
                      or (file_bytes or b"")[:5] == b"%PDF-")
            if not is_pdf:
                # Type from CONTENT first, header second — same policy the
                # local branch got in the hardening pass but the URL branch
                # never did: a server answering with a wrong/absent
                # Content-Type used to ship arbitrary bytes (HTML error page)
                # to the vision model to hallucinate over.
                _sniffed = _sniff_image_mime(file_bytes[:16] if isinstance(file_bytes, (bytes, bytearray)) else b"")
                if _sniffed:
                    content_type = _sniffed
                elif content_type in ("text/html", "application/xhtml+xml"):
                    # §4QE: say what it IS — a page — and what to do instead
                    return (f"Error: '{target}' is a web page ({content_type}), not an image "
                            f"or PDF. Do NOT retry it. {_PAGE_LINK_ADVICE}")
                elif not content_type.startswith("image/"):
                    return f"Error: '{target}' returned content-type '{content_type or 'unknown'}', not an image or PDF."
                elif content_type in _SNIFFABLE_MIMES:
                    # Header claims a sniffable raster type but the bytes carry
                    # no image signature — mislabeled response, refuse it.
                    return (f"Error: '{target}' claims content-type '{content_type}' but the "
                            f"downloaded bytes carry no image signature — refusing to send "
                            f"non-image data to the vision model.")
                content_type, _norm_bytes = await _normalize_for_node_async(content_type, file_bytes)
                _bad = _undecodable(content_type, target)
                if _bad:
                    return _bad
                b64_images.append((content_type, base64.b64encode(_norm_bytes).decode("utf-8")))
        else:
            path = _get_safe_path(sandbox_dir, target)
            # Root fallback: when a project is active, sandbox_dir is scoped to
            # <root>/projects/<id>/, but the image may have been written by a
            # tool that stays at the sandbox root (e.g. browser screenshots).
            # As a READ-only tool, vision can safely look at the root too, so
            # it finds images regardless of which tool produced them.
            if not path.exists() and sandbox_dir is not None and Path(sandbox_dir).parent.name == "projects":
                root_path = _get_safe_path(Path(sandbox_dir).parent.parent, target)
                if root_path.exists():
                    path = root_path
            if not path.exists() and sandbox_dir is not None:
                # §5BG: the other spellings the image tool accepts (a macOS screenshot's no-break space, a
                # render's bare name after its project was closed) — the same file must open here too
                from .image_gen import _resolve_reference
                try:
                    path = await asyncio.to_thread(_resolve_reference, target, sandbox_dir)
                except (ValueError, OSError):
                    pass
            if not path.exists():
                pretty_log("Vision Error", f"not found: {str(target)[:72]}", level="WARNING", icon=Icons.WARN)
                return f"Error: File '{target}' not found. Use the `file_system` tool with operation='list_files' to check the sandbox directory."

            # Hard cap PDFs / images at 50 MB. Without this an attacker
            # (or the model itself) could feed a 1 GB PDF and OOM the host —
            # PyMuPDF's get_pixmap rasterises pages at 2× zoom into JPEG.
            MAX_VISION_BYTES = 50 * 1024 * 1024
            # §4XC M3: ONE open — no symlink at any component below the
            # sandbox root, a regular file only, at most cap+1 bytes. The old
            # `path.stat()` then `path.read_bytes()` re-walked the path: a
            # container loop swapping `shot.png` for a link between the two
            # described a host file to the model, or read /dev/zero unbounded.
            from ..utils.host_paths import read_capped, sandbox_boundary
            try:
                file_bytes = await asyncio.to_thread(
                    read_capped, path, MAX_VISION_BYTES + 1, root=sandbox_boundary(sandbox_dir))
            except (OSError, ValueError) as _rx:
                pretty_log("Vision Error", f"unsafe or unreadable: {str(target)[:60]}",
                           level="WARNING", icon=Icons.WARN)
                return (f"Error: '{target}' could not be read as a regular file inside the sandbox "
                        f"({_rx.__class__.__name__}) — a symbolic link, a device or a FIFO is refused.")
            if len(file_bytes) > MAX_VISION_BYTES:
                return (f"Error: '{target}' is over {MAX_VISION_BYTES // (1024*1024)} MB; vision tool "
                        f"refuses files >{MAX_VISION_BYTES // (1024*1024)} MB to avoid host OOM.")
            is_pdf = (str(path).lower().endswith('.pdf')
                      or (file_bytes or b"")[:5] == b"%PDF-")
            if not is_pdf:
                # Type from CONTENT first (magic bytes), the ORIGINAL target
                # name second — sniffing catches images with a wrong/absent
                # extension, and the name check keeps odd-but-legit types
                # (e.g. SVG) working. A file that is neither is refused
                # instead of being labelled image/jpeg and shipped to the
                # vision model to hallucinate over.
                mime_type = _sniff_image_mime(file_bytes[:16] if isinstance(file_bytes, (bytes, bytearray)) else b"")
                if not mime_type:
                    mime_type, _ = mimetypes.guess_type(str(target))
                    if not mime_type or not mime_type.startswith("image/"):
                        return (
                            f"Error: '{target}' does not look like an image (no image "
                            f"signature; guessed type: {mime_type or 'unknown'}). "
                            f"vision_analysis reads images and PDFs — for a text file "
                            f"use file_system(operation='read') instead."
                        )
                mime_type, _norm_bytes = await _normalize_for_node_async(mime_type, file_bytes)
                _bad = _undecodable(mime_type, target)
                if _bad:
                    return _bad
                b64_images.append((mime_type, base64.b64encode(_norm_bytes).decode("utf-8")))

        # PDF rasterisation is gated on the file ACTUALLY being a PDF.
        # Previously `action='extract_text_pdf'` forced this branch for ANY
        # target, so calling it on an image REPLACED the already-extracted
        # image data with a doomed pymupdf parse — the working analysis was
        # thrown away. For a non-PDF target that action is now just a prompt
        # choice (OCR-style extraction over the image).
        if is_pdf:
            try:
                import pymupdf
                def _process_pdf():
                    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
                    try:
                        total = len(doc)
                        imgs = []
                        for i in range(min(total, 10)): # 10 pages max to protect context
                            page = doc.load_page(i)
                            # Zoom from a PIXEL budget, not a fixed 2x (see
                            # _MAX_PDF_PAGE_PIXELS): caps the raster allocation
                            # per page regardless of declared page size.
                            _pts = max(1.0, float(page.rect.width) * float(page.rect.height))
                            _zoom = min(2.0, (_MAX_PDF_PAGE_PIXELS / _pts) ** 0.5)
                            pix = page.get_pixmap(matrix=pymupdf.Matrix(_zoom, _zoom))
                            imgs.append(("image/jpeg", base64.b64encode(pix.tobytes("jpeg")).decode('utf-8')))
                        return imgs, total
                    finally:
                        doc.close()
                b64_images, pdf_total_pages = await asyncio.to_thread(_process_pdf)
                pdf_pages_analyzed = len(b64_images)
            except ImportError:
                return "Error: PyMuPDF is not installed."
            except Exception as e:
                return f"Error processing PDF: {e}"

        if not b64_images:
            return "Error: No valid image data extracted."

        sys_prompt = "You are an advanced Vision AI. Analyze the images carefully and provide the exact requested information."
        if action == "graph_analysis":
            default_prompt = "Analyze this graph/chart. Extract key data points, trends, legends, and conclusions."
        elif action == "describe_picture":
            default_prompt = "Describe this image in high detail. Mention objects, text, people, colors, and layout."
        elif action == "extract_text_picture":
            default_prompt = "Extract all text from this image exactly as written (OCR)."
        elif action == "extract_text_pdf":
            default_prompt = "Extract all text and describe any diagrams from these document pages exactly as written."
        else:
            default_prompt = "Analyze the image."

        if action == "verify_ui":
            # Verdict-shaped: the caller's question is answered strictly from
            # the pixels, in a fixed JSON schema, so the answer can feed both
            # the agent's own loop and the verifier's evidence set. A generic
            # caption structurally cannot do this — the 2026-07-31 pinball
            # session burned 5 describe_picture round-trips inferring a
            # yes/no from prose (and the late verifier refuted the turn
            # because the coordinates it claimed were "not found in the
            # vision" output).
            sys_prompt = (
                "You are a meticulous UI auditor. Judge ONLY what is actually "
                "visible in the image(s) — never what the caller hopes or "
                "expects to see."
            )
            final_prompt = (
                "Answer the QUESTION strictly from the pixels of the image(s).\n\n"
                f"QUESTION:\n{prompt}\n\n"
                "Respond ONLY with a JSON object:\n"
                "{\n"
                '  "answer": "YES" | "NO" | "UNCERTAIN" | "<the specific value asked for>",\n'
                '  "confidence": 0.0-1.0,\n'
                '  "evidence": "one sentence describing exactly what you see that supports the answer",\n'
                '  "details": "positions/coordinates/colors/text relevant to the question, if applicable",\n'
                # §4XO run 2 (assembly task): the look saw "some triangles appear mis-oriented/stretched (rendering
                # artifacts)" in `details` and still said false ("false only when the content is present") — the
                # model trusted the verdict and shipped run 1's torn terrain again; run 4: "blocks over blue gaps" (sky
                # through missing top faces) was described and still false — see-through surfaces are named
                # §4VK: a verdict the reply can be checked against, whatever way the question was put —
                # 16faf8b4 replied "the engine UI renders" after this check had seen a solid black window
                '  "shows_problem": true | false\n'
                "}\n"
                "`shows_problem` is true when the image does NOT show what the question is checking for: an "
                "unexpected error or crash, a blank / black / empty area where that content should be, a "
                "loading screen or spinner still showing, or the thing asked about not there at all (no "
                "window, a different page). An error, empty or loading screen that IS what the question asks "
                "to see is not a problem. It is ALSO true when what was asked about is there but drawn wrong: "
                "torn, stretched or missing triangles / faces, holes where the sky or background shows THROUGH a "
                "surface that should be solid (ground, walls), garbled geometry, flicker bands or other "
                "rendering defects — name the defect in `evidence`. False only when the content asked about is "
                "visibly present and drawn cleanly.\n"
                "If the image cannot answer the question (blank frame, loading "
                "screen, a start MENU instead of the running app), answer "
                "UNCERTAIN and say why in `evidence` — do NOT guess."
            )
        else:
            final_prompt = prompt if prompt else default_prompt
        if _VISION_NO_THINK:
            final_prompt += "\n\n/no_think"

        content_array = [{"type": "text", "text": final_prompt}]
        for mime, b64 in b64_images:
            content_array.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        payload = {
            "model": "default", # Will be overridden in routing
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content_array}
            ],
            "temperature": 0.1,
            "max_tokens": 4096
        }
        if _VISION_NO_THINK:
            # Hard-switch companion to the /no_think soft-switch above —
            # without it a thinking vision model spends the whole budget on
            # the <think> prelude and content comes back empty (the exact
            # silent failure that kept the verifier's VISUAL gate inert, and
            # that emptied five of six live captions on 2026-09-24).
            payload["chat_template_kwargs"] = _no_think_kwargs()

        # Bounded (§4LM): the vision node is the single main llama slot, and
        # the client default is 1200 s. A no-think caption takes seconds; a
        # 4096-token cap hit ~45 s.
        # §5BA: queue_wait — a batch of pictures waits its turn on the node as long as the line needs
        resp_data = await llm_client.chat_completion(payload, use_vision=True, timeout=_VISION_TIMEOUT_S, queue_wait=True)
        # `.get("content", "")` returns None when the key exists with a null
        # value (some OpenAI-compatible servers do that) → the concat below
        # would TypeError and a SUCCESS gets reported as an error. Coerce.
        analysis = (resp_data["choices"][0]["message"].get("content") or "")
        # §4YI: the node's reasoning ran into its answer — the answer is what follows the tag (not one quoted from the
        # picture: "`if '</think>' in s:`")
        analysis = re.split(r"(?<![`'\"\w])</think>(?![`'\"])", analysis)[-1].lstrip() if (
            "</think>" in analysis and "<think>" not in analysis) else analysis
        # An empty answer must not ship under a success banner: live req
        # 2c5ec4b5 got "" back from a contended node and the agent had to
        # NOTICE the emptiness itself before retrying (57s lost). Name the
        # failure so the retry decision has signal — and name the RIGHT
        # failure: an empty answer whose generation stopped on the token
        # cap (`finish_reason == "length"`) is the model thinking past its
        # budget, which a retry of the same call reproduces exactly (live
        # 2026-09-24: 44 s × 5 retries on one request). Only an empty
        # answer that did NOT hit the cap is contention worth one retry.
        if not analysis.strip():
            from .outcome import ToolOutcome
            pretty_log("Vision Error", f"EMPTY answer for {str(target)[:72]}"
                       + (" (token cap)" if _hit_token_cap(resp_data) else ""),
                       level="WARNING", icon=Icons.WARN)
            if _hit_token_cap(resp_data):
                return ToolOutcome.failed(
                    "Vision API Error: the vision model spent its whole token "
                    "budget reasoning and returned NO answer (finish_reason="
                    "length). Do NOT retry this call — the same call gives "
                    "the same result. You have NOT seen this image: tell the "
                    "user it could not be read, and do not describe its content.",
                    world_changed=False, reason_code="vision_thinking_cap")
            return ToolOutcome.failed(
                "Vision API Error: the vision node returned an EMPTY result "
                "(node contention or truncation — the image itself was "
                "readable). Retry the same call once; if it stays empty, "
                "the node is unhealthy.",
                world_changed=False, reason_code="vision_empty_result")
        # Truncation must never be silent (same policy as file listings): a
        # 50-page PDF analysed as if complete misleads every downstream step.
        page_note = ("\nNOTE: this answer was cut at the model's token cap — it may be incomplete."
                     if _hit_token_cap(resp_data) else "")
        if pdf_total_pages > pdf_pages_analyzed:
            _rest = (f"download it first (file_system operation='download', url='{target}'), then "
                     f"use file_system(operation='read_chunked', path=<the saved file>, "
                     f"page={pdf_pages_analyzed + 1})" if is_url else
                     f"use file_system(operation='read_chunked', path='{target}', "
                     f"page={pdf_pages_analyzed + 1})")
            page_note += (
                f"\nNOTE: this PDF has {pdf_total_pages} pages; only the first "
                f"{pdf_pages_analyzed} were analyzed. For the rest, {_rest} "
                f"or knowledge_base ingestion."
            )
        # §4LM: a caption is CONTENT — it may quote "Traceback", "EXIT CODE: 2"
        # or "SYSTEM ERROR" off a screenshot. Declared OK so no text sniffer
        # re-reads a description of an error as this call failing.
        from .outcome import ToolOutcome
        if action == "verify_ui":
            if not _has_verdict(analysis) and _hit_token_cap(resp_data):
                # review: reasoning to the cap reproduces on a retry — the thinking-cap rule, not "retry once"
                return ToolOutcome.failed(
                    "Vision API Error: the vision model spent its whole token budget reasoning and returned NO "
                    "verdict (finish_reason=length). Do NOT retry this call — the same call gives the same result. "
                    "You have NOT got an answer: say the picture could not be checked.",
                    world_changed=False, reason_code="vision_thinking_cap")
            if not _has_verdict(analysis):
                # §4XO run 4 (trees task): the node answered with 4,000+ chars of its own reasoning ("Thinking
                # Process: …") and no JSON verdict; shipped as OK, the model read "cut off midway but confirmed"
                pretty_log("Vision Error", f"verify_ui answered without a verdict for {str(target)[:60]}",
                           level="WARNING", icon=Icons.WARN)
                return ToolOutcome.failed(
                    "Vision API Error: verify_ui got NO verdict — the vision model answered with its reasoning "
                    "instead of the JSON answer. You have NOT got an answer to the question: do not read one into "
                    "it. Retry the same call once; if it fails again, say the picture could "
                    "not be checked.", world_changed=False, reason_code="vision_no_verdict")
            _log_verdict(target, analysis)                         # §4XQ-8: the answer, in the durable log
            if _shows_problem(analysis):
                _n_no = _count_problem_look()
                # §4XO run 4 (player task): vision said "garbled: large flat faces float over an empty blue void";
                # the model thought "the tests read the actual data, so the code is correct" and closed the task
                # §4XO run 8: replayed on the live model (trees step, 6 samples per arm): the old last sentence led
                # to an investigation 3/6 ("preview lighting, accept it" otherwise), this one 6/6
                page_note += ("\nNOTE: this check SAW A PROBLEM. Tests that read data or a clean page load do not "
                              "clear it — they passed on broken renders before. Do not explain it away: a guessed "
                              "harmless cause (lighting, a preview page, transparency, the camera angle) is not a "
                              "check, and a look from another viewpoint does not clear it. Find the cause (read the "
                              "code that draws it, or measure the pixels), then fix it and look again from the SAME "
                              "view, or report it as not working.")
                if _n_no >= REPEAT_NO_LOOKS:
                    # §4XQ-6 (reqs c43fa313, 07657b05: 6+ looks said "no animals" / "no flame" while a pixel count
                    # saw 10,917 cow pixels and the cause was a gravity line — 15 minutes of looking again)
                    page_note += (f"\nNOTE: {_n_no} looks this request saw a problem. Another look will not tell "
                                  "you why: MEASURE the state instead — log the object's positions or values over a "
                                  "few frames, read the pixel at its projected point, or draw one big solid test "
                                  "shape — and read the code behind the assumption you are making.")
            return ToolOutcome.ok("UI VERIFICATION RESULT (judged from pixels only):\n" + analysis + page_note,
                                  world_changed=False)
        # Moment-of-use steer (same pattern as browser's PRE_INTERACTION /
        # RENDER_CHECK lines): the prompt-level guidance loses to habit and
        # to auto-learned lessons that embed the old caption workflow — a
        # tip on the RESULT lands exactly when the agent is mid-decision.
        # Only for bare describe_picture: a caller-supplied prompt already
        # targeted the question.
        tip = ""
        if action == "describe_picture" and not prompt:
            tip = (
                "\nTIP: if you were checking for something SPECIFIC (does X "
                "render? is the ball past the wall?), call "
                "action='verify_ui' with prompt='<your exact question>' — "
                "it returns a JSON verdict {answer, confidence, evidence, "
                "details} instead of a caption that may omit the detail "
                "you need."
            )
        return ToolOutcome.ok("VISION ANALYSIS RESULT:\n" + analysis + page_note + tip, world_changed=False)

    except Exception as e:
        pretty_log("Vision Error", str(e), level="ERROR", icon=Icons.FAIL)
        from .outcome import ToolOutcome
        # The head is `Vision API Error:`, so `result_is_failure`'s anchored
        # `Error\b` never matches — 4 live hard failures reached the loop as
        # clean successes: no strike, no guard record, a competence SUCCESS
        # and world-changed credit.
        from ..core.llm import NodeSaturated
        _which = f"NOT READ: {str(target)[:300]}. "
        if isinstance(e, NodeSaturated):
            # §5BA: "offline … does not support images" sent the model away from a node that only had a line
            return ToolOutcome.failed(
                f"Vision API Error: {_which}{e}. The picture is fine. Call vision_analysis again with this same target "
                "when the other pictures of this batch have their answers; do not describe it before that.",
                world_changed=False, reason_code="vision_node_busy")
        return ToolOutcome.failed(f"Vision API Error: {_which}{e}",
                                  world_changed=False,
                                  reason_code="vision_call_failed")
