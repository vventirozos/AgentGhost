// Copied word for word from ../app.js: what a reply may draw, what is hidden from it, and what the voice says.
// Never edit here: change app.js and copy. tests/test_interface_dash.py fails when the two differ.

function _ownApiUrl(u, prefix = '/api/') {
    try {
        const p = new URL(String(u || ''), window.location.href);
        if (p.origin !== window.location.origin) return null;
        return p.pathname.startsWith(prefix) ? p : null;
    } catch (e) { return null; }
}

const _PURIFY_CONFIG = {
    FORBID_TAGS: ['form', 'button', 'select', 'textarea', 'option',
                  'picture', 'source', 'video', 'audio', 'track',
                  'image', 'use', 'feimage', 'object', 'embed', 'iframe',
                  'link', 'meta', 'base'],
    FORBID_ATTR: ['action', 'formaction', 'srcset', 'poster', 'background',
                  'style', 'ping', 'xlink:href'],
};

function _neutraliseRemoteImages(html) {
    const t = document.createElement('template');
    t.innerHTML = html;
    // a GFM task list is the only input a reply may carry (a checkbox,
    // disabled); `type=image` fetches, a text box is a phishing form
    t.content.querySelectorAll('input').forEach((el) => {
        if ((el.getAttribute('type') || '').toLowerCase() !== 'checkbox') el.remove();
        else el.setAttribute('disabled', '');
    });
    t.content.querySelectorAll('img').forEach((img) => {
        const src = img.getAttribute('src') || '';
        if (_ownApiUrl(src, '/api/download/')
                && !/\.(png|jpe?g|gif|webp|avif|bmp)$/i.test(src.split(/[?#]/)[0])) {
            // §4OJ: a reply that wrote a NON-image file as `![x](/api/download/notes.md)`
            // drew a broken-image badge; it is a file link
            const link = document.createElement('a');
            link.setAttribute('href', src);
            link.textContent = img.getAttribute('alt') || decodeURIComponent(src.split('/').pop().split(/[?#]/)[0]);
            img.replaceWith(link);
            return;
        }
        if (/^data:image\//i.test(src) || _ownApiUrl(src, '/api/download/')) return;
        const label = `🖼 ${img.getAttribute('alt') || 'remote image'} (not loaded)`;
        let scheme = '';
        try { scheme = new URL(src, window.location.href).protocol; } catch (e) { scheme = ''; }
        if (scheme !== 'http:' && scheme !== 'https:') {
            // a `data:text/html` or other non-web source is no link to open: text only
            img.replaceWith(document.createTextNode(label));
            return;
        }
        const a = document.createElement('a');
        a.setAttribute('href', src);
        a.setAttribute('rel', 'noopener noreferrer');
        a.setAttribute('target', '_blank');
        a.textContent = label;
        img.replaceWith(a);
    });
    return t.innerHTML;
}

function renderMarkdown(text) {
    const raw = String(text ?? "");
    if (window.marked && window.DOMPurify) {
        try {
            return _neutraliseRemoteImages(
                window.DOMPurify.sanitize(window.marked.parse(raw), _PURIFY_CONFIG));
        } catch (e) {
            console.warn('markdown render failed, falling back to text', e);
        }
    }
    // Fallback: HTML-escape, then keep the line structure — the comment
    // above promised <p>/<br> for two months while the code returned the
    // bare escaped text, so a sanitizer load failure collapsed every reply
    // into one paragraph (2026-09-11).
    const escaped = raw
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    return '<p>' + escaped.replace(/\r?\n/g, '<br>') + '</p>';
}

function _stripInternalTags(text, keepLen = 0) {
    const tags = (t) => t
        .replace(/<think>[\s\S]*?<\/think>/gi, '')   // closed reasoning
        .replace(/<think>[\s\S]*$/i, '')             // unclosed (still streaming)
        .replace(/<tool_call[\s\S]*?(?:<\/tool_call>|$)/gi, '');
    const s = String(text ?? "");
    const n = Math.min(Math.max(0, Number(keepLen) || 0), s.length);
    return (tags(s.slice(0, n)) + _stripOrphanThinkClose(tags(s.slice(n)))).trim();
}

function _stripOrphanThinkClose(text) {
    const s = String(text ?? "");
    // a raw-JSON body (it opens with a left brace) is a tool call, not prose
    if (!/<\/think/i.test(s) || s.trimStart().charAt(0) === "\u007B") return s;
    const fences = [];
    const shield = (m) => { fences.push(m); return `\u0000FENCE${fences.length - 1}\u0000`; };
    const shielded = s.replace(/```[\s\S]*?```/g, shield).replace(/~~~[\s\S]*?~~~/g, shield);
    let out = shielded.replace(/^[\s\S]*?(?:^|\n)<\/think(?:ing)?[ \t]*>[ \t]*\r?\n[ \t]*\r?\n/i, '');
    for (let i = fences.length - 1; i >= 0; i--) out = out.split(`\u0000FENCE${i}\u0000`).join(fences[i]);
    return out;
}

function _stripRawOrphanReasoning(text) {
    const s = String(text ?? "");
    if (!/<\/think/i.test(s)) return s;
    const m = s.match(/^([\s\S]*?)(?:^|\n)<\/think(?:ing)?[ \t]*>[ \t]*(?:\r?\n[ \t]*\r?\n|\r?\n(?=[ \t]*<(?:tool_call\b|tool\b|function\b)))/i);
    if (!m || /<(?:tool_call|tool|function|think)\b|```|~~~/i.test(m[1])) return s;
    return s.slice(m[0].length);
}

function _historyContent(text, prefixLen) {
    const s = String(text ?? "");
    const n = Math.min(Math.max(0, Number(prefixLen) || 0), s.length);
    return s.slice(0, n) + _stripRawOrphanReasoning(s.slice(n));
}

function _stripSourcesList(text) {
    return String(text ?? "").replace(/(^|\n)[ \t]*(?:Sources:|Search results used \(pages not opened\):)[ \t]*\n(?:[ \t]*- [^\n]*(?:\n|$))*/g, "$1");
}

const SPEECH_CHUNK_UNITS = 3;

const SPEECH_CHUNK_CHARS = 300;

const _SPEECH_FENCE_OPEN = /(^|\n)[ \t]*(?:`{3,}(?=[^`\n]*(?:\n|$))|~{3,})[\s\S]*$/;

function _speechStrip(text, live = false) {
    let s = String(text ?? "").replace(/<think>[\s\S]*?<\/think>|<think>[\s\S]*$|<tool_call[\s\S]*?(?:<\/tool_call>|$)/gi, "");
    if (!live) s = _stripSourcesList(s);
    // Code is never read aloud. A fence opens a line (``` with no backtick after
    // it on that line, or ~~~) and the same mark, at least as long, closes it.
    const close = live ? "(?=\\n)" : "(?=\\n|$)";
    s = s.replace(new RegExp("(^|\\n)[ \\t]*(`{3,})[^`\\n]*\\n(?:[\\s\\S]*?\\n)?[ \\t]*\\2`*[ \\t]*" + close, "g"), "$1")
         .replace(new RegExp("(^|\\n)[ \\t]*(~{3,})[^\\n]*\\n(?:[\\s\\S]*?\\n)?[ \\t]*\\2~*[ \\t]*" + close, "g"), "$1");
    if (!live) s = s.replace(_SPEECH_FENCE_OPEN, "$1");                   // a block the reply never closed
    return s.replace(/<[^>]+>|!\[[^\]\n]*\]\([^)\n]*\)|\*|_|#/g, "");
}

function _speechProse(text) {
    let s = String(text ?? "");
    for (let i = 0; i < 4; i++) {       // until nothing changes: a tidy can space out a dash the swaps then see
        const next = _speechProsePass(s);
        if (next === s) break;
        s = next;
    }
    s = s.trim();
    return /[\p{L}\p{N}]/u.test(s) ? s : "";
}

function _speechProsePass(text) {
    return text
        .replace(/[`\u200B]+/g, "")                            // code ticks; _speechLive's mid-line mark
        .replace(/!\[[^\]]*\]\([^)]*\)/g, " ")                 // an image says nothing
        .replace(/\[([^\]]*)\]\([^)\s]*\)/g, "$1")             // a link says its label
        .replace(/[\[\]]/g, "")
        .replace(/\s*[()]\s*/g, ", ")                          // an aside is set off by commas
        .replace(/(?:\.{3,}|…)(?=\s*$)/g, ".")                 // an ellipsis that ends the text,
        .replace(/(?:\.{3,}|…)(?=\s+(?!I\b)[A-Z])/g, ".")      // or comes before a capital, ends a sentence;
        .replace(/\s*(?:\.{3,}|…)\s*/g, ", ")                  // any other is a pause
        .replace(/\s*[—―]\s*/g, ", ")                          // em dash
        .replace(/\s+–\s+/g, ", ")                             // en dash between spaces ("1990–2000" stays)
        .replace(/(?<![\d\s])\s+-\s+(?![\d\s])/g, ", ")        // a hyphen as a dash ("5 - 3" stays)
        .replace(/\s+/g, " ")
        .replace(/\s+,/g, ",")                                 // tidy what the swaps leave
        .replace(/,(?:\s*,)+/g, ",")
        .replace(/,\s*([.?!;:])/g, "$1")
        .replace(/([.?!;:])\s*,/g, "$1 ")
        .replace(/([?!])\s*\.(?!\.)/g, "$1")
        .replace(/^[\s,]+|[\s,]+$/g, "")
        .replace(/\s+/g, " ");
}

function _speechUnits(clean, final) {
    const units = [];
    const n = clean.length;
    let start = 0, depth = 0, target = false;
    const skipMark = (at) => { const m = clean.slice(at, at + 12).match(/^[ \t]*(?:[-+•]|\d{1,3}[.)])[ \t]+/); return m ? at + m[0].length : at; };
    start = skipMark(0);
    const push = (endText, next, para) => {
        const text = clean.slice(start, endText).trim();
        if (text) units.push({ text, end: next, para });
        else if (para && units.length) units[units.length - 1].para = true;
        start = next;
    };
    for (let i = 0; i < n; i++) {
        const ch = clean[i];
        if (ch === '\n') {
            let j = i;
            while (j < n && /\s/.test(clean[j])) j++;
            push(i, j, (clean.slice(i, j).match(/\n/g) || []).length >= 2);
            depth = 0; target = false;
            start = skipMark(j);
            i = start - 1;
            continue;
        }
        if (ch === '[') { depth++; continue; }
        if (ch === ']' && depth > 0) { depth--; continue; }
        if (ch === '(' && clean[i - 1] === ']') { target = true; continue; }
        if (ch === ')' && target) { target = false; continue; }
        const stop = ch === '?' || ch === '!' || (ch === '.' && clean[i - 1] !== '.' && clean[i + 1] !== '.');
        if (!stop || depth > 0 || target) continue;
        let k = i + 1;
        while (k < n && /[?!]/.test(clean[k])) k++;
        while (k < n && /["'”’)\]]/.test(clean[k])) k++;
        if (k >= n || (clean[k] !== ' ' && clean[k] !== '\t')) continue;   // not yet, or "3.5", or a newline next
        let j = k;
        while (j < n && (clean[j] === ' ' || clean[j] === '\t')) j++;
        if (j < n && clean[j] === '\n') continue;                           // the line end takes it
        push(k, j, false);
        i = j - 1;
    }
    if (final && start < n) push(n, n, true);
    return units;
}

function _speechTake(clean, firstSaid, final) {
    const chunks = [];
    let used = 0, group = [], len = 0, groupEnd = 0;
    const emit = () => {
        const parts = group.map((t, i) => (i < group.length - 1 && !/[.?!:;,…]["'”’)\]]*$/.test(t)) ? t + "." : t);
        const said = _speechProse(parts.join(" "));
        if (said) { chunks.push(said); firstSaid = true; }
        used = groupEnd;
        group = []; len = 0;
    };
    for (const u of _speechUnits(clean, final)) {
        if (/[\p{L}\p{N}]/u.test(u.text)) {
            if (group.length && len + 1 + u.text.length > SPEECH_CHUNK_CHARS) emit();
            group.push(u.text);
            len += (len ? 1 : 0) + u.text.length;
        }
        groupEnd = u.end;
        if (!group.length) { used = u.end; continue; }               // nothing to say in it
        if (!firstSaid || group.length >= SPEECH_CHUNK_UNITS || u.para) emit();
    }
    if (final && group.length) emit();
    return { chunks, used, firstSaid };
}

function _speechLive(buffer, firstSaid) {
    // Reasoning or a call still open: nothing from its opener on is said yet
    // (sendMessage does not even call this then; the cut keeps it so anyway).
    const raw = String(buffer ?? "");
    const opens = [];
    const think = raw.lastIndexOf('<think>'), call = raw.lastIndexOf('<tool_call');
    if (think > raw.lastIndexOf('</think>')) opens.push(think);
    if (call > raw.lastIndexOf('</tool_call>')) opens.push(call);
    const cut = opens.length ? Math.min(...opens) : raw.length;
    const clean = _speechStrip(raw.slice(0, cut), true);
    const holds = [clean.search(/(^|\n)[ \t]*(?:Sources:|Search results used \(pages not opened\):)[ \t]*(?=\n|$)/),
                   clean.search(_SPEECH_FENCE_OPEN)].filter(i => i >= 0);  // a code block still open
    const took = _speechTake(holds.length ? clean.slice(0, Math.min(...holds)) : clean, firstSaid, false);
    let rest = raw;
    if (took.used > 0) {
        // Cut after a sentence, the rest starts mid-line: a zero-width space keeps
        // its "```", "- " or "Sources:" from reading as the start of a line.
        const nl = clean.lastIndexOf('\n', took.used - 1);
        rest = (/\S/.test(clean.slice(nl + 1, took.used)) ? "\u200B" : "") + clean.substring(took.used) + raw.slice(cut);
    }
    return { chunks: took.chunks, rest, firstSaid: took.firstSaid };
}

function _speechChunks(text, firstSaid = false) {
    return _speechTake(_speechStrip(text), firstSaid, true).chunks;
}

function _heldSpeech(buffer, text, prefixLen, firstSaid = false) {
    const s = String(text ?? "");
    const n = Math.min(Math.max(0, Number(prefixLen) || 0), s.length);
    const tail = _speechChunks(buffer, firstSaid);
    return [...tail, ..._speechChunks(_stripInternalTags(s.slice(n)), firstSaid || tail.length > 0)];
}

async function _httpError(response, prefix) {
    let body = null;
    try { body = await response.json(); } catch (e) { body = null; }
    let msg = '';
    if (body && typeof body === 'object') {
        const d = body.error || body.detail;
        msg = typeof d === 'string' ? d : (d ? JSON.stringify(d) : '');
    }
    if (!msg) msg = `HTTP ${response.status}`;
    const err = new Error(prefix ? `${prefix}: ${msg}` : msg);
    err.status = response.status;
    return err;
}

const _CANCEL_NOTE_RE = /_\(Turn cancelled: [^\n]*\.\)_(?: No output was produced before the cancellation\.)?\s*$/;
function _isCleanReply(text) {
    return typeof text === 'string' && !!text.trim() && !_CANCEL_NOTE_RE.test(text);
}

const _STOP_WORD_RE = /^(?:stop|cancel|abort|σταματα|σταματησε|ακυρο|ακυρωσε)[\s.!]*$/u;
const _HOLD_WORD_RE = /(?<![\p{L}\p{N}_])(?:no|nope|cancel|stop|wait|hold\s+on|abort|οχι|μην|μη|ακυρο|ακυρωσε|σταματα|περιμενε)(?![\p{L}\p{N}_])/u;
function _foldText(text) {
    return String(text || '').normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/ς/g, 'σ');
}

function _holdWordIn(text) {
    const f = _foldText(text).trim();
    const stop = f.match(_STOP_WORD_RE);
    if (stop) return f.replace(/[\s.!]+$/, '');
    const words = f.match(new RegExp(_HOLD_WORD_RE.source, 'gu')) || [];
    if (!words.length) return null;
    const rest = f.replace(new RegExp(_HOLD_WORD_RE.source, 'gu'), '').replace(/[^\p{L}\p{N}]+/gu, '');
    return rest ? null : words[0].replace(/\s+/g, ' ');
}

const _GENERIC_CAPTURE_NAMES = /^(image|photo|capture)\d*\.(jpe?g|png|heic|heif|webp)$/i;
function uploadNameFor(file, now) {
    const name = String((file && file.name) || 'upload');
    if (!_GENERIC_CAPTURE_NAMES.test(name)) return name;
    const d = now instanceof Date ? now : new Date();
    const pad = (n) => String(n).padStart(2, '0');
    const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-`
        + `${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
    return `photo-${stamp}.${name.split('.').pop().toLowerCase()}`;
}

function composeUploadRequest(question, storedName) {
    const q = String(question || '').trim();
    if (!q) return '';
    return `${q}\n\n(File just uploaded to the sandbox: ${storedName})`;
}

function _b64urlToUint8(base64url) {
    const pad = '='.repeat((4 - (base64url.length % 4)) % 4);
    const b64 = (base64url + pad).replace(/-/g, '+').replace(/_/g, '/');
    const raw = atob(b64);
    return Uint8Array.from(raw, (c) => c.charCodeAt(0));
}

export { renderMarkdown, _ownApiUrl, _stripInternalTags, _historyContent, _speechLive, _speechChunks, _heldSpeech, _httpError, _isCleanReply, _holdWordIn, uploadNameFor, composeUploadRequest, _b64urlToUint8 };
