// What a reply may draw, what is hidden from it, and what the voice says. The Mac app runs this file too (its bundle.sh).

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
                  'link', 'meta', 'base',
                  'style'],          // it restyles the whole page, and its url() is fetched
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
    return String(text ?? "").replace(/(^|\n)[ \t]*(?:Sources:|Search results used \(pages not opened\):|Pages read:(?=[ \t]*\n[ \t]*- https?:))[ \t]*\n(?:[ \t]*- [^\n]*(?:\n|$))*/g, "$1");
}

const SPEECH_CHUNK_UNITS = 3;

const SPEECH_CHUNK_CHARS = 300;

const SPEECH_TABLE = 'The table is on the screen.';

const _SPEECH_FENCE_OPEN = /(^|\n)[ \t]*(?:`{3,}(?=[^`\n]*(?:\n|$))|~{3,})[\s\S]*$/;

const _SPEECH_TABLE_RULE = /^(?=[^|]*\|)[ \t>]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$/;

function _speechStrip(text, live = false) {
    let s = String(text ?? "").replace(/<think>[\s\S]*?<\/think>|<think>[\s\S]*$|<tool_call[\s\S]*?(?:<\/tool_call>|$)/gi, "");
    if (!live) s = _stripSourcesList(s);
    // Code is never read aloud. A fence opens a line (``` with no backtick after
    // it on that line, or ~~~) and the same mark, at least as long, closes it.
    const close = live ? "(?=\\n)" : "(?=\\n|$)";
    s = s.replace(new RegExp("(^|\\n)[ \\t]*(`{3,})[^`\\n]*\\n(?:[\\s\\S]*?\\n)?[ \\t]*\\2`*[ \\t]*" + close, "g"), "$1")
         .replace(new RegExp("(^|\\n)[ \\t]*(~{3,})[^\\n]*\\n(?:[\\s\\S]*?\\n)?[ \\t]*\\2~*[ \\t]*" + close, "g"), "$1");
    if (!live) s = s.replace(_SPEECH_FENCE_OPEN, "$1");                   // a block the reply never closed
    return _speechTables(s, live);
}

function _speechTableHead(line) {
    const m = line.replace(/(`+)[^`]+\1/g, '').match(/^([^|]*)\|/);
    return !!m && line[0] !== '\u200B' && !/[.?!](?:["'”’)\]*_~]|<\/[a-z][a-z0-9]*>)*[ \t]/i.test(m[1]);
}

function _speechTables(text, live) {
    if (!text.includes('|')) return text;
    const lines = text.split('\n'), out = [];
    for (let i = 0; i < lines.length; i++) {
        if (!_speechTableHead(lines[i]) || !_SPEECH_TABLE_RULE.test(lines[i + 1] ?? '')) { out.push(lines[i]); continue; }
        let j = i + 2;
        while (j < lines.length && lines[j].includes('|')) j++;
        if (live && j >= lines.length - 1) { out.push(...lines.slice(i)); break; }      // the last line is still being written
        out.push(SPEECH_TABLE);
        i = j - 1;
    }
    return out.join('\n');
}

function _speechTableOpen(clean) {
    if (!clean.includes('|')) return -1;
    const lines = clean.split('\n');
    for (let i = 0, at = 0; i < lines.length; at += lines[i].length + 1, i++) {
        if (!_speechTableHead(lines[i])) continue;
        const next = lines[i + 1];
        if (next === undefined || (i + 2 === lines.length ? /^[ \t>|:-]*$/ : _SPEECH_TABLE_RULE).test(next)) return at;
    }
    return -1;
}

const _SPEECH_TAG = /<(?:\/([a-z][a-z0-9-]*)\s*|([a-z][a-z0-9-]*)(?:\s+[a-z_:@][\w.:-]*(?:\s*=\s*(?:"[^"\n]*"|'[^'\n]*'|[^\s"'=<>`]+))?)*\s*\/?|!--[^\n]*?--)>/gi;

const _SPEECH_TAG_IN_WORD = /^(?:a|abbr|b|code|del|em|font|i|ins|kbd|mark|q|s|small|span|strong|sub|sup|u|var)$/i;

function _speechInline(text) {
    const marks = /(?<![`\\])(`+)(?!`)(.*?[^`])\1(?!`)|!\[([^\]\n]*)\]\((?:[^()\n]|\([^()\n]*\))*\)|(?<!\\)\[((?:[^\[\]`]|`[^`]*`|\[[^\[\]]*\])*)\]\((?:[^()\s]|\([^()\s]*\))*(?:\s+"[^"\n]*")?\)/g;
    let out = '', at = 0;
    for (const m of text.matchAll(marks)) {
        out += _speechPlain(text.slice(at, m.index));
        if (m[1]) out += _speechCode(m[2]);
        else if (m[4] !== undefined) out += _speechInline(m[4]);      // a link says its label, a picture nothing
        at = m.index + m[0].length;
    }
    return out + _speechPlain(text.slice(at));
}

function _speechSite(text) {
    return text.replace(/(?:https?:\/\/|\bwww\.)[^\s<>"`|*]+/gi, (m) => {
        const tail = m.match(/[.,;:!?)\]'"’”…]*$/)[0];
        const host = m.slice(0, m.length - tail.length).replace(/^https?:\/\//i, '').split(/[\/?#]/)[0]
            .replace(/^[^@]*@/, '').replace(/^www\./i, '').replace(/:\d+$/, '');
        return host ? host + tail : m;
    });
}

// "2 ** 8": two stars between two values are the sign for a power. Bold text hugs its stars.
function _speechPower(text) {
    return text.replace(/(\S)\s+\*\*\s+(?=\S)|(\d)\*\*(?=\d)/g, (m, a, b) => (a || b) + " to the power of ");
}

function _speechCode(text) {
    return _speechPower(_speechSite(text))
        .replace(/(?<=[\d\s])\*(?=[\d\s])/g, " times ")
        .replace(/[*_<>\[\]{}|]+/g, " ");
}

function _speechPlain(text) {
    const number = "(?=[-+~$€£]{0,2}\\.?\\d)";
    return _speechPower(_speechSite(text.replace(_SPEECH_TAG, (m, shut, open) => _SPEECH_TAG_IN_WORD.test(shut || open || "") ? "" : " ")))
        .replace(/&(lt|gt|amp|quot|nbsp|#39);/g, (m, n) => ({ lt: "<", gt: ">", amp: "&", quot: '"', nbsp: " ", "#39": "'" })[n])
        .replace(/\\([!-\/:-@\[-`\x7b-~])/g, "$1")                                  // "\*" shows a star
        // comparisons and arrows
        .replace(/\s*(?:<=|≤)\s*/g, " at most ").replace(/\s*(?:>=|≥)\s*/g, " at least ")
        .replace(/(\d)\s*(?:<?[-=]+>|[→⇒])\s*(?=[-+]?\d)/g, "$1 to ")
        .replace(/\s*(?:<?[-=]+>|[→⇒])\s*/g, ", ")
        .replace(new RegExp("\\s*<\\s*" + number, "g"), " less than ").replace(new RegExp("\\s*>\\s*" + number, "g"), " more than ")
        .replace(/(?<=\S)\s+<\s+(?=\S)/g, " less than ").replace(/(?<=\S)\s+>\s+(?=\S)/g, ", ")
        .replace(/[<>]+/g, " ")
        .replace(/\s*\|+\s*/g, ", ")
        .replace(/~~/g, "")
        // stars: bold first, then a product, then what is left hugs a word
        .replace(/\*\*(?=[^\s*])([^*\n]*[^\s*])\*\*/g, "$1")
        .replace(/(\d)\s*\*\s*(?=\d)/g, "$1 times ").replace(/(\S\s+)\*(?=\s+\S)/g, "$1times")
        .replace(/(?<=[\p{L}\p{N}])\*+(?=[\p{L}\p{N}])/gu, " ").replace(/\*+/g, "")
        // "max_connections" is two words, "_so_" one
        .replace(/(?<=[\p{L}\p{N}])_+(?=[\p{L}\p{N}])/gu, " ").replace(/_+/g, "");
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
        .replace(/(?<=[\p{L}\p{N}])[\[\]]+(?=[\p{L}\p{N}])/gu, " ")      // "disk[0]" is two words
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
    const skipMark = (at) => at + clean.slice(at, at + 40).match(/^(?:[ \t]*(?:[-+*•]|\d{1,3}[.)]|#{1,6}|>+|\[[ xX]\])[ \t]+|[ \t]*>+)*/)[0].length;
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
        if (ch === '`') {
            let r = i;
            while (clean[r] === '`') r++;
            const eol = clean.indexOf('\n', i), line = clean.slice(r, eol < 0 ? n : eol), open = eol < 0 && !final;
            const shut = line.match(new RegExp("[^`](`{" + (r - i) + "})(?!`)" + (open ? "(?=[^`])" : "")));
            if (shut) { i = r + shut.index + shut[0].length - 1; continue; }
            if (open) return units;                                           // the closing tick may still come
            i = r - 1;
            continue;
        }
        if (ch === '<') {
            const tag = clean.slice(i, i + 2000).match(_SPEECH_TAG);
            if (tag && clean.startsWith(tag[0], i)) { i += tag[0].length - 1; continue; }
            if (!final && /^<[a-z][^<>\n]*=\s*(?:"[^"\n]*|'[^'\n]*)$/i.test(clean.slice(i))) return units;      // inside an attribute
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
        for (let m; k < n && (m = clean.slice(k, k + 12).match(/^(?:["'”’)\]*_~]|<\/[a-z][a-z0-9]*>)/i)); ) k += m[0].length;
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
        const text = _speechInline(u.text).trim();
        if (/[\p{L}\p{N}]/u.test(u.text) && /[\p{L}\p{N}]/u.test(text)) {
            if (group.length && len + 1 + text.length > SPEECH_CHUNK_CHARS) emit();
            group.push(text);
            len += (len ? 1 : 0) + text.length;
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
    const holds = [clean.search(/(^|\n)[ \t]*(?:Sources:|Search results used \(pages not opened\):|Pages read:)[ \t]*(?=\n|$)/),
                   clean.search(_SPEECH_FENCE_OPEN), _speechTableOpen(clean)].filter(i => i >= 0);  // a code block or a table still open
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
    if (body && body.running) err.running = body.running;      // another window's request in this conversation (§5CB)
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
