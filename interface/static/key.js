// The API key of this page. `apiKey()` is the ONE place it is worked out, and it leaves the answer in
// `window.GHOST_API_KEY`, the name every reader uses (app.js: the fetch wrapper and the log stream's
// address; dash/live.js: `call`). Each page calls it first: app.js at its top, dash/boot.js before it
// loads any module that calls the API.
//
// The server writes the key into the document only for a request that itself proved it (the key link,
// `…/?key=<key>`). A reload shows the server nothing but the page cookie, and a browser sends that cookie
// to every other port of this host as well, so the document it gets back carries an EMPTY key. The key is
// therefore kept here, in localStorage, which belongs to this origin alone (scheme, host and port):
//
//   inline key present  -> it is the key; it is stored for the next load
//   inline key empty    -> the stored one
//   neither             -> '' : the page says how to open it (keyNeededText) and calls no API
export const KEY_STORE = 'ghost_api_key';

export function apiKey(win = globalThis) {
    // Only a document the SERVER wrote a key field into (the page routes) may take the stored key. The
    // bare static copy of a page (/static/index.html) is served to anyone, with no key field and no
    // frame protection: with the stored key it ran as a full owner page inside any page that framed it.
    if (typeof win.GHOST_API_KEY !== 'string') return '';
    const inline = win.GHOST_API_KEY;
    try {
        const store = win.localStorage;
        if (!inline) {
            const kept = store.getItem(KEY_STORE) || '';
            if (kept) win.GHOST_API_KEY = kept;      // from here on the page reads it like a written one
            return kept;
        }
        if (store.getItem(KEY_STORE) !== inline) store.setItem(KEY_STORE, inline);
    } catch (e) { /* no storage (a private window): the key lives for this load only */ }
    return inline;
}

// The link a browser installs the app from. Its address carries the key, so the server writes it only
// into a document that carries the key; on every other load it is added here, from the stored key.
export function ensureManifest(win = globalThis) {
    const doc = win.document, key = apiKey(win);
    if (!key || !doc || doc.querySelector('link[rel="manifest"]')) return null;
    const link = doc.createElement('link');
    link.rel = 'manifest';
    link.href = '/manifest.webmanifest?key=' + encodeURIComponent(key)
        + (win.location.pathname === '/dash' ? '&page=dash' : '');
    doc.head.appendChild(link);
    return link;
}

// True when the SERVER sent this page without a key (it writes an empty one: the request showed only the
// page cookie) and this browser has none stored. Not true for the bare static file, which no server wrote
// a key into at all: that one has no key (apiKey gives it none), and its API calls are refused by the server.
export function keyMissing(win = globalThis) {
    return win.GHOST_API_KEY === '' && !apiKey(win);
}

export function keyNeededText(win = globalThis) {
    return 'This browser does not hold your Ghost key. Open this page once with your key link: '
        + win.location.origin + win.location.pathname + '?key=<your key>';
}

// The message of a page that has no key. One element, on top of whatever the page drew.
export function showKeyNeeded(win = globalThis) {
    const doc = win.document;
    let box = doc.getElementById('key-needed');
    if (!box) {
        box = doc.createElement('p');
        box.id = 'key-needed';
        box.setAttribute('role', 'alert');
        box.style.cssText = 'position:fixed;z-index:2147483647;left:50%;top:16px;transform:translateX(-50%);'
            + 'max-width:min(92vw,560px);margin:0;padding:12px 16px;border:1px solid #ff4a36;border-radius:8px;'
            + 'background:#0b0c12;color:#e6e9ef;font:14px/1.5 -apple-system,Inter,system-ui,sans-serif;'
            + 'overflow-wrap:anywhere;text-align:center';
        (doc.body || doc.documentElement).appendChild(box);
    }
    box.textContent = keyNeededText(win);
    return box;
}
