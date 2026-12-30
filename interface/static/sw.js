// Ghost service worker (rewritten 2026-09-11).
//
// Served by server.py's GET /sw.js, which fills the two placeholders below
// from the assets it actually ships: BUILD is a stamp over the shipped
// files' sizes/mtimes and the precache list, so any static change yields a
// new cache name and the old one is swept on activate; PRECACHE is the list
// server.py renders: "/" plus every versioned module and stylesheet index.html
// and the import chain reference, plus the sanitizer vendors and the icons.
// Only its /static/ entries are stored (see `storable`).
//
// Routing (fetch): GET, same-origin only.
//   "/", "/dash" network only; when the network fails, a small offline page.
//                The document carries the API key in an inline script, so it
//                is never stored: a stored copy outlived the cookie and was
//                served with no check.
//   "/static/*"  cache-first (assets are immutable per ?v=; the build stamp
//                covers every shipped file, versioned or not, and retires
//                the whole cache when one changes), filled on miss.
//   everything else (/api/*, /ws, /manifest, /sw.js) is NOT intercepted.
//
// Updates: install no longer calls skipWaiting() — that swapped the worker
// under a page mid-turn. The page shows "new version ready — Reload" and
// posts SKIP_WAITING when the operator says so.
const BUILD = '__GHOST_SW_BUILD__';
const PRECACHE = __GHOST_SW_PRECACHE__;
const CACHE = 'ghost-shell-' + BUILD;

const OFFLINE_HTML = '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    + '<meta name="viewport" content="width=device-width, initial-scale=1">'
    + '<title>Ghost — offline</title>'
    + '<style>body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;'
    + 'background:#000;color:#e6e9ef;font:15px/1.5 -apple-system,Inter,system-ui,sans-serif;text-align:center;padding:24px}'
    + 'code{font-family:JetBrains Mono,monospace;color:#b894ff}</style></head>'
    + '<body><div><p><strong>Ghost is unreachable.</strong></p>'
    + '<p>You are offline, the tailnet is not up yet, or Ghost is restarting. Nothing was sent.</p>'
    + '<p><a href="" style="color:#b894ff">Try again</a></p></div></body></html>';

// Which handler owns a same-origin GET path. Pure; executed under node.
function routeFor(pathname) {
    if (pathname === '/' || pathname === '/dash') return 'shell';
    // §4XY: the dashboard's files are revalidated by the server on every load; kept here they
    // came back stale after a hard reload
    if (pathname.startsWith('/static/dash/')) return null;
    if (pathname.startsWith('/static/')) return 'static';
    return null;
}

// What may be written to Cache Storage: a /static/ asset this worker serves, asked for as a
// file. Never the document "/" and never a navigation. Pure; executed under node.
function storable(url, mode) {
    let path;
    try { path = new URL(String(url), self.location.origin).pathname; } catch (e) { return false; }
    return mode !== 'navigate' && routeFor(path) === 'static';
}

function onlyDash(clients) {
    return (clients || []).every((c) => { try { return new URL(c.url).pathname === '/dash'; } catch (e) { return false; } });
}

// The client a notification click should land on: the focused window,
// else a visible one, else the first. Pure; executed under node.
function pickClient(clients, url) {
    if (!clients || !clients.length) return null;
    // §4XY: a notification for one page goes to a window showing that page, when there is one
    let path = null;
    try { path = url ? new URL(url, 'http://x').pathname : null; } catch (e) { path = null; }
    const at = (c) => { try { return new URL(c.url).pathname; } catch (e) { return null; } };
    const same = path ? clients.filter((c) => c && at(c) === path) : [];
    if (same.length) clients = same;
    return clients.find((c) => c && c.focused)
        || clients.find((c) => c && c.visibilityState === 'visible')
        || clients[0];
}

// Absolute URL for a same-origin path. A bare `new Request('/')` resolves
// against the worker's scope in a browser but is invalid elsewhere (the
// node harness) — resolve explicitly and the behaviour is one thing.
function _abs(path) {
    return new URL(path, self.location.origin).href;
}

function _b64urlToUint8(base64url) {
    const pad = '='.repeat((4 - (base64url.length % 4)) % 4);
    const b64 = (base64url + pad).replace(/-/g, '+').replace(/_/g, '/');
    const raw = atob(b64);
    return Uint8Array.from(raw, (c) => c.charCodeAt(0));
}

self.addEventListener('install', (event) => {
    event.waitUntil((async () => {
        const cache = await caches.open(CACHE);
        // Tolerate a missing entry: one 404 must not veto the whole shell.
        await Promise.allSettled(PRECACHE.filter((u) => storable(u)).map((u) =>
            // §4PR: `reload` — the default mode refilled the new cache from
            // the HTTP cache, where every ?v= asset is `immutable` for a
            // year, so an edit without a bump stayed stale under a new stamp
            cache.add(new Request(_abs(u), { credentials: 'same-origin', cache: 'reload' }))));
    })());
});

self.addEventListener('activate', (event) => {
    event.waitUntil((async () => {
        const names = await caches.keys();
        await Promise.all(names
            .filter((n) => n.startsWith('ghost-shell-') && n !== CACHE)
            .map((n) => caches.delete(n)));
        // a document an earlier worker stored under this cache name
        try {
            const cache = await caches.open(CACHE);
            for (const req of await cache.keys()) {
                if (!storable(req.url)) await cache.delete(req);
            }
        } catch (e) { /* nothing to remove */ }
        await self.clients.claim();
    })());
});

self.addEventListener('message', (event) => {
    if (event.data && event.data.type === 'SKIP_WAITING') self.skipWaiting();
    // The dashboard has no "new version" line: it asks at its start, and a waiting worker takes over only when
    // no other page is open (the classic page reloads when its worker changes, which would cut a running request).
    if (event.data && event.data.type === 'DASH_START') {
        event.waitUntil(self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((all) => {
            if (onlyDash(all)) return self.skipWaiting();
        }));
    }
});

async function shellResponse(request) {
    try {
        return await fetch(request);
    } catch (e) {
        return new Response(OFFLINE_HTML, {
            status: 503,
            headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' },
        });
    }
}

async function staticResponse(request) {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(request);
    if (hit) return hit;
    try {
        const fresh = await fetch(request);
        if (fresh && fresh.status === 200 && storable(request.url, request.mode)) cache.put(request, fresh.clone());
        return fresh;
    } catch (e) {
        return new Response('', { status: 504, statusText: 'offline' });
    }
}

self.addEventListener('fetch', (event) => {
    const request = event.request;
    if (request.method !== 'GET') return;
    let url;
    try { url = new URL(request.url); } catch (e) { return; }
    if (url.origin !== self.location.origin) return;
    const route = routeFor(url.pathname);
    if (route === 'shell') event.respondWith(shellResponse(request));
    else if (route === 'static') event.respondWith(staticResponse(request));
});

// Web push (2026-08-01). Payload is JSON from webpush_notify.broadcast:
// {title, body, url, tag, key}. `key` = this alert's own name: two alerts of
// one kind (`tag`) stand side by side; without it the later one took the place
// of the earlier, silently. The page is told the kind (`tag`) on a click. iOS REQUIRES a visible notification per push
// (silent pushes revoke the subscription) — always show one, even for an
// unparseable payload.
self.addEventListener('push', (event) => {
    let data = {};
    try { data = event.data ? event.data.json() : {}; } catch (e) { /* show fallback */ }
    const title = data.title || 'Ghost';
    event.waitUntil(self.registration.showNotification(title, {
        body: data.body || 'Ghost has news.',
        tag: data.key ? (data.tag || 'ghost') + '-' + data.key : data.tag || 'ghost',
        icon: '/static/icons/icon-192.png?v=2',
        badge: '/static/icons/icon-192.png?v=2',
        data: { url: data.url || '/', tag: data.tag || 'ghost' },
    }));
});

// The browser rotated (or dropped and re-issued) this device's push
// subscription. Before 2026-09-11 nothing handled it: the server kept the
// dead endpoint, every push failed, and the only repair was opening the
// app. Re-subscribe here with the same VAPID key, then tell open pages —
// registering the NEW endpoint needs the API key only the page holds
// (ensurePushSubscription POSTs it on every boot too).
self.addEventListener('pushsubscriptionchange', (event) => {
    event.waitUntil((async () => {
        let key = event.oldSubscription && event.oldSubscription.options
            && event.oldSubscription.options.applicationServerKey;
        if (!key) {
            try {
                const r = await fetch('/api/push/vapid', { credentials: 'same-origin' });
                if (r.ok) {
                    const d = await r.json();
                    if (d && d.enabled && d.key) key = _b64urlToUint8(d.key);
                }
            } catch (e) { /* offline — the page re-subscribes on its next boot */ }
        }
        if (!key) return;
        try {
            await self.registration.pushManager.subscribe(
                { userVisibleOnly: true, applicationServerKey: key });
        } catch (e) { return; }
        const clients = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
        clients.forEach((c) => c.postMessage({ type: 'push-resubscribed' }));
    })());
});

self.addEventListener('notificationclick', (event) => {
    event.notification.close();
    const url = (event.notification.data && event.notification.data.url) || null;
    const tag = (event.notification.data && event.notification.data.tag) || event.notification.tag || null;
    event.waitUntil((async () => {
        const clients = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
        const target = pickClient(clients, url);
        if (target) {
            // Focus alone fires no visibilitychange on an already-visible
            // window, so the page's resume/resync chain never ran — say it.
            try { await target.focus(); } catch (e) { /* not focusable */ }
            target.postMessage({ type: 'push-click', url, tag });
            return;
        }
        // No window: open the keyed URL from the notification data; a
        // payload without one would only reach the 401 page.
        if (url) await self.clients.openWindow(url);
    })());
});
