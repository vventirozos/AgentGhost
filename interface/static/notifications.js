// ═══════════════════════════════════════════════════════════════
//  Notifications bell (2026-07-28)
//
//  Surfaces the agent's notify-severity autonomous-activity records —
//  the "actionable events" tier — via the watermark contract:
//    GET  /api/notifications/pending?consumer=web-ui  → {records, watermark}
//    POST /api/notifications/ack {consumer, watermark}
//  First contact returns baseline:true with an end-of-ledger watermark
//  (no historical replay); we ack it silently. Records are only marked
//  delivered once acked, so a dropped poll re-serves them — dedupe by
//  (ts, summary). Watermarks are per consumer, and each browser is one
//  ('web-ui-<8 hex>'): it never takes a record from the Slack bot or from
//  another computer. An acked record is served to nobody again, so the
//  list is kept in localStorage; the browser's tabs share it.
//  Until §5BJ every browser read as 'web-ui': a new name looks there once
//  for what still waits, before it takes its baseline.
// ═══════════════════════════════════════════════════════════════

const READER_KEY = 'ghost_bell_reader';
const NOTES_KEY = 'ghost_bell_notes';      // {list: [{ts, phase, summary, fresh}] newest first, known: ['ts|summary']}
const POLL_MS = 30_000;
const KEEP = 100;
const OLD_NAME = 'web-ui';
const OLD_DAYS = 7;       // nobody reads under it any more: a browser new next month must not get that month

// This browser's consumer name; without storage, one name for all of them.
export function readerName(storage) {
    const kept = storage.get(READER_KEY);
    if (kept) return kept;
    const id = Array.from(crypto.getRandomValues(new Uint8Array(4)), (b) => b.toString(16).padStart(2, '0')).join('');
    storage.set(READER_KEY, `web-ui-${id}`);
    return storage.get(READER_KEY) || OLD_NAME;
}

export function initNotifications(ctx) {
    const { Core, el, toast, relTime } = ctx;

    const btn = document.getElementById('notif-btn');
    const badge = document.getElementById('notif-badge');
    const panel = document.getElementById('notif-panel');
    const listEl = document.getElementById('notif-list');

    const consumer = readerName(Core.safeStorage);
    let enabled = null;
    let mem = { list: [], known: [] };     // the truth when storage refuses

    function notes() {
        try {
            const n = JSON.parse(Core.safeStorage.get(NOTES_KEY));
            if (n && Array.isArray(n.list) && Array.isArray(n.known)) return n;
        } catch (e) { /* unreadable: what this page knows */ }
        return mem;
    }
    function write(n) {
        mem = { list: n.list.slice(0, KEEP), known: n.known.slice(-500) };
        // refused (storage full): an older stored list must not hide the new one
        if (!Core.safeStorage.set(NOTES_KEY, JSON.stringify(mem))) Core.safeStorage.remove(NOTES_KEY);
        updateBadge();
        renderList();
    }
    function markRead() {
        const n = notes();
        if (n.list.some(r => r.fresh)) write({ ...n, list: n.list.map(r => ({ ...r, fresh: false })) });
    }

    function updateBadge() {
        if (!badge) return;
        const unread = notes().list.filter(r => r.fresh).length;
        badge.textContent = unread > 99 ? '99+' : String(unread);
        badge.classList.toggle('hidden', unread === 0);
    }

    // Lock-screen alerts row (2026-09-11). The OS permission prompt used
    // to fire on the first click anywhere on the page — no context, and
    // on iOS a denial is permanent for the install. It now lives HERE, as
    // a deliberate control with one line saying what will be sent and the
    // resulting state. Copy per state:
    //   needsInstall  → iOS Safari tab: push needs a Home-Screen install
    //   default       → "Enable" button
    //   granted / denied / unsupported → the state, no button
    function pushRow() {
        if (typeof Core.pushPermissionState !== 'function') return null;
        const st = Core.pushPermissionState();
        const row = el('div', 'notif-push-row');
        const text = el('div', 'notif-push-text');
        row.appendChild(text);
        if (st.needsInstall) {
            text.textContent = 'Lock-screen alerts need the app installed: Share → Add to Home Screen, then enable them here.';
            return row;
        }
        if (!st.supported || st.permission === 'unsupported') {
            text.textContent = 'This browser cannot show lock-screen alerts.';
            return row;
        }
        if (st.permission === 'granted') {
            const { state, why } = Core.pushState();
            text.textContent = state === 'on'
                ? 'Lock-screen alerts are on: you are told when a reply is ready while this tab is hidden or the phone is locked.'
                : state === 'off' ? `Lock-screen alerts do not get through. ${why}`.trim()
                : state === 'untried' ? 'Lock-screen alerts are allowed, not tried yet on this device.'
                : 'Lock-screen alerts are allowed in this browser.';
            return row;
        }
        if (st.permission === 'denied') {
            text.textContent = 'Lock-screen alerts are blocked in the browser settings for this site.';
            return row;
        }
        text.textContent = 'Get told when a reply is ready while this tab is hidden or the phone is locked.';
        const btn = el('button', 'notif-push-btn', 'Enable alerts');
        btn.type = 'button';
        btn.addEventListener('click', async () => {
            btn.disabled = true;
            const result = await Core.requestNotificationPermission();
            const works = result === 'granted' && Core.pushState().state !== 'off';
            toast(works ? 'Lock-screen alerts on'
                : result === 'granted' ? `Lock-screen alerts do not get through. ${Core.pushState().why}`.trim()
                : result === 'denied' ? 'Alerts blocked — allow notifications for this site to turn them on'
                : 'Alerts not enabled', works ? 'info' : 'error');
            renderList();
        });
        row.appendChild(btn);
        return row;
    }

    function renderList() {
        if (!listEl) return;
        listEl.replaceChildren();
        const pr = pushRow();
        if (pr) listEl.appendChild(pr);
        if (enabled === false) {
            listEl.appendChild(el('div', 'notif-empty',
                'The agent’s activity ledger is disabled.'));
            return;
        }
        const records = notes().list;
        if (!records.length) {
            listEl.appendChild(el('div', 'notif-empty',
                'Nothing yet. Actionable agent events land here.'));
            return;
        }
        for (const r of records) {
            const item = el('div', 'notif-item');
            const head = el('div', 'notif-item-head');
            head.appendChild(el('span', 'notif-phase', String(r.phase || 'event').toUpperCase()));
            head.appendChild(el('span', 'notif-time', relTime(r.ts)));
            item.appendChild(head);
            item.appendChild(el('div', 'notif-summary', String(r.summary || '')));
            listEl.appendChild(item);
        }
    }

    async function ack(watermark) {
        try {
            await fetch('/api/notifications/ack', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ consumer, watermark }),
            });
        } catch (e) { /* re-served next poll — by design */ }
    }

    async function poll() {
        try {
            const res = await fetch(
                `/api/notifications/pending?consumer=${encodeURIComponent(consumer)}&limit=50`);
            if (!res.ok) return;
            const data = await res.json();
            enabled = !!data.enabled;
            if (!enabled) { renderList(); return; }
            if (data.baseline && consumer !== OLD_NAME) {
                const r = await fetch(`/api/notifications/pending?consumer=${OLD_NAME}&limit=200`);
                const old = r.ok ? await r.json() : null;
                if (!old || old.quiet_hours) return;      // the next poll asks again
                data.records = (old.records || []).filter(x => x && x.ts * 1000 > Date.now() - OLD_DAYS * 86400000);
            }
            const n = notes(), known = new Set(n.known);
            const fresh = (data.records || []).filter(r => r && !known.has(`${r.ts}|${r.summary}`)
                && known.add(`${r.ts}|${r.summary}`));
            if (fresh.length) {
                // Records arriving while the panel is OPEN are being seen —
                // don't count them as unread.
                const unseen = !!(panel && panel.classList.contains('hidden'));
                write({ list: [...fresh.map(r => ({ ts: r.ts, phase: r.phase, summary: r.summary, fresh: unseen })).reverse(),
                               ...n.list], known: [...known] });
                const first = fresh[fresh.length - 1];
                toast(`${String(first.phase || 'agent').toUpperCase()} — ${first.summary}`,
                    'notify', openPanel);
                if (fresh.length > 1) {
                    toast(`+${fresh.length - 1} more agent notifications`, 'notify', openPanel);
                }
            }
            // Ack AFTER the list is kept: a crash before this line re-serves
            // the records on the next poll instead of dropping them.
            await ack(data.watermark);
        } catch (e) { /* agent down — next poll retries */ }
    }

    function openPanel() {
        if (!panel) return;
        renderList();
        panel.classList.remove('hidden');
        markRead();
        if (Core.pushPermissionState?.().permission === 'granted') Core.checkPush();   // the row says how it is NOW
    }
    function closePanel() { panel?.classList.add('hidden'); }
    function togglePanel() {
        if (panel?.classList.contains('hidden')) openPanel();
        else closePanel();
    }

    btn?.addEventListener('click', togglePanel);
    document.getElementById('notif-close')?.addEventListener('click', closePanel);
    // Clear all (2026-08-01): local-only — the records were already acked at
    // delivery. `known` is KEPT (§4PR): after a failed ack the server
    // re-serves them, and they must not come back as fresh items.
    document.getElementById('notif-clear')?.addEventListener('click', () => write({ ...notes(), list: [] }));
    // another tab of this browser read, cleared or received something
    window.addEventListener('storage', (e) => {
        if (e.key === NOTES_KEY || e.key === null) { updateBadge(); renderList(); }
    });
    Core.events.addEventListener('push-state', renderList);
    document.addEventListener('click', (e) => {
        // §4PR: a toast or a palette row OPENS the panel; the same click
        // then bubbled here and closed it again (and the badge was cleared)
        const opener = e.target && e.target.closest
            && e.target.closest('#toast-stack, #cmd-palette');
        if (panel && !panel.classList.contains('hidden') && !opener
            && !panel.contains(e.target) && !btn?.contains(e.target)) {
            closePanel();
        }
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && panel && !panel.classList.contains('hidden')) closePanel();
    });

    // iOS Safari suspends timers in background tabs — poll immediately on
    // return so the badge is fresh when the operator looks.
    document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'visible') poll();
    });

    updateBadge();
    poll();
    setInterval(poll, POLL_MS);

    return { poll, openPanel, closePanel, togglePanel, count: () => notes().list.length };
}
