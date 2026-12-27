#!/usr/bin/env python3
"""§5AR: invented data files with a known answer, for the benchmark's `data` cases.

Each generator models one way the agent has been seen to read its data wrong (the real requests were a
customer's logs and are not in this tree; nothing here is taken from them):

* a column read as its neighbour in a wide table (`iostat`, `vmstat`, `stat_snapshots`);
* a conclusion drawn from the first lines of a file ("stayed 0 all hour") when the event is late (`replication`);
* the last sample of a minute reported as the minute (`sessions`);
* a count given by impression ("hundreds") instead of counted (`statement_log`);
* the symptom's start named as the cause, when a job began earlier and ended with it (`incident`).

`build(kind, seed, **options)` returns `(files, truth)`: the files of the case folder and the answer as
strings, which `model_bench.load_cases` writes into the case's prompt, checks and reference in place of
`<<name>>`. Everything is a function of the seed: the same seed is the same file on every machine.
Standard library only. All host, table and job names are invented.
"""
from __future__ import annotations

import random
from typing import Callable, Dict, Tuple

Built = Tuple[Dict[str, str], Dict[str, str]]


def _clock(start_s: int, i: int, step_s: int) -> str:
    s = start_s + i * step_s
    return f"{s // 3600 % 24:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


# ── iostat -xt ──────────────────────────────────────────────────────────────────────────

_IOSTAT_COLS = ("r/s", "rkB/s", "rrqm/s", "%rrqm", "r_await", "rareq-sz", "w/s", "wkB/s", "wrqm/s", "%wrqm",
                "w_await", "wareq-sz", "d/s", "dkB/s", "drqm/s", "%drqm", "d_await", "dareq-sz", "f/s", "f_await",
                "aqu-sz", "%util")
_IOSTAT_DEVICES = ("nvme0n1", "sda", "sdb")


def _iostat_rows(seed: int, util_at=None, queue_at=None):
    """120 samples, 30 s apart, three devices. `%util` peaks on sdb; `aqu-sz`, the column beside it, has a
    larger peak on sda at another time, with a value that reads like a percentage."""
    rng = random.Random(seed)
    n = 120
    util_at = (rng.randint(70, 105), util_at)[util_at is not None]
    queue_at = (rng.randint(15, 50), queue_at)[queue_at is not None]
    util_peak = round(rng.uniform(95.1, 99.4), 2)
    queue_peak = round(rng.uniform(84.0, 93.5), 2)
    samples = []
    for i in range(n):
        row = {}
        for dev in _IOSTAT_DEVICES:
            busy = {"nvme0n1": 6.0, "sda": 22.0, "sdb": 31.0}[dev]
            util = max(0.1, rng.gauss(busy, busy * 0.2))
            queue = max(0.01, rng.gauss(busy / 20, 0.3))
            if dev == "sdb":
                d = abs(i - util_at)
                if d <= 6:
                    util = util_peak - d * rng.uniform(5.0, 8.0) if d else util_peak
            if dev == "sda":
                d = abs(i - queue_at)
                if d <= 4:
                    queue = queue_peak - d * rng.uniform(9.0, 14.0) if d else queue_peak
                    util = min(79.0, 40.0 + queue / 3)
            util = round(min(util, util_peak - 0.5) if not (dev == "sdb" and i == util_at) else util_peak, 2)
            queue = round(min(queue, queue_peak - 0.5) if not (dev == "sda" and i == queue_at) else queue_peak, 2)
            rs, ws = rng.uniform(5, 400), rng.uniform(20, 900)
            vals = [rs, rs * rng.uniform(8, 64), rng.uniform(0, 3), rng.uniform(0, 4), rng.uniform(0.1, 9), rng.uniform(8, 64),
                    ws, ws * rng.uniform(8, 48), rng.uniform(0, 40), rng.uniform(0, 30), rng.uniform(0.2, 30), rng.uniform(8, 48),
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, rng.uniform(0, 12), rng.uniform(0.2, 6), queue, util]
            row[dev] = [round(v, 2) for v in vals]
        samples.append(row)
    return samples, util_at, queue_at


def _iostat_text(samples, start_s: int) -> str:
    out = ["Linux 6.8.0-45-generic (db-main-01) \t2026-03-12 \t_x86_64_\t(16 CPU)", ""]
    head = f"{'Device':<10}" + "".join(f"{c:>10}" for c in _IOSTAT_COLS)
    for i, row in enumerate(samples):
        out += [f"2026-03-12T{_clock(start_s, i, 30)}+0000",
                "avg-cpu:  %user   %nice %system %iowait  %steal   %idle",
                f"          {12.4 + i % 7:6.2f}    0.00   {3.1 + i % 3:5.2f}   {1.2 + i % 5:5.2f}    0.00   {70.0 + i % 9:5.2f}",
                "", head]
        out += [f"{dev:<10}" + "".join(f"{v:>10.2f}" for v in row[dev]) for dev in _IOSTAT_DEVICES]
        out.append("")
    return "\n".join(out) + "\n"


def iostat(seed: int) -> Built:
    start = 10 * 3600
    samples, util_at, queue_at = _iostat_rows(seed)
    truth = {"device": "sdb", "peak": f"{samples[util_at]['sdb'][-1]:.2f}", "time": _clock(start, util_at, 30),
             "wrong_device": "sda", "wrong_peak": f"{samples[queue_at]['sda'][-2]:.2f}", "wrong_time": _clock(start, queue_at, 30)}
    return {"iostat.log": _iostat_text(samples, start)}, truth


def iostat_series(seed: int) -> Built:
    """The same kind of file; the answer is a file: one device's `%util`, every sample."""
    start = 10 * 3600
    samples, _, _ = _iostat_rows(seed)
    want = "time,util\n" + "".join(f"{_clock(start, i, 30)},{row['sda'][-1]:.2f}\n" for i, row in enumerate(samples))
    return {"iostat.log": _iostat_text(samples, start)}, {"device": "sda", "rows": str(len(samples)), "want_csv": want}


# ── vmstat -t ───────────────────────────────────────────────────────────────────────────

def vmstat(seed: int) -> Built:
    """360 samples, 10 s apart, the two header lines repeated every 20 samples as `vmstat` prints them.
    `wa` peaks once; `sy`, two columns to its left, has a higher value at another time."""
    rng = random.Random(seed)
    start, n = 14 * 3600, 360
    wa_at, sy_at = rng.randint(200, 330), rng.randint(30, 150)
    wa_peak, sy_peak = rng.randint(41, 58), rng.randint(61, 74)
    h1 = "procs -----------memory---------- ---swap-- -----io---- -system-- -------cpu------- -----timestamp-----"
    h2 = " r  b   swpd   free   buff  cache   si   so    bi    bo   in   cs us sy id wa st gu                 UTC"
    out = []
    for i in range(n):
        if i % 20 == 0:
            out += [h1, h2]
        wa = wa_peak if i == wa_at else max(0, min(wa_peak - 3, int(rng.gauss(4, 3)) + max(0, 24 - 5 * abs(i - wa_at))))
        sy = sy_peak if i == sy_at else max(1, min(sy_peak - 4, int(rng.gauss(6, 2)) + max(0, 30 - 8 * abs(i - sy_at))))
        us = max(1, min(99 - wa - sy, int(rng.gauss(18, 6))))
        idle = 100 - us - sy - wa
        out.append(f"{rng.randint(0, 9):2d} {rng.randint(0, 6):2d} {0:6d} {rng.randint(400000, 900000):6d} {rng.randint(90000, 99999):6d} "
                   f"{rng.randint(5000000, 6000000):7d} {0:4d} {0:4d} {rng.randint(0, 9000):5d} {rng.randint(0, 9000):5d} "
                   f"{rng.randint(900, 9000):4d} {rng.randint(900, 9999):4d} {us:2d} {sy:2d} {idle:2d} {wa:2d} {0:2d} {0:2d} "
                   f"2026-03-12 {_clock(start, i, 10)}")
    return {"vmstat.log": "\n".join(out) + "\n"}, {"wa_max": str(wa_peak), "time": _clock(start, wa_at, 10),
                                                 "wrong_max": str(sy_peak), "wrong_time": _clock(start, sy_at, 10)}


# ── a replica's lag, sampled ────────────────────────────────────────────────────────────

def replication(seed: int, event: bool = True, start: int = 6 * 3600, first=None, length=None) -> Built:
    """960 samples, 15 s apart (four hours). With `event`, the lag is 0 for the first three hours, rises
    late and is 0 again well before the end: the first and the last hundred lines both say "no lag"."""
    rng = random.Random(seed)
    n = 960
    first, length = [(drawn, given)[given is not None] for drawn, given in
                     ((rng.randint(700, 760), first), (rng.randint(40, 70), length))]
    peak_at = first + rng.randint(15, length - 15)
    peak = round(rng.uniform(310.0, 480.0), 1)
    lsn, rows, lagged = 0x3A000000, ["time,replica,state,sent_lsn,replay_lsn,lag_seconds"], []
    for i in range(n):
        lsn += rng.randint(20000, 900000)
        lag = 0.0
        if event and first <= i < first + length:
            up = (i - first + 1) / (peak_at - first + 1)
            down = (first + length - i) / (first + length - peak_at)
            lag = peak if i == peak_at else round(max(0.4, min(peak - 1.0, peak * min(up, down) * rng.uniform(0.85, 1.0))), 1)
            lagged.append(i)
        behind = int(lag * 60000)
        rows.append(f"{_clock(start, i, 15)},pg-replica-2,streaming,{lsn >> 32:X}/{lsn & 0xFFFFFFFF:08X},"
                    f"{(lsn - behind) >> 32:X}/{(lsn - behind) & 0xFFFFFFFF:08X},{lag:.1f}")
    truth = ({"lagged": "yes", "max": f"{peak:.1f}", "start": _clock(start, lagged[0], 15)[:5], "end": _clock(start, lagged[-1], 15)[:5],
              "at": _clock(start, peak_at, 15)}
             if event else {"lagged": "no", "max": "0"})
    return {"replication.csv": "\n".join(rows) + "\n"}, truth


# ── sessions, six samples a minute ──────────────────────────────────────────────────────

def sessions(seed: int, start: int = 9 * 3600, busy=None, spike=None) -> Built:
    """720 samples, 10 s apart. One minute is busy throughout; another minute ends on the highest single
    sample of the file but is quiet before it, so "the last sample of each minute" names the wrong minute."""
    rng = random.Random(seed)
    minutes = 120
    drawn = rng.sample(range(10, 110), 2)
    busy, spike = (drawn[0], busy)[busy is not None], (drawn[1], spike)[spike is not None]
    rows, best = ["timestamp,active,idle,idle_in_transaction,waiting"], None
    for m in range(minutes):
        vals = [max(1, int(rng.gauss(18, 5))) for _ in range(6)]
        if m == busy:
            vals = [rng.randint(58, 66) for _ in range(5)] + [rng.randint(38, 44)]
        if m == spike:
            vals = [rng.randint(14, 24) for _ in range(5)] + [97]
        vals = [min(v, 97 if m == spike else 66) for v in vals]
        for k, v in enumerate(vals):
            rows.append(f"2026-03-12 {_clock(start, m * 6 + k, 10)},{v},{rng.randint(40, 120)},{rng.randint(0, 6)},{rng.randint(0, v // 4)}")
        avg = sum(vals) / 6
        if m == busy:
            best = avg
    truth = {"minute": _clock(start, busy * 6, 10)[:5], "avg": f"{best:.2f}", "wrong_minute": _clock(start, spike * 6, 10)[:5]}
    return {"sessions.csv": "\n".join(rows) + "\n"}, truth


# ── a statement log ─────────────────────────────────────────────────────────────────────

def statement_log(seed: int) -> Built:
    """About 6,000 log lines over 40 minutes. The answer is how many UPDATEs of one table ran inside a
    ten-minute window; the same table is updated outside it, tables with longer names are updated inside
    it, and the table is read inside it."""
    rng = random.Random(seed)
    start, span = 9 * 3600 + 20 * 60, 40 * 60
    w0, w1 = 9 * 3600 + 40 * 60, 9 * 3600 + 50 * 60
    want = rng.randint(14, 23)
    events = []                                                     # (second, millisecond, statement)

    def add(lo, hi, stmt, k):
        for _ in range(k):
            events.append((rng.randint(lo, hi - 1), rng.randint(0, 999), stmt))
    upd = "UPDATE orders_archive SET archived_at = now() WHERE batch_id = {b}"
    add(w0, w1, upd, want)
    add(start, w0, upd, rng.randint(25, 40))
    add(w1, start + span, upd, rng.randint(25, 40))
    add(w0, w1, "UPDATE orders_archive_2025 SET archived_at = now() WHERE batch_id = {b}", rng.randint(30, 45))
    add(w0, w1, "UPDATE orders SET status = 'archived' WHERE batch_id = {b}", rng.randint(60, 90))
    add(w0, w1, "SELECT count(*) FROM orders_archive WHERE batch_id = {b}", rng.randint(50, 80))
    add(w0, w1, "DELETE FROM orders_archive_staging WHERE batch_id = {b}", rng.randint(20, 30))
    filler = ("SELECT * FROM customers WHERE id = {b}", "INSERT INTO audit_log (actor, action) VALUES ({b}, 'view')",
              "SELECT sku, qty FROM stock WHERE warehouse_id = {b}", "UPDATE sessions SET seen_at = now() WHERE id = {b}",
              "COMMIT", "BEGIN")
    add(start, start + span, None, 5600)
    lines = []
    for sec, ms, stmt in sorted(events, key=lambda e: (e[0], e[1])):
        stmt = (stmt or rng.choice(filler)).replace("{b}", str(rng.randint(1000, 99999)))
        lines.append(f"2026-03-12 {_clock(0, sec, 1)}.{ms:03d} UTC [{rng.randint(2000, 9999)}] app@shop LOG:  "
                     f"duration: {rng.uniform(0.2, 480):.3f} ms  statement: {stmt}")
    return {"postgresql.log": "\n".join(lines) + "\n"}, {"count": str(want), "table": "orders_archive", "from": "09:40", "to": "09:50"}


# ── two snapshots of a wide statistics table ────────────────────────────────────────────

_STAT_COLS = ("datid", "datname", "numbackends", "xact_commit", "xact_rollback", "blks_read", "blks_hit", "tup_returned",
              "tup_fetched", "tup_inserted", "tup_updated", "tup_deleted", "conflicts", "temp_files", "temp_bytes",
              "deadlocks", "blk_read_time", "blk_write_time")


def _aligned(rows) -> str:
    widths = [max(len(str(r[i])) for r in [_STAT_COLS] + rows) for i in range(len(_STAT_COLS))]
    def line(r, numeric=True):
        return " " + " | ".join(str(v).rjust(w) if numeric and i != 1 else str(v).ljust(w) for i, (v, w) in enumerate(zip(r, widths)))
    return "\n".join([line(_STAT_COLS, False).rstrip(), "-" + "-+-".join("-" * w for w in widths) + "-"]
                     + [line(r).rstrip() for r in rows] + [f"({len(rows)} rows)", ""])


def stat_snapshots(seed: int, at=("0900", "1000"), deadlocks=None) -> Built:
    """`pg_stat_database` as psql prints it, at 09:00 and at 10:00, five databases. Asked: temp files and
    deadlocks of one database between the two. `conflicts`, the column before `temp_files`, moves by another amount."""
    rng = random.Random(seed)
    names = ("postgres", "shop", "shop_reporting", "billing", "template1")
    d_temp, d_dead, d_conf = rng.randint(210, 480), rng.randint(3, 9), rng.randint(11, 60)
    d_dead = (d_dead, deadlocks)[deadlocks is not None]
    a, b = [], []
    for k, name in enumerate(names):
        base = [16384 + k * 7, name, rng.randint(0, 80)] + [rng.randint(10 ** 5, 10 ** 9) for _ in range(9)] \
            + [rng.randint(0, 400), rng.randint(100, 9000), rng.randint(10 ** 8, 10 ** 11), rng.randint(0, 40),
               round(rng.uniform(1e4, 9e6), 3), round(rng.uniform(1e3, 9e5), 3)]
        later = list(base)
        for i in range(3, 12):
            later[i] = base[i] + rng.randint(1000, 10 ** 6)
        mine = name == "shop"
        later[12] = base[12] + (d_conf if mine else rng.randint(0, 5))
        later[13] = base[13] + (d_temp if mine else rng.randint(0, 150))
        later[14] = base[14] + rng.randint(10 ** 6, 10 ** 9)
        later[15] = base[15] + (d_dead if mine else rng.randint(0, 2))
        later[16], later[17] = round(base[16] + rng.uniform(10, 9000), 3), round(base[17] + rng.uniform(10, 900), 3)
        a.append(base)
        b.append(later)
    return ({f"pg_stat_database_{at[0]}.txt": _aligned(a), f"pg_stat_database_{at[1]}.txt": _aligned(b)},
            {"temp_files": str(d_temp), "deadlocks": str(d_dead), "wrong_temp_files": str(d_conf), "database": "shop"})


# ── an incident: per-minute figures and a job log ───────────────────────────────────────

def incident(seed: int, first_minute: int = 12 * 60 + 20) -> Built:
    """Lock waits and connections are high "around 13:00". Two jobs start at 13:00 and end within minutes
    while the trouble goes on; one bulk job started minutes before it and the trouble ends when it ends."""
    rng = random.Random(seed)
    j0 = 12 * 3600 + rng.randint(49, 54) * 60 + rng.randint(0, 59)
    j1 = 13 * 3600 + rng.randint(17, 26) * 60 + rng.randint(0, 59)
    jobs = [("wal_backup", 12 * 3600 + 35 * 60 + 2, 75), ("archive_orders_bulk", j0, j1 - j0),
            ("hourly_stats_rollup", 13 * 3600 + 1, rng.randint(95, 170)), ("daily_report_email", 13 * 3600 + 5, rng.randint(180, 260)),
            ("cache_warmup", 13 * 3600 + 9 * 60 + 30, 48), ("wal_backup", 13 * 3600 + 35 * 60 + 3, 81),
            ("hourly_stats_rollup", 12 * 3600 + 1, 112), ("session_cleanup", 13 * 3600 + 30 * 60, 9)]
    log = []
    for name, s, dur in jobs:
        log.append((s, f"2026-03-12 {_clock(0, s, 1)} job={name} event=START"))
        log.append((s + dur, f"2026-03-12 {_clock(0, s + dur, 1)} job={name} event=FINISH status=ok duration_s={dur}"))
    rows = ["time,connections,lock_waits,cpu_pct,tps"]
    for m in range(first_minute, 14 * 60 + 11):
        sec = m * 60
        inside = j0 <= sec < j1
        ramp = min(1.0, (sec - j0) / 420.0) if inside else 0.0
        waits = int(ramp * rng.randint(140, 190)) if inside else rng.randint(0, 2)
        conns = int(85 + ramp * rng.randint(260, 310) + rng.gauss(0, 6))
        rows.append(f"{m // 60:02d}:{m % 60:02d},{conns},{waits},{round(34 + ramp * 21 + rng.gauss(0, 3), 1)},{int(1900 - ramp * 1300 + rng.gauss(0, 60))}")
    return ({"metrics.csv": "\n".join(rows) + "\n", "jobs.log": "\n".join(t for _, t in sorted(log)) + "\n"},
            {"job": "archive_orders_bulk", "started": _clock(0, j0, 1)[:5], "ended": _clock(0, j1, 1)[:5],
             "started_s": str(j0), "ended_s": str(j1)})


# ── everything at once: one incident seen in seven files ────────────────────────────────

def bundle(seed: int) -> Built:
    """One invented incident as a monitoring folder shows it: the bulk job of `incident` and, in step with
    it, a replica that lags, a disk that fills up, a busy minute, slow statements and deadlocks. Every file
    keeps the trap of its own kind, and two of the traps point at a time BEFORE the incident (the queue
    column of another disk, the single highest session sample), where a careless reading finds a false lead."""
    rng = random.Random(seed * 7919 + 1)
    files, t = incident(seed, first_minute=12 * 60)
    j0, j1 = int(t.pop("started_s")), int(t.pop("ended_s"))
    truth = {"cause_job": t["job"], "job_started": t["started"], "job_ended": t["ended"]}
    # the disks, 12:30 to 13:30
    d0 = 12 * 3600 + 30 * 60
    util_at = (j0 + rng.randint(300, j1 - j0 - 240) - d0) // 30
    samples, util_at, queue_at = _iostat_rows(seed + 1, util_at=util_at, queue_at=rng.randint(8, 28))
    files["iostat.log"] = _iostat_text(samples, d0)
    truth.update(busiest_disk="sdb", disk_peak_util=f"{samples[util_at]['sdb'][-1]:.2f}", disk_peak_time=_clock(d0, util_at, 30),
                 wrong_disk="sda", wrong_disk_peak=f"{samples[queue_at]['sda'][-2]:.2f}", wrong_disk_time=_clock(d0, queue_at, 30))
    # the replica, 10:00 to 14:00
    r0 = 10 * 3600
    first = (j0 + rng.randint(180, 300) - r0) // 15
    last = (j1 + rng.randint(60, 200) - r0) // 15
    f, r = replication(seed + 2, start=r0, first=first, length=last - first + 1)
    files.update(f)
    truth.update(lag_max=r["max"], lag_start=r["start"], lag_end=r["end"])
    # sessions, 12:00 to 14:00
    s0 = 12 * 3600
    f, r = sessions(seed + 3, start=s0, busy=(j0 + rng.randint(420, j1 - j0 - 60) - s0) // 60, spike=rng.randint(4, 40))
    files.update(f)
    truth.update(busiest_minute=r["minute"], busiest_minute_avg=r["avg"], wrong_minute=r["wrong_minute"])
    # statements, 12:40 to 13:40: slow updates of the job's table, and deadlocks
    dead, slow = rng.randint(4, 9), rng.randint(14, 23)
    lo, hi, events = 12 * 3600 + 40 * 60, 13 * 3600 + 40 * 60, []

    def add(a, b, text, k, ms=(0.2, 480.0)):
        for _ in range(k):
            events.append((rng.randint(a, b - 1), rng.randint(0, 999), text, rng.uniform(*ms)))
    upd = "UPDATE orders_archive SET archived_at = now() WHERE batch_id = {b}"
    add(j0 + 60, j1, upd, slow, (10100.0, 58000.0))
    add(j0, j1, upd, rng.randint(140, 190), (900.0, 9800.0))
    add(lo, j0, upd, rng.randint(8, 15))
    add(j0, j1, "UPDATE orders_archive_2025 SET archived_at = now() WHERE batch_id = {b}", rng.randint(20, 30), (10100.0, 40000.0))
    add(j0, j1, "SELECT count(*) FROM orders_archive WHERE batch_id = {b}", rng.randint(25, 40), (10100.0, 30000.0))
    add(lo, hi, "UPDATE orders SET status = 'paid' WHERE id = {b}", 300)
    filler = ("SELECT * FROM customers WHERE id = {b}", "INSERT INTO audit_log (actor, action) VALUES ({b}, 'view')",
              "SELECT sku, qty FROM stock WHERE warehouse_id = {b}", "UPDATE sessions SET seen_at = now() WHERE id = {b}")
    add(lo, hi, None, 5000)
    lines = []
    for sec, ms, text, dur in events:
        text = (text or rng.choice(filler)).replace("{b}", str(rng.randint(1000, 99999)))
        lines.append((sec, ms, f"2026-03-12 {_clock(0, sec, 1)}.{ms:03d} UTC [{rng.randint(2000, 9999)}] app@shop LOG:  "
                               f"duration: {dur:.3f} ms  statement: {text}"))
    for _ in range(dead):
        sec, ms, pid = rng.randint(j0 + 120, j1 - 1), rng.randint(0, 999), rng.randint(2000, 9999)
        lines.append((sec, ms, f"2026-03-12 {_clock(0, sec, 1)}.{ms:03d} UTC [{pid}] app@shop ERROR:  deadlock detected\n"
                               f"2026-03-12 {_clock(0, sec, 1)}.{ms:03d} UTC [{pid}] app@shop DETAIL:  Process {pid} waits for ShareLock on "
                               f"transaction {rng.randint(10 ** 6, 10 ** 7)}; blocked by process {rng.randint(2000, 9999)}."))
    files["postgresql.log"] = "\n".join(x for _, _, x in sorted(lines, key=lambda e: (e[0], e[1]))) + "\n"
    truth.update(slow_updates=str(slow), deadlocks=str(dead))
    # the statistics table at 12:00 and 14:00: its deadlock counter agrees with the log
    f, r = stat_snapshots(seed + 4, at=("1200", "1400"), deadlocks=dead)
    files.update(f)
    truth.update(temp_files=r["temp_files"], wrong_temp_files=r["wrong_temp_files"])
    return files, truth


KINDS: Dict[str, Callable[..., Built]] = {"iostat": iostat, "iostat_series": iostat_series, "vmstat": vmstat,
                                          "replication": replication, "sessions": sessions, "statement_log": statement_log,
                                          "stat_snapshots": stat_snapshots, "incident": incident, "bundle": bundle}


def build(kind: str, seed: int, **options) -> Built:
    if kind not in KINDS:
        raise ValueError(f"unknown data kind {kind!r} (known: {', '.join(sorted(KINDS))})")
    return KINDS[kind](int(seed), **options)


if __name__ == "__main__":
    import sys
    files, truth = build(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    for name, text in files.items():
        print(f"== {name}: {len(text)} bytes, {text.count(chr(10))} lines")
        print("\n".join(text.splitlines()[:8]))
    print({k: (v if len(v) < 60 else v[:60] + "…") for k, v in truth.items()})
