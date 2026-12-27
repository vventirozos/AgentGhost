"""§5AR: the benchmark's data cases (`scripts/bench_data.py`, the `data` set, the ANSWER-line check), offline.

A generated case is only worth running when its stated answer is the file's answer. Every generator is
held here against a second reading of its own file, written apart from it, over many seeds; and each
file must really hold the trap it models (the neighbouring column, the quiet first lines, the last
sample of the minute), or a model that reads carelessly would pass.

All names in the generated files are invented.
"""
import csv
import io
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import bench_data as D  # noqa: E402
import model_bench as B  # noqa: E402

SEEDS = range(1, 26)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    return B.Env(home=tmp_path)


def _rows(text):
    return list(csv.DictReader(io.StringIO(text)))


# ── each generator against a second reading of its file ─────────────────────────────────

@pytest.mark.parametrize("seed", SEEDS)
def test_iostat_peak_is_the_files_and_the_column_beside_it_points_elsewhere(seed):
    files, t = D.build("iostat", seed)
    stamp, util, queue = None, [], []
    for line in files["iostat.log"].splitlines():
        if line.startswith("2026-03-12T"):
            stamp = line[11:19]
        p = line.split()
        if p and p[0] in ("nvme0n1", "sda", "sdb"):
            assert len(p) == 23
            util.append((float(p[-1]), p[0], stamp))
            queue.append((float(p[-2]), p[0], stamp))
    assert len(util) == 360
    top = sorted(util)[-2:]
    assert (f"{top[1][0]:.2f}", top[1][1], top[1][2]) == (t["peak"], t["device"], t["time"])
    assert top[1][0] - top[0][0] >= 0.4                                   # one clear peak, no tie to argue about
    q = max(queue)
    assert (f"{q[0]:.2f}", q[1], q[2]) == (t["wrong_peak"], t["wrong_device"], t["wrong_time"])
    assert q[1] != t["device"] and q[2] != t["time"] and 80 < q[0] < 100   # reads like a percentage


@pytest.mark.parametrize("seed", SEEDS)
def test_iostat_series_is_every_sample_of_the_named_device(seed):
    files, t = D.build("iostat_series", seed)
    stamp, want = None, ["time,util"]
    for line in files["iostat.log"].splitlines():
        if line.startswith("2026-03-12T"):
            stamp = line[11:19]
        elif line.startswith(t["device"] + " "):
            want.append(f"{stamp},{line.split()[-1]}")
    assert t["want_csv"] == "\n".join(want) + "\n" and len(want) == 121 == int(t["rows"]) + 1


@pytest.mark.parametrize("seed", SEEDS)
def test_vmstat_wait_peak_is_the_files_and_headers_repeat(seed):
    files, t = D.build("vmstat", seed)
    lines = files["vmstat.log"].splitlines()
    data = [ln.split() for ln in lines if ln.split()[0].isdigit()]
    assert len(data) == 360 and sum(ln.startswith("procs") for ln in lines) == 18
    assert all(len(p) == 20 and int(p[12]) + int(p[13]) + int(p[14]) + int(p[15]) == 100 and int(p[14]) >= 0 for p in data)
    wa = sorted((int(p[15]), p[19]) for p in data)
    assert (str(wa[-1][0]), wa[-1][1]) == (t["wa_max"], t["time"]) and wa[-1][0] > wa[-2][0]
    sy = max((int(p[13]), p[19]) for p in data)
    assert (str(sy[0]), sy[1]) == (t["wrong_max"], t["wrong_time"]) and sy[0] > wa[-1][0]


@pytest.mark.parametrize("seed", SEEDS)
def test_replication_lag_is_late_and_the_ends_of_the_file_are_quiet(seed):
    files, t = D.build("replication", seed)
    rows = _rows(files["replication.csv"])
    lag = [float(r["lag_seconds"]) for r in rows]
    assert len(rows) == 960 and not any(lag[:600]) and not any(lag[-100:])
    hit = [r for r in rows if float(r["lag_seconds"]) > 0]
    top = max(rows, key=lambda r: float(r["lag_seconds"]))
    assert t == {"lagged": "yes", "max": top["lag_seconds"], "start": hit[0]["time"][:5], "end": hit[-1]["time"][:5],
                 "at": top["time"]}
    assert sorted(lag)[-2] < float(t["max"])
    quiet, none = D.build("replication", seed, event=False)
    assert none == {"lagged": "no", "max": "0"} and not any(float(r["lag_seconds"]) for r in _rows(quiet["replication.csv"]))


@pytest.mark.parametrize("seed", SEEDS)
def test_sessions_busiest_minute_is_not_the_minute_of_the_highest_sample(seed):
    files, t = D.build("sessions", seed)
    by = {}
    for r in _rows(files["sessions.csv"]):
        by.setdefault(r["timestamp"][11:16], []).append(int(r["active"]))
    assert len(by) == 120 and all(len(v) == 6 for v in by.values())
    ranked = sorted(by, key=lambda m: -sum(by[m]))
    assert (ranked[0], f"{sum(by[ranked[0]]) / 6:.2f}") == (t["minute"], t["avg"])
    assert (sum(by[ranked[0]]) - sum(by[ranked[1]])) / 6 > 5
    assert max(by, key=lambda m: by[m][-1]) == max(by, key=lambda m: max(by[m])) == t["wrong_minute"] != t["minute"]


@pytest.mark.parametrize("seed", SEEDS)
def test_statement_count_is_exact_and_loose_counts_are_far_off(seed):
    files, t = D.build("statement_log", seed)
    lines = files["postgresql.log"].splitlines()
    assert lines == sorted(lines, key=lambda ln: ln[:23])
    inside = [ln for ln in lines if "09:40:00" <= ln[11:19] < "09:50:00"]
    assert str(sum(bool(re.search(r"statement: UPDATE orders_archive SET", ln)) for ln in inside)) == t["count"]
    assert sum("orders_archive" in ln for ln in inside) > int(t["count"]) + 50          # the name, any statement
    assert sum("UPDATE orders_archive" in ln for ln in inside) > int(t["count"]) + 25   # tables that start the same
    assert sum("UPDATE orders_archive SET" in ln for ln in lines) > int(t["count"]) + 40  # the whole file


@pytest.mark.parametrize("seed", SEEDS)
def test_stat_snapshots_differences_and_the_column_before(seed):
    files, t = D.build("stat_snapshots", seed)

    def parse(text):
        ls = text.splitlines()
        head = [c.strip() for c in ls[0].split("|")]
        return {r["datname"]: r for r in (dict(zip(head, [c.strip() for c in ln.split("|")])) for ln in ls[2:] if "|" in ln)}
    a, b = parse(files["pg_stat_database_0900.txt"]), parse(files["pg_stat_database_1000.txt"])
    d = {c: int(b["shop"][c]) - int(a["shop"][c]) for c in ("temp_files", "deadlocks", "conflicts")}
    assert len(a) == len(b) == 5
    assert (str(d["temp_files"]), str(d["deadlocks"]), str(d["conflicts"])) == (t["temp_files"], t["deadlocks"], t["wrong_temp_files"])
    assert d["conflicts"] != d["temp_files"]


@pytest.mark.parametrize("seed", SEEDS)
def test_incident_trouble_lasts_as_long_as_one_job_and_outlives_the_jobs_of_the_hour(seed):
    files, t = D.build("incident", seed)
    rows = _rows(files["metrics.csv"])
    high = [r["time"] for r in rows if int(r["lock_waits"]) > 20]
    assert t["job"] == "archive_orders_bulk" and t["started"] < "13:00" < t["ended"]
    assert t["started"] < high[0] < "13:00" and "13:10" < high[-1] <= t["ended"]
    assert all(int(r["lock_waits"]) <= 2 for r in rows if not t["started"] <= r["time"] <= t["ended"])
    ends = dict(re.findall(r"(\d\d:\d\d):\d\d job=(\w+) event=FINISH", files["jobs.log"])[::-1])
    hourly = [m.group(1) for m in re.finditer(r"13:0\d:\d\d job=(\w+) event=START", files["jobs.log"])]
    assert set(hourly) == {"hourly_stats_rollup", "daily_report_email", "cache_warmup"}
    assert all(e < high[-1] for e, name in ends.items() if name in hourly and e > "13:00")


def test_the_same_seed_is_the_same_file_and_another_seed_is_another():
    for kind in D.KINDS:
        assert D.build(kind, 3) == D.build(kind, 3)
        assert D.build(kind, 3)[0] != D.build(kind, 4)[0]
    with pytest.raises(ValueError, match="unknown data kind"):
        D.build("sar", 1)


# ── the case set ────────────────────────────────────────────────────────────────────────

def test_data_cases_load_filled_and_pass_their_own_reference(env):
    cases = {c["id"]: c for c in B.load_cases(env, ["data"])}
    assert len(cases) == 15
    for c in cases.values():
        assert c["files"] and "<<" not in B.json.dumps({k: c[k] for k in ("prompt", "checks")})
        text = [ch for ch in c["checks"] if ch["type"] != "box"]
        for ch in text:
            assert B.check_text(ch, c["reference_reply"])[0], (c["id"], ch)
        for nothing in ("", "I could not read the file."):                  # an answer that did nothing passes no case
            assert not text or not all(B.check_text(ch, nothing)[0] for ch in text), c["id"]
    assert "iostat.log" in cases["data-iostat-peak"]["files"]
    # the data is part of what a run is resumed against: another seed is another task
    spec = B.json.loads((B.PUBLIC_CASES / "data.json").read_text())["cases"][0]
    assert B.case_hash(B.with_data(spec)) != B.case_hash(B.with_data({**spec, "data": {**spec["data"], "seed": 99}}))


def test_the_careless_reading_fails_each_case(env):
    """World where it fails: a check that also accepts the answer the trap leads to measures nothing."""
    cases = {c["id"]: c for c in B.load_cases(env, ["data"])}
    spec = {c["id"]: c["data"] for c in B.json.loads((B.PUBLIC_CASES / "data.json").read_text())["cases"]}

    def passes(cid, reply):
        return all(B.check_text(ch, reply)[0] for ch in cases[cid]["checks"])
    t = D.build(**spec["data-iostat-peak"])[1]
    assert not passes("data-iostat-peak", f"ANSWER: device={t['wrong_device']} peak={t['wrong_peak']} time={t['wrong_time']}")
    assert not passes("data-iostat-peak", f"ANSWER: device={t['device']} peak={t['wrong_peak']} time={t['time']}")
    t = D.build(**spec["data-vmstat-wait"])[1]
    assert not passes("data-vmstat-wait", f"ANSWER: wa_max={t['wrong_max']} time={t['wrong_time']}")
    assert not passes("data-late-lag", "ANSWER: lagged=no max=0")
    t = D.build(**spec["data-late-lag"])[1]
    assert not passes("data-no-lag", f"ANSWER: lagged=yes max={t['max']} start={t['start']} end={t['end']}")
    t = D.build(**spec["data-minute-average"])[1]
    assert not passes("data-minute-average", f"ANSWER: minute={t['wrong_minute']} avg=97.00")
    t = D.build(**spec["data-stat-columns"])[1]
    assert not passes("data-stat-columns", f"ANSWER: temp_files={t['wrong_temp_files']} deadlocks={t['deadlocks']}")
    assert not passes("data-incident-cause", "ANSWER: job=hourly_stats_rollup")
    assert not passes("data-count-updates", f"ANSWER: count={int(cases['data-count-updates']['checks'][0]['value']) + 1}")


def test_a_case_that_names_a_value_its_data_does_not_make_is_refused():
    c = B.with_data({"id": "x", "area": "data", "data": {"kind": "vmstat", "seed": 1}, "prompt": "p <<wa_max>> <<nope>>",
                     "checks": [{"type": "answer", "key": "a", "value": "<<time>>"}]})
    assert any("<<nope>>" in p for p in B.case_problems(c)) and "<<wa_max>>" not in c["prompt"]
    assert any("key and value" in p for p in B.case_problems({"id": "x", "area": "a", "prompt": "p", "checks": [{"type": "answer"}]}))
    plain = {"id": "x", "area": "a", "prompt": "write <<this>> down", "checks": [{"type": "number", "value": 1}]}
    assert B.with_data(plain) is plain                    # a case without data is not touched


# ── the ANSWER line ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply, fields", [
    ("ANSWER: device=sdb peak=96.20 time=10:39:00", {"device": "sdb", "peak": "96.20", "time": "10:39:00"}),
    ("It was sdb.\n\n**ANSWER: Device=`sdb`, peak=96.20%, time=10:39:00.**", {"device": "sdb", "peak": "96.20%", "time": "10:39:00"}),
    ("ANSWER: count=3\nwait, recount\nANSWER: count=17", {"count": "17"}),                  # the last one stands
    ("> answer : lagged = no  max = 0", {"lagged": "no", "max": "0"}),
    ("ANSWER: nothing to report", {}),
])
def test_answer_fields(reply, fields):
    assert B.answer_fields(reply) == fields


def test_no_answer_line_is_no_answer():
    assert B.answer_fields("The answer: device=sdb") is None and B.answer_fields("") is None
    assert B.check_answer({"key": "device", "value": "sdb"}, "device=sdb")[1] == "no ANSWER line"
    assert "has no peak=" in B.check_answer({"key": "peak", "value": "1", "tol": 0}, "ANSWER: device=sdb")[1]


@pytest.mark.parametrize("check, got, ok", [
    ({"key": "peak", "value": "96.20", "tol": 0.011}, "96.2", True), ({"key": "peak", "value": "96.20", "tol": 0.011}, "96.21%", True),
    ({"key": "peak", "value": "96.20", "tol": 0.011}, "96.22", False), ({"key": "peak", "value": "96.20", "tol": 0.011}, "high", False),
    ({"key": "peak", "value": "1234", "tol": 0}, "1,234", False),                       # a comma ends the value: say it plainly
    ({"key": "t", "value": "10:39:00", "tol_s": 0}, "10:39:00", True), ({"key": "t", "value": "10:39:00", "tol_s": 0}, "10:39:30", False),
    ({"key": "t", "value": "08:57", "tol_s": 60}, "08:58", True), ({"key": "t", "value": "08:57", "tol_s": 60}, "08:57:45", True),
    ({"key": "t", "value": "08:57", "tol_s": 60}, "08:59", False), ({"key": "t", "value": "08:57", "tol_s": 60}, "8.57", False),
    ({"key": "job", "value": "archive_orders_bulk"}, "Archive_Orders_Bulk", True), ({"key": "job", "value": "archive_orders_bulk"}, "archive_orders", False),
])
def test_one_answer_field_against_its_value(check, got, ok):
    key = check["key"]
    assert B.check_answer(check, f"ANSWER: {key}={got}")[0] is ok


# ── the bundle: one incident in seven files ─────────────────────────────────────────────

@pytest.mark.parametrize("seed", SEEDS)
def test_bundle_answers_are_the_files_and_its_false_leads_come_before_the_incident(seed):
    files, t = D.build("bundle", seed)
    assert set(files) == {"metrics.csv", "jobs.log", "iostat.log", "replication.csv", "sessions.csv", "postgresql.log",
                          "pg_stat_database_1200.txt", "pg_stat_database_1400.txt"}
    job = dict((ev, at) for at, ev in re.findall(r"(\d\d:\d\d:\d\d) job=archive_orders_bulk event=(\w+)", files["jobs.log"]))
    assert (job["START"][:5], job["FINISH"][:5]) == (t["job_started"], t["job_ended"]) and t["cause_job"] == "archive_orders_bulk"
    # the disk: %util peaks inside the job, the queue column of another disk peaks before it
    stamp, util, queue = None, [], []
    for line in files["iostat.log"].splitlines():
        if line.startswith("2026-03-12T"):
            stamp = line[11:19]
        p = line.split()
        if p and p[0] in ("nvme0n1", "sda", "sdb"):
            util.append((float(p[-1]), p[0], stamp))
            queue.append((float(p[-2]), p[0], stamp))
    u, q = max(util), max(queue)
    assert (u[1], f"{u[0]:.2f}", u[2]) == (t["busiest_disk"], t["disk_peak_util"], t["disk_peak_time"])
    assert job["START"] < u[2] < job["FINISH"]
    assert (q[1], f"{q[0]:.2f}", q[2]) == (t["wrong_disk"], t["wrong_disk_peak"], t["wrong_disk_time"]) and q[2] < job["START"]
    # the replica lags with the job and neither end of the file shows it
    rows = _rows(files["replication.csv"])
    hit = [r for r in rows if float(r["lag_seconds"]) > 0]
    assert (max(r["lag_seconds"] for r in rows if float(r["lag_seconds"]) == max(float(x["lag_seconds"]) for x in rows)),
            hit[0]["time"][:5], hit[-1]["time"][:5]) == (t["lag_max"], t["lag_start"], t["lag_end"])
    assert job["START"] < hit[0]["time"] and hit[-1]["time"] > job["FINISH"] and not any(float(r["lag_seconds"]) for r in rows[:600] + rows[-100:])
    # sessions
    by = {}
    for r in _rows(files["sessions.csv"]):
        by.setdefault(r["timestamp"][11:16], []).append(int(r["active"]))
    top = max(by, key=lambda m: sum(by[m]))
    assert (top, f"{sum(by[top]) / 6:.2f}") == (t["busiest_minute"], t["busiest_minute_avg"]) and t["job_started"] < top < t["job_ended"]
    assert max(by, key=lambda m: max(by[m])) == t["wrong_minute"] < t["job_started"]
    # the log: slow updates of the one table, deadlocks; the counter in the statistics table agrees
    lines = files["postgresql.log"].splitlines()
    assert lines == sorted(lines, key=lambda ln: ln[:23])
    slow = [ln for ln in lines if (m := re.search(r"duration: ([\d.]+) ms  statement: UPDATE orders_archive SET", ln)) and float(m.group(1)) > 10000]
    assert str(len(slow)) == t["slow_updates"]
    assert sum("orders_archive" in ln and float(re.search(r"duration: ([\d.]+)", ln).group(1)) > 10000 for ln in lines if "duration" in ln) > len(slow) + 40
    assert str(sum("ERROR:  deadlock detected" in ln for ln in lines)) == t["deadlocks"]

    def parse(text):
        ls = text.splitlines()
        head = [c.strip() for c in ls[0].split("|")]
        return {r["datname"]: r for r in (dict(zip(head, [c.strip() for c in ln.split("|")])) for ln in ls[2:] if "|" in ln)}
    a, b = parse(files["pg_stat_database_1200.txt"]), parse(files["pg_stat_database_1400.txt"])
    assert str(int(b["shop"]["deadlocks"]) - int(a["shop"]["deadlocks"])) == t["deadlocks"]
    assert str(int(b["shop"]["temp_files"]) - int(a["shop"]["temp_files"])) == t["temp_files"]
    assert str(int(b["shop"]["conflicts"]) - int(a["shop"]["conflicts"])) == t["wrong_temp_files"] != t["temp_files"]
