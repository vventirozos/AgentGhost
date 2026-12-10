import os
from ghost_agent.tools import runs as R
from ghost_agent.sandbox import services as S

def test_slow_start_answer_keeps_tail_drops_failure_advice():
    sup = ("Service 'w' started (pid 9) but nothing is listening on port 8100 after ~6s. It likely FAILED to bind "
           "(missing dependency, a crash on import, or the app binds a different port). Check the log below BEFORE "
           "trying to reach it:\n--- w log tail ---\ninstalling deps...\nFix the cause (e.g. pip install the missing "
           "module, or point the app at port 8100), then action='restart' name='w'.")
    out = str(R._not_listening_yet("w", 8100, "run_x", sup, "started"))
    assert "installing deps" in out
    assert "likely FAILED" not in out and "Fix the cause" not in out

def test_unpublished_warning_names_the_configured_range(monkeypatch):
    monkeypatch.setenv("GHOST_SANDBOX_SERVICE_PORTS", "18200-18204")
    txt = S.unpublished_port_warning(9999)
    assert "one of 18200-18204" in txt and "8100-8104" not in txt


def test_a_launching_row_is_valid_only_in_its_window_but_a_row_without_a_pid_field_records_no_death():
    import time
    sup = S.ServiceSupervisor.__new__(S.ServiceSupervisor)
    now = time.time()
    assert sup.token_usable("p:a", {"pid": None, "started_at": now})                     # launching
    assert not sup.token_usable("p:a", {"pid": None, "started_at": now - 3600})          # stale launch
    assert sup.token_usable("p:a", {"name": "a", "token": "t"})                          # no pid field, no death
    assert not sup.token_usable("p:a", {"pid": 5, "dead_since": now - 3600})            # recorded death, past grace
