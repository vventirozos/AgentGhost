"""§5BF: a call that asks not to think does not think on Splash 1.9.3 either."""
from ghost_agent.core import model_profile as M

OFF = {"messages": [{"role": "user", "content": "One word: TASK or CHAT?"}], "max_tokens": 8,
       "chat_template_kwargs": M.no_think_kwargs()}
FIELD = "thinking_token_budget"


def test_a_thinking_off_call_carries_a_budget_of_zero_on_splash():
    """Fails where Splash 1.9.3 reads "no thinking" as "a little": the short answer comes back empty."""
    prof = M.from_dict({"name": "muse-on-splash", "engine": "splash"})
    sent = M.shape(OFF, prof)
    # §5BI: the budget is the whole switch; the template's own one rewrote the head and was refused beside a level
    assert sent[FIELD] == 0 and not sent.get("chat_template_kwargs") and FIELD not in OFF
    child = M.from_dict({"name": "child", "extends": "muse-on-splash"}, {**M.BUILTIN, prof.name: prof})
    assert M.shape(OFF, child)[FIELD] == 0
    # a call that may think is untouched, and the caller's own number stays
    think = {**OFF, "chat_template_kwargs": {"enable_thinking": True}}
    assert FIELD not in M.shape(think, prof) and FIELD not in M.shape({"messages": OFF["messages"]}, prof)
    assert M.shape({**OFF, FIELD: 64}, prof)[FIELD] == 64


def test_a_profile_file_as_the_hosts_have_it(tmp_path):
    """Fails where `null`, which the files say since before Splash had such a field, keeps it out of the live calls."""
    import json
    (tmp_path / "p.json").write_text(json.dumps({"name": "p-splash", "extends": "qwen38", "think_off_request": None,
                                                 "engine": "splash"}))
    known, bad = M.load_all(tmp_path)
    assert not bad and M.shape(OFF, known["p-splash"])[FIELD] == 0
    # a llama field of the profile it extends is not Splash's
    base = M.from_dict({"name": "b", "think_off_request": {"reasoning_budget_tokens": 0}})
    child = M.from_dict({"name": "c", "extends": "b", "engine": "splash", "think_off_request": None}, {**M.BUILTIN, "b": base})
    assert child.think_off_request == {FIELD: 0}


def test_no_other_engine_and_no_explicit_choice_is_changed():
    """Fails where llama-server, which has its own field names, gets this one, or where a profile cannot say no."""
    for prof in (M.QWEN38, M.GEMMA, M.GENERIC, M.from_dict({"name": "x"}), M.from_dict({"name": "x", "engine": "llama"}),
                 M.from_dict({"name": "x", "engine": "splash", "think_off_request": {}})):
        assert FIELD not in M.shape(OFF, prof)
    own = M.from_dict({"name": "x", "engine": "splash", "think_off_request": {FIELD: 16}})
    assert M.shape(OFF, own)[FIELD] == 16
