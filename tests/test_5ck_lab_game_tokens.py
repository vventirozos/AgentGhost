"""§5CK: an app on the labs host plays through a token of its own, which opens the game routes only."""
import pytest

from ghost_agent.sandbox.services import valid_service_token

TOK = "a" * 43


@pytest.fixture
def tokens(tmp_path, monkeypatch):
    f = tmp_path / "tokens"
    monkeypatch.setenv("GHOST_GAME_TOKENS_FILE", str(f))
    return f


def test_a_listed_token_is_valid_until_its_line_goes(tokens):
    tokens.write_text(f"# apps\n\n{'b' * 43}\n{TOK}  chess-coach\n")
    assert valid_service_token(None, TOK) is True
    for wrong in ("", None, TOK[:-1], TOK + "a", "chess-coach", "#", "apps", f"{TOK}  chess-coach"):
        assert valid_service_token(None, wrong) is False, wrong
    tokens.write_text("")
    assert valid_service_token(None, TOK) is False


@pytest.mark.parametrize("line", ["secret", "-" * 40, "_" * 40, "#" * 40, "=" * 40])
def test_a_short_word_or_a_line_of_dashes_is_no_credential(tokens, line):
    tokens.write_text(f"{line}\n{TOK}\n")
    assert valid_service_token(None, line) is False
    assert valid_service_token(None, TOK) is True


def test_no_variable_no_file_or_a_broken_file_opens_nothing(tokens, monkeypatch):
    assert valid_service_token(None, TOK) is False
    tokens.write_bytes(b"\xff\xfe" + TOK.encode())
    assert valid_service_token(None, TOK) is False
    tokens.write_text(TOK)
    monkeypatch.delenv("GHOST_GAME_TOKENS_FILE")
    assert valid_service_token(None, TOK) is False


def test_an_unreadable_file_does_not_close_the_registry(tokens, monkeypatch):
    import ghost_agent.sandbox.services as services

    class Sup:
        def list_entries(self):
            return [{"key": "k", "token": "live"}]

        def token_usable(self, key, entry):
            return True
    monkeypatch.setattr(services, "get_service_supervisor", lambda mgr: Sup())
    assert valid_service_token(object(), "live") is True


def test_through_the_gate_it_opens_the_game_routes_only(tokens, monkeypatch):
    from fastapi.testclient import TestClient
    from test_5ao_caller_gate import callers, make_app
    monkeypatch.setattr(callers, "pretty_log", lambda *a, **k: None)
    tokens.write_text(TOK + "\n")
    app, _ = make_app()
    c, h = TestClient(app), {"X-Ghost-Service-Token": TOK}
    assert c.get("/api/game/games", headers=h).status_code == 200
    for path in ("/api/sessions", "/api/health", "/api/projects"):
        assert c.get(path, headers=h).status_code == 403, path
    assert c.get("/api/game/games", headers={"X-Ghost-Service-Token": "b" * 43}).status_code == 403
