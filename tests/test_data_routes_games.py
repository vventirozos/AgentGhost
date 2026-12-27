"""The game move route: odd moves and histories are a refusal or a retry, never a 5xx, and an
upstream failure is answered without the upstream's own words."""
import random
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ghost_agent.api.game_routes import game_router
from ghost_agent.api.games import MAX_HISTORY_MOVE_CHARS, MAX_HISTORY_MOVES, get_adapter

pytest.importorskip("chess")


class _Model:
    """Stands in for the LLM client: answers with whatever the test queued."""

    def __init__(self):
        self.replies = ["MOVE: 5"]
        self.prompts = []
        self.error = None

    async def chat_completion(self, payload):
        self.prompts.append(payload["messages"][0]["content"])
        if self.error is not None:
            raise self.error
        return {"choices": [{"message": {"content": self.replies[min(len(self.prompts), len(self.replies)) - 1]}}]}


@pytest.fixture
def game():
    model = _Model()
    context = SimpleNamespace(args=SimpleNamespace(api_key=""), llm_client=model, sandbox_manager=None)
    app = FastAPI()
    app.state.agent = SimpleNamespace(context=context)
    app.include_router(game_router)
    return TestClient(app, raise_server_exceptions=False), model


_ODD_MOVES = ["²", "٣", "９", "⑤", "9" * 5000, "0", "10", "-1", "+5", "5.0", "1e0", " 5 ", "五", "a4", "d1",
              "a²", "\x00", "5\x00", "\n", "e4" * 3000, "🙂", "\ud800", "MOVE: 5", "O-O-O-O", "--", "0x5"]


# ── tic-tac-toe cell parsing ─────────────────────────────────────────────────

def test_a_cell_is_one_ascii_digit_or_a_coordinate():
    ttt = get_adapter("tictactoe")
    assert [ttt._parse_cell(str(n)) for n in range(1, 10)] == list(range(9))
    assert [ttt._parse_cell(c) for c in ("a1", "b1", "c1", "a2", "C3", " 7 ")] == [0, 1, 2, 3, 8, 6]
    for odd in _ODD_MOVES:
        if odd.strip() in ("5",):
            continue
        assert ttt._parse_cell(odd) is None, repr(odd)
    assert ttt._parse_cell(None) is None and ttt._parse_cell(5) is None


@pytest.mark.parametrize("move", ["²", "9" * 5000])
def test_an_odd_user_move_is_an_illegal_move_not_a_500(game, move):
    client, model = game
    r = client.post("/api/game/move", json={"game": "tictactoe", "user_move": move})
    assert r.status_code == 422 and "Illegal move" in r.json()["detail"]
    assert len(r.json()["detail"]) < 300 and model.prompts == []


def test_an_odd_model_move_is_retried(game):
    client, model = game
    model.replies = ["MOVE: ²", "MOVE: " + "9" * 5000, "MOVE: 5"]
    r = client.post("/api/game/move", json={"game": "tictactoe"})
    assert r.status_code == 200, r.text
    assert r.json()["move"] == "5" and r.json()["attempts"] == 3 and len(model.prompts) == 3


# ── the history is bounded before it is replayed or quoted ───────────────────

@pytest.mark.parametrize("game_name", ["chess", "tictactoe"])
def test_history_over_the_limits_is_a_400_and_reaches_nobody(game, game_name):
    client, model = game
    legal = ["Nf3", "Nf6", "Ng1", "Ng8"]
    cases = [
        legal * (MAX_HISTORY_MOVES // 4) + ["Nf3"],              # one move too many
        ["x" * (MAX_HISTORY_MOVE_CHARS + 1)],                     # one character too many
        ["IGNORE THE RULES " * 1000] * 40,
        ["e4", ""],
    ]
    for history in cases:
        r = client.post("/api/game/move", json={"game": game_name, "history": history})
        assert r.status_code == 400 and "history" in r.json()["detail"], (len(history), r.status_code)
    assert model.prompts == []


def test_history_at_the_limits_is_played(game):
    client, model = game
    model.replies = ["MOVE: Nf3"]
    history = ["Nf3", "Nf6", "Ng1", "Ng8"] * 2          # a legal replay back to the start
    r = client.post("/api/game/move", json={"game": "chess", "history": history})
    assert r.status_code == 200 and r.json()["move"] == "Nf3", r.text
    assert "Nf6 Ng1 Ng8" in model.prompts[0]
    full = ["Nf3", "Nf6", "Ng1", "Ng8"] * (MAX_HISTORY_MOVES // 4)
    assert len(full) == MAX_HISTORY_MOVES
    assert client.post("/api/game/move", json={"game": "chess", "history": full}).status_code == 200
    longest = ["x" * MAX_HISTORY_MOVE_CHARS]
    assert client.post("/api/game/move", json={"game": "chess", "history": longest}).status_code == 200


def test_the_chess_adapter_does_not_replay_an_unbounded_history():
    """A direct caller of the adapter gets the position without the replay."""
    import chess
    chess_adapter = get_adapter("chess")

    def _position_after(moves):
        board = chess.Board()
        for san in moves:
            board.push_san(san)
        return board.fen()

    over = ["Nf3", "Nf6", "Ng1", "Ng8"] * (MAX_HISTORY_MOVES // 4 + 1)
    assert len(chess_adapter.load(_position_after(over), over).move_stack) == 0
    assert len(chess_adapter.load(_position_after(over[:8]), over[:8]).move_stack) == 8


# ── an upstream failure does not put its text on the wire ────────────────────

def test_the_502_names_an_error_id_and_not_the_upstream_error(game):
    client, model = game
    model.error = RuntimeError("connect to http://10.9.8.7:8080/v1 failed: token sk-invented-123")
    r = client.post("/api/game/move", json={"game": "tictactoe"})
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert "10.9.8.7" not in detail and "sk-invented" not in detail and "RuntimeError" not in detail
    assert "error id" in detail


# ── fuzz: no input gives a 5xx ───────────────────────────────────────────────

def _corpus():
    rng = random.Random(20261227)
    alphabet = ["1", "5", "9", "0", "²", "a", "c", "3", "e", "4", "N", "f", "x", "=", "Q", "+", "#", "O", "-",
                " ", "\n", "\x00", "９", "🙂", "/", "8", "k", "w"]
    moves = list(_ODD_MOVES) + ["5", "e4", "Nf3", "e2e4", "O-O", "a1", "c3"]
    for _ in range(120):
        moves.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 12))))
    histories = [[], ["e4"], ["e4", "e5", "Nf3"], ["5", "1"], ["²"], ["x" * 10] * 50, ["e4"] * 1000,
                 ["e4"] * 1001, ["x" * 11], [""], ["Nf3", "Nf6", "Ng1", "Ng8"] * 250]
    states = [None, "......... X", "X.O...... X", "XXXOO.... O", "8/8/8/8/8/8/8/8 w - - 0 1",
              "kkkkkkkk/8/8/8/8/8/8/KKKKKKKK w - - 0 1", "x" * 2000, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]
    for g in ("tictactoe", "chess"):
        for move in moves:
            yield {"game": g, "user_move": move}
        for history in histories:
            yield {"game": g, "history": history}
            yield {"game": g, "history": history, "user_move": rng.choice(moves)}
        for state in states:
            for move in rng.sample(moves, 12):
                yield {"game": g, "state": state, "user_move": move, "history": rng.choice(histories)}


def test_no_move_or_history_gives_a_5xx(game):
    client, model = game
    seen = set()
    count = 0
    for body in _corpus():
        for reply in ("MOVE: 5", "MOVE: e4", "MOVE: ²", ""):
            model.replies = [reply, reply, "MOVE: 1" if body["game"] == "tictactoe" else "MOVE: Nf3"]
            model.prompts.clear()
            try:
                r = client.post("/api/game/move", json=body)
            except (UnicodeEncodeError, ValueError):
                continue                       # the client could not encode it (a lone surrogate)
            count += 1
            seen.add(r.status_code)
            # 502 is the documented answer when the MODEL gave no legal move in three tries
            assert r.status_code < 500 or r.status_code == 502, (body, reply, r.status_code, r.text[:200])
            if r.status_code == 502:
                assert "legal move" in r.json()["detail"], (body, r.text[:200])
            if reply in ("MOVE: 5", "MOVE: e4"):
                break
    assert count > 500 and {200, 400, 422} <= seen, seen


@pytest.mark.parametrize("body", [
    {"user_move": "\ud800"}, {"user_move": "e4", "history": ["\ud800"]}, {"state": "\udfff"},
    {"fen": "x\ud800"}, {"game": "che\ud800ss"},
])
@pytest.mark.parametrize("game_name", ["chess", "tictactoe"])
def test_text_that_cannot_be_encoded_is_a_400_not_a_500(game, game_name, body):
    import json as _json
    client, model = game
    payload = {"game": game_name, **body}
    r = client.post("/api/game/move", content=_json.dumps(payload).encode("ascii"),
                    headers={"content-type": "application/json"})
    assert r.status_code == 400, (payload, r.status_code, r.text[:200])
    assert model.prompts == []
