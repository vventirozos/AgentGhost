"""§4WN — the recall pool and headings (B5, B6). The owner-fact RANKING rules
(B1–B4, B7, r2–r13) were rolled back to the original after 13 review rounds;
their tests went with them (PROJECT_JOURNAL §4WN).

Each test names the world in which it fails (what the review measured on a
copy of a store). All owner data is fictional: Elena, her husband Markos, sons
Kosmas and Petros, the dog Bruno, "Kaledonias 83, Kalopetres 10101",
Athens/Patras. No embedder, no model, no network: the vector store is a
stand-in, the graph and the profile are the real stores in a temp dir.
"""
import asyncio


from ghost_agent.memory.graph import GraphMemory
from ghost_agent.tools import memory as mem


class _Mem:
    """Returns the rows a test gives it, honouring ``limit`` like the real store."""

    def __init__(self, rows=(), identity=(), vectors=None):
        self.rows, self.identity, self.vectors = list(rows), list(identity), vectors
        self.limits = []

    def search_advanced(self, query, limit=10, where=None, record_retrievals=True):
        if where == {"type": "identity"}:
            return list(self.identity)[:limit]
        self.limits.append(limit)
        return list(self.rows)[:limit]

    def bump_retrievals(self, ids):
        pass

    def get_library(self):
        return []

    @property
    def embedding_fn(self):
        if self.vectors is None:
            return None
        return lambda texts: [self.vectors[t] for t in texts]


def _row(score, text, typ="auto", ts="2026-11-08T10:00:00Z", rid=None):
    return {"id": rid or f"{typ}-{score}-{len(text)}", "score": score, "text": text,
            "metadata": {"type": typ, "timestamp": ts}}


def _recall(query, **kw):
    kw.setdefault("memory_system", _Mem())
    return str(asyncio.run(mem.tool_recall(query=query, **kw)))


#: the owner's edges, as mirrors and extractor facts write them (oldest first)
_EDGES = [
    ("HAS_RELATIONSHIPS_HUSBAND_NAME", "markos"), ("HAS_RELATIONSHIPS_SON_NAME", "kosmas"),
    ("HAS_RELATIONSHIPS_SON_BIRTHDAY", "2015-04-02"), ("HAS_ASSETS_VEHICLES", "blue hatchback"),
    ("HAS_ASSETS_UPS_INSTALLATION", "ups in the hall closet"), ("HAS_INVESTMENTS_ALLOCATION", "ninety percent world fund"),
    ("HAS_LOCATION", "athens"), ("HAS_WORK_COMPANY", "orbitdata"), ("HAS_CONDITION", "asthma"),
    ("HAS_PET_DOG_NAME", "bruno"),                          # the NEWEST edge
]


def _graph(tmp_path):
    g = GraphMemory(tmp_path)
    for i, (p, o) in enumerate(_EDGES):
        g.add_triplets([{"subject": "user", "predicate": p, "object": o}], raw=True, as_of=1.7e9 + i * 86400)
    return g


# ── B1 (1): the word rule ────────────────────────────────────────────────────


def test_b5_notes_after_the_graph_section_have_their_own_heading(tmp_path):
    # world: "Found N memories" printed the notes straight under "### TOPOLOGICAL GRAPH EDGES"
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "nginx", "predicate": "RUNS_ON", "object": "debian"}], raw=True)
    out = _recall("nginx reverse proxy", graph_memory=g,
                  memory_system=_Mem(rows=[_row(0.30, "nginx proxy_pass needs a trailing slash")]))
    i_graph, i_head = out.index("### TOPOLOGICAL GRAPH EDGES"), out.index("### STORED NOTES AND PAST REQUESTS")
    assert i_graph < i_head < out.index("proxy_pass needs")


# ── B6: the pool is filtered before it is cut ───────────────────────────────

def test_b6_a_note_ranked_after_ten_off_topic_past_requests_is_still_seen():
    # world: 10 rows fetched, past requests then dropped by topic: the 11th-ranked note never showed
    eps = [_row(0.20 + i / 100, f"status update {i}", "episode", rid=f"ep{i}") for i in range(12)]
    note = _row(0.33, "kubernetes ingress needs the controller installed", rid="n1")
    out = _recall("kubernetes ingress controller", memory_system=_Mem(rows=eps + [note]))
    assert "controller installed" in out


def test_b6_no_more_than_ten_rows_are_shown():
    rows = [_row(0.20 + i / 200, f"kubernetes ingress note {i}", rid=f"n{i}") for i in range(20)]
    out = _recall("kubernetes ingress", memory_system=_Mem(rows=rows))
    assert out.count("CONTENT:") == 10


# ── A2 (r2): the near-duplicate ordering was removed — see tools/memory.py ──


# ── r2: owner recalls the r1 rules broke ────────────────────────────────────


def test_r6_a_profile_row_past_the_shown_cut_does_not_hide_its_edge(tmp_path):
    """r6 world: rows 11–30 of the pool marked their edge "already printed" and were
    then cut — "my laptop fan is loud" showed the laptop nowhere."""
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_ASSETS_LAPTOP", "object": "thinkpad x1"}],
                   raw=True, as_of=1.8e9)
    q = "my laptop fan is loud"
    notes = [_row(0.20 + i * 0.009, f"NOTE-{i} past request: {q} variant {i}", rid=f"n{i}") for i in range(10)]
    ident = [_row(0.335, "User assets_laptop is thinkpad x1", "identity", rid="idl")]
    out = _recall(q, graph_memory=g, memory_system=_Mem(rows=notes + ident))
    assert "thinkpad" in out.lower(), out


def test_r10_a_superseded_best_match_is_not_cut_by_weaker_current_rows(tmp_path):
    """r10 world: superseded-last BEFORE the cut let ten weaker current notes push out the
    closest row ("what was the old office wifi password")."""
    rows = [dict(_row(0.12, "office wifi password was hunter2", rid="old"),
                 metadata={"type": "auto", "timestamp": "2026-01-01T00:00:00Z", "superseded": "2026-02-01"})]
    rows += [_row(0.20 + i * 0.013, f"unrelated office note {i}", rid=f"n{i}") for i in range(12)]
    out = _recall("what was the old office wifi password", memory_system=_Mem(rows=rows))
    assert "hunter2" in out, out


def test_r14_owner_named_profile_rows_are_not_cut_for_closer_filler():
    """r14 world: profile rows named for the owner beyond the six-fact cap fell into the
    rows and the 10-closest cut dropped them for unrelated profile filler (0.38–0.40)
    — "tell me about my family and my health" lost the husband's name."""
    rows = [_row(0.38 + i * 0.002, f"unrelated stored note {i}", rid=f"n{i}") for i in range(12)]
    named = [dict(_row(0.44, f"User relationships_husband_x{i} is zval{i}q", rid=f"p{i}"),
                  metadata={"type": "identity"}) for i in range(20)]
    out = _recall("tell me about my family", memory_system=_Mem(rows=rows, identity=named))
    assert all(f"zval{i}q" in out for i in range(20)), out


def test_r15_the_held_back_note_counts_only_rows_the_original_could_show(tmp_path, monkeypatch):
    """r15 world: with the profile unreadable, street-like rows at ranks 11–30 of the
    new pool were counted as "held back" — rows the 10-row cut drops anyway."""
    rows = [_row(0.20 + i * 0.01, f"nginx reload note {chr(97 + i)}", rid=f"n{i}") for i in range(10)]
    rows += [_row(0.35 + i * 0.01, f"send it to Kaledonias 8{i}, Kalopetres 10101", rid=f"s{i}") for i in range(5)]

    class _Broken:
        def get_context_string(self, *a, **k):
            raise RuntimeError("corrupt profile")
        load = get_context_string

    out = _recall("nginx config reload", memory_system=_Mem(rows=rows), profile_memory=_Broken())
    assert "held back" not in out, out
