"""The hydration stash (2026-07-14).

(§4NM: the post-turn usefulness judge, its observations ledger and the
dream's RRF refit were removed. §5AS: `VectorMemory.bump_helpful`, the
credit primitive nothing called since then, was removed with its two tests.)
"""

from unittest.mock import MagicMock

from ghost_agent.core.bus import MemoryBus


class TestStash:
    async def test_hydrate_context_returns_the_survivors(self):
        graph = MagicMock()
        graph.owner_facts_matching = MagicMock(return_value=["(Elena) -[LIVES_IN]-> (Kalopetres)"])
        bus = MemoryBus(graph_memory=graph)

        out = await bus.hydrate_context("where do I live")

        assert "Kalopetres" in out
