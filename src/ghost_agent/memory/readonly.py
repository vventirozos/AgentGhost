"""Read-only façades over the memory stores.

Used to isolate an agent that must be able to READ the operator's memory
but must never WRITE to it — today the coding-loop leaves (the delegated
sub-agent that first used it was removed in §4SI).

Design (hardened 2026-07-14): a **default-allow-reads / explicit-deny-writes**
proxy. Every genuine mutator is intercepted and no-op'd by NAME, and the raw
writable handles (``.real``, the chromadb ``collection``/``client``, the
NetworkX ``nx_graph``) are blocked so a caller can't reach the underlying
store around the façade (``memory_system.real.add(...)`` /
``memory_system.collection.delete(...)``). Everything else proxies through to
the real store, so reads keep working unchanged.

The previous version listed no-op methods by GUESSED names (``add_memory``,
``delete_memory``, ``add_triplet``, ``insert_fact`` …) that DO NOT EXIST on
the real stores, while the real mutators (``add``, ``ingest_document``,
``delete_fragment``, ``add_triplets``, ``delete_by_target`` …) fell straight through ``__getattr__`` to the
writable store and executed. The mutator lists below are pinned to the real
methods and covered by ``tests/test_readonly_memory.py`` so a store growing a
new writer surfaces there.

NOTE: ``core.dream``'s self-play path defines its own equivalent classes
inline (they predate this module and carry self-play-specific behaviour). They
are deliberately left alone — the self-play isolation is proven in production.
Keep the semantics here in sync if you change them there.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger("GhostAgent")


#: what a read-only store's no-op `ingest_document` means to the reader of an ingest failure
READ_ONLY_INGEST = "the knowledge base is read-only in this run, so nothing was stored"


def ingest_batch(memory_system, filename: str, chunks) -> tuple:
    """`memory_system.ingest_document(filename, chunks, _batch=True)` as an ``(ok, msg)`` pair, always.

    A read-only proxy (a project task's) turns every writer into a no-op that
    returns None, and the streaming ingesters unpacked it: live 2026-12-16 a project task's PDF
    ingest died as "cannot unpack non-iterable NoneType object", and the model blamed the PDF."""
    res = memory_system.ingest_document(filename, chunks, _batch=True)
    if isinstance(res, tuple) and len(res) == 2:
        return res
    if res is None and isinstance(memory_system, _ReadOnlyProxy):
        return False, READ_ONLY_INGEST
    return False, f"the store returned {type(res).__name__} instead of a result"


#: §4LH final review: the named lists are a deny-list, and every writer added
#: after them leaked through (four lesson-store writers, since removed with
#: that store). A method named for a mutation —
#: public or private — is a no-op through any façade, listed or not.
_MUTATING_NAME = re.compile(
    r"^_*(?:add|set|save|write|update|upsert|delete|remove|retract|prune|mark|credit|record|bump|"
    r"quarantine|unquarantine|reconcile|heal|learn|forget|wipe|ingest|reset|archive|rotate|store|"
    r"put|insert|merge|apply|purge|clear|drop|rename|restore|relabel|backfill|graduate|"
    r"promote|demote|evict|compact|rebuild|reindex|migrate|repair|refresh|"
    # KB review 10-30: `sync_owner_field` and `rollback_partial_document` reached
    # the real store through the façade (store maintenance now resyncs mirrors)
    r"sync|resync|rollback|stamp)_")


class _ReadOnlyProxy:
    """Base façade: reads proxy through, named mutators no-op, raw writable
    handles are blocked. Subclasses set ``_MUTATORS`` and ``_BLOCKED_ATTRS``.

    A wrap is NOT the marker of a simulated context: that is the context's
    own ``simulated`` flag (``core/isolation.is_simulated_context``, §4TD —
    the ``is_read_only`` attribute these classes carried for that purpose is
    gone, so there is one marker and not two).
    """

    _MUTATORS: frozenset = frozenset()
    # Raw writable handles that must never be reachable THROUGH the proxy.
    # ``real`` is always blocked (the underlying store is kept as ``_real``).
    _BLOCKED_ATTRS: frozenset = frozenset({"real"})

    def __init__(self, real):
        # Stored under a private name so ``proxy.real`` hits __getattr__ and
        # is blocked, while internal code uses ``self._real``.
        self._real = real

    @staticmethod
    def _noop(*a, **kw):
        return None

    def __getattr__(self, name):
        # Only fires for names not found by normal lookup (so the class-level
        # methods / _MUTATORS / _BLOCKED_ATTRS resolve first).
        if name in self._MUTATORS or _MUTATING_NAME.match(name):
            return self._noop
        if name in self._BLOCKED_ATTRS:
            return None
        real = self.__dict__.get("_real")
        if real is None:
            return None
        return getattr(real, name)


class ReadOnlyVectorMemory(_ReadOnlyProxy):
    """Vector store: search/get pass through, every writer is a no-op."""

    _MUTATORS = frozenset({
        "add", "smart_update", "ingest_document", "process_batch",
        "bump_retrievals", "bump_helpful", "forget_episode",
        "delete_document_by_name", "correct_fragment", "delete_fragment",
        "delete_by_query",
        # 2026-07-22: `_update_library_index` writes the operator's real
        # library_index.json. `ingest_document` was already blocked (returns
        # None), but tools/memory.py's `tool_gain_knowledge` only checks for a
        # tuple result, so it fell through and called this DIRECTLY — a
        # self-play ingest permanently registered a synthetic filename with
        # ZERO stored chunks, after which ingest_document's dedup refused every
        # future REAL ingest of that name ("Skipped: already ingested") while
        # query_document returned nothing. Silent, permanent, hand-fixable only.
        "_update_library_index",
        # KB review 10-30: the in-progress ingest marker (I5)
        "mark_ingest_started", "clear_ingest_marker", "_write_ingest_marker",
        "_rollback_interrupted_ingests",
        # legacy guessed names kept harmless in case an external caller used them
        "add_memory", "delete_memory", "forget",
    })
    # chromadb handles are directly writable — never expose them.
    _BLOCKED_ATTRS = frozenset({"real", "collection", "client"})

    def search(self, *a, **kw):
        """Proxy ``search`` but force ``record_retrievals=False`` — a read
        that reinforces retrieval stats is still a WRITE to operator memory,
        which the façade must not perform."""
        real = self.__dict__.get("_real")
        if real is None:
            return ""
        kw["record_retrievals"] = False
        return real.search(*a, **kw)

    def search_advanced(self, *a, **kw):
        """Same contract as ``search``: results pass through, but the
        retrieval-stat bump is forced OFF. Without this the façade leaked a
        writer — `search_advanced` unconditionally called
        `_bump_retrieval_stats`, so a delegated sub-agent (which is granted
        `recall`) mutated operator memory metadata on every single recall."""
        real = self.__dict__.get("_real")
        if real is None:
            return []
        kw["record_retrievals"] = False
        return real.search_advanced(*a, **kw)


class ReadOnlyGraphMemory(_ReadOnlyProxy):
    """Knowledge graph: queries pass through, triple writes are no-ops."""

    _MUTATORS = frozenset({
        "add_triplets", "delete_by_target", "delete_edge", "forget_entries", "forget_entity", "forget_project", "wipe_all", "prune_stale_edges",
        "execute_graph_compression", "bump", "initialize_graph",
        "record_rejected_merge_pairs",      # §4WN (A9): writes a file beside the db
        "record_decided_merge_pairs",       # §5AS (G4): the same file
        # legacy guessed names kept harmless
        "add_triplet", "insert_fact", "delete_triplet",
    })
    # The in-memory NetworkX mirror is directly mutable — block the handle so
    # a caller can't do graph_memory.nx_graph.add_edge(...).
    _BLOCKED_ATTRS = frozenset({"real", "nx_graph"})


__all__ = [
    "ReadOnlyVectorMemory", "ReadOnlyGraphMemory",
]
