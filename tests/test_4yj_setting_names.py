"""§4YJ: a setting's name in a query (`hot_standby_feedback`) and the page titled in words ("Hot Standby"). The official
PostgreSQL page was hidden as off-topic in four searches on 12-19, below six blog posts."""
import pytest

from ghost_agent.tools import search as S

DOC = {"title": "PostgreSQL: Documentation: 19: 26.4. Hot Standby", "href": "https://www.postgresql.org/docs/current/hot-standby.html",
       "body": "This section describes how to connect and run queries while the server is in archive recovery."}


def rows(*extra):
    good = [{"title": f"PostgreSQL vacuum conflict recovery {i}", "body": "hot_standby_feedback off", "href": f"https://e{i}.org"} for i in range(4)]
    return good + list(extra)


@pytest.mark.parametrize("query, row, shown", [
    ("postgresql hot_standby_feedback off replication slots bloat primary", DOC, True),
    ("postgresql max_standby_streaming_delay -1 replication slots bloat primary", DOC, True),
    # the subject is still required: a page that shares a word of the setting only is another product's
    ("postgresql hot_standby_feedback off replication slots bloat primary",
     {"title": "Generators: hot standby explained", "body": "diesel", "href": "https://g.org"}, False),
    # the subject alone is still not enough
    ("postgresql hot_standby_feedback off replication slots bloat primary",
     {"title": "PostgreSQL: Downloads", "body": "packages", "href": "https://www.postgresql.org/download/"}, False),
    # short parts ("max", "hot", "log", "min") say nothing
    ("postgresql log_min_error replication slots bloat primary",
     {"title": "PostgreSQL log of changes, min version", "body": "", "href": "https://x.org"}, False),
    # the subject's own name inside the setting is not a second detail
    ("docker docker_opts replication slots bloat primary", {"title": "Docker hub", "body": "images", "href": "https://h.org"}, False),
    ("postgresql postgres_fdw replication slots bloat primary offline", {"title": "PostgreSQL 17 released - Postgres news", "body": "", "href": "https://n.org"}, False),
    # words in a query without a setting's name are judged as before
    ("postgresql standbys feedback replication slots bloat primary offline", {"title": "PostgreSQL 教程", "body": "", "href": "https://r.cn"}, False),
])
def test_what_is_shown(query, row, shown):
    kept, low = S.prune_off_topic(query, [{**r, "body": query} for r in rows()] + [row])
    assert (row in kept) is shown and not low
