"""Parse Python the way the SANDBOX will read it (§4YM, §5AB).

Code the model writes runs in the sandbox image, and that Python need not be the agent's own. ``parse_python``
refuses syntax newer than the sandbox's. The other way round it cannot help: an agent on an older Python than the
sandbox refuses syntax that would run there (3.10 to 3.12: ``f"{d["a"]}"``, ``type X = int``), so the agent is best
run on the sandbox's version.
"""
from __future__ import annotations

import ast
import warnings

#: sandbox/Dockerfile and sandbox/docker.py (`python:3.13-slim-bookworm`); a test keeps the three in step.
SANDBOX_PYTHON = (3, 13)

# 3.12+ warns about "\d" in a plain string: the model's code, not ours, and it went to the agent's error log.
# One filter for the name `ast.parse` gives a text without a file; `catch_warnings` is not safe across threads.
warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"<unknown>")


def parse_python(source, *, too_deep_is_fine: bool = True) -> ast.AST:
    """``ast.parse`` by the sandbox's rules; raises what ``ast.parse`` raises."""
    try:
        return ast.parse(source, feature_version=SANDBOX_PYTHON)
    except (RecursionError, MemoryError):            # MemoryError: "Parser stack overflowed", thousands of brackets
        # 3.13 gives up on an expression of some 10,000 terms that older ones read: no verdict is not a refusal.
        # (An outline needs the tree itself, so it asks for the error.)
        if not too_deep_is_fine:
            raise
        return ast.Module(body=[], type_ignores=[])
