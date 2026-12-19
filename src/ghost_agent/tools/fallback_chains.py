"""Tool fallback chains.

When a tool fails, instead of burning a strike and hoping the LLM picks
a better tool next turn, we can automatically suggest (or attempt) the
next-best tool in a predefined fallback chain. This reduces wasted turns
on transient failures and gives the agent a recovery path.

The chains are advisory — they're injected as hints into the diagnostic
message so the LLM makes the final decision, rather than being executed
automatically (which could cause unintended side effects).
"""

import logging
import re
from typing import Optional

logger = logging.getLogger("GhostAgent")

# Fallback chains: tool_name → list of (fallback_tool, hint) pairs.
# When tool_name fails, suggest the first applicable fallback.
FALLBACK_CHAINS = {
    # web_search / deep_research: NO chain (§4UY N1) — each sent the model to the other, which races
    # the SAME engines (2 live calls: a 16 s failure and 71 s for nothing); their failures name their
    # own next step (tests/test_4uy_internet.py enumerates the table against
    # `link_grounding.RESEARCH_TOOLS`).
    "execute": [
        ("file_system", "Read the file first with file_system to check for syntax errors before re-executing."),
    ],
    # vision_analysis: NO chain (§4LM). "Read it as text with file_system"
    # sent the model to a binary-file refusal that points back at vision, and
    # contradicted the failure's own advice ("Do NOT retry"); each vision
    # failure message carries its own next step.
}


def get_fallback_chain_hint(failed_tool: str, error_text: str = "") -> Optional[str]:
    """Get a fallback suggestion for a failed tool.

    Returns a hint string suggesting the next tool to try, or None if
    no fallback chain exists for this tool.
    """
    chain = FALLBACK_CHAINS.get(failed_tool)
    if not chain:
        return None

    error_lower = (error_text or "").lower()

    for fallback_tool, hint in chain:
        # Skip if the error suggests the fallback would also fail
        if fallback_tool == "execute" and "docker" in error_lower:
            continue
        # §4YI: "check for syntax errors" is advice for a syntax error — it followed every failed run
        if failed_tool == "execute" and not re.search(r"syntax\s*error|indentationerror|taberror|unexpected eof",
                                                      error_lower):
            continue
        return f"FALLBACK SUGGESTION: {hint}"

    return None
