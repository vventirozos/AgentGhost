"""The "did anything actually render?" check on a browser screenshot.

Moved out of browser.py (§4XC) so browser.py stays under its size cap — tool
code only lives there; browser.py re-exports the name.
"""


def analyze_screenshot_render(host_path, sample_max: int = 200, *, sandbox_dir=None):
    """Objective "did anything actually render?" check on a screenshot PNG.

    The live failure was the agent claiming a Minecraft world rendered when
    the screenshot was empty blue sky (the world only loads after a pointer-
    lock click). A screenshot + an LLM/vision self-assessment couldn't catch
    it — the model described what it EXPECTED. This is the un-gameable
    ground-truth signal: a near-UNIFORM frame (one colour dominating, very
    few distinct colours) is the signature of a blank / loading / sky-only
    capture, regardless of what the model claims.

    Returns ``{dominant_pct, distinct_colors, verdict, note}`` or ``None``
    when PIL or the file is unavailable (caller treats None as "no signal").
    """
    try:
        from PIL import Image
    except Exception:
        return None
    try:    # §4XC: capped, never via a link/FIFO; shrink BEFORE the RGB convert (a huge planted frame)
        import io
        from ..utils.host_paths import cap_image_pixels, read_capped
        cap_image_pixels()
        # §4XC r1: with the sandbox known, re-walked from its OUTER root with
        # O_NOFOLLOW at every component (a parent swapped for a link after the
        # path was made was followed)
        if sandbox_dir is not None:
            from ..utils.host_paths import sandbox_boundary
            raw = read_capped(host_path, 50 * 1024 * 1024 + 1, root=sandbox_boundary(sandbox_dir))
        else:
            raw = read_capped(host_path, 50 * 1024 * 1024 + 1)
        if len(raw) > 50 * 1024 * 1024:
            return None
        img = Image.open(io.BytesIO(raw))
        img.thumbnail((sample_max, sample_max))
        img = img.convert("RGB")
    except Exception:
        return None
    try:
        px = list(img.getdata())
    except Exception:
        return None
    total = len(px)
    if total == 0:
        return None
    from collections import Counter
    # Quantise to 5-bit/channel buckets so anti-aliasing/gradient noise
    # doesn't inflate the distinct-colour count (a sky gradient is still
    # "basically one colour" for our purposes).
    buckets = Counter((r >> 3, g >> 3, b >> 3) for r, g, b in px)
    dominant = buckets.most_common(1)[0][1]
    dominant_pct = dominant / total
    distinct = len(buckets)
    # "uniform" needs BOTH a dominant colour AND few distinct buckets. A
    # dominant-colour-only rule (the original `>= 0.80 or`) false-flagged
    # every white-background TEXT page as "BLANK/sky-only" — ordinary docs
    # pages are >80% white but their anti-aliased glyphs span dozens of
    # colour buckets, while a real blank/sky/loading frame has almost none.
    # Poisoned evidence cuts both ways: a false BLANK invites the verifier
    # to refute a true "the page renders" claim.
    if (dominant_pct >= 0.80 and distinct <= 24) or distinct <= 6:
        verdict = "uniform"
        note = (
            f"{dominant_pct:.0%} of the frame is a single colour "
            f"({distinct} distinct colours) — this capture looks BLANK / "
            f"sky-only / a loading screen, NOT a populated scene. Any claim "
            f"that content (terrain, a chart, a UI) renders is UNSUPPORTED "
            f"by this screenshot. Interact first (e.g. screenshot with "
            f"click_center=true to focus/lock a canvas game, or raise "
            f"settle_ms), re-capture, or honestly report it is still broken."
        )
    else:
        # NOT "the frame contains visual content" — that sentence was an
        # assertion this instrument cannot support, and it was believed.
        # Live (2026-09-15): a Telegram share overlay — a gradient with a
        # 3-button pill and nothing else — scored 13% dominant / 182
        # colours and was reported HAS_CONTENT; the turn spent three
        # screenshot+vision rounds re-confirming an empty frame and then
        # filed the answer it was looking for as "not obtained".
        #
        # Every pixel statistic was measured against a labelled set and
        # none separates the two populations: the overlay's edge density
        # (0.011) is HIGHER than a correctly rendered desktop UI's
        # (0.009), so a tighter pixel rule would fail good pages. The
        # probe can only ever detect the UNIFORM case, so it now reports
        # its numbers and says what it does not know, rather than
        # certifying a render. (§4CM: when a proxy cannot carry the
        # property, drop the gate and report the number.)
        verdict = "indeterminate"
        note = (
            f"{dominant_pct:.0%} dominant colour across {distinct} distinct "
            f"colours — NOT blank, but this check cannot confirm the content "
            f"you wanted is present (page chrome on a background scores the "
            f"same as a full page). Confirm from DOM_TEXT_CHARS below or by "
            f"reading the image; if the page loads its content lazily, a bare "
            f"screenshot captures the pre-render state — re-take it with "
            f"settle_ms, or run goto → sleep → screenshot in ONE "
            f"operation='interact' actions list."
        )
    return {
        "dominant_pct": round(dominant_pct, 3),
        "distinct_colors": distinct,
        "verdict": verdict,
        "note": note,
    }
