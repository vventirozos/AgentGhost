#!/usr/bin/env python3
r"""§4VQ battery — slack-af (2026-11-26): `image_generation(face_only=true)` renders only a square around the
head beside the face to use and pastes it back into the original photo (tools/face_region.py), with a line-up
check before the paste and a measured "the swap did not apply" note.
Coverage-selected, parallel (scripts/battery_cov.py); the real src/ is never mutated. A no-op control must
SURVIVE, a known-bad control must DIE.      python3 scripts/mutate_4vq.py [-jN] [all|rerun M1 M2 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FR = "src/ghost_agent/tools/face_region.py"
IG = "src/ghost_agent/tools/image_gen.py"
AG = "src/ghost_agent/core/agent.py"
RG = "src/ghost_agent/tools/registry.py"
MUT = [
    ('CONTROL no-op', FR, 'def find_faces(im) -> List[Face]:', 'def find_faces(im) -> List[Face]:  # no-op'),
    ('CONTROL known-bad', FR, '    if not faces:\n        return "no face was found"', '    if False:\n        return "no face was found"'),
    ('D1 score-is-product', FR, 'score = np.sqrt(np.clip(outputs[f"cls_{s}"][0, :, 0], 0, 1) * np.clip(outputs[f"obj_{s}"][0, :, 0], 0, 1))', 'score = (np.clip(outputs[f"cls_{s}"][0, :, 0], 0, 1) * np.clip(outputs[f"obj_{s}"][0, :, 0], 0, 1))'),
    ('D2 no-threshold', FR, 'for i in np.nonzero(score >= min_score)[0]:', 'for i in np.nonzero(score > 0)[0]:'),
    ('D3 no-nms', FR, '        if all(_iou(f, k) <= _NMS_IOU for k in kept):', '        if True:'),
    ('D7 centre-not-corner', FR, '(cx - w / 2) / scale, (cy - h / 2) / scale', '(cx - w / 2) / scale, cy / scale'),
    ('D8 stretched-into-square', FR, '    nw, nh = max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))\n    canvas', '    nw, nh = _NET_SIDE, _NET_SIDE\n    canvas'),
    ('D9 scale-by-width', FR, '    scale = _NET_SIDE / max(rgb.size)', '    scale = _NET_SIDE / rgb.width'),
    ('D10 row-col-swapped', FR, '            row, col = divmod(int(i), n)', '            col, row = divmod(int(i), n)'),
    ('D11 iou-zero', FR, '    return (ix * iy / union) if union > 0 else 0.0', '    return 0.0'),
    ('W1 rival-ignored', FR, '    if alone and len(by_area) > 1 and', '    if False and len(by_area) > 1 and'),
    ('W2 rival-for-reference', FR, '    if alone and len(by_area) > 1 and', '    if len(by_area) > 1 and'),
    ('W3 best-by-score', FR, '    by_area = sorted(faces, key=lambda f: f[3] * f[4], reverse=True)', '    by_area = sorted(faces, reverse=True)'),
    ('W4 rival-share', FR, 'RIVAL_AREA_SHARE = 0.5', 'RIVAL_AREA_SHARE = 0.4'),
    ('W4b rival-share-up', FR, 'RIVAL_AREA_SHARE = 0.5', 'RIVAL_AREA_SHARE = 0.51'),
    ('W5 square-by-width', FR, '    side = max(1, min(round(scale * max(fw, fh)), w, h))', '    side = max(1, min(round(scale * fw), w, h))'),
    ('W6 square-past-picture', FR, '    side = max(1, min(round(scale * max(fw, fh)), w, h))', '    side = max(1, round(scale * max(fw, fh)))'),
    ('W7 left-unclamped', FR, '    left = min(max(0, round(cx - side / 2)), w - side)\n    top = min(max(0, round(cy - side / 2)), h - side)\n    return (left, top, left + side, top + side)', '    left = round(cx - side / 2)\n    top = min(max(0, round(cy - side / 2)), h - side)\n    return (left, top, left + side, top + side)'),
    ('W8 top-unclamped', FR, '    top = min(max(0, round(cy - side / 2)), h - side)\n    return (left, top, left + side, top + side)', '    top = round(cy - side / 2)\n    return (left, top, left + side, top + side)'),
    ('W9 head-scale', FR, 'HEAD_SCALE = 2.6', 'HEAD_SCALE = 2.2'),
    ('R1 tall', FR, 'REFERENCE_TALL = 2.6', 'REFERENCE_TALL = 2.0'),
    ('R2 min-wide', FR, 'REFERENCE_MIN_WIDE = 1.4', 'REFERENCE_MIN_WIDE = 1.0'),
    ('R3 face-at', FR, 'REFERENCE_FACE_AT = 0.4', 'REFERENCE_FACE_AT = 0.5'),
    ('R4 no-wide-cap', FR, '    bw = max(1, min(w, bw, round(bh * hi)))', '    bw = max(1, min(w, bw))'),
    ('R5 thin-panel', FR, '    if bw < bh * lo:                       # a narrow picture: less height, not a thinner panel', '    if False:'),
    ('R6 past-the-height', FR, '    bh = max(1, min(h, round(REFERENCE_TALL * fh)))', '    bh = max(1, round(REFERENCE_TALL * fh))'),
    ('R7 ref-left-unclamped', FR, '    left = min(max(0, round(x + fw / 2 - bw / 2)), w - bw)', '    left = round(x + fw / 2 - bw / 2)'),
    ('R8 ref-top-unclamped', FR, '    top = min(max(0, round(y + fh / 2 - REFERENCE_FACE_AT * bh)), h - bh)', '    top = round(y + fh / 2 - REFERENCE_FACE_AT * bh)'),
    ('R9 aspect-lo', FR, 'REFERENCE_ASPECT = (0.5, 0.75)', 'REFERENCE_ASPECT = (0.6, 0.75)'),
    ('P1 small-face-allowed', FR, '    if max(face[3], face[4]) < MIN_FACE_PX:', '    if False:'),
    ('P2 close-up-allowed', FR, '    if (box[2] - box[0]) > MAX_REGION_SHARE * min(scene.size):', '    if False:'),
    ('P3 two-people-allowed', FR, '    face = main_face(find_faces(scene), alone=True)', '    face = main_face(find_faces(scene), alone=False)'),
    ('P4 reference-rivals-refused', FR, '    ref_face = main_face(find_faces(ref), alone=False)', '    ref_face = main_face(find_faces(ref), alone=True)'),
    ('P5 exif-ignored', FR, '        rgb = _on_white(ImageOps.exif_transpose(im))', '        rgb = _on_white(im)'),
    ('P6 no-size-cap', FR, '    if max(rgb.size) > max_side:', '    if False:'),
    ('P7 cap-value', FR, 'MAX_SIDE = 2048', 'MAX_SIDE = 4096'),
    ('P8 reference-stretched', FR, '    panel_w = round(COMBINED_HEIGHT * (ref_box[2] - ref_box[0]) / (ref_box[3] - ref_box[1]))', '    panel_w = round(COMBINED_HEIGHT * 0.75)'),
    ('P9 no-gap', FR, '    strip.paste(right, (COMBINED_HEIGHT + COMBINED_GAP, 0))', '    strip.paste(right, (COMBINED_HEIGHT, 0))'),
    ('P11 whole-scene-as-head', FR, '    left = scene.crop(box).resize((COMBINED_HEIGHT, COMBINED_HEIGHT), Image.Resampling.LANCZOS)', '    left = scene.resize((COMBINED_HEIGHT, COMBINED_HEIGHT), Image.Resampling.LANCZOS)'),
    ('P12 min-face-value', FR, 'MIN_FACE_PX = 40', 'MIN_FACE_PX = 20'),
    ('P13 max-region-value', FR, 'MAX_REGION_SHARE = 0.85', 'MAX_REGION_SHARE = 1.0'),
    ('A7 flat-band-zero', FR, '    if a.std() < 1e-3 or b.std() < 1e-3:\n        return None\n    return float(np.corrcoef', '    if False:\n        return None\n    return float(np.corrcoef'),
    ('B1 hard-paste', FR, '    out.paste(patch, (l, t), feather_mask(side, (l == 0, t == 0, r == w, b == h)))', '    out.paste(patch, (l, t))'),
    ('B2 flush-ignored', FR, 'feather_mask(side, (l == 0, t == 0, r == w, b == h)))', 'feather_mask(side, (False, False, False, False)))'),
    ('B3 pasted-at-origin', FR, '    out.paste(patch, (l, t), feather', '    out.paste(patch, (0, 0), feather'),
    ('B4 flush-sides-swapped', FR, '    m = np.outer(axis(flush[1], flush[3]), axis(flush[0], flush[2]))', '    m = np.outer(axis(flush[0], flush[2]), axis(flush[1], flush[3]))'),
    ('B5 low-edge-never-fades', FR, '        if not lo_flush:\n', '        if False:\n'),
    ('B6 high-edge-never-fades', FR, '        if not hi_flush:\n', '        if False:\n'),
    ('B7 feather-share', FR, 'FEATHER_SHARE = 0.10', 'FEATHER_SHARE = 0.02'),
    ('B8 returns-the-patch-size', FR, '    out = plan_.scene.copy()\n    w, h = out.size', '    out = plan_.scene.copy().resize(patch.size)\n    w, h = out.size'),
    ('C1 inside-outside-swapped', FR, '    return float(diff[inside].mean()), float(diff[~inside].mean())', '    return float(diff[~inside].mean()), float(diff[inside].mean())'),
    ('C2 unreadable-raises', FR, '    except Exception:  # noqa: BLE001 — unreadable: no measurement\n        return None', '    except ZeroDivisionError:\n        return None'),
    ('C3 ratio', FR, 'FACE_CHANGED_RATIO = 1.5', 'FACE_CHANGED_RATIO = 1.2'),
    ('C3b ratio-up', FR, 'FACE_CHANGED_RATIO = 1.5', 'FACE_CHANGED_RATIO = 2.2'),
    ('C4 none-is-unchanged', FR, '    if not change:\n        return False', '    if not change:\n        return True'),
    ('C5 never-unchanged', FR, '    return inside < FACE_CHANGED_RATIO * max(outside, 1e-6)', '    return False'),
    ('C6 face-box-not-offset', FR, '    x0, y0 = max(0, round(fx - l)), max(0, round(fy - t))', '    x0, y0 = max(0, round(fx)), max(0, round(fy))'),
    ('T1 flag-ignored', IG, '    if not _truthy(face_only):\n        return None, ""', '    if True:\n        return None, ""'),
    ('T3 detector-failure-raises', IG, '    except Exception as e:  # noqa: BLE001 — a missing detector must not cost the edit', '    except ZeroDivisionError as e:'),
    ('T4 reason-unsaid', IG, '        return None, (f"NOTE: `face_only` was not possible ({got}); the whole first picture was edited instead"\n                      + _smaller_words() + ". ")', '        return None, ""'),
    ('T5 not-implied', IG, '        _keep = (_truthy(keep_first) or _truthy(face_only)) and bool(_uploads)', '        _keep = _truthy(keep_first) and bool(_uploads)'),
    ('T10 head-note-gone', IG, '                              if _face_plan is not None else\n                              f"The result was cut back to the first picture; the whole render is {_whole_name}. ")', '                              if False else\n                              f"The result was cut back to the first picture; the whole render is {_whole_name}. ")'),
    ('T14 estimate-ladder', IG, '    panels = 0 if (_truthy(a.get("keep_first")) or _truthy(a.get("face_only"))) and n_refs else', '    panels = 0 if _truthy(a.get("keep_first")) and n_refs else'),
    ('T16 face-note-dropped', IG, '            _edit_note += _keep_ref_note + _crop_note + _face_note + "\\n\\n"', '            _edit_note += _keep_ref_note + _crop_note + "\\n\\n"'),
    ('T17 plan-strip-unused', IG, '                if _face_plan is not None:\n                    data, _crop_box = _face_plan.strip, _face_plan.crop_box\n                else:', '                if False:\n                    data, _crop_box = _face_plan.strip, _face_plan.crop_box\n                else:'),
    ('S1 member-refused', AG, '"seed", "transparent", "size", "reference_images", "subjects", "keep_first",\n                                    "face_only"})', '"seed", "transparent", "size", "reference_images", "subjects", "keep_first"})'),
    ('S2 schema-gone', RG, '                        "face_only": {\n                            "type": "boolean",', '                        "face_only_x": {\n                            "type": "boolean",'),
    ('E2 edge-tolerance-wide', FR, 'EDGE_TOLERANCE = 0.015', 'EDGE_TOLERANCE = 0.04'),
    ('E2b edge-tolerance-tight', FR, 'EDGE_TOLERANCE = 0.015', 'EDGE_TOLERANCE = 0.002'),
    ('T7 old-cut-check', IG, '    head = await asyncio.to_thread(face_region.take_whole if whole else face_region.take_head, plan, render_bytes)', '    head = None'),
    ('T23 kept-render-stale', IG, '                _whole_render = image_bytes             # the render that was kept', '                pass'),
    ('T24 second-failure-raises', IG, '                    except Exception as _re:  # noqa: BLE001 — the first render stands', '                    except ZeroDivisionError as _re:'),
    ('T26 two-retries', IG, 'FACE_RETRIES = 1', 'FACE_RETRIES = 2'),
    ('T27 unchanged-is-fine', IG, '    return head, (1 if face_region.face_unchanged(moved) else 2)', '    return head, 2'),
    ('T28 moved-is-fine', IG, '    if not head:\n        return None, 0', '    if not head:\n        return None, 2'),
    ('E1 width-place-unchecked', FR, '    if abs(width - round(plan_.crop_box[0] * rgb.width)) > EDGE_TOLERANCE * rgb.width or match < ALIGN_MIN:', '    if match < ALIGN_MIN:'),
    ('E2 match-unchecked', FR, '    if abs(width - round(plan_.crop_box[0] * rgb.width)) > EDGE_TOLERANCE * rgb.width or match < ALIGN_MIN:', '    if abs(width - round(plan_.crop_box[0] * rgb.width)) > EDGE_TOLERANCE * rgb.width:'),
    ('E3 tolerance-wide', FR, 'EDGE_TOLERANCE = 0.015', 'EDGE_TOLERANCE = 0.04'),
    ('E3b tolerance-tight', FR, 'EDGE_TOLERANCE = 0.015', 'EDGE_TOLERANCE = 0.003'),
    ('E4 align-low', FR, 'ALIGN_MIN = 0.95', 'ALIGN_MIN = 0.5'),
    ('E4b align-high', FR, 'ALIGN_MIN = 0.95', 'ALIGN_MIN = 0.995'),
    ('E5 expected-width-only', FR, '    for c in range(lo, hi + 1):', '    for c in (min(hi, max(lo, round(expected))),):'),
    ('E7 search-narrow', FR, 'EDGE_SEARCH = 0.08', 'EDGE_SEARCH = 0.01'),
    ('E8 cut-at-expected', FR, '    rgb.crop((0, 0, width, rgb.height)).save(buf, format="PNG")\n    return buf.getvalue()', '    rgb.crop((0, 0, round(plan_.crop_box[0] * rgb.width), rgb.height)).save(buf, format="PNG")\n    return buf.getvalue()'),
    ('E9 flat-band-matches', FR, '    if a.std() < 1e-3 or b.std() < 1e-3:\n        return None\n    return float(np.corrcoef(a, b)[0, 1])', '    if a.std() < 1e-3 or b.std() < 1e-3:\n        return 1.0\n    return float(np.corrcoef(a, b)[0, 1])'),
    ('E10 match-reads-middle', FR, '    band = _band(old.shape[0])\n    a, b = new[band], old[band]', '    band = ~_band(old.shape[0])\n    a, b = new[band], old[band]'),
    ('D12 nan-is-a-face', FR, '            if all(math.isfinite(v) for v in face) and 0 < face[3] < 1e6 and 0 < face[4] < 1e6:', '            if True:'),
    ('D13 no-candidate-cap', FR, '    del found[_MAX_CANDIDATES:]', '    pass'),
    ('D14 nms-limit', FR, '_NMS_IOU = 0.3', '_NMS_IOU = 0.6'),
    ('D15 iou-union-plus', FR, '    union = a[3] * a[4] + b[3] * b[4] - ix * iy', '    union = a[3] * a[4] + b[3] * b[4] + ix * iy'),
    ('D16 min-score', FR, 'MIN_SCORE = 0.6', 'MIN_SCORE = 0.8'),
    ('D17 not-on-white', FR, '    rgb = _on_white(im)                 # as it looks: transparency on white, 16-bit scaled', '    rgb = im.convert("RGB")'),
    ('P14 small-reference-allowed', FR, '    if max(ref_face[3], ref_face[4]) < MIN_FACE_PX:', '    if False:'),
    ('P15 face-size-by-shorter', FR, '    if max(face[3], face[4]) < MIN_FACE_PX:', '    if min(face[3], face[4]) < MIN_FACE_PX:'),
    ('P16 region-of-longer-side', FR, '    if (box[2] - box[0]) > MAX_REGION_SHARE * min(scene.size):', '    if (box[2] - box[0]) > MAX_REGION_SHARE * max(scene.size):'),
    ('P17 strip-quality', FR, '    strip.save(buf, format="JPEG", quality=90)', '    strip.save(buf, format="JPEG", quality=30)'),
    ('P18 reduced-unrecorded', FR, '                    full if full != scene.size else None, alone[0], alone[1])', '                    None, alone[0], alone[1])'),
    ('P19 scene-flatten-skipped', FR, '        rgb = _on_white(ImageOps.exif_transpose(im))', '        rgb = ImageOps.exif_transpose(im).convert("RGB")'),
    ('B9 flush-read-across', FR, 'feather_mask(side, (l == 0, t == 0, r == w, b == h)))', 'feather_mask(side, (l == 0, t == 0, r == h, b == w)))'),
    ('B10 paste-into-the-plan', FR, '    out = plan_.scene.copy()\n    w, h = out.size', '    out = plan_.scene\n    w, h = out.size'),
    ('T7 never-lined-up', IG, '    head = await asyncio.to_thread(face_region.take_whole if whole else face_region.take_head, plan, render_bytes)', '    head = None'),
    ('T13 single-picture-rendered', IG, '    if _truthy(face_only) and (not ref_paths or len(ref_paths) + len(subj) != 2):', '    if False:'),
    ('T13b refusal-counts-files-only', IG, '    if _truthy(face_only) and (not ref_paths or len(ref_paths) + len(subj) != 2):', '    if _truthy(face_only) and (not ref_paths or len(ref_paths) != 2):'),
    ('T13c no-file-allowed', IG, '    if _truthy(face_only) and (not ref_paths or len(ref_paths) + len(subj) != 2):', '    if _truthy(face_only) and (len(ref_paths) + len(subj) != 2):'),
    ('T13d three-allowed', IG, '    if _truthy(face_only) and (not ref_paths or len(ref_paths) + len(subj) != 2):', '    if _truthy(face_only) and (not ref_paths or len(ref_paths) + len(subj) < 2):'),
    ('VB1 no-tool-sentence', IG, '                lead += FACE_SWAP_SENTENCE + FACE_SWAP_KEEP', '                pass'),
    ('VB2 head-only-sentence', IG, '            _swap = _truthy(face_only) and _panels == 2\n', '            _swap = _face_plan is not None\n'),
    ('VB3 no-keep-phrase', IG, '                lead += FACE_SWAP_SENTENCE + FACE_SWAP_KEEP', '                lead += FACE_SWAP_SENTENCE + " "'),
    ('VB4 sentence-on-every-keep-edit', IG, '            _swap = _truthy(face_only) and _panels == 2\n', '            _swap = _panels == 2\n'),
    ('VB5 old-retry-advice', IG, '        if _edit_note and _truthy(face_only):', '        if False:'),
    ('VB6 group-photo-falls-back', IG, '    if isinstance(got, str) and "two or more faces" in got:', '    if False:'),
    ('VB7 refusal-not-returned', IG, '                if _face_note.startswith("ERROR"):\n                    return _face_note', '                if False:\n                    return _face_note'),
    ('T34 cancel-keeps-raw-only', IG, '        data, name = ((face_region.paste_back(plan, head), f"gen_{uuid.uuid4().hex[:8]}.png") if head else', '        data, name = ((face_region.paste_back(plan, head), f"gen_{uuid.uuid4().hex[:8]}.png") if False else'),
    ('T37 reduced-unsaid', IG, 'if _face_plan.reduced_from\n                                 else ", at its own size")', 'if False\n                                 else ", at its own size")'),
    ('T40 names-only-is-kept-first', IG, '        _keep = (_truthy(keep_first) or _truthy(face_only)) and bool(_uploads)', '        _keep = (_truthy(keep_first) or _truthy(face_only))'),
    ('D4 worst-first', FR, '    found.sort(reverse=True)\n    del found', '    found.sort()\n    del found'),
    ('D5 x-unscaled', FR, '            face = (float(score[i]), (cx - w / 2) / scale,', '            face = (float(score[i]), (cx - w / 2),'),
    ('D6 w-unscaled', FR, 'w / scale, h / scale)\n', 'w, h / scale)\n'),
    ('P10 edge-share-wrong', FR, '(COMBINED_HEIGHT / width, 0.0, 1.0, COMBINED_GAP / width), face,', '((COMBINED_HEIGHT + 4 * COMBINED_GAP) / width, 0.0, 1.0, COMBINED_GAP / width), face,'),
    ('P20 plain-band-planned', FR, '    if band_contrast(scene.crop(box)) < BAND_MIN_CONTRAST:', '    if False:'),
    ('P21 contrast-limit', FR, 'BAND_MIN_CONTRAST = 20.0', 'BAND_MIN_CONTRAST = 2.0'),
    ('P22 contrast-of-the-middle', FR, '    return float(g[_band(g.shape[0])].std())', '    return float(g[~_band(g.shape[0])].std())'),
    ('P23 full-before-turning', FR, '        rgb = _on_white(ImageOps.exif_transpose(im))\n    full = (rgb.width * by, rgb.height * by)', '        full = (im.width * by, im.height * by)\n        rgb = _on_white(ImageOps.exif_transpose(im))'),
    ('P24 reference-size-by-shorter', FR, '    if max(ref_face[3], ref_face[4]) < MIN_FACE_PX:', '    if min(ref_face[3], ref_face[4]) < MIN_FACE_PX:'),
    ('A9 unreadable-render-raises', FR, '    except Exception:  # noqa: BLE001 — unreadable: the caller keeps it whole\n        return None\n    found = register', '    except ZeroDivisionError:\n        return None\n    found = register'),
    ('T34b cancel-save-may-raise', IG, '    except Exception:  # noqa: BLE001\n        pass\n\n\nasync def _face_take', '    except ZeroDivisionError:\n        pass\n\n\nasync def _face_take'),
    ('T35b kept-unrecorded', IG, '    note_project_write_hook(sandbox_dir, path, reopen=False)\n\n\ndef _face_keep_on_cancel', '    pass\n\n\ndef _face_keep_on_cancel'),
    ('T21 same-seed-again', IG, '{k: v for k, v in payload.items() if k != "seed"}, _kind)', 'dict(payload), _kind)'),
    ('T38 rerender-drops-negative', IG, '{k: v for k, v in payload.items() if k != "seed"}, _kind)', '{k: v for k, v in payload.items() if k not in ("seed", "negative_prompt")}, _kind)'),
    ('T39 rerender-booked-as-generate', IG, '{k: v for k, v in payload.items() if k != "seed"}, _kind)', '{k: v for k, v in payload.items() if k != "seed"}, "generate")'),
    ('E12 sliver-tried', FR, '    if h < 8 or w < 16:                # nothing to line up, and a sliver would be enlarged to a huge copy\n        return None', '    if False:\n        return None'),
    ('T8 little-change-unsaid', IG, '                if _rank < 2:\n                    # measured, not known', '                if False:\n                    # measured, not known'),
    ('T9 caveat-on-a-hit', IG, '                if _rank < 2:\n                    # measured, not known', '                if True:\n                    # measured, not known'),
    ('T20 no-time-guard', IG, '                    _has_time = _left is None or _left >= _single_render_seconds("edit") + _look_seconds()', '                    _has_time = True'),
    ('T20b guard-without-the-look', IG, '                    _has_time = _left is None or _left >= _single_render_seconds("edit") + _look_seconds()', '                    _has_time = _left is None or _left >= _single_render_seconds("edit")'),
    ('T20c unknown-deadline-means-no-time', IG, '                    _has_time = _left is None or _left >= _single_render_seconds("edit") + _look_seconds()', '                    _has_time = _left is not None and _left >= _single_render_seconds("edit") + _look_seconds()'),
    ('T22 worse-replaces-better', IG, '                            if (_rank2, _ratio2) > (_rank, _ratio):', '                            if True:'),
    ('T22b equal-replaces-first', IG, '                            if (_rank2, _ratio2) > (_rank, _ratio):', '                            if (_rank2, _ratio2) >= (_rank, _ratio):'),
    ('T22c ratio-ignored', IG, '                            if (_rank2, _ratio2) > (_rank, _ratio):', '                            if _rank2 > _rank:'),
    ('T32 cancel-swallowed', IG, '                    _face_keep_on_cancel(sandbox_dir, _face_plan, _cut, image_bytes)\n                    raise', '                    _face_keep_on_cancel(sandbox_dir, _face_plan, _cut, image_bytes)\n                    return "ERROR: stopped"'),
    ('T33 render-lost-on-cancel', IG, '                    _face_keep_on_cancel(sandbox_dir, _face_plan, _cut, image_bytes)\n                    raise', '                    raise'),
    ('T35b kept-unprepared', IG, '    prepare_project_write_hook(sandbox_dir, path)\n', '    pass\n'),
    ('T35c kept-unrecorded', IG, '    note_project_write_hook(sandbox_dir, path, reopen=False)\n\n\ndef _face_keep_on_cancel', '    pass\n\n\ndef _face_keep_on_cancel'),
    ('T25b caveat-without-stop', IG, '"seen it. Do NOT call image_generation again for this swap in this turn (each "', '"seen it. (each "'),
    ('T25d look-tail-beside-the-caveat', IG, '            + (_face_caveat if _face_caveat else\n', '            + (_face_caveat if False else\n'),
    ('T41 kept-record-stale', IG, '                                image_bytes, resp_data, _cut, _rank, _ratio = _bytes2, _resp2, _cut2, _rank2, _ratio2', '                                image_bytes, _cut, _rank, _ratio = _bytes2, _cut2, _rank2, _ratio2'),
    ('T42 not-pasted', IG, '                _cut = _pasted\n', '                pass\n'),
    ('T45 ratio-inverted', IG, '    return head, (1 if face_region.face_unchanged(moved) else 2), moved[0] / max(moved[1], 1e-6)', '    return head, (1 if face_region.face_unchanged(moved) else 2), moved[1] / max(moved[0], 1e-6)'),
    ('T28 unaligned-is-fine', IG, '    if not head:\n        return None, 0, 0.0', '    if not head:\n        return None, 2, 0.0'),
    ('T46 unmeasured-is-a-miss', IG, '    if not moved:\n        return head, 2, 0.0', '    if not moved:\n        return head, 1, 0.0'),
    ('T34b keep-may-raise', IG, '    except Exception:  # noqa: BLE001\n        pass\n\n\nasync def _face_take', '    except ZeroDivisionError:\n        pass\n\n\nasync def _face_take'),
    ('T25 stop-not-first', IG, '_FACE_FAILED = ("ERROR: the face swap did not work this time. Do NOT call image_generation again for this swap in "', '_FACE_FAILED = ("ERROR: the face swap did not work this time. You may call image_generation again for this swap in "'),
    ('T48 kept-render-not-named-as-not-the-result', IG, '+ f") is kept as {kept}: it is not the result and must not be shown as one.")', '+ f") is kept as {kept}.")'),
    ('E6 worst-width-kept', FR, '        if m is not None and m > best_m:                # (a NaN is never greater: it cannot win)', '        if m is not None and m < best_m or best_c == 0 and m is not None:'),
    ('E13 nothing-matched-is-a-width', FR, '    if best_c == 0:\n        return None\n    return max(1, min(w, round(best_c', '    if False:\n        return None\n    return max(1, min(w, round(best_c'),
    ('T44 retry-when-off', IG, '                    _second = _rank < 2 and FACE_RETRIES > 0 and _has_time', '                    _second = _rank < 2 and _has_time'),
    ('T44b retry-without-time', IG, '                    _second = _rank < 2 and FACE_RETRIES > 0 and _has_time', '                    _second = _rank < 2 and FACE_RETRIES > 0'),
    ('T44c no-retry', IG, '                    _second = _rank < 2 and FACE_RETRIES > 0 and _has_time', '                    _second = False'),
    ('T44d no-retry-for-a-moved-head', IG, '                    _second = _rank < 2 and FACE_RETRIES > 0 and _has_time', '                    _second = _rank == 1 and FACE_RETRIES > 0 and _has_time'),
    ('T44e no-retry-for-little-change', IG, '                    _second = _rank < 2 and FACE_RETRIES > 0 and _has_time', '                    _second = _rank == 0 and FACE_RETRIES > 0 and _has_time'),
    ('T44f retry-after-a-hit', IG, '                    _second = _rank < 2 and FACE_RETRIES > 0 and _has_time', '                    _second = FACE_RETRIES > 0 and _has_time'),
    ('T31 both-said-of-one', IG, '                            _both_little = _first_rank == 1 and _rank2 == 1     # said only when BOTH were measured so', '                            _both_little = _rank2 == 1'),
    ('T31b both-never-said', IG, '                            _both_little = _first_rank == 1 and _rank2 == 1     # said only when BOTH were measured so', '                            _both_little = False'),
    ('T31c both-said-after-a-moved-second', IG, '                            _both_little = _first_rank == 1 and _rank2 == 1     # said only when BOTH were measured so', '                            _both_little = _first_rank == 1'),
    ('T35 raw-render-not-kept', IG, '                    await _save_render(sandbox_dir, _kept, image_bytes)\n                    return (_FACE_FAILED', '                    pass\n                    return (_FACE_FAILED'),
    ('T36 two-renders-claimed-of-one', IG, '" in either of the tool\'s two renders, so it could not be put back. " if _renders > 1', '" in either of the tool\'s two renders, so it could not be put back. " if True'),
    ('T36b reason-off-said-as-no-time', IG, '                               + ("second renders are switched off. " if FACE_RETRIES <= 0 else', '                               + ("second renders are switched off. " if False else'),
    ('T36c reason-failed-said-as-no-time', IG, '                                  "the request had no time left for a second render. " if not _has_time else', '                                  "the request had no time left for a second render. " if True else'),
    ('T31d failed-render-counted', IG, '                        if _bytes2:\n                            _renders = 2                        # counted only when the node gave a picture', '                        _renders = 2\n                        if _bytes2:'),
    ('T11 unaligned-pasted-anyway', IG, '                if not _cut:\n                    # the head never lined up: nothing to show', '                if False:\n                    # the head never lined up: nothing to show'),
    ('T25c invite-beside-the-caveat', IG, '        ) if ref_b64 and not subject_note and not _face_caveat else ""', '        ) if ref_b64 and not subject_note else ""'),
]
# (T47 "the size-ignored note replaces earlier notes" and T36d, a change of letter case only, were dropped:
#  with the whole-picture fallback gone no other note can precede that one, so T47 is equivalent.)
# (T43i "the fallback gets the caller's raw reference_images, not the healed list" was dropped as EQUIVALENT:
#  the rest of the call is forwarded too, and the inner call heals a synonym or a bare string itself.)
FORCE: dict = {"T25 stop-not-first": ["tests/test_face_only_edit.py::test_no_time_for_a_second_render",
                                      "tests/test_face_only_edit.py::test_second_renders_can_be_switched_off"],
               "T48 kept-render-not-named-as-not-the-result": ["tests/test_face_only_edit.py"],
               "T26 two-retries": ["tests/test_face_only_edit.py::test_two_renders_that_changed_the_face_little_show_the_picture_with_one_caveat"]}
ONLY: dict = {}
PINS = [
    "tests/test_face_only_edit.py", "tests/test_image_join_references.py", "tests/test_4mg_image_subjects.py",
    "tests/test_4pb_image_review.py", "tests/test_image_gen_integration.py", "tests/test_requester_role.py",
]


def main():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    args = sys.argv[1:] or ["all"]
    workers = 6
    if args[0].startswith("-j"):
        workers = int(args[0][2:]); args = args[1:] or ["all"]
    if args[0] == "rerun":
        want = set(args[1:]); batch = [m for m in MUT if m[0].split(" ")[0] in want or m[0].startswith("CONTROL")]
    else:
        batch = MUT
    srcs = sorted({m[1] for m in MUT})
    originals = {f: open(os.path.join(ROOT, f)).read() for f in srcs}
    bad = [lab for lab, f, old, new in MUT if originals[f].count(old) != 1]
    if bad:
        raise SystemExit(f"anchors not unique/absent: {bad}")
    if len({m[0] for m in MUT}) != len(MUT) or any(lab not in {m[0] for m in MUT} for lab in list(FORCE) + list(ONLY)):
        raise SystemExit("duplicate mutant label, or a FORCE entry names no mutant")
    missing = [p for p in PINS if not os.path.exists(os.path.join(ROOT, p))]
    if missing:
        raise SystemExit(f"test files not found: {missing}")
    if args[0] == "check":
        print(f"anchors ok: {len(MUT)} mutants in {len(srcs)} files; {len(PINS)} test files"); return
    import battery_cov as BC
    cov = BC.build_map(srcs, PINS, log=lambda m: print(m, flush=True))
    sel = {lab: BC.tests_for(cov, f, old, originals[f]) for lab, f, old, new in batch}
    union = sorted({i for v in sel.values() if v for i in v})

    def select(label, f, old):
        if label.startswith("CONTROL no-op"):
            return union, f"cov {len(union)} tests (all covering)"
        if label in ONLY:
            return list(ONLY[label]), f"only {len(ONLY[label])} file(s)"
        ids = sel.get(label)
        if label in FORCE:
            ids = sorted(set(ids or []) | set(FORCE[label]))
        if ids:
            return ids, f"cov {len(ids)} tests"
        return list(PINS), f"fallback {len(PINS)} files"
    print(f"{len(PINS)} test files; {len(batch)} mutants; {len(union)} covering tests; {workers} trees", flush=True)
    res = BC.run_parallel(batch, originals, select, workers=workers, log=lambda m: print(m, flush=True))
    by = {}
    for _, st, _, _ in res:
        by[st] = by.get(st, 0) + 1
    print("SUMMARY " + " ".join(f"{k.lower()}={v}" for k, v in sorted(by.items())), flush=True)
    for lab, st, tier, tail in res:
        if st != "KILLED":
            print(f"  {st:8} {lab} — [{tier}] {tail}", flush=True)


if __name__ == "__main__":
    main()
