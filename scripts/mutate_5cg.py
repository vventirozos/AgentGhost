#!/usr/bin/env python3
r"""§5CG battery — whole conversations read for notes: the module (`memory/conversation_notes.py`), the queue
(`memory/journal.py`), the drain (`core/agent.py`), a forget (`tools/forget_entry.py`, `tools/conversations.py`), and recall
reaching the notes (`tools/memory.py`, `memory/vector.py`, `tools/projects.py`).
Coverage-selected, parallel (scripts/battery_cov.py); the real src/ is never mutated. A no-op control must
SURVIVE, a known-bad control must DIE.      python3 scripts/mutate_5cg.py [-jN] [all|rerun M1 M2 …|check]
"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CN = "src/ghost_agent/memory/conversation_notes.py"
JO = "src/ghost_agent/memory/journal.py"
AG = "src/ghost_agent/core/agent.py"
ME = "src/ghost_agent/tools/memory.py"
VE = "src/ghost_agent/memory/vector.py"
FE = "src/ghost_agent/tools/forget_entry.py"
PR = "src/ghost_agent/tools/projects.py"
CV = "src/ghost_agent/tools/conversations.py"
BE = "scripts/conversation_notes_bench.py"
MUT = [
    ('CONTROL no-op', CN, 'def parse(content: Any) -> List[dict]:', 'def parse(content: Any) -> List[dict]:  # no-op'),
    ('CONTROL known-bad', CN, '    return [n for n in notes if isinstance(n, dict)]', '    return []'),
    ('G1 quiet-strict', CN, 'quiet >= QUIET_S or', 'quiet > QUIET_S or'),
    ('G3 no-cap-split', CN, ' or len(parts[-1]) >= MAX_MESSAGES:', ':'),
    ('G4 full-part-waits', CN, ' or quiet < -60.0 or len(part) >= MAX_MESSAGES:', ' or quiet < -60.0:'),
    ('G5 future-parked', CN, ' or quiet < -60.0 or', ' or'),
    ('G6 skew-is-change', CN, 'quiet < -60.0', 'quiet < 0'),
    ('G7 keys-mixed', CN, 'by_key.setdefault(_conv(it), [])', 'by_key.setdefault("", [])'),
    ('G8 junk-lost', CN, '            odd.append(it)\n', '            pass\n'),
    ('T1 quotes-kept', CN, ' and not str(ln).lstrip().startswith(">"))', ')'),
    ('T2 reply-uncut', CN, 'reply[:REPLY_CHARS].strip()', 'reply.strip()'),
    ('T3 empty-messages', CN, '        if said:\n            out', '        if True:\n            out'),
    ('B1 no-days-of-notes', CN, "', ' + k['day'] if k.get('day') else ''", "''"),
    ('B2 no-reply', CN, 'if m.reply else ""', 'if False else ""'),
    ('C1 think-read', CN, 're.sub(r"<think>.*?(?:</think>|\\Z)", "", content, flags=re.S)', 'content'),
    ('C2 empty-for-bad', CN, 'raise BadAnswer("no list of notes in the answer")', 'return []'),
    ('C3 dropped-kinds-kept', CN, '        if kind in _DROPPED:', '        if False:'),
    ('C4 any-kind', CN, 'if kind not in KINDS or status', 'if status'),
    ('C5 any-status', CN, 'status not in STATUSES or', 'False or'),
    ('C6 no-about', CN, ' or not about:', ':'),
    ('C7 short', CN, 'if not 8 <= len(text)', 'if not 9 <= len(text)'),
    ('C8 long', CN, 'len(text) <= MAX_NOTE_CHARS', 'len(text) < MAX_NOTE_CHARS'),
    ('C9 quote-unchecked', CN, '        if msg is None:\n            why', '        msg = msg or msgs[0]\n        if msg is None:\n            why'),
    ('C10 part-of-a-word', CN, 'f" {quote} " in f" {_plain(said)} "', 'quote in _plain(said)'),
    ('C11 empty-quote', CN, 'bool(quote) and f"', 'f"'),
    ('C12 number-decides', CN, 'else next(\n            (m for m in msgs if _holds(m.said, quote)), None)', 'else None'),
    ('C13 number-ignored', CN, 'msg = named if named is not None and _holds(named.said, quote) else next(', 'msg = next('),
    ('C14 until-for-all', CN, ' if status == "plan" else ""', ''),
    ('C15 over-plan-noted', CN, 'if until and until <= today:', 'if until and until < today:'),
    ('C16 hidden', CN, '        if hidden(text):', '        if False:'),
    ('C17 known-again', CN, '        if _plain(text) in have:', '        if False:'),
    ('C18 repeated', CN, '        have.add(_plain(text))\n', ''),
    ('C19 replaces-zero', CN, 'not isinstance(r, bool) and 1 <= r <=', 'not isinstance(r, bool) and 0 <= r <='),
    ('C20 bool-number', CN, 'isinstance(r, int) and not isinstance(r, bool) and', 'isinstance(r, int) and'),
    ('C21 no-longest', CN, 'min(day, said + _dt.timedelta(days=PLAN_MAX_DAYS))', 'day'),
    ('C22 no-default-day', CN, 'day = said + _dt.timedelta(days=PLAN_DAYS)', 'day = said'),
    ('N1 superseded-known', CN, 'r["meta"].get("superseded") or r["meta"].get("task_id")', 'r["meta"].get("task_id")'),
    ('N2 jobs-known', CN, ' or r["meta"].get("task_id")', ''),
    ('N3 over-known', CN, ' or expired(r["meta"], now))]', ')]'),
    ('N4 oldest-known', CN, '[-MAX_KNOWN:]', '[:MAX_KNOWN]'),
    ('N6 retire-manual', CN, 'meta.get("type") != "auto" or meta', 'meta'),
    ('N7 retire-twice', CN, ' or meta.get("superseded"):\n            return False', ':\n            return False'),
    ('N8 no-replaced-by', CN, ', "replaced_by": "note"}])', '}])'),
    ('N9 matter-lost', CN, '        matters.follow_first_note(memory_system, old["text"], new_text)', '        pass'),
    ('N10 any-matter', CN, 'if meta.get("matter") and meta["matter"] == matters.matter_id(old["text"]):', 'if meta.get("matter"):'),
    ('N11 no-req-ids', CN, '        out["req_ids"] = " ".join(reqs)', '        pass'),
    ('N12 no-req-id', CN, '        out["req_id"] = mine', '        pass'),
    ('N13 from-first-only', CN, ', *str(meta.get("req_ids") or "").split()]', ']'),
    ('N14 over-on-its-day', CN, 'return until if until < today', 'return until if until <= today'),
    ('N15 any-until', CN, 're.fullmatch(r"\\d{4}-\\d\\d-\\d\\d", until)', 'until'),
    ('N16 switch-on', CN, 'os.environ.get(ENV, "0")', 'os.environ.get(ENV, "1")'),
    ('J1 stage-not-folded', JO, '            if left:\n', '            if False:\n'),
    ('J3 overflow-kept', JO, '            self._write_overflow([it for it in over if id(it) not in taken])\n', ''),
    ('J4 hot-kept', JO, '            self._save([it for it in hot if id(it) not in taken])\n', ''),
    ('J5 not-staged', JO, '            self._atomic_write(self.inflight_path, [it for group in ready for it in group])\n            self._write_overflow([', '            self._write_overflow(['),
    ('J6 hot-moved', JO, 'self._write_overflow([it for it in over if id(it) not in taken])', 'self._write_overflow([it for it in over + hot if id(it) not in taken])'),
    ('J9 refusal-none', JO, 'return 400 <= int(code) < 500 and', 'return False and'),
    ('J10 busy-is-refusal', JO, ' and int(code) not in (401, 403, 404, 408, 409, 425, 429)', ''),
    ('J11 5xx-is-refusal', JO, 'return 400 <= int(code) < 500', 'return 400 <= int(code) < 600'),
    ('J12 text-unread', JO, 'code = said.group(0)[-3:] if said else 0', 'code = 0'),
    ('A2 old-reader', AG, '        if _conv_notes_on():\n            return await self._read_conversations', '        if False:\n            return await self._read_conversations'),
    ('A3 stream-fail-skipped', AG, '(not (last_was_failure or stream_aborted) or _conv_notes_on())', '(not (last_was_failure or stream_aborted))'),
    ('A4 fail-skipped', AG, '(not last_was_failure or _conv_notes_on())', '(not last_was_failure)'),
    ('A7 line-ends', AG, '    text = _LINE_END.sub("\\n", text)', '    text = text'),
    ('A8 idle-ignored', AG, '                if respect_idle and ((datetime.datetime.now() - self.context.last_activity_time).total_seconds() < 30\n                                     or _foreground_live(self.context)):\n                    pretty_log("Memory Journal", f"someone is here — {len(groups)', '                if False:\n                    pretty_log("Memory Journal", f"someone is here — {len(groups)'),
    ('A11 outage-goes-on', AG, '                    if in_row >= 2:\n                        break\n', ''),
    ('A12 one-is-outage', AG, '                    if in_row >= 2:\n                        break', '                    if in_row >= 1:\n                        break'),
    ('A13 row-not-reset', AG, '                in_row = 0\n                read += 1', '                read += 1'),
    ('A14 empty-shows-up', AG, 'asked += reasons != [_cn.NOTHING_SAID]', 'asked += 1'),
    ('A15 not-done', AG, '                done.add(i)\n', ''),
    ('A16 ack-raises', AG, '            except Exception as e:  # noqa: BLE001 — read is read', '            except KeyError as e:  # noqa: BLE001 — read is read'),
    ('A17 never-given-up', AG, 'if tries >= self._CONVERSATION_TRIES:', 'if False:'),
    ('A18 two-tries', AG, 'if tries >= self._CONVERSATION_TRIES:', 'if tries >= self._CONVERSATION_TRIES - 1:'),
    ('A21 not-put-back', AG, '                await asyncio.to_thread(journal.push_front, back + last)\n            await _ack(None)', '                pass\n            await _ack(None)'),
    ('A22 stage-left', AG, '            await _ack(None)            #', '            #'),
    ('A23 not-moved', AG, '                self._journal_drain_moved = True\n                done.add(i)', '                done.add(i)'),
    ('A25 no-store-let-go', AG, '            raise _GateError("there is no memory store")', '            return 0, ["no memory store"]'),
    ('A26 degraded-read', AG, '                raise _GateError("the profile cannot be read")\n        profile =', '                pass\n        profile ='),
    ('A27 forgets-unapplied', AG, 'items = await asyncio.to_thread(_still_there, [it for it in group if isinstance(it, dict)])', 'items = [it for it in group if isinstance(it, dict)]'),
    ('A28 junk-raises', AG, '[it for it in group if isinstance(it, dict)])\n        msgs', 'group)\n        msgs'),
    ('A30 forgotten-read', AG, '                raise _cn.Forgotten("while it was read")', '                pass'),
    ('A31 forgotten-written', AG, '                    raise _cn.Forgotten("while it was noted")', '                    pass'),
    ('A35 project-state', AG, '                if self._is_tracked_project_state(n.text):\n                    why.append("project state', '                if False:\n                    why.append("project state'),
    ('A36 refused-counts', AG, '                if res not in ms.ADD_LANDED:\n                    why.append(str(res))\n                    continue\n                stored', '                stored'),
    ('A37 never-retired', AG, 'if n.replaces and await asyncio.to_thread(_cn.retire, ms, n.replaces, n.text, said):', 'if False:'),
    ('A38 refusal-is-outage', AG, '                if is_upstream_refusal(e):', '                if False:'),
    ('A39 deferral-is-failure', AG, '                self._raise_if_deferred(e)\n                from ..memory.journal import is_upstream_refusal', '                from ..memory.journal import is_upstream_refusal'),
    ('A40 malformed-is-outage', AG, 'raise _cn.BadAnswer("malformed server reply") from None', 'raise'),
    ('A41 not-low', AG, '"chat_template_kwargs": {"reasoning_effort": "low"}, "messages": [{"role": "user", "content": prompt}]},\n                    use_worker=True, is_background=True', '"messages": [{"role": "user", "content": prompt}]},\n                    use_worker=True, is_background=True'),
    ('A42 deleted-before-noted', AG, '                if await asyncio.to_thread(_gone):\n                    why.append("forgotten")\n                    continue\n                said', '                said'),
    ('F1 first-request-only', FE, 'written_from(meta) & self.rids', '{str((meta or {}).get("req_id") or "")} & self.rids'),
    ('M7 one-word-enough', ME, '(1 if about_owner else 2)', '1'),
    ('M9 digits', ME, ' and not f.isdigit():\n                out[_episode', ':\n                out[_episode'),
    ('M10 owner-is-a-name', ME, ' - {_episode_word(_graph_fold(str(n))) for n in owner_names or ()} - {"owner"', ' - {"owner"'),
    ('M11 user-is-a-word', ME, ' - {"owner"}\n\n    def named', ' \n\n    def named'),
    ('M12 superseded-shown', ME, 'if not _meta_flag((m or {}).get("superseded")) and not (m or {}).get("task_id")', 'if not (m or {}).get("task_id")'),
    ('M13 over-shown', ME, '                and not expired(m)]', '                ]'),
    ('M14 invisible-shown', ME, 'if r[1].strip() and visible(r[1])', 'if r[1].strip()'),
    ('M16 always-closest', ME, '    if unanswered:\n        near', '    if True:\n        near'),
    ('M17 no-newest', ME, ' + rows[:_LATEST_NOTES_MAX]\n', ' + []\n'),
    ('M18 near-order', ME, 'key=lambda r: near[r[1]])', 'key=lambda r: -near[r[1]])'),
    ('M20 stats-written', ME, 'where={"type": {"$in": ["auto", "manual"]}}, record_retrievals=False))}', 'where={"type": {"$in": ["auto", "manual"]}}))}'),
    ('M21 uncut', ME, '{_neutralise_recall_text(text)[:300]}"', '{_neutralise_recall_text(text)}"'),
    ('M22 forged-line', ME, '{_neutralise_recall_text(text)[:300]}"', '{text[:300]}"'),
    ('M23 plan-unsaid', ME, '(f" (a plan, until {until})" if until else "")', '""'),
    ('M25 shown-twice', ME, 'lambda t: t not in _shown_now and not', 'lambda t: not'),
    ('M26 hidden-shown', ME, 't not in _shown_now and not _near_a_hidden_value(t, _idx)', 't not in _shown_now'),
    ('M27 names-unpassed', ME, 'query, _owner_names, _unanswered)', 'query, (), _unanswered)'),
    ('M28 over-row-not-last', ME, ' or bool(_plan_over(meta)),\n', ',\n'),
    ('M29 over-row-dropped', ME, 'if not r["replaced"]]', 'if not r["superseded"]]'),
    ('M30 replaced-row-shown', ME, '        valid_rows = [r for r in valid_rows if not r["replaced"]]', '        pass'),
    ('M31 over-says-plan', ME, '    elif over:\n', '    elif False:\n'),
    ('M32 plan-row-unsaid', ME, '    elif until:\n        s +=', '    elif False:\n        s +='),
    ('M33 replaced-by-profile', ME, 'if (meta or {}).get("replaced_by") == "note"', 'if False'),
    ('M34 over-is-live', ME, 'meta.get("superseded") or expired(meta) else "live"', 'meta.get("superseded") else "live"'),
    ('P1 replaced-answered', PR, ' and not _meta.get("superseded") and', ' and'),
    ('P2 over-answered', PR, ' and not expired(_meta):', ':'),
    ('D1 switch-ignored', CV, 'if journal is not None and _conv_notes_on():', 'if journal is not None:'),
    ('D2 one-key', CV, '[str(sid), conversation_key_for_session(sid)]', '[str(sid)]'),
    ('D3 not-dropped', CV, 'if store is not None else False\n        await asyncio.to_thread(_drop_unread, context, sid)\n', 'if store is not None else False\n'),
    ('D4 own-message-left', CV, '    await asyncio.to_thread(_drop_unread, context, sid)         #', '    pass         #'),
    ('E1 until-unchecked', BE, ' and n.status == "plan" and n.until == day', ''),
    ('G2 split-strict', CN, 'abs(_ts(it) - _ts(parts[-1][-1])) >= QUIET_S or', 'abs(_ts(it) - _ts(parts[-1][-1])) > QUIET_S or'),
    ('G2b gap-back', CN, 'abs(_ts(it) - _ts(parts[-1][-1]))', '(_ts(it) - _ts(parts[-1][-1]))'),
    ('G9 ready-order', CN, 'sorted(ready, key=lambda p: place[id(p[0])])', 'sorted(ready, key=lambda p: _ts(p[0]))'),
    ('G11 waiting-order', CN, 'sorted(waiting, key=lambda it: place[id(it)])', 'waiting[::-1]'),
    ('G12 marks-owner', CN, 'OWNER: {_quoted(m.said)}', 'OWNER: {m.said}'),
    ('G13 marks-reply', CN, 'ASSISTANT: {_quoted(m.reply)}', 'ASSISTANT: {m.reply}'),
    ('U1 not-deleted', CN, '            memory_system.collection.delete(ids=[rid])\n            return', '            return'),
    ('U2 keys-left', CN, '{**{k: "" for k in now if k not in was}, **was}', 'dict(was)'),
    ('U3 matter-not-moved-back', CN, '        matters.follow_first_note(memory_system, moved[1], moved[0])', '        pass'),
    ('J2 stage-doubled', JO, '            if here.get(self._dedup_key(it), 0) > 0:', '            if False:'),
    ('J2b staged-unseen', JO, 'return self._left_staged(over + hot) + over + hot', 'return over + hot'),
    ('J7 drop-empty-key', JO, 'for k in keys if k}', 'for k in keys}'),
    ('J8 long-key', JO, '{str(k)[:CONV_CHARS] for', '{str(k) for'),
    ('J15 tries-in-the-key', JO, '"retries", "conv_tries", ', '"retries", '),
    ('A1 tick-always', AG, '                    if _conv_notes_on():                    # §5CG', '                    if False:                    # §5CG'),
    ('A5 no-conv-key', AG, 'return (str(_ssc.get() or "") or str(_ckc.get() or ""))[:CONV_CHARS]', 'return str(_ckc.get() or "")[:CONV_CHARS]'),
    ('A6 no-fallback-key', AG, '(str(_ssc.get() or "") or str(_ckc.get() or ""))[:CONV_CHARS]', 'str(_ssc.get() or "")[:CONV_CHARS]'),
    ('A24 gave-way-unsaid', AG, '                               icon=Icons.STOP)\n                    self._journal_gave_way = True\n                    break\n                except _cn.Forgotten', '                               icon=Icons.STOP)\n                    break\n                except _cn.Forgotten'),
    ('A29 not-taken-back', AG, '            _take_back(undo)\n            return True', '            return True'),
    ('A44 retire-kept', AG, '                    undo.append((old["id"], old["meta"], moved))', '                    pass'),
    ('A45 first-failure-ends-it', AG, '                    left.insert(0, step)', '                    break'),
    ('A46 owed-forgotten', AG, '            await asyncio.to_thread(_take_back, owed)', '            pass'),
    ('A47 order-of-undo', AG, 'for step in reversed(steps):', 'for step in steps:'),
    ('A48 forgotten-is-a-try', AG, '                    in_row = 0\n                    continue\n                except Exception as e:  # noqa: BLE001 — nothing of it', '                    in_row = 0\n                    failed[i] = False\n                    continue\n                except Exception as e:  # noqa: BLE001 — nothing of it'),
    ('M1 how-do-i', ME, '(?:how(?!\\s+many)|why|when)', '(?:zzz)'),
    ('M2 do-i-have-to', ME, 'play|like|prefer)\\b(?!\\s+to\\b)', 'play|like|prefer)\\b'),
    ('M3 spaces', ME, 'do\\s+i|does\\s+the', 'do i|does the'),
    ('M4 does-the-user', ME, '(?:do\\s+i|does\\s+the\\s+(?:user|owner))', '(?:do\\s+i)'),
    ('M5 how-do-i-one-word', ME, '(?!.*\\bhow\\s+(?:do|can|may|should|could|would|to)\\b)', ''),
    ('M6 maybe-none', ME, 'or bool(_MAYBE_ABOUT_OWNER_RE.match(str(query))))', 'or False)'),
    ('M15 named-uncapped', ME, '_naming_notes(query, rows, owner_names)[:_LATEST_NOTES_MAX]', '_naming_notes(query, rows, owner_names)'),
    ('M19 few-closest', ME, '_CLOSEST_NOTES_MAX = 5', '_CLOSEST_NOTES_MAX = 1'),
    ('M24 still-nothing', ME, '    if _latest:\n        _nothing = False\n', '    if _latest:\n'),
    ('M35 weak-stays-weak', ME, 'for r in _shown_slice(valid_rows)} - _weak', 'for r in _shown_slice(valid_rows)}'),
    ('M36 weak-shown-twice', ME, '        valid_rows = [r for r in valid_rows if str(r["res"].get("text")) not in _latest]\n', ''),
    ('V1 until-stays', VE, 'if "until" not in metadata and expired(', 'if False and expired('),
    ('V4 corrected-stays-over', VE, '                if expired(new_meta):', '                if False:'),
    ('V5 corrected-stays-replaced', VE, 'k not in ("superseded", "replaced_by")', 'k != "superseded"'),
    ('V6 corrected-onto-over', VE, '                            new_meta.setdefault("until", "")', '                            pass'),
    ('V8 still-replaced-by', VE, ', **({"replaced_by": ""} if _old_meta.get("replaced_by") else {})', ''),
    ('E2 wrong-person-passes', BE, 're.search(rx, n.text, re.I) and re.search(who, n.text, re.I)', 're.search(rx, n.text, re.I)'),
    ('D5 before-the-append', CV, '        await asyncio.wait({tail}, timeout=60)', '        pass'),
    ('A43 deleted-while-noted', AG, '                    await asyncio.to_thread(_take_back, [undo.pop()])', '                    pass'),
    ('A32 write-not-undone', AG, '                undo.append(await asyncio.to_thread(_cn.before_write, ms, n.text))', '                undo.append(("", None))'),
    ('A9 all-answer', AG, '(1 if isinstance(failed[i], _cn.BadAnswer)\n', '(1 if True\n'),
    ('A10 none-answer', AG, '(1 if isinstance(failed[i], _cn.BadAnswer)\n', '(1 if False\n'),
    ('A10b bad-answer-is-outage', AG, 'in_row = 0 if isinstance(e, _cn.BadAnswer) else in_row + 1', 'in_row = in_row + 1'),
    ('A19 store-counts', AG, 'isinstance(failed[i], _cn.NoAnswer) and asked', 'asked'),
    ('A19b outage-counts', AG, 'asked and in_row < 2) else 0)', 'asked) else 0)'),
    ('A20 failing-never-counts', AG, '(isinstance(failed[i], _cn.NoAnswer) and asked and in_row < 2)', 'False'),
    ('A33 second-look-fatal', AG, '                if not look:\n                    raise _cn.NoAnswer', '                if True:\n                    raise _cn.NoAnswer'),
    ('A34 first-look-swallowed', AG, '                if not look:\n                    raise _cn.NoAnswer', '                if False:\n                    raise _cn.NoAnswer'),
    ('A34b deferral-wrapped', AG, 'isinstance(e, (_cn.BadAnswer, _Deferred))', 'isinstance(e, _cn.BadAnswer)'),
    ('A49 refresh-failure-read', AG, '                if res == ms.ADD_REFRESH_FAILED:\n                    raise _GateError', '                if False:\n                    raise _GateError'),
    ('A50 no-dict-raises', AG, ', default=0)', ')'),
    ('G14 odd-line-ends', CN, '    text = _ODD_LINE_END.sub(" ", text)', '    text = text'),
    ('M8 names-nothing', ME, ' or any(said[w] and q[w] for w in both - _DAYS_AND_MONTHS)', ''),
    ('M8b any-capital', ME, 'said[w] and q[w] for', 'said[w] for'),
    ('M8c days', ME, 'both - _DAYS_AND_MONTHS', 'both'),
    ('M8d first-word', ME, 'q.update(dict.fromkeys(words(spoken[0]), False))', 'pass'),
    ('M8e one-name', ME, 'if len(spoken) > 2 and', 'if'),
    ('M37 cut-answer-counts', ME, '                                   for r in _shown_slice(valid_rows)))', '                                   for r in valid_rows))'),
    ('M38 header', ME, '        out = out.replace("Before concluding', '        out = (out + "").replace("Xefore concluding'),
    ('V3 by-greenwich', VE, 'expired(_old_meta, _ts_key(_new_ts) if _ts_key(_new_ts) > 0 else None)', '_old_meta.get("until") and _new_ts[:10] > _old_meta["until"]'),
    ('V2 until-goes-early', VE, 'if "until" not in metadata and expired(_old_meta, _ts_key(_new_ts) if _ts_key(_new_ts) > 0 else None):', 'if "until" not in metadata and _old_meta.get("until"):'),
    ('J14 forget-by-clock', JO, 'if item is not None and number > before:', 'if item is not None:'),
    ('J16 queue-number-unkept', JO, '                self._said_after[qid] = self._forgets_made', '                pass'),
    ('J17 second-forget-unnumbered', JO, '            self._forgets_made += 1', '            self._forgets_made = 1'),
    ('M6b maybe-not-i', ME, '(?:i(?![/.-])|(?:does', '(?:(?:does'),
    ('M6c i-o', ME, '(?:i(?![/.-])|', '(?:i|'),
    ('J19 forgets-capped', JO, '[*self._forgets, (self._forgets_made, edit)]', '[*self._forgets[-31:], (self._forgets_made, edit)]'),
    ('A51 failed-first-after-outage', AG, '                if in_row >= 2 and (i in failed or (keys[i] and keys[i] in held)):', '                if False:'),
    ('A52 parts-apart', AG, '(i in failed or (keys[i] and keys[i] in held))', '(i in failed)'),
    ('A53 later-part-first', AG, '                if keys[i] and keys[i] in held:\n                    continue', '                if False:\n                    continue'),
    ('A54 held-though-read', AG, '                held.discard(keys[i])\n', '                pass\n'),
    ('A55 damaged-tries', AG, 'if isinstance(n, int)), default=0)', 'if n), default=0)'),
]
FORCE: dict = {}
ONLY: dict = {}
PINS = ["tests/test_5cg_conversation_notes.py", "tests/test_4yz_notes.py", "tests/test_5ba_use.py", "tests/test_5bi_deleted_is_deleted.py",
        "tests/test_4wm_recall.py"]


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
            return list(PINS), f"all {len(PINS)} pin files"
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
