"""Shell command analysis for the sandbox guards (§4KW fourth/fifth review).

A command line is split OUTSIDE quotes into simple commands; comments,
heredoc bodies (data — unless a shell reads them) and huge quoted strings
are set aside; wrappers are stripped (`VAR=1`, `sudo -u x`, `timeout 5`,
`nice -n 5`, `exec`, `xargs -0`, `busybox`, `doas`, `do`/`then`, subshell
parentheses); a nested shell's `-c` payload (`-c`, `-lc`, `-ec`, `-c --`),
`eval`, `echo … | sh`, `$( … )` substitutions and interpreter one-liners
(`python -c "os.system(…)"`, `node -e "rmSync(…)"`) are analysed as commands
of their own; variables assigned in the command are substituted. Each simple
command's OWN verb is read — not a regex over the whole text (which took
`grep -rn 'rm -rf'` and `--rm` for removals and missed `bash -c "rm -rf
projects"`). Used by the execute guards (bulk removal, released workspaces,
the re-run heal).

This is the soft layer: the hard guarantee for a RELEASED workspace is the
user-immutable flag its release sets (memory/projects.py).
"""
import re

#: a quoted string longer than this is DATA (a base64 blob, a file body):
#: replaced before tokenising — `shlex` is quadratic on one long token
#: (fifth review: 2 MB took 22 s, on the event loop)
_MAX_QUOTED = 4096
_INTERPRETERS = {"python", "python3", "node", "nodejs", "perl", "ruby", "php", "deno", "bun"}


#: a heredoc operator and its delimiter (`<<EOF`, `<<-'END-SCRIPT'`, `<<"x.y"`, `<<\EOF`). Review r4: never a
#: here-string `<<<`, an unquoted delimiter starts with a letter or `_` (`1<<3` is a shift), and a `<<` inside
#: `((…))` / `$((…))` or inside quotes on its line is not an operator (`heredoc_op`)
_HEREDOC_OP_RE = re.compile(r"(?<!<)<<(?!<)-?[ \t]*(?:(['\"])([\w.-]+)\1|\\?([A-Za-z_][\w.-]*))")
#: a header line that pipes the heredoc into a shell / interpreter: the body is that program's code
_HEADER_FED_RE = re.compile(r"\|\s*(?:sudo\s+)?(?:/\S*/)?((?:ba|z|da|k)?sh|python[0-9.]*|perl|ruby|node|php)\b")


def heredoc_op(line: str):
    """The first heredoc operator on `line` that bash would read as one, or None."""
    for m in _HEREDOC_OP_RE.finditer(line):
        pre = line[:m.start()]
        if pre.count("((") > pre.count("))"):
            continue                                    # arithmetic: `$((1<<n))`, `((x <<= 2))`
        if pre.count("'") % 2 or (pre.count('"') - pre.count('\\"')) % 2:
            continue                                    # inside a quoted string
        return m
    return None


def heredocs(cmd: str) -> list:
    """THE heredoc reader — one pass over the lines: [(header line, reader head, body, index of the line after
    the terminator), …]. A body runs to the first line that is its delimiter (leading tabs / spaces
    stripped). The reader head is the header's program, or the shell / interpreter it pipes into
    (`cat <<EOF | bash`)."""
    lines = str(cmd or "").split("\n")
    found, i = [], 0
    while i < len(lines):
        line = lines[i]
        m = heredoc_op(line)
        i += 1
        if not m:
            continue
        delim, body = m.group(2) or m.group(3), []
        while i < len(lines) and lines[i].strip() != delim:
            body.append(lines[i])
            i += 1
        i += 1                                          # the delimiter line
        fed = _HEADER_FED_RE.search(line[m.end():])
        head = fed.group(1).lower() if fed else \
            (line[:m.start()].strip().split() or [""])[0].lower().rsplit("/", 1)[-1]
        found.append((line, head, "\n".join(body), i))
    return found


def _strip_heredocs(cmd: str):
    """(command without heredoc bodies, [(reader head, body), …]) — over `heredocs`."""
    lines = str(cmd or "").split("\n")
    docs = heredocs(cmd)
    if not docs:
        return "\n".join(lines), []
    out, i, k = [], 0, 0
    while i < len(lines):
        out.append(lines[i])
        if k < len(docs) and heredoc_op(lines[i]):                  # the k-th header `heredocs` read
            i = docs[k][3]
            k += 1
            continue
        i += 1
    return "\n".join(out), [(h, b) for _l, h, b, _n in docs]


def _shrink_quotes(cmd: str) -> str:
    return re.sub(r"'[^']{%d,}'|\"(?:[^\"\\\\]|\\\\.){%d,}\"" % (_MAX_QUOTED, _MAX_QUOTED), "'<data>'", cmd)


def _split_shell_sep(cmd: str) -> list:
    out, cur, q, i, sep = [], [], None, 0, ""
    s = str(cmd or "")
    depth = 0                                            # inside `$( … )`

    def _flush(next_sep):
        nonlocal cur, sep
        text = "".join(cur)
        if text.strip():
            out.append((text, sep))
        cur, sep = [], next_sep
    while i < len(s):
        c = s[i]
        if q:
            cur.append(c)
            if c == "\\" and q == '"' and i + 1 < len(s):
                cur.append(s[i + 1]); i += 2; continue
            if c == q:
                q = None
            i += 1
            continue
        if c in "'\"":
            q = c; cur.append(c); i += 1; continue
        if c == "\\" and i + 1 < len(s):
            cur.append(s[i:i + 2]); i += 2; continue
        if s.startswith("$(", i):
            depth += 1; cur.append("$("); i += 2; continue
        if depth:
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            cur.append(c); i += 1
            continue
        if c == "#" and (not cur or cur[-1] in " \t"):
            while i < len(s) and s[i] != "\n":
                i += 1
            continue
        if c == "|" and cur and cur[-1] == ">":
            cur.append(c); i += 1; continue             # `>|` clobber redirect
        if c in "()":
            _flush(c); i += 1; continue
        if c in ";\n" or c == "|" or (c == "&" and not (i and s[i - 1] in "<>") and s[i + 1:i + 2] != ">"):
            two = s[i:i + 2]
            _flush(two if two in ("&&", "||") else c)
            i += 2 if two in ("&&", "||") else 1
            continue
        cur.append(c); i += 1
    _flush("")
    return out


def _span_end(s: str, i: int) -> int:
    """Where the quoted or substituted span that starts at `s[i]` ends (`'…'`, `"…"`, `` `…` ``, `$(…)`,
    `$((…))`, `${…}`, `\\x`), or `i` when none starts there."""
    n, c = len(s), s[i]
    if c == "\\":
        return min(n, i + 2)
    if c == "'":
        j = s.find("'", i + 1)
        return n if j < 0 else j + 1
    if c in "\"`":
        j = i + 1
        while j < n and s[j] != c:
            j += 2 if s[j] == "\\" else 1
        return min(n, j + 1)
    if c == "$" and s[i + 1:i + 2] in ("(", "{"):
        o, k, d, j = s[i + 1], {"(": ")", "{": "}"}[s[i + 1]], 1, i + 2
        while j < n and d:
            if s[j] in "\\'\"":
                j = _span_end(s, j)
                continue
            d += (s[j] == o) - (s[j] == k)
            j += 1
        return j
    return i


#: a redirection operator at an unquoted position: its descriptor (`2`, `&`, `{fd}`) and the operator
_REDIR_OP_RE = re.compile(r"(?:\{\w+\}|\d+|&)?(?:>>|>\||>&|<<<|<<-?|<>|<&|>|<)")


_TEST_OPEN_RE = re.compile(r"\s*(?:(?:if|elif|while|until|then|do|else|!|\{)\s+)*\[\[(?=\s)")
#: outside single quotes a backslash-newline is nothing at all (`echo x > \⏎ f` writes f)
_CONTINUATION_RE = re.compile(r"""'[^']*'|"(?:[^"\\]|\\.)*"|\\.""", re.S)


def _join_continued(text: str) -> str:
    if "\\\n" not in text:
        return text
    return _CONTINUATION_RE.sub(
        lambda m: m.group(0) if m.group(0)[0] == "'" else
        re.sub(r"\\(.)", lambda e: "" if e.group(1) == "\n" else e.group(0), m.group(0), flags=re.S), text)


class _Segment(str):
    """The text of one simple command; ``targets``: the files its redirections write, variables filled in."""
    targets: list = []


def split_redirects(seg: str):
    """THE reader of redirections (§5BB): ``(the simple command without the writing ones, [files they WRITE])``.

    Quote-aware, so `> "my notes.txt"`, `>'a b'`, `> my\\ notes.txt`, `>|f`, `&>f`, `2>f` and `>&f` name their
    file and the `>` of `grep '>' f`, `$((a > b))` or `[[ a > b ]]` names none. A copy onto a descriptor
    (`2>&1`, `>&-`), a device and an input (`<`, `<<EOF`, `<<<`) write nothing. A target holding `$VAR` is
    returned as it stands. (It blanked the quotes first: `cat > "app.py"` kept no earlier version of the file
    and passed the wall of a released project.)"""
    import shlex
    out, targets, i, n, word = [], [], 0, len(seg), 0        # `word`: where the current word starts in seg
    if _TEST_OPEN_RE.match(seg):                            # `[[ a > b ]] > f`: only what follows `]]` redirects
        end = re.search(r"\s\]\](?=[\s<>]|$)", seg)
        if not end:
            return seg, []
        out.append(seg[:end.end()])
        i = word = end.end()
    while i < n:
        j = i + len(_UNKNOWN) if seg.startswith(_UNKNOWN, i) else _span_end(seg, i)   # our own marker is a word
        if j > i:
            out.append(seg[i:j])
            i = j
            continue
        m = _REDIR_OP_RE.match(seg, i) if i == word or seg[i] in "<>&" else None
        if not m or (seg[i] == "&" and m.group(0)[1] != ">"):
            out.append(seg[i])
            i += 1
            if seg[i - 1] in " \t\n":                    # to bash a form feed or a no-break space is part of a word
                word = i
            continue
        op = m.group(0).lstrip("0123456789&") if m.group(0)[0] != "{" else m.group(0).split("}", 1)[1]
        i = m.end()
        while i < n and seg[i] in " \t":
            i += 1
        start = i
        while i < n and seg[i] not in " \t\n" and (seg[i] not in "<>;|&()" or seg.startswith(_UNKNOWN, i)):
            i = i + len(_UNKNOWN) if seg.startswith(_UNKNOWN, i) else max(i + 1, _span_end(seg, i))
        raw = seg[start:i]
        word = i
        if op.startswith("<") and op != "<>":                # `<>` opens the file for writing too
            out.append(f" {op} {raw}")                       # an input stays among the words (`tar xz < a.tgz`)
            continue
        out.append(" ")
        if not raw:
            continue
        try:
            name = "".join(shlex.split(raw))
        except ValueError:
            name = raw.strip("'\"")
        if (op == ">&" and re.fullmatch(r"\d+-?|-", name)) or not name or re.fullmatch(
                r"/dev/(?:null|stdout|stderr|tty|fd/\d+)", name):
            continue
        targets.append(name)
    return "".join(out), targets


#: wrappers that run the next word as the command, and the options of each
#: that take a value
_WRAPPERS = {"sudo": {"-u", "-g", "-C", "-h", "-p", "-U"}, "doas": {"-u", "-C"}, "env": {"-u", "-C", "-S"},
             "nohup": set(), "time": set(), "command": set(), "exec": set(), "builtin": set(), "nice": {"-n"},
             "ionice": {"-c", "-n", "-p"}, "stdbuf": {"-i", "-o", "-e"}, "timeout": {"-s", "-k", "--signal", "--kill-after"},
             "xargs": {"-I", "-i", "-n", "-P", "-L", "-l", "-d", "-E", "-e", "-s", "-a", "--max-args", "--max-procs",
                       "--delimiter", "--arg-file", "--replace", "--max-lines"},
             "busybox": set(), "do": set(), "then": set(), "else": set(), "{": set(), "!": set(), "}": set()}
#: a compound command's own words before the program it runs (`if yt-dlp …`, `until curl …`). Not skipped before a
#: `cd`: that one may fail, so the guards that follow the directory must not follow it.
_LEAD_WORDS = {"if", "elif", "while", "until"}
_CD_HEADS = {"cd", "pushd", "popd"}
_SHELLS = {"bash", "sh", "zsh", "dash", "ksh", "ash"}
_UNKNOWN = "<unknown>"


def _subst_vars(tok: str, env: dict) -> str:
    def _rep(m):
        name = m.group(1) or m.group(3)
        if name in env:
            return env[name]
        if m.group(2) is not None:
            return m.group(2)                            # ${NAME:-default}
        return m.group(0)
    return re.sub(r"\$\{(\w+)(?::?-([^}]*))?\}|\$(\w+)", _rep, tok)


def _resolve_substitutions(seg: str, extra: list, depth: int) -> str:
    """`$( … )` / backticks: their commands are analysed too; a substitution
    that only prints its arguments (`echo X`, `printf X`, `ls -d X`) is
    replaced by them, any other by an unknown marker."""
    def _one(inner: str) -> str:
        if not inner.strip():
            return ""                                    # an empty substitution is nothing
        extra.extend(_shell_segments(inner, depth + 1))
        m = re.match(r"\s*(?:echo|printf|ls(?:\s+-\w+)*)\s+(.+?)\s*$", inner, re.S)
        return m.group(1) if m else _UNKNOWN
    out, i = [], 0
    while i < len(seg):
        if seg.startswith("$(", i) and not seg.startswith("$((", i):
            d, j = 1, i + 2
            while j < len(seg) and d:
                d += {"(": 1, ")": -1}.get(seg[j], 0)
                j += 1
            out.append(_one(seg[i + 2:j - 1]))
            i = j
            continue
        if seg[i] == "`":
            j = seg.find("`", i + 1)
            if j > i:
                out.append(_one(seg[i + 1:j]))
                i = j + 1
                continue
        out.append(seg[i])
        i += 1
    return "".join(out)


def _shell_segments(cmd: str, _depth: int = 0) -> list:
    """Each simple command as ``(head, args, raw, via_xargs)`` — see the
    module docstring for what is stripped and expanded."""
    import shlex
    if _depth > 3:
        # nesting past the limit: fail CLOSED when it could remove anything
        if re.search(r"\b(?:rm|rmdir|unlink|shred|truncate|mv|find|rsync|rmtree|rmSync|git|tar|zip)\b", str(cmd or "")):
            return [("rm", ["-rf", _UNKNOWN], str(cmd)[:200], False)]
        return []
    text, bodies = _strip_heredocs(_shrink_quotes(str(cmd or "")))
    if "$'" in text or '$"' in text:
        from .validators import _ansi_c_unquote
        text = _ansi_c_unquote(text)                     # `> $'a b.txt'` names `a b.txt`
    text = _join_continued(text)
    out = []
    # code quoted as text (a lesson's fix, an inline snippet): the
    # parenthesis split below would cut `shutil.rmtree('projects')` apart
    _bare = re.sub(r"(?:python3?|node|nodejs|perl|ruby|php)\s+-[ceEr]\s+(?:'[^']*'|\"(?:[^\"\\]|\\.)*\")", " ", text)
    if re.search(r"\b(?:rmtree|rmSync|rmdirSync|os\.system|subprocess\.|execSync|fs\.rm)\b", _bare):
        out.extend(_interpreter_segments(_bare, _depth))
    env: dict = {}
    loops: dict = {}                                     # `for f in a b`: f stands for every one of them
    prev = None                                          # (head, args) of the segment before
    for seg, sep in _split_shell_sep(text):
        extra: list = []
        if "$(" in seg or "`" in seg:
            seg = _resolve_substitutions(seg, extra, _depth)
        out.extend(extra)
        plain_seg, redirected = split_redirects(seg)     # a redirection is no argument of the program
        try:
            toks = shlex.split(plain_seg, posix=True)
        except ValueError:
            toks = plain_seg.split()
        via_xargs = False
        assigns = {}

        def _values(tok, names):
            """What ``tok`` may stand for: known variables filled in, one word per value of a loop's variable."""
            done = [_subst_vars(tok, names)]
            for v, vals in loops.items():
                if v not in names and re.search(r"\$(?:\{%s\}|%s(?!\w))" % (v, v), done[0]):
                    done = [_subst_vars(d, {v: x}) for d in done for x in vals]
                    if len(done) > _MAX_LOOP_VALUES:
                        return [_subst_vars(tok, names)]
            return done

        while toks:
            if toks[0] in _LEAD_WORDS and next((t for t in toks[1:] if t != "!"), "cd") not in _CD_HEADS:
                toks = toks[1:]
                continue
            am = re.match(r"^([A-Za-z_]\w*)=(.*)$", toks[0], re.S)
            if am:
                assigns[am.group(1)] = _subst_vars(am.group(2), env)
                toks = toks[1:]
                continue
            w = toks[0].lower().rsplit("/", 1)[-1]
            if w not in _WRAPPERS or (w == "time" and len(toks) == 1):
                break
            via_xargs = via_xargs or w == "xargs"
            valued = _WRAPPERS[w]
            toks = toks[1:]
            while toks and (toks[0].startswith("-") or (w == "env" and "=" in toks[0])):
                opt = toks[0]
                toks = toks[1:]
                if opt in valued and toks:
                    toks = toks[1:]
            if w == "timeout" and toks and re.fullmatch(r"[\d.]+[smhd]?", toks[0]):
                toks = toks[1:]
            if w == "nice" and toks and re.fullmatch(r"-?\d+", toks[0]):
                toks = toks[1:]
        seg = _Segment(seg)
        # (a redirection is expanded before the command's own `X=…` takes effect)
        seg.targets = [v for t in redirected for v in _values(t, env)]
        if not toks:
            env.update(assigns)                          # `D=projects; rm -rf $D`
            if redirected:
                out.append((":", [], seg, False))        # `> app.py` alone empties the file
            continue
        local_env = dict(env, **assigns)
        if toks[0] == "for" and toks[2:3] == ["in"] and re.fullmatch(r"[A-Za-z_]\w*", toks[1]):
            env.pop(toks[1], None)
            loops.pop(toks[1], None)
            vals = [_subst_vars(t, local_env) for t in toks[3:]]
            if vals and not any("$" in v or _UNKNOWN in v for v in vals):
                loops[toks[1]] = vals
            toks = toks[:3] + vals
        else:
            toks = [v for t in toks for v in _values(t, local_env)]
            if toks[0] in ("export", "declare", "local", "readonly", "typeset") \
                    and not any(re.match(r"-\w*n", t) for t in toks[1:]):               # `declare -n R=P`: another name for P
                env.update(t.split("=", 1) for t in toks[1:] if re.match(r"[A-Za-z_]\w*=", t))
        head = toks[0].lower().rsplit("/", 1)[-1]
        args = toks[1:]
        if head in _SHELLS:
            # `-c`, `-lc`, `-ec`, `-c --`: the payload is the first plain word after
            k = next((j for j, a in enumerate(args) if re.fullmatch(r"-[A-Za-z]*c[A-Za-z]*", a)), None)
            if k is not None:
                rest = [a for a in args[k + 1:] if a != "--"]
                if rest:
                    out.extend(_shell_segments(rest[0], _depth + 1))
                    if redirected:                       # `bash -c '…' > f`: the outer shell's own redirection
                        out.append((":", [], seg, False))
                    prev = (head, args)
                    continue
            if sep == "|" and prev and prev[0] in ("echo", "printf") and not [a for a in args if not a.startswith("-")]:
                out.extend(_shell_segments(" ".join(a for a in prev[1] if not a.startswith("-")), _depth + 1))
        if head == "eval" and args:
            out.extend(_shell_segments(" ".join(args), _depth + 1))
            if redirected:
                out.append((":", [], seg, False))
            prev = (head, args)
            continue
        if head in _INTERPRETERS:
            code = next((args[j + 1] for j, a in enumerate(args)
                         if a in ("-c", "-e", "--eval", "-E", "-r") and j + 1 < len(args)), "")
            out.extend(_interpreter_segments(code, _depth))

        out.append((head, args, seg, via_xargs))
        prev = (head, args)
    for reader, body in bodies:
        if reader in _SHELLS:
            out.extend(_shell_segments(body, _depth + 1))
        elif reader in _INTERPRETERS:
            out.extend(_interpreter_segments(body, _depth))
    return out


#: past this many values a loop's variable stays unknown (`$f`)
_MAX_LOOP_VALUES = 200


def programs(cmd: str, _depth: int = 0) -> list:
    """`_shell_segments` and the programs those run for others: `find … -exec PROG …`, `parallel PROG`, `watch PROG`
    (`xargs PROG`, `timeout 5 PROG`, `if PROG` are unwrapped by the reader itself). For the guards that ask WHICH
    program runs — the removal guards read a `find` by its own rules."""
    import shlex
    out = []
    for item in _shell_segments(cmd):
        out.append(item)
        head, args = item[0], item[1]
        subs = []
        if head == "find":
            for k, a in enumerate(args):
                if a in ("-exec", "-execdir", "-ok", "-okdir"):
                    end = next((j for j in range(k + 1, len(args)) if args[j] in (";", "\\;", "+")), len(args))
                    subs.append(args[k + 1:end])
        elif head in ("parallel", "watch"):
            k = 0
            while k < len(args) and args[k].startswith("-"):
                k += 2 if args[k] in ("-j", "-n", "-N", "-d", "--jobs", "--interval") else 1
            subs.append(args[k:])
        if _depth < 3:
            for sub in subs:
                out.extend((h, a, r, True) for h, a, r, _x in programs(
                    sub[0] if len(sub) == 1 else shlex.join(sub), _depth + 1))
    return out


_LIT = r"""(?:'([^']*)'|"([^"]*)"|`([^`]*)`)"""


def _interpreter_segments(code: str, depth: int) -> list:
    """Shell commands inside interpreter code: strings handed to os.system /
    subprocess / child_process, and file-removal APIs (rmtree, rmSync,
    fs.rm, os.remove …) as `rm -rf` of their literal argument — or of an
    unknown target when the argument is computed (`os.listdir('.')`)."""
    if not code or depth > 3:
        return []
    out = []
    for m in re.finditer(r"(?:system|popen|execSync|exec|spawnSync|check_output|check_call|call|run|Popen)\(\s*"
                         + _LIT, code):
        out.extend(_shell_segments(next(g for g in m.groups() if g is not None), depth + 1))
    for m in re.finditer(r"(?:run|call|check_call|check_output|Popen)\(\s*\[([^\]]*)\]", code):
        words = re.findall(_LIT, m.group(1))
        out.extend(_shell_segments(" ".join(next(g for g in w if g is not None) for w in words), depth + 1))
    for m in re.finditer(r"\b(?:rmtree|rmSync|rmdirSync|unlinkSync|removedirs|remove|unlink|rmdir)\s*\(\s*(" + _LIT + r")?",
                         code):
        arg = next((g for g in m.groups()[1:] if g is not None), None)
        if re.search(r"\bfs\.rm\b|rmtree|rmSync|removedirs", m.group(0)) or arg is not None:
            out.append(("rm", ["-rf", arg if arg is not None else _UNKNOWN], m.group(0), False))
    for m in re.finditer(r"\bfs\.(?:promises\.)?rm\(\s*(" + _LIT + r")?", code):
        arg = next((g for g in m.groups()[1:] if g is not None), None)
        out.append(("rm", ["-rf", arg if arg is not None else _UNKNOWN], m.group(0), False))
    return out


def _norm_shell_arg(arg: str) -> str:
    """A shell argument as the path it names: quotes stripped, `$PWD`,
    `${PWD}`, `$(pwd)` and backtick-pwd read as `.`, `//`, `/./` and `x/..`
    collapsed, lower-cased (APFS)."""
    import posixpath
    a = str(arg).strip().strip("'\"")
    a = re.sub(r"\$\{?PWD\}?|\$\(\s*pwd\s*\)|`\s*pwd\s*`", ".", a, flags=re.IGNORECASE)
    a = re.sub(r"/{2,}", "/", a)
    if a and a not in (".", "..") and not a.startswith("..") and ".." in a.split("/"):
        a = posixpath.normpath(a)                       # `projects/<id>/..` is `projects`
    a = re.sub(r"/(?:\./)+", "/", a)
    if a.startswith("./") and len(a) > 2:
        a = a[2:]
    return a.rstrip("/").lower() or "/"


def _expand_braces(arg: str) -> list:
    """The words of a brace expansion. Past 256 of them the rest is one unknown word (the count doubles per group)."""
    out, todo = [], [arg]
    while todo:
        a = todo.pop()
        m = next((m for m in re.finditer(r"\{([^{}]*)\}", a) if "," in m.group(1)), None)
        if not m:
            out.append(a)
        elif len(out) + len(todo) > 256:
            return out + [_UNKNOWN]
        else:
            todo += [a[:m.start()] + part + a[m.end():] for part in reversed(m.group(1).split(","))]
    return out


_GLOB_CHARS = "*?["


def _names_id(path: str, rid: str) -> bool:
    """`rid` is a whole path component of `path` (fifth review: a substring
    match refused `rm /tmp/<id>-backup.tgz`)."""
    return bool(re.search(r"(?:^|/)" + re.escape(rid) + r"(?:/|$)", path))


def _bulk_target(arg: str, released_ids) -> bool:
    """Does this (normalised) argument name the projects folder, a glob over
    it, the workspace or its root, `..`, or a released project?"""
    import fnmatch
    a = _norm_shell_arg(arg)
    if a in ("/", "/workspace", "/workspace/*", "workspace", "workspace/*", "/*",
             "projects", "/workspace/projects", "projects/*", "/workspace/projects/*", "projects/."):
        return True
    if a == ".." or a.startswith(("../", "/workspace/..")):
        return True
    m = re.match(r"^(?:/workspace/)?projects/(.+)$", a)
    if m and any(ch in m.group(1) for ch in _GLOB_CHARS) and "/" not in m.group(1):
        return True                                   # a glob over the project ids
    # §4UY C6: a whole project's folder (or everything in it) — `manage_projects delete` owns that
    if re.fullmatch(r"(?:/workspace/)?projects/[0-9a-f]{12}(?:/\*|/\.)?", a):
        return True
    # a glob at the workspace root that matches the projects folder (`proj*`)
    base = a[len("/workspace/"):] if a.startswith("/workspace/") else a
    if "/" not in base and any(ch in base for ch in _GLOB_CHARS) and fnmatch.fnmatch("projects", base):
        return True
    return any(_names_id(a, rid) for rid in released_ids)


_RM_HEADS = {"rm", "rmdir", "unlink", "shred", "truncate", "srm"}
_FIND_FILTERS = ("-name", "-iname", "-path", "-ipath", "-regex", "-iregex", "-wholename", "-iwholename")
_FIND_ACTIONS = ("-delete", "-exec", "-execdir", "-ok", "-okdir")
#: §4UY r1: predicates that select SOME files (`find . -empty -delete`, `-mtime +7`, `-newer x`): a find that
#: carries one positively is cleanup, not a wipe. `-type f` alone is not one (it still takes every file).
#: §4UY r2 M2: ownership / permission / link-count tests are NOT narrowers — in the sandbox everything is
#: root's, readable and writable, so `find <project> -user root -delete` takes every file.
_FIND_NARROWERS = frozenset({"-empty", "-newer", "-anewer", "-cnewer", "-newermt", "-newerct", "-newerat",
                             "-mtime", "-mmin", "-atime", "-amin", "-ctime", "-cmin", "-size", "-inum",
                             "-samefile", "-used"})


def _regex_takes_all(pat: str) -> bool:
    """§4UY r4: a `-regex` that matches every path (`.*`, `./.*`) does not narrow a wipe. Probed on a few
    typical paths; a pattern Python cannot read narrows (judged by its intent, as before)."""
    try:
        rx = re.compile(pat.strip("'\""))
    except re.error:
        return False
    return all(rx.fullmatch(p) for p in ("./a", "./a.py", "./src/b.txt", "./.env", "./Makefile"))


def _find_removes_trees(expr: list) -> bool:
    """§4UY r2 M2: the find removes whole FOLDERS — `-exec rm -r… {}` (a matched folder goes with everything in
    it), or `-delete` with `-maxdepth 1` / on directories. Then no narrower makes it cleanup: an old folder
    or a matched project is still the whole folder. `-empty` stays a narrower (an empty folder holds nothing)."""
    for k, e in enumerate(expr):
        if e in ("-exec", "-execdir", "-ok", "-okdir") and k + 1 < len(expr) \
                and expr[k + 1].lower().rsplit("/", 1)[-1] in _RM_HEADS:
            tail = []
            for a in expr[k + 2:]:
                if a in (";", "\\;", "+"):
                    break
                tail.append(a)
            if _is_recursive([a for a in tail if a.startswith("-")]):
                return True
    if "-delete" in expr:
        if any(e == "-maxdepth" and k + 1 < len(expr) and expr[k + 1] == "1" for k, e in enumerate(expr)):
            return True
        if any(e == "-type" and k + 1 < len(expr) and "d" in expr[k + 1].split(",")
               and not (k and expr[k - 1] in ("-not", "!")) for k, e in enumerate(expr)):
            return True
    return False


def _git_clean_wipes(args) -> bool:
    """§4UY r1: `git clean` with both -d (folders) and -x (ignored files too) removes everything git does not
    track — at a project's top that is the project's untracked work, builds and `.env` at once."""
    flags = "".join(a.lstrip("-") for a in args if a.startswith("-") and not a.startswith("--"))
    return ("d" in flags) and ("x" in flags or "X" in flags)


def _is_recursive(opts) -> bool:
    return any(re.match(r"^-\w*[rR]|^--recursive", o) for o in opts)


def _find_removes(expr: list) -> bool:
    return "-delete" in expr or any(
        e in ("-exec", "-execdir", "-ok", "-okdir") and k + 1 < len(expr)
        and expr[k + 1].lower().rsplit("/", 1)[-1] in _RM_HEADS | {"mv"}
        for k, e in enumerate(expr))


#: find primaries that take no argument (every other `-x` takes one; `-exec …` runs to `;` / `+`)
_FIND_NOARG = frozenset({"-delete", "-print", "-print0", "-ls", "-prune", "-quit", "-true", "-false", "-empty",
                         "-readable", "-writable", "-executable", "-nouser", "-nogroup", "-depth", "-xdev",
                         "-mount", "-follow", "-noleaf", "-daystart", "-ignore_readdir_race",
                         "-noignore_readdir_race", "-nowarn", "-warn"})


def _find_expr_matcher(expr: list):
    """§4UY r3: find's expression as a three-valued test ``f(name, printed) -> True | False | None`` over its
    name / path / regex tests, with find's own grammar (`!`/`-not`, implicit and `-a`, `-o`, `( )`, `,`).
    Every other test — and every action — is UNKNOWN (None), so ``f(...) is not False`` is a SUPERSET of
    what find selects: `\\( -name '*.tmp' -o -name '*.bak' \\)` keeps the union, never everything."""
    import fnmatch
    toks = [{"\\(": "(", "\\)": ")", "\\!": "!", "\\;": ";"}.get(t, t) for t in expr]
    n = len(toks)

    def unknown(*_x):
        return None

    def _and(a, b):
        return lambda *x: (lambda u, v: False if (u is False or v is False) else
                           (None if (u is None or v is None) else True))(a(*x), b(*x))

    def _or(a, b):
        return lambda *x: (lambda u, v: True if (u is True or v is True) else
                           (None if (u is None or v is None) else False))(a(*x), b(*x))

    def _not(a):
        return lambda *x: (lambda u: None if u is None else not u)(a(*x))

    _rt = next((toks[k + 1] for k in range(n - 1) if toks[k] == "-regextype"), "emacs")

    def _test(e, pat):
        pat = pat.strip("'\"")
        # §4UY r4: only what Python reads EXACTLY as find does narrows. find's default regex dialect is emacs
        # (`\(`, `\|`, `\{` mean the opposite of Python's), a backslash escape or a `[^…]` class differs
        # from fnmatch — those tests are UNKNOWN (everything is kept)
        if e in ("-regex", "-iregex"):
            if _rt not in ("posix-extended", "egrep") or "\\" in pat or "[[:" in pat:
                return unknown
        elif "\\" in pat or "[^" in pat:
            return unknown

        def t(name, printed):
            if e == "-name":
                return fnmatch.fnmatchcase(name, pat)
            if e == "-iname":
                return fnmatch.fnmatchcase(name.lower(), pat.lower())
            if e in ("-path", "-wholename"):
                return fnmatch.fnmatchcase(printed, pat)
            if e in ("-ipath", "-iwholename"):
                return fnmatch.fnmatchcase(printed.lower(), pat.lower())
            try:
                return re.fullmatch(pat, printed, re.I if e == "-iregex" else 0) is not None
            except re.error:
                return None
        return t

    def p_list(i):
        v, i = p_or(i)
        while i < n and toks[i] == ",":
            w, i = p_or(i + 1)
            v = _or(v, w)
        return v, i

    def p_or(i):
        v, i = p_and(i)
        while i < n and toks[i] in ("-o", "-or"):
            w, i = p_and(i + 1)
            v = _or(v, w)
        return v, i

    def p_and(i):
        v, i = p_not(i)
        while i < n and toks[i] not in ("-o", "-or", ")", ","):
            if toks[i] in ("-a", "-and"):
                i += 1
            w, i = p_not(i)
            v = _and(v, w)
        return v, i

    def p_not(i):
        if i >= n:
            return unknown, i
        t = toks[i]
        if t in ("!", "-not"):
            v, i = p_not(i + 1)
            return _not(v), i
        if t == "(":
            v, i = p_list(i + 1)
            return v, (i + 1 if i < n and toks[i] == ")" else i)
        if t in _FIND_FILTERS and i + 1 < n:
            return _test(t, toks[i + 1]), i + 2
        if t in ("-true",):
            return (lambda *_x: True), i + 1
        if t in ("-false",):
            return (lambda *_x: False), i + 1
        if t in _FIND_ACTIONS and t != "-delete":
            j = i + 1
            while j < n and toks[j] not in (";", "+"):
                j += 1
            return unknown, j + 1
        if t in _FIND_NOARG or not t.startswith("-"):
            return unknown, i + 1
        return unknown, (i + 3 if t == "-fprintf" else i + 2)

    try:
        f, i = p_list(0)
        return f if i >= n else (lambda *_x: None)
    except Exception:  # noqa: BLE001 — unreadable: everything may go
        return lambda *_x: None


def _find_kept_match(args: list, *, removes: bool = False):
    """§4UY r2 m4 / r3: what a NARROWED removing `find` (`find src -name '*.py' -delete`, or one piped to
    `xargs rm` — ``removes=True``) may remove, for the version store: [(start, match)] where
    ``match(rel, is_dir)`` is a SUPERSET of find's selection (`_find_expr_matcher`: the name / path / regex
    tests under find's grammar, everything else unknown). None when the find removes nothing."""
    import os
    expr_at = next((i for i, a in enumerate(args) if a.startswith("-") or a in ("(", "!", "\\(", "\\!")),
                   len(args))
    expr = args[expr_at:]
    if not removes and not _find_removes(expr):
        return None
    starts = args[:expr_at] or ["."]
    test = _find_expr_matcher(expr)

    def _for(start: str):
        def match(rel: str, is_dir: bool) -> bool:
            if not rel:
                return test(start.rstrip("/").rsplit("/", 1)[-1] or start, start) is not False
            rel = rel.replace(os.sep, "/")
            name = rel.rsplit("/", 1)[-1]
            # §4UY r4: how find PRINTS the path `-path` sees — GNU appends to a start ending in `/` as is
            # (`src//` → `src//a.py`), BSD adds one more; any of them matching keeps the file (a superset)
            printed = {start + rel if start.endswith("/") else start + "/" + rel,
                       start.rstrip("/") + "/" + rel, start + "/" + rel}
            return any(test(name, p) is not False for p in printed)
        return match
    return [(s, _for(s)) for s in starts]


def _destructive_targets(head: str, args: list, via_xargs: bool):
    """The paths a simple command REMOVES or moves away, or None when it
    removes nothing. An unknown target is ``"<unknown>"``."""
    opts = [a for a in args if a.startswith("-")]
    plain = [a for a in args if not a.startswith("-")]
    if head in _RM_HEADS:
        if head == "truncate":
            plain = [a for i, a in enumerate(args) if not a.startswith("-")
                     and not (i and args[i - 1] in ("-s", "--size", "-r", "--reference"))]
        if via_xargs:
            # targets come from stdin; a recursive one is unbounded
            return [_UNKNOWN] if _is_recursive(opts) else []
        if _UNKNOWN in plain and not _is_recursive(opts):
            plain = [a for a in plain if a != _UNKNOWN]
        return plain
    if head == "mv":
        if via_xargs:
            return []
        if "-t" in args:
            k = args.index("-t")
            dest = args[k + 1] if k + 1 < len(args) else None
            return [a for a in plain if a != dest]
        if any(o.startswith("--target-directory") for o in opts):
            return plain
        return plain[:-1]
    if head == "rsync" and any(o.startswith("--delete") or o == "--remove-source-files" for o in opts):
        return plain[-1:] if "--remove-source-files" not in opts else plain
    if head == "zip" and any(re.match(r"^-\w*m", o) for o in opts):
        return plain[1:]                                 # `zip -m` moves its inputs into the archive
    if head == "find":
        expr_at = next((i for i, a in enumerate(args) if a.startswith("-") or a in ("(", "!")), len(args))
        expr = args[expr_at:]
        if not _find_removes(expr):
            return None
        starts = args[:expr_at] or ["."]
        # a name/path filter that is not a bare wildcard narrows it — only a
        # POSITIVE filter placed BEFORE the action (fifth review: `-not
        # -name x`, `! -name x` and `-delete -name x` counted as narrowing)
        act = next((k for k, e in enumerate(expr) if e in _FIND_ACTIONS), len(expr))
        narrowing = [expr[k + 1] for k, e in enumerate(expr[:act]) if k + 1 < act and e in _FIND_FILTERS
                     and not (k and expr[k - 1] in ("-not", "!"))
                     and not (e in ("-regex", "-iregex") and _regex_takes_all(expr[k + 1]))]
        if narrowing and any(p.strip("'\"") not in ("*", "*.*", ".*", "") for p in narrowing):
            return []
        if any(e in _FIND_NARROWERS and not (k and expr[k - 1] in ("-not", "!"))
               and (e == "-empty" or not _find_removes_trees(expr))
               for k, e in enumerate(expr[:act])):
            return []                                # §4UY r1: `-empty`, `-mtime +7`, `-newer x` select some
        # `-maxdepth 1` sweeps the start folder's contents: judged as the
        # folder itself, the same verdict (fifth review: the old `<entry>`
        # marker made `find projects -maxdepth 1 -exec rm -rf {} +` pass)
        return starts
    if head == "git":
        cdir = args[args.index("-C") + 1] if "-C" in args and args.index("-C") + 1 < len(args) else None
        sub = [a for a in plain if a != cdir]
        if sub[:1] == ["clean"] and any(re.match(r"^-\w*f", o) or o == "--force" for o in opts):
            return [cdir or "."]
        return None
    if head == "tar" and "--remove-files" in opts:
        return [a for a in plain if not a.endswith((".tar", ".tgz", ".gz", ".bz2", ".xz", ".zst"))]
    return None


class _Cwd:
    """Where a command runs: ``kind`` ∈ root | bulk (the projects folder) |
    project | released | elsewhere | unknown; ``pid`` the project; ``depth``
    how far below the project's own folder."""
    __slots__ = ("kind", "pid", "depth")

    def __init__(self, workdir: str, rel):
        m = re.search(r"/projects/([0-9a-f]{12})((?:/[^/]+)*)/?$", str(workdir or ""), re.IGNORECASE)
        if m:
            self.pid = m.group(1).lower()
            self.kind = "released" if self.pid in rel else "project"
            self.depth = len([x for x in m.group(2).split("/") if x])
        else:
            self.kind, self.pid, self.depth = "root", None, 0

    def cd(self, args, head, rel):
        tgt = next((a for a in args if not a.startswith("-") or a == "-"), None)
        if tgt is None or tgt in ("-", "~") or tgt.startswith("~") or head == "popd" or "$" in tgt or _UNKNOWN in tgt:
            self.kind, self.pid, self.depth = "unknown", None, 0
            return
        n = _norm_shell_arg(tgt)
        if n.startswith("/"):
            if n == "/workspace" or n.startswith("/workspace/"):
                self.kind, self.pid, self.depth = "root", None, 0
                n = n[len("/workspace"):].lstrip("/")
            else:
                self.kind, self.pid, self.depth = ("root" if n == "/" else "elsewhere"), None, 0
                return
        for part in [x for x in n.split("/") if x not in ("", ".")]:
            self._step(part, rel)

    def _step(self, part, rel):
        if part == "..":
            if self.kind in ("project", "released"):
                if self.depth:
                    self.depth -= 1
                else:
                    self.kind, self.pid = "bulk", None
            elif self.kind == "bulk":
                self.kind = "root"
            else:
                self.kind = "unknown"
        elif self.kind == "root":
            self.kind = "bulk" if part == "projects" else "elsewhere"
        elif self.kind == "bulk":
            if re.fullmatch(r"[0-9a-f]{12}", part):
                self.pid, self.depth = part, 0
                self.kind = "released" if part in rel else "project"
            else:
                self.kind = "elsewhere"
        elif self.kind in ("project", "released"):
            self.depth += 1

    def resolves_inside_project(self, n: str) -> bool:
        """A relative path that stays strictly inside the current project's
        folder (`../build` from `<project>/src` does; `..` from its root
        does not)."""
        if self.kind not in ("project", "released"):
            return False
        parts = [x for x in n.split("/") if x not in ("", ".")]
        ups = 0
        while ups < len(parts) and parts[ups] == "..":
            ups += 1
        rest = parts[ups:]
        return ups < self.depth or (ups == self.depth and bool(rest)) if ups else True


def _bulk_destructive(command: str, released_ids, workdir: str = "") -> bool:
    """A command that removes or moves files IN BULK — the projects folder, a
    glob over it, the workspace, `.`/`*` where the directory is the workspace
    root or the projects folder, or a released project — anywhere in the
    command (including nested shells, `eval`, pipes into a shell, `$( … )`
    and interpreter one-liners). The current directory is tracked through
    `cd`/`pushd`, including depth inside a project: `.`/`*` are refused at
    the workspace root or a bulk/unknown location, allowed in a project's own
    folder or any other directory. A real name filter narrows a find."""
    import fnmatch
    rel = [str(r).lower() for r in released_ids or [] if r]
    cwd = _Cwd(workdir, rel)
    loops = {}
    for head, args, _raw, via_xargs in _shell_segments(command):
        if head == "for" and len(args) >= 2 and args[1] == "in":
            loops[args[0]] = args[2:]
            continue
        if head in ("cd", "pushd", "popd"):
            cwd.cd(args, head, rel)
            continue
        tg = _destructive_targets(head, args, via_xargs)
        if not tg:
            continue
        expanded = []
        for t in tg:
            v = re.fullmatch(r"\$\{?(\w+)\}?(.*)", t)
            if v and v.group(1) in loops:
                expanded += [x + v.group(2) for x in loops[v.group(1)]]
            else:
                expanded += _expand_braces(t)
        for t in expanded:
            n = _norm_shell_arg(t)
            # an unresolved variable or substitution standing for the whole
            # target (`rm -rf $D`, `"$P"/*`) is unknown
            unknown = t == _UNKNOWN or bool(re.fullmatch(r"\$\{?\w+\}?(?:/\*?)?|<unknown>(?:/\*?)?", n))
            if unknown:
                if cwd.kind in ("root", "bulk", "unknown", "released") or n.endswith("*"):
                    return True
                continue
            relative = not n.startswith(("/", "~"))
            if cwd.kind == "released" and relative and cwd.resolves_inside_project(n):
                return True
            local = n in (".", "*", "./*") or ("/" not in n and any(c in n for c in _GLOB_CHARS))
            if cwd.kind == "bulk" and relative and (local or re.fullmatch(r"[0-9a-f]{12}", n) or n == ".."
                                                    or any(_names_id(n, r) for r in rel)):
                return True
            if local:
                if cwd.kind in ("root", "unknown") and (n in (".", "*", "./*") or fnmatch.fnmatch("projects", n)):
                    return True
                # §4UY C6: everything in a project's OWN folder (`rm -rf *`, `find . -delete` at its top) wipes
                # the project at once; one level down (`cd build && rm -rf *`) is ordinary cleanup
                if (cwd.kind == "project" and cwd.depth == 0 and n in (".", "*", "./*")
                        and (head in _RM_HEADS or head == "find"
                             or (head == "git" and _git_clean_wipes(args)))):
                    return True
                continue
            if relative and n.startswith("..") and cwd.resolves_inside_project(n):
                # §4UY C6: `cd src && rm -rf ../*` is the project-top wipe from one level down
                _parts = [x for x in n.split("/") if x not in ("", ".")]
                _ups = len(_parts) - len([x for x in _parts if x != ".."])
                if (cwd.kind == "project" and _ups == cwd.depth and _parts[_ups:] == ["*"]
                        and (head in _RM_HEADS or head == "find")):
                    return True
                continue                                 # `cd src && rm -rf ../build` stays in the project
            if cwd.kind in ("root", "bulk", "unknown") or not relative or n.startswith(".."):
                if _bulk_target(t, rel):
                    return True
            elif any(_names_id(n, r) for r in rel):
                return True
    return False


_GIT_WRITES = {"checkout", "reset", "clean", "apply", "pull", "merge", "rm", "mv", "restore", "stash",
               "switch", "rebase", "cherry-pick", "revert", "am", "init", "clone", "commit", "add"}
#: tools that write into their working directory (dependencies, builds)
_CWD_WRITERS = {"npm", "pnpm", "yarn", "pip", "pip3", "make", "cargo", "go", "poetry", "uv", "bundle", "composer"}


def _tar_archive(args: list):
    """The archive a `tar` invocation names (`-f X`, `-czf X`, `--file=X`)."""
    for i, a in enumerate(args):
        if a.startswith("--file="):
            return a.split("=", 1)[1]
        if a == "--file" and i + 1 < len(args):
            return args[i + 1]
        if (i == 0 or a.startswith("-")) and not a.startswith("--") and "f" in a.lstrip("-") and i + 1 < len(args):
            return args[i + 1]
    return None


def _flag_value(args: list, *flags) -> str:
    """The word after the first of ``flags`` in ``args`` ("" when absent or last). §5AT r2 F8: `-` is the
    standard output, never a file (`wget -O - … | tar tz` read as a write of a file named `-`, which the
    RELEASED wall refused) — "" for it; and `--flag=VALUE` is read as `--flag VALUE`."""
    for i, a in enumerate(args):
        if a in flags and i + 1 < len(args):
            return "" if str(args[i + 1]) == "-" else str(args[i + 1])
        if any(f.startswith("--") and a.startswith(f + "=") for f in flags):
            return "" if a.split("=", 1)[1] == "-" else a.split("=", 1)[1]
    return ""


def _written_paths(head: str, args: list, raw: str) -> list:
    """The paths one simple command WRITES or removes (`.` = its directory).
    Sources of a copy are read, not written (fourth review); `find -exec
    grep`, `tar -czf /tmp/x.tgz .`, a `>` inside `$(( ))` or a heredoc body
    are no writes (fifth review)."""
    out = list(raw.targets) if isinstance(raw, _Segment) else split_redirects(raw)[1]
    plain = [a for a in args if not a.startswith("-")]
    if head in ("cp", "install", "ln", "rsync", "scp"):
        if "-t" in args and args.index("-t") + 1 < len(args):
            out.append(args[args.index("-t") + 1])
        else:
            out += plain[-1:]
        if head == "rsync" and "--remove-source-files" in args:
            out += plain[:-1]
    elif head == "mv" or head in _RM_HEADS or head in ("touch", "mkdir", "tee", "patch"):
        out += [a for a in plain if a != _UNKNOWN]
    elif head in ("chmod", "chown", "chgrp"):
        out += plain[1:]
    elif head in ("sed", "perl") and any(a.startswith("-i") or a.startswith("--in-place") for a in args):
        out += plain[1:]
    elif head == "perl" and any(re.fullmatch(r"-[pnlae0]+i(?:\.\w+)?", a) for a in args):     # §5AT m7: `perl -pi -e`
        out += plain[1:]
    elif head == "sort" and _flag_value(args, "-o", "--output"):                           # §5AT m7: `sort -o FILE`
        out.append(_flag_value(args, "-o", "--output"))
    elif head == "curl" and _flag_value(args, "-o", "--output", "-sSLo"):                  # §5AT m7: `curl -o FILE` (r2: + the literal `-sSLo`)
        out.append(_flag_value(args, "-o", "--output", "-sSLo"))
    elif head == "wget" and _flag_value(args, "-O", "--output-document"):                  # §5AT m7: `wget -O FILE`
        out.append(_flag_value(args, "-O", "--output-document"))
    elif head == "dd":
        out += [a[3:] for a in args if a.startswith("of=")]
    elif head == "unzip":
        out.append(args[args.index("-d") + 1] if "-d" in args and args.index("-d") + 1 < len(args) else ".")
    elif head == "zip" and plain:
        out.append(plain[0])                             # the archive
        if any(re.match(r"^-\w*m", a) for a in args if a.startswith("-")):
            out += plain[1:]
    elif head == "tar" and args:
        flags = args[0].lstrip("-") if not args[0].startswith("--") else ""
        archive = _tar_archive(args)
        if "x" in flags or "--extract" in args or "--get" in args:
            out.append(args[args.index("-C") + 1] if "-C" in args and args.index("-C") + 1 < len(args) else ".")
        elif "c" in flags or "--create" in args:
            if archive:
                out.append(archive)
            if "--remove-files" in args:
                out += [a for a in plain if a != archive]
    elif head == "git":
        cdir = args[args.index("-C") + 1] if "-C" in args and args.index("-C") + 1 < len(args) else None
        sub = [a for a in plain if a != cdir]
        if sub and sub[0] in _GIT_WRITES:
            out.append(cdir or ".")
            if sub[0] in ("checkout", "restore", "rm", "mv"):       # the files it NAMES (§5BB: `git checkout -- f`)
                out += [f"{cdir}/{a}" if cdir and not a.startswith("/") else a for a in sub[1:]]
    elif head == "find":
        expr_at = next((i for i, a in enumerate(args) if a.startswith("-") or a in ("(", "!")), len(args))
        expr = args[expr_at:]
        writes = _find_removes(expr) or any(
            e in ("-exec", "-execdir") and k + 2 < len(expr) and expr[k + 1] in ("sed", "perl")
            and expr[k + 2].startswith("-i") for k, e in enumerate(expr))
        if writes:
            out += args[:expr_at] or ["."]
    elif head in _CWD_WRITERS:
        out.append(".")
    return out


def _released_written_ids(command: str, ids, workdir: str = "") -> set:
    """Project ids among ``ids`` whose workspace a command WRITES into: a
    written path naming `projects/<id>`, or a relative path while the
    current directory (the working directory, then each `cd`, tracked like
    the bulk guard does) is inside that project's workspace."""
    rel = [str(i).lower() for i in ids or []]
    cwd = _Cwd(workdir, rel)
    hit = set()
    for head, args, raw, _x in _shell_segments(command):
        if head in ("cd", "pushd", "popd"):
            cwd.cd(args, head, rel)
            continue
        for w in _written_paths(head, args, raw):
            pm = re.search(r"projects/+(?:\./)*([0-9a-fA-F]{12})(?:/|$)", w)
            if pm and pm.group(1).lower() in rel:
                hit.add(pm.group(1).lower())
            elif cwd.kind == "released" and not w.startswith(("/", "~")) and cwd.resolves_inside_project(_norm_shell_arg(w)):
                hit.add(cwd.pid)
            elif cwd.kind == "bulk" and not w.startswith(("/", "~")):
                first = _norm_shell_arg(w).split("/")[0]
                if first in rel:
                    hit.add(first)
    return hit
