"""Regression test for the docstring-fence mangling bug.

`extract_code_from_markdown` used to always extract the longest
triple-backtick fence content, regardless of whether the input was
"prose wrapping code" or "raw code that happens to contain fenced
examples in a docstring". The second case is common in real Python
— sphinx / mkdocs / rst-style docstrings embed fenced examples
constantly. Before the fix, submitting:

    '''Example:
    ```python
    x = 1
    ```
    '''
    def main():
        return 42

…as a .py file got SILENTLY replaced with just `x = 1` before
execution. The agent then ran the stub, got exit 0, reported
"success", and the actual logic was gone.

Fix (§5BB, wider): only a content that is ONE fenced block as a whole
is unwrapped; a block inside a longer text is that text's own.
"""

from ghost_agent.utils.sanitizer import extract_code_from_markdown, sanitize_code


_RAW_PY_WITH_FENCED_DOCSTRING = '''"""Example docstring:
```python
x = 1
```
"""
def main():
    return 42
'''


# ------------------------------------------------------------------
# The bug scenario: raw Python file with fenced docstring examples
# ------------------------------------------------------------------

def test_raw_python_with_fenced_docstring_is_preserved():
    out = extract_code_from_markdown(_RAW_PY_WITH_FENCED_DOCSTRING, filename="foo.py")
    assert "def main()" in out, f"BUG: main() dropped; got {out!r}"
    assert "return 42" in out, "function body dropped"
    assert "Example docstring" in out, "docstring content dropped"


def test_sanitize_code_does_not_mangle_fenced_docstring_py():
    cleaned, err = sanitize_code(_RAW_PY_WITH_FENCED_DOCSTRING, "foo.py")
    assert err is None, f"should parse cleanly; got err={err!r}"
    assert "def main()" in cleaned


def test_complex_sphinx_style_docstring_preserved():
    """A more realistic docstring with multiple embedded code examples."""
    src = '''"""Module-level doc.

Basic usage::
    ```python
    from foo import solve
    solve(42)
    ```

Advanced usage::
    ```python
    result = solve(42, mode="fast")
    assert result > 0
    ```
"""

def solve(x, mode="slow"):
    if mode == "fast":
        return x * 2
    return x
'''
    cleaned, err = sanitize_code(src, "foo.py")
    assert err is None
    assert "def solve(x, mode=" in cleaned
    assert "Advanced usage" in cleaned
    assert "Module-level doc" in cleaned


# ------------------------------------------------------------------
# Normal LLM patterns still work
# ------------------------------------------------------------------

def test_a_wrapped_module_is_unwrapped():
    md = "```python\ndef hello():\n    return 'hi'\n```\n"
    assert extract_code_from_markdown(md, filename="foo.py") == "def hello():\n    return 'hi'"
    assert extract_code_from_markdown(md) == "def hello():\n    return 'hi'"


def test_a_block_in_a_js_file_never_replaces_the_file():
    md = "// comment\n// ```js\nconsole.log(1)\n// ```\nmain()"
    assert extract_code_from_markdown(md, filename="foo.js") == md


def test_unfenced_python_unchanged():
    plain = "def f(x):\n    return x + 1\n"
    out = extract_code_from_markdown(plain, filename="foo.py")
    assert out.strip() == "def f(x):\n    return x + 1"


def test_syntax_broken_python_is_not_replaced_by_its_sample():
    """A module with a typo and a fenced sample in it ran as the sample alone (§5BB): it must stay whole, so
    the syntax error is what the model reads."""
    broken = '"""Use:\n```python\nx = 1\n```\n"""\ndef broken(:\n    pass'
    assert extract_code_from_markdown(broken, filename="foo.py") == broken
    _code, err = sanitize_code(broken, "foo.py")
    assert err


# ------------------------------------------------------------------
# Edge: Python that HAS fences AND is valid — must preserve
# ------------------------------------------------------------------

def test_valid_python_with_top_level_fenced_comment_preserved():
    """A module-level string (common in notebooks → scripts conversion)
    that contains fences inside it. Must not be mangled."""
    src = '''_DOC = """
Example:
```python
x = 1
```
"""
print(_DOC[:10])
'''
    cleaned, err = sanitize_code(src, "foo.py")
    assert err is None
    assert "print(_DOC[:10])" in cleaned
    assert "_DOC =" in cleaned


def test_a_shell_script_with_a_fence_in_it_stays_whole():
    src = '# My shell script\n# ```bash\necho "hello"\n# ```'
    assert extract_code_from_markdown(src, filename="foo.sh") == src
