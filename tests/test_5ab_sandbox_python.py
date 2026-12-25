"""§5AB: the sandbox runs Python 3.13. A container or image on another Python is told apart by what it holds, not by
the provisioning marker (which names the packages and says nothing about the interpreter)."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ghost_agent.sandbox.docker import SANDBOX_ENV, DockerSandbox, _python_of
from ghost_agent.utils.pysyntax import SANDBOX_PYTHON
from tests.test_bughunt_unit2_sandbox import _ready_exec_map, _stub

RIGHT, OLD = "%d.%d.4" % SANDBOX_PYTHON, "3.11.15"


def _thing(version, **kw):
    env = ["PATH=/usr/bin", "LANG=C.UTF-8"] + ([f"PYTHON_VERSION={version}"] if version else [])
    m = MagicMock(**kw)
    m.attrs = {"Config": {"Env": env}}
    m.exec_run.side_effect = _ready_exec_map()
    return m


def _run(tmp_path, *, container, image):
    """One `ensure_running` of a fresh agent process; returns the sandbox and the log lines."""
    sb = _stub(tmp_path)
    sb.container = None
    old = _thing(container) if container != "none" else None
    if old is None:
        sb.client.containers.get.side_effect = sb.NotFound("none")
    else:
        old.attrs["Mounts"] = [{"Source": str(tmp_path)}]
        sb.client.containers.get.return_value = old
    if image == "none":
        sb.client.images.get.side_effect = sb.ImageNotFound("none")
    else:
        sb.client.images.get.return_value = _thing(image)
    new = _thing(RIGHT)
    sb.client.containers.run.return_value = new
    lines = []
    with patch.object(DockerSandbox, "_is_container_ready", return_value=True), \
         patch("ghost_agent.sandbox.docker.pretty_log", side_effect=lambda *a, **k: lines.append((a, k))), \
         patch("ghost_agent.sandbox.docker.time.sleep"):
        sb.ensure_running()
    said = [(a[1], k.get("level")) for a, k in lines if a[0] == "Sandbox Python"]
    return SimpleNamespace(sb=sb, old=old, new=new, said=said)


def test_an_old_sandbox_is_replaced_when_the_image_is_ready(tmp_path):
    r = _run(tmp_path, container=OLD, image=RIGHT)
    r.old.remove.assert_called_once_with(force=True)
    assert r.sb.container is r.new
    assert r.sb.client.containers.run.call_args.kwargs["image"] == "ghost-agent-base:latest"
    assert len(r.said) == 1 and "replacing" in r.said[0][0] and r.said[0][1] is None


@pytest.mark.parametrize("image", [OLD, "none", None])
def test_an_old_sandbox_is_kept_until_an_image_is_ready(tmp_path, image):
    """The other way is a full provision over Tor on the owner's next request."""
    r = _run(tmp_path, container=OLD, image=image)
    r.old.remove.assert_not_called()
    r.sb.client.containers.run.assert_not_called()
    assert r.sb.container is r.old
    assert len(r.said) == 1 and "build_sandbox_image.sh" in r.said[0][0] and r.said[0][1] == "WARNING"


@pytest.mark.parametrize("container", [RIGHT, None])
def test_a_sandbox_on_the_right_or_an_unknown_python_is_left_alone(tmp_path, container):
    r = _run(tmp_path, container=container, image=RIGHT)
    r.old.remove.assert_not_called()
    assert r.sb.container is r.old and r.said == []


def test_a_new_sandbox_from_an_old_image_says_so(tmp_path):
    r = _run(tmp_path, container="none", image=OLD)
    assert r.sb.container is r.new and len(r.said) == 1 and r.said[0][1] == "WARNING"
    assert _run(tmp_path, container="none", image=RIGHT).said == []


def test_a_container_of_another_workspace_is_never_removed(tmp_path):
    sb = _stub(tmp_path)
    sb.container = None
    other = _thing(OLD)
    other.attrs["Mounts"] = [{"Source": "/somewhere/else"}]
    sb.client.containers.get.return_value = other
    sb.client.images.get.return_value = _thing(RIGHT)
    with patch.object(DockerSandbox, "_is_container_ready", return_value=True), \
         patch("ghost_agent.sandbox.docker.pretty_log"), patch("ghost_agent.sandbox.docker.time.sleep"), \
         pytest.raises(Exception, match="DIFFERENT workspace"):
        sb.ensure_running()
    other.remove.assert_not_called()


@pytest.mark.parametrize("attrs,want", [
    ({"Config": {"Env": ["PYTHON_VERSION=3.13.11"]}}, (3, 13)), ({"Config": {"Env": ["PYTHON_VERSION=3.9"]}}, (3, 9)),
    ({"Config": {"Env": ["MY_PYTHON_VERSION=3.9.1", "PYTHON_VERSION=x"]}}, None), ({"Config": {"Env": None}}, None),
    ({"Config": {}}, None), ({}, None), (None, None),
])
def test_reading_the_version(attrs, want):
    assert _python_of(SimpleNamespace(attrs=attrs)) == want


def test_nothing_to_read_is_no_version():
    assert _python_of(None) is None and _python_of(MagicMock()) is None


def test_an_old_sandbox_another_process_made_is_not_used(tmp_path):
    """The 409 path adopts by name; the version is read there too."""
    sb = _stub(tmp_path)
    sb.container = None
    old = _thing(OLD)
    sb.client.containers.get.side_effect = [sb.NotFound("none"), sb.NotFound("none"), old]
    sb.client.containers.run.side_effect = sb.APIError("409 name already in use")
    sb.client.images.get.return_value = _thing(RIGHT)
    with patch.object(DockerSandbox, "_is_container_ready", return_value=True), \
         patch("ghost_agent.sandbox.docker.pretty_log"), patch("ghost_agent.sandbox.docker.time.sleep"), \
         pytest.raises(RuntimeError, match="another Python version"):
        sb.ensure_running()
    assert sb.container is None


def test_the_confinement_check_comes_first(tmp_path):
    sb = _stub(tmp_path)
    sb.container = None
    sb.client.containers.get.return_value = _thing(RIGHT)
    order = []
    with patch.object(DockerSandbox, "_gate_adopted_sandbox", lambda s: order.append("gate")), \
         patch.object(DockerSandbox, "_retire_other_python", lambda s: order.append("python")), \
         patch.object(DockerSandbox, "_is_container_ready", return_value=True), \
         patch("ghost_agent.sandbox.docker.pretty_log"):
        sb.ensure_running()
    assert order == ["gate", "python"]


@pytest.mark.parametrize("container,image,saved", [
    (OLD, RIGHT, False), (OLD, OLD, True), (OLD, "none", True), (RIGHT, OLD, True), (None, RIGHT, True)])
def test_an_old_sandbox_is_not_saved_over_a_new_image(tmp_path, container, image, saved):
    sb = _stub(tmp_path)
    sb.container = _thing(container)
    if image == "none":
        sb.client.images.get.side_effect = sb.ImageNotFound("none")
    else:
        sb.client.images.get.return_value = _thing(image)
    sb._commit_image()
    assert sb.container.commit.called is saved


def test_a_backslash_warning_does_not_reach_the_output(tmp_path):
    from ghost_agent.core.strikes import error_line
    assert _run(tmp_path, container="none", image=RIGHT).sb.client.containers.run.call_args.kwargs["environment"] == SANDBOX_ENV
    f = tmp_path / "a.py"
    f.write_text('import re\nprint(bool(re.match("ERROR \\d+ failed", "x")), "\\777"[:0])\n')

    def out(env):
        r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True,
                           env={k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"} | env)
        return r.stdout + r.stderr
    assert out(SANDBOX_ENV) == "False \n" and not error_line(out(SANDBOX_ENV))
    if sys.version_info >= (3, 12):
        assert error_line(out({}))                      # what it is for
    f.write_text("x = 1\nprint(x is 1)\n")
    assert "SyntaxWarning" in out(SANDBOX_ENV)          # other warnings stay


def test_only_nameless_source_is_silenced():
    """The agent's own files must still warn."""
    from ghost_agent.utils import pysyntax
    r = subprocess.run([sys.executable, "-c", "import sys, warnings, runpy\nrunpy.run_path(sys.argv[1])\n"
                        "f = [x[3] for x in warnings.filters if x[2] is SyntaxWarning]\n"
                        "print(len(f), all(m and m.match('<unknown>') and not m.match('ghost_agent.core.agent') for m in f))",
                        pysyntax.__file__], capture_output=True, text=True)
    assert r.stdout.split() == ["1", "True"], r.stderr


@pytest.mark.parametrize("check_passes", [True, False])
def test_the_build_script_moves_the_tag_only_after_its_checks(tmp_path, check_passes):
    """Run with a stand-in `docker` that writes down its calls."""
    log = tmp_path / "calls"
    fake = tmp_path / "docker"
    fake.write_text(f'#!/bin/bash\necho "$*" | head -1 >> "{log}"\n[ "$1" != run ] || exit {0 if check_passes else 1}\n')
    fake.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_sandbox_image.sh"
    r = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                       env={**os.environ, "PATH": f"{tmp_path}:/usr/bin:/bin"})
    calls = log.read_text().splitlines()
    live = [n for n, c in enumerate(calls) if "ghost-agent-base:latest" in c]
    assert (r.returncode == 0) is check_passes
    assert calls[0].startswith("build ") and calls[1].startswith("run ")
    assert live == ([2] if check_passes else [])
