"""Examples and docs call functions and use keywords that exist, and doc links have a target.

Nothing is executed. Functions that take ``**kwargs`` ignore unknown keywords silently, so a
keyword is an error here if it is used nowhere in the package.
"""
import ast
import inspect
import re
import subprocess
import textwrap
from pathlib import Path

import pytest

import integrate as ig

ROOT = Path(__file__).resolve().parents[1]
_git = subprocess.run(["git", "ls-files", "-z", "examples", "doc", "README.md"], cwd=ROOT,
                      capture_output=True, text=True)
FILES = [f for f in _git.stdout.split("\0") if f and (ROOT / f).exists()]
if not FILES:
    pytest.skip("needs the git repository", allow_module_level=True)
PY = [f for f in FILES if f.endswith(".py") and f.startswith("examples/")
      and not f.startswith("examples/obsolete/")]
DOC = [f for f in FILES if f.endswith((".rst", ".md")) and "/notes/" not in f]


def _known_names():
    """Every parameter name and string in the package (comments and docstring text not included)."""
    out = set()
    for f in (ROOT / "integrate").glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf8"))):
            if isinstance(n, ast.arg):
                out.add(n.arg)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier():
                out.add(n.value)
    return out


KNOWN = _known_names()


def problems(code):
    tree = ast.parse(code)
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "ig":
            if not hasattr(ig, n.attr):
                out.append("line %d: ig.%s does not exist" % (n.lineno, n.attr))
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name) and n.func.value.id == "ig"):
            f = getattr(ig, n.func.attr, None)
            if not inspect.isfunction(f):
                continue
            par = inspect.signature(f).parameters
            var_kw = any(p.kind == p.VAR_KEYWORD for p in par.values())
            for k in n.keywords:
                if k.arg and k.arg not in par and not (var_kw and k.arg in KNOWN):
                    out.append("line %d: ig.%s has no %s=" % (n.lineno, n.func.attr, k.arg))
    return out


def blocks(text, markdown):
    if markdown:
        return [(text[:m.start()].count("\n") + 1, m[1]) for m in re.finditer(r"```python\n(.*?)```", text, re.S)]
    out, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        m = re.match(r"( *)(\.\. code-block:: python|.*::)\s*$", lines[i])
        i += 1
        if m:
            start, body = i, []
            while i < len(lines) and (not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > len(m[1])):
                body.append(lines[i])
                i += 1
            out.append((start, textwrap.dedent("\n".join(body))))
    return out


def test_problems_are_found():
    assert problems("ig.plot_data('a.h5', uselog=0, hardcopy=True)") == []
    assert len(problems("ig.no_such_function()\nig.save_borehole_data(a, b, c, r_data=1)")) == 2


@pytest.mark.parametrize("name", PY)
def test_example_calls(name):
    assert problems((ROOT / name).read_text(encoding="utf8")) == []


@pytest.mark.parametrize("name", DOC)
def test_doc_calls(name):
    bad = []
    for line, code in blocks((ROOT / name).read_text(encoding="utf8"), name.endswith(".md")):
        try:
            bad += ["block at line %d, %s" % (line, p) for p in problems(code)]
        except SyntaxError:      # shell commands and fragments
            pass
    assert bad == []


def test_doc_links_to_examples():
    bad = []
    for name in DOC:
        for link in re.findall(r"auto_examples/([\w/]+)", (ROOT / name).read_text(encoding="utf8")):
            target = re.sub(r"(^|/)index$", r"\1GALLERY_HEADER.rst", link)
            target = target if target.endswith(".rst") else target + ".py"
            if "examples/gallery/" + target not in FILES:
                bad.append("%s: %s" % (name, link))
    assert bad == []
