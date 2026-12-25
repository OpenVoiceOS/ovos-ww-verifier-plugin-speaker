"""Compare the tables and examples of the pages with the source files. Exit 1 on a difference.

    python3 docs/check_examples.py

It reads the source as text and as a syntax tree. It imports only the standard library.
"""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "ovos_ww_verifier_plugin_speaker"
INIT = ast.parse((PACKAGE / "__init__.py").read_text())
MAIN = ast.parse((PACKAGE / "__main__.py").read_text())
TESTS = ast.parse((ROOT / "tests/test_e2e.py").read_text())
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]

# The listener reads this key, not the plugin.
LISTENER_KEYS = {"enabled": "true"}

errors = []
compared = []


def check(what, expected, found):
    compared.append(what)
    if expected != found:
        errors.append(f"{what}\n  source: {expected}\n  page:   {found}")


def read(name):
    return (ROOT / name).read_text()


def table(name, header):
    """The cells of each row of the table that starts with this header."""
    body = read(name).split(f"\n{header}\n")[1].split("\n\n")[0]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in body.splitlines()[1:]]


def blocks(name, kind):
    return re.findall(rf"^```{kind}\n(.*?)\n```$", read(name), re.S | re.M)


def calls(tree, attribute):
    found = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == attribute]
    return sorted(found, key=lambda node: node.lineno)


def shown(value):
    return value if isinstance(value, str) else json.dumps(value)


# Config keys and defaults.
default_path = "~/.local/share/ovos_speaker_verifier/profiles.json"
source_text = read("ovos_ww_verifier_plugin_speaker/__init__.py")
for part in ('"XDG_DATA_HOME"', '".local", "share"', '"ovos_speaker_verifier"', '"profiles.json"'):
    check(f"default profiles path has {part}", True, part in source_text)

keys = {}
for call in calls(INIT, "get"):
    if getattr(call.func.value, "id", "") == "cfg":
        default = call.args[1]
        keys[call.args[0].value] = (default_path if isinstance(default, ast.Name)
                                    else shown(ast.literal_eval(default)))
rows = table("README.md", "| Key | Default | Effect |")
check("README.md: config keys and defaults", keys | LISTENER_KEYS,
      {row[0].strip("`"): row[1].strip("`") for row in rows})

# JSON config blocks.
entry_points = PROJECT["entry-points"]["opm.wake_word.verifier"]
for page in PAGES:
    name = str(page.relative_to(ROOT))
    for text in blocks(name, "json"):
        verifiers = json.loads(text)["listener"]["ww_verifiers"]
        check(f"{name}: entry point names", set(entry_points), set(verifiers))
        for config in verifiers.values():
            check(f"{name}: unknown config keys", set(), set(config) - set(keys) - set(LISTENER_KEYS))
    for text in blocks(name, "python"):
        ast.parse(text)
        compared.append(f"{name}: python block parses")

# Install line and command name.
check("README.md: package in the install line", True,
      f"uv pip install --prerelease=allow {PROJECT['name']} " in read("README.md"))
for name in ("README.md", "docs/enrollment.md"):
    commands = [text.split()[0] for text in blocks(name, "bash") if "enroll" in text]
    check(f"{name}: command name", list(PROJECT["scripts"]), commands)

# Command arguments.
arguments = {}
for call in calls(MAIN, "add_argument"):
    default = next((ast.literal_eval(k.value) for k in call.keywords if k.arg == "default"), None)
    flag = call.args[0].value
    if not flag.startswith("-"):
        arguments[flag] = "required"
    else:
        arguments[flag] = "the default profiles file" if default is None else default
rows = table("docs/enrollment.md", "| Argument | Default | Effect |")
check("docs/enrollment.md: arguments and defaults", arguments,
      {row[0].strip("`"): row[1].strip("`") for row in rows})


# Printed lines and log lines: each <word> on the page is one value in the f-string.
def pattern(node):
    parts = node.values if isinstance(node, ast.JoinedStr) else [node]
    regex = "".join(re.escape(p.value) if isinstance(p, ast.Constant) else "<[^<>]+>" for p in parts)
    return regex


def match_lines(name, patterns):
    block = next(text for text in blocks(name, "text") if "<name>" in text)
    lines = block.splitlines()
    check(f"{name}: number of output lines", len(patterns), len(lines))
    for regex, line in zip(patterns, lines):
        check(f"{name}: output line {line!r}", True, bool(re.fullmatch(regex, line)))


match_lines("docs/enrollment.md", [pattern(call.args[0]) for call in calls(MAIN, "print")])
match_lines("docs/listener.md", [pattern(call.args[0]) for call in calls(INIT, "info")])

# Public methods.
cls = next(node for node in INIT.body if isinstance(node, ast.ClassDef) and node.name == "SpeakerVerifier")
methods = set()
for node in cls.body:
    if isinstance(node, ast.FunctionDef) and (node.name == "__init__" or not node.name.startswith("_")):
        args = [a.arg for a in node.args.args[1:]]
        if node.name == "__init__":
            methods.add(f"SpeakerVerifier({args[0]}={ast.literal_eval(node.args.defaults[0])})")
        else:
            methods.add(f"{node.name}({', '.join(args)})")
check("docs/python.md: methods", methods,
      {row[0].strip("`") for row in table("docs/python.md", "| Call | Returns |")})

# The README example and the assertions of tests/test_e2e.py.
asserted = {}
for node in ast.walk(TESTS):
    if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
        call = node.test.left
        if getattr(getattr(call, "func", None), "attr", "") == "verify" and isinstance(call.args[0], ast.Call):
            asserted[call.args[0].args[0].id] = str(ast.literal_eval(node.test.comparators[0]))
example = blocks("README.md", "python")[0]
output = blocks("README.md", "text")[0].splitlines()
check("README.md: example output", [asserted["VERIFY_A"], asserted["GUEST_B"]], output)
for fixture in re.findall(r'"(tests/fixtures/[^"]+)"', example):
    check(f"README.md: {fixture} exists", True, (ROOT / fixture).is_file())

print(f"compared: {len(compared)}, differences: {len(errors)}")
for line in compared:
    print(f"  {line}")
for error in errors:
    print(f"DIFF {error}")
sys.exit(1 if errors else 0)
