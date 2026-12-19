"""Permanent repository hygiene and architecture-boundary guard."""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]

# Forbidden model names, branch codenames, and legacy project brand tokens.
FORBIDDEN_TOKENS_RE = re.compile(
    r"(argon|astra|claude|codex|3\.8\s*flash|\bflash\b|neon|carbon|\bagy\b|"
    r"YUANZHENG-CC|gemini|openai|anthropic|deepseek|Done by)",
    re.IGNORECASE,
)

SCANNED_SUFFIXES = {".py", ".json", ".md", ".yml", ".yaml", ".txt", ".bat", ".gitignore"}


def _iter_repo_text_files():
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "artifacts", "results", "solver_outputs"}
    # Keep tracked files in scope even inside ignored directories. Avoid traversing
    # local environments, generated data and other ignored workspace files.
    if (ROOT / ".git").exists():
        names = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        ).decode("utf-8").split("\0")
        paths = (ROOT / name for name in names if name)
    else:
        paths = ROOT.rglob("*")
    for p in paths:
        if any(part in skip_dirs for part in p.parts):
            continue
        if not p.is_file():
            continue
        if p.name == "test_repo_hygiene.py":
            continue
        if p.suffix.lower() in SCANNED_SUFFIXES or p.name == ".gitignore":
            yield p


def test_zero_model_names_or_codenames_in_paths_and_content():
    bad_paths = []
    bad_contents = []
    for p in _iter_repo_text_files():
        rel = p.relative_to(ROOT).as_posix()
        if FORBIDDEN_TOKENS_RE.search(rel):
            bad_paths.append(rel)
        txt = p.read_text(encoding="utf-8", errors="replace")
        hits = sorted(set(m.lower() for m in FORBIDDEN_TOKENS_RE.findall(txt)))
        if hits:
            bad_contents.append((rel, hits))
    assert not bad_paths, f"Forbidden tokens in file paths: {bad_paths}"
    assert not bad_contents, f"Forbidden model/codename tokens in files: {bad_contents[:15]}"


def test_rules_engine_has_zero_reverse_dependencies():
    for fp in sorted((ROOT / "rules_engine").glob("*.py")):
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    assert top not in ("solver", "simulator"), f"{fp.name} imports {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                assert top not in ("solver", "simulator"), f"{fp.name} imports {node.module}"


def test_simulator_has_no_monkey_patching_or_circular_imports():
    sim_dir = ROOT / "simulator"
    imports_of: dict[str, set[str]] = defaultdict(set)
    mods = {f"simulator.{p.stem}" for p in sim_dir.glob("*.py") if p.name != "__init__.py"}
    mods.add("simulator")

    for fp in sorted(sim_dir.glob("*.py")):
        txt = fp.read_text(encoding="utf-8")
        assert "install_route_ux" not in txt, f"Legacy monkey-patch found in {fp.name}"
        assert "_solver_result.engine_for =" not in txt, f"Result loader patch found in {fp.name}"
        assert "eng._relevel" not in txt, f"Private engine call in {fp.name}"
        assert "_REACHABLE_CACHE" not in txt, f"Private cache access in {fp.name}"

        src_mod = "simulator" if fp.name == "__init__.py" else f"simulator.{fp.stem}"
        tree = ast.parse(txt, filename=str(fp))
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    mod = f"simulator.{node.module}" if node.module else "simulator"
                    targets.append(mod)
                elif node.module:
                    targets.append(node.module)
            for t in targets:
                if t in mods and t != src_mod:
                    imports_of[src_mod].add(t)

    # Detect any cycle in simulator package
    visited: set[str] = set()
    stack: set[str] = set()

    def dfs(u: str):
        visited.add(u)
        stack.add(u)
        for v in imports_of[u]:
            assert v not in stack, f"Circular import detected in simulator: {u} -> {v}"
            if v not in visited:
                dfs(v)
        stack.remove(u)

    for m in sorted(mods):
        if m not in visited:
            dfs(m)


def test_no_tracked_pyc_or_cache_files_in_git():
    if not (ROOT / ".git").exists():
        return
    tracked = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files"],
        text=True,
        encoding="utf-8",
    ).splitlines()
    bad = [
        p for p in tracked
        if p.endswith(".pyc") or "__pycache__" in p or p.startswith("artifacts/")
    ]
    assert not bad, f"Generated cache/bytecode tracked in git: {bad[:10]}"
