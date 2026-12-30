"""Fast (<0.1s) offline summary & diff viewer for mutmut 3.x results in ``mutants/``.

Reads ``mutants/**/*.py.meta`` and ``mutants/**/*.py`` directly without spawning
per-mutant ``mutmut show`` subprocesses.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MUTANTS_DIR = REPO_ROOT / "mutants"


def _classify_exit_code(code: Any) -> str:
    if code == 1:
        return "killed"
    if code == 0:
        return "survived"
    if code == 33:
        return "not_checked"
    if code == 35:
        return "skipped"
    if code == 36 or code is None or (isinstance(code, int) and code < 0):
        return "timeout"
    return f"other({code})"


def _load_mutated_functions(py_path: Path) -> dict[str, list[str]]:
    if not py_path.exists():
        return {}
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines()
    fns: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and "__mutmut_" in node.name:
            end = node.end_lineno or node.lineno
            fns[node.name] = lines[node.lineno - 1 : end]
    return fns


def _extract_oneline_diff(fns: dict[str, list[str]], key: str) -> str:
    mname = key.rsplit(".", 1)[-1]
    orig_name = mname.rsplit("__mutmut_", 1)[0] + "__mutmut_orig"
    orig = fns.get(orig_name)
    mut = fns.get(mname)
    if (orig is None or mut is None) and "ǁ" in mname:
        orig = fns.get(orig_name.rsplit("ǁ", 1)[1])
        mut = fns.get(mname.rsplit("ǁ", 1)[1])
    if orig is None or mut is None:
        return "<diff unavailable>"
    diffs = [
        line
        for line in difflib.unified_diff(orig, mut, n=0)
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")) and "def " not in line
    ]
    if not diffs:
        return "<no line diff>"
    return " => ".join(d[1:].strip() for d in diffs[:2])


def _load_meta_entries(mutants_dir: Path, module_filter: str | None) -> list[tuple[str, Path, dict[str, Any]]]:
    entries: list[tuple[str, Path, dict[str, Any]]] = []
    for meta_path in sorted(mutants_dir.rglob("*.py.meta")):
        rel_py = meta_path.relative_to(mutants_dir).with_suffix("")
        mod_label = rel_py.with_suffix("").as_posix().replace("/", ".")
        if module_filter and module_filter not in mod_label:
            continue
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        entries.append((mod_label, mutants_dir / rel_py, data))
    return entries


def _print_summary_table(
    entries: list[tuple[str, Path, dict[str, Any]]],
) -> tuple[dict[str, Counter[str]], list[str]]:
    by_fn: dict[str, Counter[str]] = defaultdict(Counter)
    not_checked_keys: list[str] = []
    totals: Counter[str] = Counter()

    print(f"{'Module':<30s} {'Total':>6s} {'Killed':>7s} {'T/O':>5s} {'NoChk':>6s} {'Surv':>6s} {'Score':>7s}")
    print("-" * 73)

    for mod_label, _py_path, data in entries:
        counts: Counter[str] = Counter()
        for key, code in data.get("exit_code_by_key", {}).items():
            status = _classify_exit_code(code)
            counts[status] += 1
            totals[status] += 1
            fn_name = key.rsplit("__mutmut_", 1)[0]
            by_fn[fn_name][status] += 1
            if status == "not_checked":
                not_checked_keys.append(key)

        tot = sum(counts.values())
        killed = counts["killed"]
        timeout = counts["timeout"]
        nochk = counts["not_checked"]
        surv = counts["survived"]
        checked = killed + timeout + surv
        score = (100.0 * (killed + timeout) / checked) if checked else 0.0
        print(f"{mod_label:<30s} {tot:6d} {killed:7d} {timeout:5d} {nochk:6d} {surv:6d} {score:6.1f}%")

    tot_all = sum(totals.values())
    checked_all = totals["killed"] + totals["timeout"] + totals["survived"]
    score_all = (100.0 * (totals["killed"] + totals["timeout"]) / checked_all) if checked_all else 0.0
    print("-" * 73)
    print(
        f"{'TOTAL':<30s} {tot_all:6d} {totals['killed']:7d} {totals['timeout']:5d} "
        f"{totals['not_checked']:6d} {totals['survived']:6d} {score_all:6.1f}%"
    )
    return by_fn, not_checked_keys


def _print_top_functions(by_fn: dict[str, Counter[str]], top_n: int) -> None:
    ranked = sorted(
        ((c["survived"], c["killed"] + c["timeout"], fn) for fn, c in by_fn.items() if c["survived"] > 0),
        reverse=True,
    )
    if not ranked or top_n <= 0:
        return
    print(f"\nTop {min(top_n, len(ranked))} functions by surviving mutants:")
    for surv, killed, fn in ranked[:top_n]:
        tot = surv + killed
        pct = (100.0 * killed / tot) if tot else 0.0
        print(f"  surv={surv:3d} / {tot:3d} ({pct:5.1f}%)  {fn}")


def _print_diffs(
    entries: list[tuple[str, Path, dict[str, Any]]],
    pattern: str,
    limit: int,
) -> None:
    shown = 0
    print(f"\nSurviving mutant diffs matching {pattern!r} (max {limit}):")
    for _mod_label, py_path, data in entries:
        surv_keys = [k for k, code in data.get("exit_code_by_key", {}).items() if code == 0 and pattern in k]
        if not surv_keys:
            continue
        fns = _load_mutated_functions(py_path)
        for key in surv_keys:
            diff_str = _extract_oneline_diff(fns, key)
            print(f"  {key}: {diff_str[:160]}")
            shown += 1
            if shown >= limit:
                return
    if shown == 0:
        print("  (none)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fast summary and diff viewer for mutmut 3.x results.")
    parser.add_argument("--mutants-dir", type=Path, default=DEFAULT_MUTANTS_DIR, help="Path to mutants/ directory.")
    parser.add_argument("--module", type=str, default=None, help="Filter modules by substring.")
    parser.add_argument("--top", type=int, default=15, help="Number of top surviving functions to display.")
    parser.add_argument("--diffs", type=str, default=None, help="Show 1-line diffs for survivors matching substring.")
    parser.add_argument("--diff-limit", type=int, default=40, help="Maximum diffs to print with --diffs.")
    parser.add_argument("--show-not-checked", action="store_true", help="List functions with not_checked mutants.")
    args = parser.parse_args(argv)

    if not args.mutants_dir.exists():
        print(f"[mutate_summary] Directory not found: {args.mutants_dir}. Run `just mutate` first.", file=sys.stderr)
        return 1

    entries = _load_meta_entries(args.mutants_dir, args.module)
    if not entries:
        print(f"[mutate_summary] No *.py.meta files found in {args.mutants_dir}.", file=sys.stderr)
        return 1

    by_fn, not_checked_keys = _print_summary_table(entries)
    _print_top_functions(by_fn, args.top)

    if args.show_not_checked and not_checked_keys:
        nc_counts = Counter(k.rsplit("__mutmut_", 1)[0] for k in not_checked_keys)
        print(f"\nNot-checked mutants ({len(not_checked_keys)}):")
        for fn, cnt in nc_counts.most_common():
            print(f"  {cnt:3d}  {fn}")

    if args.diffs:
        _print_diffs(entries, args.diffs, args.diff_limit)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
