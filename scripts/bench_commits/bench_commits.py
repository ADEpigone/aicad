#!/usr/bin/env python3
"""Compare the compilation time of aicad across commits on a few graph-colouring and
nurse-scheduling instances.

For each commit: check it out in a temporary git worktree, drop `compile_bench.rs` into its
`examples/`, build it in release mode, then compile every (instance, width, passes) of the grid
once. Prints a table of compilation times (commits as columns), one of peak memory, and one of
diagram sizes, so a change of speed can be told apart from a change of what is compiled.

One run per point: this shows a trend, not a measurement. Compare commits on the same machine,
back to back, with nothing heavy running.

Example (from the root of the aicad repository):

    python scripts/bench_commits/bench_commits.py 385c3a1 7c3a7b6 b570f82 ee2da2b 5c87ef5 ec2d10a 52a5a84
    python scripts/bench_commits/bench_commits.py 385c3a1 HEAD --case gcol100-10.gcol:1,10,100 --passes 1 --timeout 300

Default grid: gcol100-10.gcol at widths 1, 10, 100, gcol200-10.gcol at widths 1, 10, and, if
1.nsp and 7.gen are at the root, the nurse-scheduling instance 1.nsp with the case file 7.gen at
widths 10, 100, all with 1 and 2 passes. The number of colours of a graph is read from the file
name (`gcol100-10` -> 10) unless --colours is given; a nurse-scheduling instance names its case
file after an `@`, as in `--case 1.nsp@7.gen:10,100`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH_SOURCE = HERE / "compile_bench.rs"
EXE = ".exe" if os.name == "nt" else ""


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> str:
    result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"command failed ({result.returncode}): {' '.join(cmd)}")
    return result.stdout


def parse_case(text: str) -> tuple[Path, list[int]]:
    path, _, widths = text.rpartition(":")
    if not path or not widths:
        raise argparse.ArgumentTypeError(f"expected <instance>:<w1,w2,...>, got {text!r}")
    return Path(path), [int(w) for w in widths.split(",")]


def split_case(instance: Path) -> tuple[Path, Path | None]:
    """`1.nsp@7.gen` -> (1.nsp, 7.gen); a graph has no case file."""
    name, at, case = str(instance).partition("@")
    return Path(name), (Path(case) if at else None)


def parameter_of(instance: Path, override: int | None) -> str:
    """The second argument of compile_bench: the case file of a nurse-scheduling instance, or
    the number of colours of a graph."""
    path, case = split_case(instance)
    if path.suffix == ".nsp":
        if case is None:
            raise SystemExit(f"{path.name}: name its case file, as in {path.name}@7.gen")
        return str(case.resolve())
    if override is not None:
        return str(override)
    match = re.search(r"-(\d+)$", path.stem)
    if not match:
        raise SystemExit(f"cannot read the number of colours from {path.name}: use --colours")
    return str(match.group(1))


def build(repo: Path, commit: str, work: Path, target_dir: Path) -> tuple[str, Path]:
    """Builds compile_bench at `commit`; returns (short hash and subject, path of the binary)."""
    label = run(["git", "log", "-1", "--format=%h %s", commit], cwd=repo).strip()
    short = label.split()[0]
    tree = work / f"tree-{short}"
    run(["git", "worktree", "add", "--detach", "--force", str(tree), commit], cwd=repo)
    try:
        (tree / "examples").mkdir(exist_ok=True)
        shutil.copy(BENCH_SOURCE, tree / "examples" / "compile_bench.rs")
        env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
        print(f"building {label}", file=sys.stderr, flush=True)
        run(["cargo", "build", "--release", "--no-default-features", "--example", "compile_bench"],
            cwd=tree, env=env)
        # The target directory is shared by all commits (the dependencies are built once), so the
        # binary is copied out before the next commit overwrites it.
        binary = work / f"compile_bench-{short}{EXE}"
        shutil.copy(target_dir / "release" / "examples" / f"compile_bench{EXE}", binary)
    finally:
        run(["git", "worktree", "remove", "--force", str(tree)], cwd=repo)
    return label, binary


def measure(binary: Path, instance: Path, parameter: str, width: int, passes: int,
            timeout: float) -> dict:
    cmd = [str(binary), str(instance), parameter, str(width), str(passes)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        if lines:
            return {"status": f"crash: {lines[-1][:60]}"}
        # Killed without a word: on Linux a negative code is the signal (9 is what the
        # out-of-memory killer sends); on Windows an exhausted allocation aborts the process.
        return {"status": f"killed ({result.returncode}), out of memory?"}
    return {"status": "ok", **json.loads(result.stdout.strip().splitlines()[-1])}


def table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(header), sep] + [line(r) for r in rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("commits", nargs="+", help="commits to compare, oldest first")
    parser.add_argument("--repo", type=Path, default=Path.cwd(),
                        help="the aicad repository (default: current directory)")
    parser.add_argument("--case", type=parse_case, action="append",
                        help="<instance>:<widths>, or <instance.nsp>@<case.gen>:<widths>, "
                             "repeatable (default: see above)")
    parser.add_argument("--passes", default="1,2", help="refinement passes, comma-separated")
    parser.add_argument("--colours", type=int, help="number of colours (default: from the name)")
    parser.add_argument("--timeout", type=float, default=600, help="seconds per run")
    parser.add_argument("--json", type=Path, help="also write every raw result to this file")
    args = parser.parse_args()

    repo = args.repo.resolve()
    cases = args.case or [(repo / "gcol100-10.gcol", [1, 10, 100]),
                          (repo / "gcol200-10.gcol", [1, 10])]
    if not args.case and (repo / "1.nsp").is_file() and (repo / "7.gen").is_file():
        cases.append((Path(f"{repo / '1.nsp'}@{repo / '7.gen'}"), [10, 100]))
    passes = [int(p) for p in args.passes.split(",")]
    for instance, _ in cases:
        for path in split_case(instance):
            if path is not None and not path.is_file():
                raise SystemExit(f"no such file: {path}")

    work = Path(tempfile.mkdtemp(prefix="aicad-bench-"))
    target_dir = work / "target"
    labels, results = [], {}
    try:
        binaries = []
        for commit in args.commits:
            label, binary = build(repo, commit, work, target_dir)
            labels.append(label)
            binaries.append(binary)
        # Points outer, commits inner: the commits of one point run back to back, so a change of
        # machine load hits a point rather than a commit.
        for instance, widths in cases:
            parameter = parameter_of(instance, args.colours)
            path, _ = split_case(instance)
            for width in widths:
                for p in passes:
                    point = (path.name, width, p)
                    for label, binary in zip(labels, binaries):
                        r = measure(binary, path.resolve(), parameter, width, p, args.timeout)
                        results[(point, label)] = r
                        shown = f"{r['total_s']:.3f}s" if r["status"] == "ok" else r["status"]
                        print(f"  {path.name} W={width} passes={p} {label.split()[0]}: "
                              f"{shown}", file=sys.stderr, flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        run(["git", "worktree", "prune"], cwd=repo)

    points = sorted({point for point, _ in results}, key=lambda p: (p[0], p[1], p[2]))
    shorts = [label.split()[0] for label in labels]
    base = labels[0]

    def cell_time(point, label):
        r = results[(point, label)]
        if r["status"] != "ok":
            return r["status"]
        text = f"{r['total_s']:.3f}"
        b = results[(point, base)]
        if label != base and b["status"] == "ok" and b["total_s"] > 0:
            text += f" ({r['total_s'] / b['total_s']:.2f}x)"
        return text

    def cell_memory(point, label):
        r = results[(point, label)]
        if r["status"] != "ok":
            return r["status"]
        return "?" if r.get("peak_mb") is None else f"{r['peak_mb']:.0f}"

    def cell_size(point, label):
        r = results[(point, label)]
        if r["status"] != "ok":
            return r["status"]
        return "unsat" if r["unsat"] else f"{r['nodes']} / 2^{r['log2_solutions']}"

    print("\nCommits:")
    for label in labels:
        print(f"  {label}")
    print(f"\nCompilation time in seconds (one run; ratio against {shorts[0]}):\n")
    print(table(["instance", "W", "passes"] + shorts,
                [[p[0], str(p[1]), str(p[2])] + [cell_time(p, l) for l in labels]
                 for p in points]))
    print("\nPeak memory in MB (resident set of the whole run):\n")
    print(table(["instance", "W", "passes"] + shorts,
                [[p[0], str(p[1]), str(p[2])] + [cell_memory(p, l) for l in labels]
                 for p in points]))
    print("\nDiagram: nodes / solutions encoded (a difference means the commits compile "
          "different diagrams):\n")
    print(table(["instance", "W", "passes"] + shorts,
                [[p[0], str(p[1]), str(p[2])] + [cell_size(p, l) for l in labels]
                 for p in points]))
    for p in points:
        sizes = {(r["nodes"], r["log2_solutions"], r["solutions_mod_1e9"])
                 for l in labels if (r := results[(p, l)])["status"] == "ok"}
        if len(sizes) > 1:
            print(f"note: the diagrams differ between commits at {p[0]} W={p[1]} passes={p[2]}")
    if args.json:
        args.json.write_text(json.dumps(
            [{"instance": p[0], "width": p[1], "passes": p[2], "commit": l, **results[(p, l)]}
             for p in points for l in labels], indent=1))


if __name__ == "__main__":
    main()
