"""What decides between programs on a station: success up to 99%, then throughput.

    .venv-station/bin/python -m cap_harness.station.score SWEEP [SWEEP ...] [--seeds 51 52 ...]

prints one line for each sweep, the best first. A sweep is a folder with runs, such as the
``--output-root`` of ``run-batch``.

A station's task has many parts, so an episode has a success rate and a throughput, and not only
a verdict. The success rate is counted over the parts of all episodes together, in whole percent
rounded down. Below 99% the program with the higher one is better. If that is the same, or if both
reach 99%, the one with the higher throughput is. Damaged objects have failed already, so damage
has no rule of its own and is only reported. There is no score from which on a task is solved.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import json
import math
from pathlib import Path
import sys
from typing import Any

KEYS = ("successes", "tries", "throughput", "damaged")
ENOUGH = 99  # Percent. From here on only the throughput decides


def read_run(run_dir: Path) -> dict[str, float]:
    """What the station counted in one run; empty if the run left no result."""
    path = run_dir / "evaluation/station.json"
    try:
        result = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    # A station without parts to count says only yes or no.
    success = float(result.get("success") or 0.0)
    tries = result.get("tries", 1)
    return {
        "successes": float(result.get("successes", success * tries)),
        "tries": float(tries),
        "throughput": float(result.get("throughput") or 0.0),
        "damaged": float(result.get("damaged") or 0.0),
    }


def ended_early(run_dir: Path) -> bool:
    """Whether the episode ended before its time was over."""
    try:
        result = json.loads((run_dir / "evaluation/station.json").read_text())
        return result["ended_at"] < result["seconds"] - 0.1
    except (OSError, ValueError, KeyError):
        return False


def combine(rows: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Success over the parts of all episodes together; means per episode for the rest.

    An episode without a result, such as one that was killed, is a failure: nothing in it
    succeeded, out of as many tries as the other episodes have on average.
    """
    rows = list(rows)
    kept = [{key: float(row.get(key) or 0.0) for key in KEYS} for row in rows if "tries" in row]
    if kept:
        tries = sum(row["tries"] for row in kept) / len(kept)
        kept += [dict.fromkeys(KEYS, 0.0) | {"tries": tries}] * (len(rows) - len(kept))
    episodes = max(1, len(kept))
    return {
        "success_rate": round(
            sum(row["successes"] for row in kept) / max(1.0, sum(row["tries"] for row in kept)), 6
        ),
        "throughput": round(sum(row["throughput"] for row in kept) / episodes, 6),
        "damaged": round(sum(row["damaged"] for row in kept) / episodes, 6),
    }


def rank(score: Mapping[str, float]) -> list[float]:
    """The larger list is the better program."""
    percent = math.floor(100 * score["success_rate"] + 1e-6)  # 0.29 * 100 is a little below 29
    return [float(min(percent, ENOUGH)), score["throughput"]]


def describe(score: Mapping[str, float]) -> str:
    return (
        f"success {score['success_rate']:.1%}, {score['throughput']:.2f} per minute, "
        f"{score['damaged']:.1f} damaged"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sweeps", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", help="only these seeds of each sweep")
    args = parser.parse_args()
    sweeps = []
    for sweep in args.sweeps:
        outcomes = sorted(sweep.rglob("outcome.json"))
        started = {path.parents[1] for path in sweep.rglob("run.json")}  # <seed>/<run id>/run.json
        if args.seeds:
            outcomes = [path for path in outcomes if int(path.parents[1].name) in args.seeds]
            started = {folder for folder in started if int(folder.name) in args.seeds}
        if not outcomes:
            print(f"{sweep}: no finished runs", file=sys.stderr)
            continue
        missing = len(started - {path.parents[1] for path in outcomes})
        verdicts = [json.loads(path.read_text()) for path in outcomes]
        errors = sum(not verdict.get("program_ok") for verdict in verdicts)
        score = combine([read_run(path.parent) for path in outcomes] + [{}] * missing)
        early = sum(ended_early(path.parent) for path in outcomes)
        note = f"{len(outcomes)} episodes, {errors} program errors"
        if missing:
            note += (
                f", {missing} more without a result (killed or still running), counted as failed"
            )
        if early:
            note += (
                f", {early} ended before the time was over, so what they left undone is not counted"
            )
        sweeps.append((rank(score), f"{sweep}: {describe(score)}, {note}"))
    for _, line in sorted(sweeps, key=lambda item: item[0], reverse=True):
        print(line)
    return 0 if sweeps else 1


if __name__ == "__main__":
    raise SystemExit(main())
