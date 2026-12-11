"""Check the official sealed inputs and record the start of the single five-league scoring run."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

from eventdata.tables import VOCAB

LEAGUES = ("England", "France", "Germany", "Italy", "Spain")
SEEDS = (20260715, 20260716, 20260717)


def audit(league):
    config = json.loads(Path(f"configs/leagues/{league}_season.json").read_text())
    start, stop = config["games"]["sealed"]
    blocks = Path(f"data/blocks/{league}_sealed")
    summary = json.loads((blocks / "checks/audit.json").read_text())
    expected = {f"{game:03d}.npz" for game in range(start, stop)}
    for kind in ("queries", "native", "actor"):
        if {p.name for p in (blocks / kind).glob("*.npz") if p.stat().st_size > 0} != expected:
            raise ValueError(f"{league} incomplete {kind} inputs for games {start}–{stop - 1}")
    names = pq.read_table(blocks / "events.parquet", columns=["event_name", "sub_event_name"])
    for field in names.column_names:
        unknown = set(names[field].unique().to_pylist()) - set(VOCAB[field])
        if unknown:
            raise ValueError(f"{league} unregistered {field}: {unknown}")
    with (blocks / "checks/coverage.csv").open() as f:
        rows = list(csv.DictReader(f))
    halves = sorted((int(r["game"]), int(r["period"])) for r in rows)
    if halves != [(g, h) for g in range(start, stop) for h in (0, 1)] or summary["games"] != stop - start:
        raise ValueError(f"{league} sealed audit does not cover the registered matches")
    if summary["totals"]["exposures"] != 0 or any(int(r["exposures"]) != 0 for r in rows):
        raise ValueError(f"{league} exposed target partners in sealed inputs")
    # The official builder tests the prefix and the suffix in each half of each registered probe match.
    checks = 4 * len(set(config["prefix_suffix_games"]) & set(range(start, stop)))
    if not checks or summary["prefix_and_suffix_checks"] != checks:
        raise ValueError(f"{league} prefix/suffix checks: {summary['prefix_and_suffix_checks']} of {checks}")
    return dict(league=league, games=stop-start, first=start, last=stop-1, unregistered_types=0,
                paired_exposures=0, prefix_suffix_passed=checks)


def start_once(output, runs):
    marker = output / "SCORING_STARTED"
    if marker.exists() or (output.is_dir() and any(output.iterdir())):
        raise FileExistsError(f"Sealed scoring marker or results already exist in {output}")
    for league in LEAGUES:
        suffix = f"{league}_sealed"
        paths = [runs / "role_prior" / suffix]
        paths += [runs / model / str(seed) / suffix for seed in SEEDS
                  for model in ("place", "lem_player", "feature_gbdt", "feature_gbdt_given_action")]
        for path in paths:
            if path.exists():
                raise FileExistsError(f"Sealed forecast directory already exists: {path}")
    audits = [audit(league) for league in LEAGUES]
    output.mkdir(parents=True, exist_ok=True)
    record = dict(started=datetime.now().astimezone().isoformat(), report="configs/reports/leagues_sealed.json",
                  models="Pooled two-layer PLACE and the registered fitted baselines", seeds=SEEDS, inputs=audits)
    with marker.open("x") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(f"All five input audits passed. Created {marker} before forecasting.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit").add_argument("league", choices=LEAGUES)
    sub.add_parser("start")
    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit(args.league)), flush=True)
    else:
        start_once(Path("results/five_leagues/sealed"), Path("runs/leagues/pooled"))
