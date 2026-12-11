"""Combine the five league reports on next-event and joint player–action forecasting."""

import argparse
import json
from pathlib import Path

import pandas as pd

from training.io import write_csv, write_text

LEAGUES = ("England", "France", "Germany", "Italy", "Spain")
NEXT_EVENT = "Next actor and next action"
JOINT = "Joint player and action prediction"
CONTRASTS = [
    (NEXT_EVENT, "actor", "feature_gbdt", 2),
    (NEXT_EVENT, "action", "lem_player", 2),
    *[
        (JOINT, endpoint, other, 6)
        for endpoint in ("pair", "given")
        for other in ("independent", "own_marginals", "two_stage")
    ],
]
ENDPOINTS = {"actor": "Next actor", "action": "Next action", "pair": "Actor and action together",
             "given": "Actor given a shot, cross or through ball"}
COMPARATORS = {"feature_gbdt": "Feature gradient-boosted trees", "lem_player": "Player-informed LEM",
               "independent": "Independent actor and action models", "own_marginals": "Product of PLACE marginals",
               "two_stage": "Action model followed by an action-conditioned actor model"}


def table(folder, split):
    rows = []
    for league in LEAGUES:
        s = json.loads((folder / league / "summary.json").read_text())
        expected = 10_000 if split == "development" else 100_000
        if (s["league"], s["split"], s["scope"], s["place"], s["event"], s["resamples"]) != (
            league,
            split,
            "pooled",
            "place",
            "lem_player",
            expected,
        ):
            raise ValueError(f"Wrong league, split, comparison model or inference scope in {league}")
        contrasts = {(k["metric"], k["comparator"]): k for k in s["comparisons"]}
        if len(s["comparisons"]) != len(CONTRASTS) or len(contrasts) != len(CONTRASTS):
            raise ValueError(f"Expected exactly eight comparisons in {league}")
        for study, metric, other, family in CONTRASTS:
            k = contrasts[metric, other]
            if k["model"] != "place" or k["family"] != family:
                raise ValueError(k)
            rows.append(
                dict(
                    study=study,
                    endpoint=metric,
                    comparator=other,
                    league=league,
                    family_size=family,
                    comparator_nll=s["models"][other][metric],
                    place_nll=s["models"]["place"][metric],
                    gain=k["point"],
                    lower=k["ci"][0],
                    upper=k["ci"][1],
                    queries=k["queries"],
                    matches=k["games"],
                )
            )
    frame = pd.DataFrame(rows)
    if frame.isna().any().any():
        raise ValueError("Completed league reports must supply all eight comparisons")
    return frame, render_table(frame, split)


def render_table(frame, split):
    """Format the supplied comparison scores and their family-adjusted intervals."""
    expected = 10_000 if split == "development" else 100_000
    lines = [
        f"# Next-event and joint player–action prediction on the five {split} splits",
        "",
        "## Configuration", "",
        f"The same two-layer PLACE was fitted on 832 matches. Each cell gives the comparator NLL minus PLACE NLL in nats and the family-adjusted interval from {expected:,} paired whole-match resamples.",
        "",
        "Each league has two comparisons for the next actor and next action and six for joint player–action prediction.", "",
        "## Results", "",
        "| Experiment | Endpoint | Comparator | " + " | ".join(LEAGUES) + " |",
        "|---|---|---|" + "---:|" * len(LEAGUES),
    ]
    for study, metric, other, _ in CONTRASTS:
        z = frame[(frame.endpoint == metric) & (frame.comparator == other)].set_index("league")
        values = [
            "" if pd.isna(z.at[k, "gain"]) else
            f"{z.at[k,'gain']:+.4f} [{z.at[k,'lower']:+.4f}, {z.at[k,'upper']:+.4f}]" for k in LEAGUES
        ]
        lines.append("| " + " | ".join([study, ENDPOINTS[metric], COMPARATORS[other], *values]) + " |")
    lines += [
        "",
        "[Absolute NLLs and sample sizes](forecast_comparisons.csv).", "", "## Conclusions", "",
    ]
    if frame.gain.notna().all():
        lines += [f"The adjusted lower limit exceeded zero for {int((frame.lower > 0).sum())} of {len(frame)} comparisons.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--split", choices=["development", "sealed"], required=True)
    args = p.parse_args()
    rows, md = table(args.folder, args.split)
    write_csv(args.folder / "forecast_comparisons.csv", rows, index=False)
    write_text(args.folder / "forecast_comparisons.md", md)
