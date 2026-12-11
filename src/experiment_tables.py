"""Compile the action and player comparison tables from the saved league summaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paper_league_table import LEAGUES, table
from training.io import write_csv, write_text

ENCODERS = ("seq2event", "nmstpp", "lem")
DISPLAY = {"seq2event": "Seq2Event", "nmstpp": "NMSTPP", "lem": "LEM", "place": "PLACE",
           "feature_gbdt": "Feature GBDT", "lem_player": "Player-informed LEM",
           "independent": "Independent product", "own_marginals": "Product of PLACE marginals",
           "two_stage": "Two-stage model"}
LABELS = {"actor": "Actor", "action": "Action", "pair": "Actor and action", "given": "Actor given action"}
TITLES = {"player_information": "Player information in existing event models",
          "encoder_place": "Joint prediction with existing event encoders",
          "next_actor_action": "Next actor and next action",
          "player_action": "Joint and two-stage player–action forecasts"}


def native_rows(results):
    inventory, transfer = [], []
    for league in LEAGUES:
        scopes = (results / "five_leagues/baselines/development", results / "encoder_place/development")
        base, enc = [json.loads((root / league / "summary.json").read_text()) for root in scopes]
        for s in (base, enc):
            assert (s["league"], s["split"], s["scope"]) == (league, "development", "pooled")
        assert base["games"] == enc["games"] and base["denominators"] == enc["denominators"]
        count = base["denominators"]
        contrasts = {(q["comparator"], q["model"]): q for q in enc["comparisons"]}
        for family in ENCODERS:
            for native, model, summary, out in [
                (family + "_tuned", family + "_player", base, inventory),
                (family, family + "_place", enc, transfer),
                (family + "_tuned", family + "_place", enc, transfer),
            ]:
                old, new = (summary["models"][name] for name in (native, model))
                row = dict(league=league, encoder=family, comparator=native, model=model,
                           matches=count["games"], queries=count["unique_targets"],
                           comparator_nll=old["action"], model_nll=new["action"],
                           gain=old["action"] - new["action"])
                if model == family + "_place":
                    q = contrasts[native, model]
                    assert (q["metric"], q["family"], q["queries"]) == ("action", 6, row["queries"])
                    np.testing.assert_allclose(row["gain"], q["point"], rtol=0, atol=1e-10)
                    row.update(gain=q["point"], lower=q["ci"][0], upper=q["ci"][1])
                for output, key in [("top1", "action_top1"), ("macro_f1", "macro_f1")]:
                    row.update({f"comparator_{output}": old[key], f"model_{output}": new[key],
                                f"{output}_gain_pp": 100 * (new[key] - old[key])})
                out.append(row)
    return pd.DataFrame(inventory), pd.DataFrame(transfer)


def forecast_rows(results, split):
    root = results / "five_leagues" / split
    comparisons, _ = table(root, split)
    technical, joint = [], []
    for league in LEAGUES:
        s = json.loads((root / league / "summary.json").read_text())
        for r in comparisons[comparisons.league == league].itertuples():
            item = dict(league=league, endpoint=r.endpoint, comparator=r.comparator, model="place",
                        matches=r.matches, queries=r.queries, family=r.family_size, comparator_nll=r.comparator_nll,
                        model_nll=r.place_nll, gain=r.gain, lower=r.lower, upper=r.upper)
            metrics = s["descriptive"][r.endpoint]
            for name, key in [(r.comparator, "comparator"), ("place", "model")]:
                d = metrics[name]
                assert d["queries"] == r.queries
                np.testing.assert_allclose(d["nll"], item[key + "_nll"], rtol=0, atol=1e-6)
                item[key + "_top1"] = d["top1"]
                if r.endpoint in ("actor", "action"):
                    item[key + "_macro_f1"] = d["macro_f1"]
            dest = technical if r.endpoint in ("actor", "action") else joint
            dest.append(item)
    return pd.DataFrame(technical), pd.DataFrame(joint)


def write_scores(results, study, split, frame):
    out = results / study / split
    write_csv(out / "scores.csv", frame, index=False)
    native = study in ("player_information", "encoder_place")
    adjusted = study != "player_information"
    macro = study != "player_action"
    config = ("Training uses 832 matches across five leagues and three seeds. "
              "Each league is scored separately. NLL is in nats per query. "
              "The gain is the comparator NLL minus the model NLL. "
              "Each pair of percentages lists the comparator followed by the model.")
    if adjusted:
        reps = "10,000" if split == "development" else "100,000"
        size = 2 if study == "next_actor_action" else 6
        config += f" Intervals use {reps} paired whole-match resamples with Bonferroni correction over {size} comparisons per league."
    else:
        config += " The comparisons are descriptive."
    lines = [f"# {TITLES[study]} on the {split} matches", "", "## Configuration", "", config, "",
             "## Results", "", "[Full-precision scores and sample sizes](scores.csv).", ""]
    columns = ["League", "Comparison" if native else "Endpoint", "Comparator" if not native else "Encoder",
               "Queries", "Comparator NLL", "Model NLL", "NLL gain [95% interval]" if adjusted else "NLL gain",
               "Top-1 (%)"] + (["Macro-F1 (%)"] if macro else [])
    lines += ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in frame.itertuples():
        if native:
            form = "tuned" if r.comparator.endswith("_tuned") else "original"
            label = "player-informed" if study == "player_information" else "joint predictor"
            left = [r.league, f"{form} → {label}", DISPLAY[r.encoder]]
        else:
            left = [r.league, LABELS[r.endpoint], DISPLAY[r.comparator]]
        gain = f"{r.gain:+.4f}" + (f" [{r.lower:+.4f}, {r.upper:+.4f}]" if adjusted else "")
        cells = left + [f"{r.queries:,}", f"{r.comparator_nll:.4f}", f"{r.model_nll:.4f}", gain,
                        f"{100*r.comparator_top1:.2f} / {100*r.model_top1:.2f}"]
        if macro:
            cells.append(f"{100*r.comparator_macro_f1:.2f} / {100*r.model_macro_f1:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    n = len(frame)
    conclusion = (f"The adjusted lower limit for the NLL gain exceeded zero in {int((frame.lower > 0).sum())} of {n} comparisons."
                  if adjusted else f"Player-informed models reduced action NLL in {int((frame.gain > 0).sum())} of {n} comparisons.")
    lines += ["", "## Conclusions", "", conclusion, ""]
    write_text(out / "RESULTS.md", "\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["native", "forecast"])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--split", choices=["development", "sealed"], required=True)
    args = parser.parse_args()
    if args.study == "native":
        if args.split != "development":
            parser.error("The player-information and encoder-transfer studies use development matches.")
        rows = native_rows(args.results)
        studies = ("player_information", "encoder_place")
    else:
        rows = forecast_rows(args.results, args.split)
        studies = ("next_actor_action", "player_action")
    for study, data in zip(studies, rows, strict=True):
        write_scores(args.results, study, args.split, data)
