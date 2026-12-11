"""Report the baseline inventory or transfer of joint player–action prediction to event encoders."""

import argparse
import json
from pathlib import Path

from report import LeagueReport, fmt
from training.io import write_json, write_text

ACTORS = ("role_prior", "recency", "logit_distance", "logit_transition", "logit_features", "feature_gbdt")
REPORT_NAMES = {
    "baseline_inventory": "Actor and action baselines",
    "encoder_transfer": "Joint player and action prediction with existing event encoders",
}


def make_report(r, stage, families):
    r.denominators()
    for seed in r.seeds:
        p = r.place("place", seed)
        if stage == "baseline_inventory":
            r.describe("actor", "place", seed, p.sum(2))
            r.describe("action", "place", seed, p.sum(1))
            for actor in ACTORS:
                pi = r.ev.actor_baseline(actor, seed, r.path(actor, seed))
                r.describe("actor", actor, seed, pi[r.ev.unique])
        for f in families:
            if stage == "encoder_transfer":
                r.place(f + "_place", seed)
            for n in [f, f + "_tuned", f + "_player"] if stage == "baseline_inventory" else [f, f + "_tuned"]:
                prob = r.ev.event_model(n, seed, r.path(n, seed))
                if stage == "baseline_inventory":
                    r.describe("action", n, seed, prob)
    r.means()
    s = r.summary
    if stage == "encoder_transfer":
        r.comparisons([(n, f + "_place", ["action"]) for f in families for n in (f, f + "_tuned")], family=6)
        s["descriptive_hybrid_minus_place"] = {
            f: {m: s["models"][f + "_place"][m] - s["models"]["place"][m] for m in ("actor", "action", "joint")}
            for f in families
        }
    s.update(study=REPORT_NAMES[stage], title=f"{REPORT_NAMES[stage]} · {r.league}")
    if stage == "baseline_inventory":
        r.finish_descriptive()
    return s, render_report(s, stage, families)


def render_report(s, stage, families):
    d = s["denominators"]
    lines = [f"# {s['title']}", "", "## Configuration", "",
             f"The pooled training scope contains 832 matches. The development games are {s['games'][0]}–{s['games'][1]}. "
             f"Action uses {d['unique_targets']:,} unique targets. Actor and joint scores use "
             f"{d['named_known_zone']:,} named targets with known zones. Scores are averaged over three seeds.", ""]
    if stage == "encoder_transfer":
        lines += [f"Action NLL gains use {s['resamples']:,} paired whole-match resamples and a Bonferroni family "
                  "of six comparisons. Full PLACE comparisons are descriptive.", "", "## Results", "",
                  "| Native predictor | Encoder with PLACE | Action NLL gain [95% interval] |", "|---|---|---:|"]
        for q in s["comparisons"]:
            lines.append(f"| {q['comparator']} | {q['model']} | {fmt(q)} |")
        lines += ["", "| Model | Actor NLL | Action NLL | Actor–zone–action NLL |", "|---|---:|---:|---:|"]
        for n in ["place", *[f + "_place" for f in families]]:
            lines.append("| " + n + " | " + " | ".join(f"{s['models'][n][m]:.4f}" for m in ("actor", "action", "joint")) + " |")
        lines += ["", "| Encoder minus full PLACE | Actor NLL | Action NLL | Joint NLL |", "|---|---:|---:|---:|"]
        for f, values in s["descriptive_hybrid_minus_place"].items():
            lines.append("| " + f + " | " + " | ".join(f"{values[m]:+.4f}" for m in ("actor", "action", "joint")) + " |")
        count = sum(q["ci"][0] > 0 for q in s["comparisons"])
        conclusion = f"The adjusted lower limit for the action NLL gain exceeded zero in {count} of six comparisons."
    else:
        lines += ["Top-1 and macro-F1 are percentages. Macro-F1 uses the observed player identities or the 18 action "
                  "classes. nDCG uses the rank of the observed outcome.", "", "## Results"]
        for endpoint, rows in s["descriptive"].items():
            lines += ["", f"### {endpoint.capitalize()}", "", "| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |",
                      "|---|---:|---:|---:|---:|---:|"]
            for n, v in rows.items():
                lines.append(f"| {n} | {v['nll']:.4f} | {100*v['top1']:.2f} | {100*v['macro_f1']:.2f} | "
                             f"{v['ndcg3']:.4f} | {v['ndcg5']:.4f} |")
        actor = min(ACTORS, key=lambda n: s["models"][n]["actor"])
        event = min((f + end for f in families for end in ("", "_tuned", "_player")), key=lambda n: s["models"][n]["action"])
        conclusion = f"Among the baselines, `{actor}` had the lowest actor NLL and `{event}` the lowest action NLL."
    return "\n".join([*lines, "", "## Conclusions", "", conclusion, ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=REPORT_NAMES)
    for key in ("registration", "report", "league", "runs", "blocks", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads(a.report.read_text())
    assert cfg["split"] == "development"
    reg = json.loads(a.registration.read_text())
    r = LeagueReport(cfg, json.loads(a.league.read_text()), a.runs, a.blocks, "place", "lem_player")
    s, md = make_report(r, a.stage, reg["families"])
    write_json(a.out / "summary.json", s)
    write_text(a.out / "RESULTS.md", md)
