"""Metrics and paired comparisons of the models of a report configuration (configs/reports/*.json), computed from
the saved forecasts in runs/<split>/. Writes RESULTS.md and summary.json to --out."""

import argparse
import json
from pathlib import Path

import numpy as np

from baselines.actors import grid_choice, max_abs_leaf_output
from eventdata.schema import ACTIONS
from evaluation.metrics import Evaluation, identity_measures, ndcg
from evaluation.player_action import decomposition, two_stage
from evaluation.returns import return_slots
from training.io import write_csv, write_json, write_text

LINEAR = {"role_prior", "recency", "logit_distance", "logit_transition", "logit_features"}
METRICS = ["full", "actor", "team", "within", "action", "joint", "clock", "pair", "given", "return_binary",
           "actual_return", "actor_top1", "action_top1", "macro_f1", "actor_skill"]


class Report:
    def __init__(self, cfg, league, runs, blocks):
        self.cfg, self.runs, self.blocks = cfg, runs / cfg["split"], blocks
        self.seeds = cfg["seeds"]
        self.start, self.end = league["games"][cfg["split"]]
        self.ev = Evaluation(self.path(cfg["place"], self.seeds[0]), self.start, self.end)
        self.summary = dict(title=cfg["title"], split=cfg["split"], games=[self.start, self.end - 1], seeds=self.seeds,
                            resamples=cfg["resamples"])
        self.descriptive = {}

    def path(self, name, seed):
        folder = self.runs / name if name in LINEAR else self.runs / name / str(seed)
        return folder / ("forecast.npy" if name.endswith("_given_action") else "forecast.npz")

    def denominators(self):
        ev, m = self.ev, self.ev.meta
        other = ev.unique & np.isin(m["slot"], [11, 23])
        high = {ACTIONS[a]: int((ev.high & (m["action"] == a)).sum()) for a in (7, 2, 3)}
        self.summary["denominators"] = dict(
            games=int(len(np.unique(ev.game))), queries=int(len(ev.game)), unique_targets=int(ev.unique.sum()),
            tied=int((~ev.unique & m["observed"]).sum()), censored=int((~m["observed"]).sum()), other_slot=int(other.sum()),
            named_unknown_zone=int((ev.unique & ~other & (m["zone"] < 0)).sum()), named_known_zone=int(ev.named.sum()),
            shot_cross_through_ball=int(ev.high.sum()), shot_cross_through_ball_games=int(len(np.unique(ev.game[ev.high]))),
            by_action=high)

    # Descriptive metrics: every seed scored separately, then averaged.
    def roster(self):
        if not hasattr(self, "_roster"):
            parts = []
            for g in range(self.start, self.end):
                with np.load(self.blocks / "queries" / f"{g:03}.npz") as f:
                    parts.append(f["roster"])
            self._roster = np.concatenate(parts)[self.ev.unique]
        return self._roster

    def describe(self, endpoint, name, seed, p):
        ev = self.ev
        roster = self.roster()
        s, y = (ev.meta[k][ev.unique] for k in ("slot", "action"))
        idx = np.arange(len(y))
        mask = ev.named[ev.unique]
        high = ev.high[ev.unique]
        pid = roster[idx, s].astype("int64")
        if endpoint == "action":
            row = dict(**identity_measures(y, p.argmax(1), p[idx, y], np.arange(len(ACTIONS))), **dict(zip(("ndcg3", "ndcg5"), ndcg(p, y))))
        elif endpoint == "actor":
            row = dict(**identity_measures(pid[mask], roster[idx, p.argmax(1)][mask], p[idx, s][mask], np.unique(pid[mask])),
                       **dict(zip(("ndcg3", "ndcg5"), ndcg(p[mask], s[mask]))))
        elif endpoint == "pair":
            pred = p.reshape(len(y), -1).argmax(1)
            true = pid * len(ACTIONS) + y
            guess = roster[idx, pred // len(ACTIONS)].astype("int64") * len(ACTIONS) + pred % len(ACTIONS)
            row = dict(**identity_measures(true[mask], guess[mask], p[idx, s, y][mask], np.unique(true[mask])),
                       **dict(zip(("ndcg3", "ndcg5"), ndcg(p.reshape(len(y), -1)[mask], (s.astype(np.int64) * len(ACTIONS) + y)[mask]))))
        else:
            c = p[idx, :, y][high]
            ix = np.arange(len(c))
            row = dict(**identity_measures(pid[high], roster[high][ix, c.argmax(1)], c[ix, s[high]] / c.sum(1), np.unique(pid[high])),
                       **dict(zip(("ndcg3", "ndcg5"), ndcg(c, s[high]))))
        self.descriptive.setdefault(endpoint, {}).setdefault(name, []).append(row)

    def finish_descriptive(self):
        out = {}
        for endpoint, models in self.descriptive.items():
            out[endpoint] = {}
            for name, rows in models.items():
                assert len(rows) == len(self.seeds)
                out[endpoint][name] = {k: (rows[0][k] if k in ("queries", "classes") else float(np.mean([r[k] for r in rows])))
                                       for k in rows[0]}
        self.summary["descriptive"] = out

    def place(self, name, seed, with_pairs=False, full=False):
        p = self.ev.place(name, seed, self.path(name, seed), with_pairs, full)
        return p[self.ev.unique]

    def comparisons(self, items, family=1):
        out = []
        for comp, model, metrics in items:
            for metric, q in self.ev.compare(comp, model, metrics, self.cfg["resamples"], family).items():
                out.append(dict(comparator=comp, model=model, metric=metric, family=family, **q))
        self.summary.setdefault("comparisons", []).extend(out)
        return out

    def means(self):
        avg, per_seed = self.ev.means()
        self.summary["models"] = {n: {k: float(v) for k, v in r.items() if k in METRICS and np.isfinite(v)} for n, r in avg.iterrows()}
        self.summary["by_seed"] = {f"{r['model']}/{int(r['seed'])}": {k: float(v) for k, v in r.items() if k in METRICS and np.isfinite(v)}
                                   for r in per_seed.to_dict("records")}
        return avg

    def trees(self, names, boosting=None):
        """Report selection on the eligible grid and check it against the saved fit."""
        out = {}
        for name in names:
            out[name] = {}
            for seed in self.seeds:
                fit = json.loads((self.runs / name / str(seed) / "fit.json").read_text())
                curve = json.loads((self.runs / name / str(seed) / "holdout_curve.json").read_text())
                if fit["grid"] != curve:
                    raise ValueError(f"Selection curve disagrees with fit for {name}/{seed}")
                checked = {}
                if boosting is not None:
                    grid, bound = boosting["trees"], boosting["max_abs_leaf_contribution"]
                    if name == "feature_gbdt_given_action":
                        if ([v[1] for v in curve] != grid
                                or fit["max_delta_step"] != bound / boosting["learning_rate"]
                                or fit["max_abs_leaf_contribution"] != bound):
                            raise ValueError(f"Conditional booster does not match the registered settings at {seed}")
                    curve = [v for v in curve if v[1] in grid]
                    if [v[1] for v in curve] != grid:
                        raise ValueError(f"Incomplete registered tree grid for {name}/{seed}")
                    peak = max_abs_leaf_output(self.runs / name / str(seed) / "model.txt")
                    if peak > bound + 1e-12:
                        raise ValueError(f"Leaf contribution {peak} exceeds {bound} for {name}/{seed}")
                    checked = dict(max_abs_leaf_contribution=bound, observed_max_abs_leaf=peak)
                if tuple(grid_choice(curve, 1e-12)) != (fit["train_holdout_nll"], fit["trees"], fit["temperature"]):
                    raise ValueError(f"Saved tree count, temperature or loss disagrees with selection for {name}/{seed}")
                out[name][str(seed)] = dict(trees=fit["trees"], temperature=fit["temperature"],
                                            holdout_nll=fit["train_holdout_nll"], largest_checkpoint=curve[-1][1],
                                            training_games=[fit["train_start"], fit["train_stop"] - 1],
                                            holdout_games=[fit["chronological_start"], fit["train_stop"] - 1],
                                            curve=[dict(trees=n, holdout_nll=v, temperature=t) for v, n, t in curve], **checked)
        self.summary["trees"] = out

    def event_fits(self, names, source):
        out = {}
        for name in names:
            out[name] = {}
            for seed in self.seeds:
                s = json.loads((source / name / str(seed) / "selection.json").read_text())
                out[name][str(seed)] = dict(recipe=s["recipe"], epochs=s["epoch"], temperature=s["temperature"])
        self.summary["event_fits"] = out


def baseline_comparison(r, cfg):
    ev = r.ev
    r.denominators()
    for seed in r.seeds:
        p = r.place(cfg["place"], seed)
        r.describe("action", cfg["place"], seed, p.sum(1))
        r.describe("actor", cfg["place"], seed, p.sum(2))
        for name in cfg["actor_models"]:
            pi = ev.actor_baseline(name, seed, r.path(name, seed))
            r.describe("actor", name, seed, pi[ev.unique])
        for name in cfg["event_models"]:
            e = ev.event_model(name, seed, r.path(name, seed))
            r.describe("action", name, seed, e)
    avg = r.means()
    if "selection" in cfg:
        sel = cfg["selection"]
        actor = avg.loc[sel["actor_candidates"], "actor"].idxmin()
        event = avg.loc[sel["event_candidates"], "action"].idxmin()
        if (actor, event) != (cfg["actor_comparator"], cfg["event_comparator"]):
            raise ValueError(f"Selection {actor}, {event} differs from the configured comparators")
        r.summary["selection"] = dict(strongest_actor_baseline=actor, strongest_event_model=event,
                                      actor_candidates=sel["actor_candidates"], event_candidates=sel["event_candidates"])
    r.comparisons([(cfg["actor_comparator"], cfg["place"], ["actor", "team", "within"]),
                   (cfg["event_comparator"], cfg["place"], ["action"])])
    r.trees(cfg["boosted"])
    if "event_fits" in cfg:
        r.event_fits(cfg["event_fits"], r.runs.parent / "internal")
    r.finish_descriptive()


def model_checks(r, cfg):
    ev = r.ev
    ev.set_returns(return_slots(ev.game, ev.meta, r.blocks))
    for seed in r.seeds:
        r.place(cfg["place"], seed, full=cfg["full"])
        for name in cfg["variants"]:
            r.place(name, seed, full=cfg["full"])
        ev.actor_baseline(cfg["actor_baseline"], seed, r.path(cfg["actor_baseline"], seed))
    r.means()
    rule = cfg["retention"]
    decisions = {}
    for name in cfg["variants"]:
        gains = r.comparisons([(cfg["place"], name, cfg["metrics"])])
        q = {g["metric"]: g for g in gains}
        decisions[name] = bool(q["joint"]["point"] >= rule["min_gain"] and q["joint"]["ci"][0] > rule["lower_gt"]
                               and q["action"]["ci"][0] > rule["action_lower_gt"])
    r.summary["retained"] = decisions
    r.summary["return_opportunities"] = dict(opportunities=int(ev.masks["return_binary"].sum()),
                                             returns=int(ev.masks["actual_return"].sum()))
    returns = [(cfg["place"], v, ["return_binary", "actual_return"]) for v in cfg["return_variants"]]
    returns += [(cfg["actor_baseline"], m, ["return_binary", "actual_return"]) for m in [cfg["place"], *cfg["return_variants"]]]
    r.comparisons(returns)


def ablations(r, cfg):
    """Every variant switches off one module of PLACE; the gain of a module is the loss of the variant minus the
    loss of PLACE, and a module shows a gain when the lower end of its interval on the main metric is above zero."""
    r.denominators()
    for seed in r.seeds:
        for name in [cfg["place"], *cfg["variants"]]:
            p = r.place(name, seed, with_pairs=True, full=True)
            r.describe("actor", name, seed, p.sum(2))
            r.describe("action", name, seed, p.sum(1))
    r.means()
    gains = {}
    for name in cfg["variants"]:
        q = {g["metric"]: g for g in r.comparisons([(name, cfg["place"], cfg["metrics"])])}
        gains[name] = bool(q[cfg["main_metric"]]["ci"][0] > 0)
    r.summary["module_gain"] = dict(main_metric=cfg["main_metric"], gains=gains)
    r.finish_descriptive()


def event_selection(r, cfg):
    """Strongest event model among the candidates: the lowest seed-mean action NLL on the evaluation games."""
    ev = r.ev
    for seed in r.seeds:
        for name in cfg["candidates"]:
            e = ev.event_model(name, seed, r.path(name, seed))
            r.describe("action", name, seed, e)
    avg = r.means()
    r.summary["event_selection"] = dict(strongest_event_model=str(avg.loc[cfg["candidates"], "action"].idxmin()),
                                        candidates=cfg["candidates"])
    r.event_fits(cfg["fitted"], r.runs)
    r.finish_descriptive()


class LeagueReport(Report):
    """Forecasts of the models trained for the league stage (runs/leagues/<scope>/<model>/<seed>/<league>_<split>/)
    on the development or sealed games of one league."""

    def __init__(self, cfg, league, runs, blocks, place, event):
        self.cfg, self.runs, self.blocks = cfg, runs, blocks
        self.seeds = cfg["seeds"]
        self.league = league["name"]
        self.start, self.end = league["games"][cfg["split"]]
        self.ev = Evaluation(self.path(place, self.seeds[0]), self.start, self.end)
        self.summary = dict(title=f"{cfg['title']}: {self.league}", split=cfg["split"], league=self.league,
                            games=[self.start, self.end - 1], seeds=self.seeds, resamples=cfg["resamples"],
                            scope=runs.name, place=place, event=event)
        self.descriptive = {}

    def path(self, name, seed):
        folder = self.runs / name if name in LINEAR else self.runs / name / str(seed)
        folder = folder / f"{self.league}_{self.cfg['split']}"
        return folder / ("forecast.npy" if name.endswith("_given_action") else "forecast.npz")


def leagues(r, cfg):
    """Technical family (actor NLL against feature_gbdt, action NLL against the strongest event model) and
    player-action family (pair and given against the three products), each Bonferroni-adjusted."""
    ev = r.ev
    place, event = r.summary["place"], r.summary["event"]
    boosting = json.loads(Path(cfg["actor_baselines"]).read_text())["boosting"]
    r.trees(["feature_gbdt", "feature_gbdt_given_action"], boosting)
    r.denominators()
    for seed in r.seeds:
        current = ev.place(place, seed, r.path(place, seed), with_pairs=True)
        r.describe("actor", place, seed, current.sum(2)[ev.unique])
        r.describe("action", place, seed, current.sum(1)[ev.unique])
        actors = {}
        for name in ("feature_gbdt", "role_prior"):
            actors[name] = ev.actor_baseline(name, seed, r.path(name, seed))
            r.describe("actor", name, seed, actors[name][ev.unique])
        gbdt = actors["feature_gbdt"]
        e = ev.event_model(event, seed, r.path(event, seed))
        r.describe("action", event, seed, e)
        eventx = ev.expand(e)
        pipeline = two_stage(ev, r.path("feature_gbdt_given_action", seed).parent, e)
        tables = [("independent", gbdt[:, :, None] * eventx[:, None]),
                  ("own_marginals", current.sum(2)[:, :, None] * current.sum(1)[:, None]),
                  ("two_stage", ev.expand(pipeline))]
        for name, table in tables:
            ev.record(name, seed, ev.player_action(table))
        for name, table in [(place, current), *tables]:
            r.describe("pair", name, seed, table[ev.unique])
            r.describe("given", name, seed, table[ev.unique])
    r.means()
    fam = cfg["families"]
    technical = r.comparisons([("feature_gbdt", place, ["actor"]), (event, place, ["action"])],
                              family=fam["technical"])
    player_action = r.comparisons([(c, place, ["pair", "given"]) for c in ("independent", "own_marginals", "two_stage")],
                                  family=fam["player_action"])
    if len(technical) != fam["technical"] or len(player_action) != fam["player_action"]:
        raise ValueError("Family sizes differ from the configuration")
    r.summary["families"] = {name: dict(size=len(items), passed=[bool(c["ci"][0] > 0) for c in items])
                             for name, items in (("technical", technical), ("player_action", player_action))}
    r.summary["decomposition"] = decomposition(ev.game_losses(), place)
    fits = {s: json.loads((r.runs / event / str(s) / "fit.json").read_text()) for s in r.seeds}
    r.summary["event_fits"] = {event: {str(s): dict(recipe=f["recipe"], epochs=f["epoch"], temperature=f["temperature"])
                                       for s, f in fits.items()}}
    r.finish_descriptive()


def player_action_forecast(r, cfg):
    ev = r.ev
    r.denominators()
    model = cfg["place"]
    for seed in r.seeds:
        current = ev.place(model, seed, r.path(model, seed), with_pairs=True)
        h = ev.actor_baseline(cfg["actor"], seed, r.path(cfg["actor"], seed))
        e = ev.load_baseline(r.path(cfg["event"], seed), "logp")
        event = ev.expand(e)
        loss, extra = ev.action(event)
        ev.record(cfg["event"], seed, loss, extra)
        pipeline = two_stage(ev, r.runs / cfg["conditional"] / str(seed), e)
        tables = [(model, current), ("independent", h[:, :, None] * event[:, None]),
                  ("own_marginals", current.sum(2)[:, :, None] * current.sum(1)[:, None]),
                  ("two_stage", ev.expand(pipeline))]
        for name, table in tables[1:]:
            ev.record(name, seed, ev.player_action(table))
        for name, table in tables:
            r.describe("pair", name, seed, table[ev.unique])
            r.describe("given", name, seed, table[ev.unique])
        r.describe("actor", "two_stage", seed, pipeline.sum(2))
    r.means()
    r.comparisons([(c, model, ["pair", "given"]) for c in ("independent", "own_marginals", "two_stage")])
    r.summary["decomposition"] = decomposition(ev.game_losses(), model)
    r.finish_descriptive()


def fmt(q):
    return f"{q['point']:+.4f} [{q['ci'][0]:+.4f}, {q['ci'][1]:+.4f}]"


def results_markdown(s):
    lines = [f"# {s['title']}", "", "## Configuration", "",
             f"Games {s['games'][0]}–{s['games'][1]}. Seeds {', '.join(map(str, s['seeds']))}. "
             "NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. "
             f"Intervals use {s['resamples']:,} paired whole-match resamples."
             + (" Each family uses Bonferroni-adjusted 95% intervals." if "families" in s else ""), ""]
    if "scope" in s:
        lines += [f"The {s['scope']} training scope supplies PLACE, the feature GBDTs, the role prior "
                  f"and the event comparator `{s['event']}`.", ""]
    lines += ["## Results", ""]
    if "denominators" in s:
        lines += ["### Queries", "", "| Item | Count |", "|---|---:|"]
        lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in s["denominators"].items() if not isinstance(v, dict)]
        lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in s["denominators"].get("by_action", {}).items()] + [""]
    if "event_selection" in s:
        sel = s["event_selection"]
        lines += ["### Selection", "", f"Strongest event model (lowest action NLL among {', '.join(sel['candidates'])}): "
                  f"{sel['strongest_event_model']}.", ""]
    if "selection" in s:
        sel = s["selection"]
        lines += ["### Selection", "", f"Strongest actor baseline (lowest actor NLL among {', '.join(sel['actor_candidates'])}): "
                  f"{sel['strongest_actor_baseline']}. Strongest event model (lowest action NLL among the nine forms): "
                  f"{sel['strongest_event_model']}.", ""]
    cols = [c for c in METRICS if any(c in v for v in s["models"].values())]
    lines += ["### Models (seed means)", "", "| Model | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, v in s["models"].items():
        lines.append(f"| {name} | " + " | ".join(f"{v[c]:.4f}" if c in v else "—" for c in cols) + " |")
    if "comparisons" in s:
        lines += ["", "### Comparisons", "", "| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {c['comparator']} | {c['model']} | {c['metric']} | {c['family']} | {fmt(c)} | {c['mde80']:.4f} | {c['queries']} | {c['games']} |"
                  for c in s["comparisons"]]
    if "families" in s:
        lines += ["", "### Families", "", "| Family | Comparisons | Lower end above zero |", "|---|---:|---:|"]
        lines += [f"| {k} | {v['size']} | {sum(v['passed'])} of {v['size']} |" for k, v in s["families"].items()]
    if "retained" in s:
        lines += ["", "### Retention", "", "| Variant | Retained |", "|---|---|"]
        lines += [f"| {k} | {'yes' if v else 'no'} |" for k, v in s["retained"].items()]
    if "module_gain" in s:
        mg = s["module_gain"]
        lines += ["", f"### Module gains ({mg['main_metric']}: loss of the variant minus loss of PLACE)", "",
                  "| Variant | Lower end above zero |", "|---|---|"]
        lines += [f"| {k} | {'yes' if v else 'no'} |" for k, v in mg["gains"].items()]
    if "return_opportunities" in s:
        ro = s["return_opportunities"]
        lines += ["", f"Return opportunities: {ro['opportunities']}, of which {ro['returns']} return to A."]
    if "decomposition" in s:
        lines += ["", "### Decomposition of the difference to the event-then-actor pipeline", "",
                  "| Endpoint | Total difference | Marginal difference | Coupling gain of our model | Coupling gain of the pipeline | Coupling difference |",
                  "|---|---:|---:|---:|---:|---:|"]
        for endpoint, parts in s["decomposition"].items():
            lines.append(f"| {endpoint} | " + " | ".join(fmt(parts[k]) for k in ("total_difference", "marginal_difference",
                                                                              "joint_coupling", "two_stage_coupling",
                                                                              "coupling_difference")) + " |")
    if "trees" in s:
        lines += ["", "### Trees and temperatures of the boosted models", "", "| Model | Seed | Trees | Temperature | Holdout NLL | Largest checkpoint |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, seeds in s["trees"].items():
            lines += [f"| {name} | {seed} | {t['trees']} | {t['temperature']:.4f} | {t['holdout_nll']:.5f} | {t['largest_checkpoint']} |"
                      for seed, t in seeds.items()]
    if "event_fits" in s:
        lines += ["", "### Recipes of the tuned and player-informed event models", "", "| Model | Seed | Recipe | Epochs | Temperature |",
                  "|---|---:|---:|---:|---:|"]
        for name, seeds in s["event_fits"].items():
            lines += [f"| {name} | {seed} | {f['recipe']} | {f['epochs']} | {f['temperature']:.4f} |" for seed, f in seeds.items()]
    if "descriptive" in s:
        lines += ["", "### Descriptive metrics (each seed scored separately, then averaged)"]
        for endpoint, models in s["descriptive"].items():
            first = next(iter(models.values()))
            lines += ["", f"#### {endpoint} ({first['queries']} queries, {first['classes']} classes)", "",
                      "| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |", "|---|---:|---:|---:|---:|---:|"]
            lines += [f"| {n} | {v['nll']:.4f} | {100 * v['top1']:.2f}% | {100 * v['macro_f1']:.2f}% | {v['ndcg3']:.4f} | {v['ndcg5']:.4f} |"
                      for n, v in models.items()]
    lines += ["", "## Conclusions", ""]
    if "families" in s:
        for name, d in s["families"].items():
            label = {"technical": "next actor and next action", "player_action": "joint player–action prediction"}[name]
            lines.append(f"For {label}, {sum(d['passed'])} of {d['size']} adjusted intervals had positive lower limits.")
    elif "module_gain" in s:
        gains = s["module_gain"]["gains"]
        lines.append(f"The full event NLL difference had a positive lower limit for {sum(gains.values())} of {len(gains)} ablations.")
    return "\n".join(lines) + "\n"


KINDS = dict(baseline_comparison=baseline_comparison, model_checks=model_checks, ablations=ablations,
             player_action_forecast=player_action_forecast, leagues=leagues, event_selection=event_selection)

def write_ioe(cfg, a):
    from evaluation.ioe import analyse, results_markdown as ioe_markdown

    summary, players, teams, reliability = analyse(cfg, json.loads(a.league.read_text()), a.runs, a.blocks,
                                                   a.processed, a.raw)
    write_json(a.out / "summary.json", summary)
    write_text(a.out / "RESULTS.md", ioe_markdown(cfg, summary, players, teams))
    write_csv(a.out / "players.csv", players, index=False)
    write_csv(a.out / "teams.csv", teams)
    write_csv(a.out / "reliability.csv", reliability, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "league", "runs", "blocks", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--place", help="league stage: the PLACE model of the scope")
    p.add_argument("--event", help="league stage: the strongest event model")
    p.add_argument("--decomposition-out", type=Path, help="save the league coupling diagnostic separately")
    p.add_argument("--processed", type=Path, help="IOE: processed tables of the league")
    p.add_argument("--raw", type=Path, help="IOE: raw data folder")
    a = p.parse_args()
    cfg = json.loads(a.report.read_text())
    if cfg["kind"] == "ioe":
        if a.processed is None or a.raw is None:
            p.error("IOE needs --processed and --raw")
        write_ioe(cfg, a)
    else:
        if cfg["kind"] == "leagues":
            if a.place is None or a.event is None:
                p.error("the league stage needs --place and --event")
            report = LeagueReport(cfg, json.loads(a.league.read_text()), a.runs, a.blocks, a.place, a.event)
        else:
            report = Report(cfg, json.loads(a.league.read_text()), a.runs, a.blocks)
        KINDS[cfg["kind"]](report, cfg)
        if cfg["kind"] == "leagues" and a.decomposition_out is not None:
            write_json(a.decomposition_out, report.summary.pop("decomposition"))
        write_json(a.out / "summary.json", report.summary)
        write_text(a.out / "RESULTS.md", results_markdown(report.summary))
    print("Wrote", a.out, flush=True)
