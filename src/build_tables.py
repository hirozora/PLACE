"""Tables of a league from the raw Wyscout files: matches, records, substitutions, on-pitch intervals and the
position summary of every player in every match. Writes to --out: matches, events, substitutions, onpitch and
player_match (parquet)."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from eventdata.rosters import onpitch_intervals
from eventdata.schema import PERIOD_ORDER, load, player_match_roles
from training.io import write_parquet

# Sub-events whose start is not a real location (goal kick, goalkeeper events, whistle).
PLACEHOLDER_SUBEVENTS = {34, 40, 51, 90, 91}


def clock_of(period, sec):
    return np.where(period == 0, np.minimum(sec, 2700.0), 2700.0 + sec)


def event_table(by_match):
    """Records of every match in time order (ties keep the file order), with start locations where valid."""
    rows = []
    for m in sorted(by_match):
        for s, e in enumerate(sorted(by_match[m], key=lambda e: (PERIOD_ORDER[e["matchPeriod"]], e["eventSec"]))):
            sub = -1 if e["subEventId"] == "" else int(e["subEventId"])
            valid = bool(e["positions"]) and sub not in PLACEHOLDER_SUBEVENTS
            rows.append({"match_id": m, "seq": s, "event_id": e["id"], "period": PERIOD_ORDER[e["matchPeriod"]],
                         "sec": float(e["eventSec"]), "team_id": e["teamId"], "player_id": e["playerId"],
                         "event_name": e["eventName"], "sub_event_name": e["subEventName"],
                         "x": float(e["positions"][0]["x"]) if valid else 0.0,
                         "y": float(e["positions"][0]["y"]) if valid else 0.0, "xy_valid": valid})
    events = pd.DataFrame(rows)
    events["clock"] = clock_of(events["period"].to_numpy(), events["sec"].to_numpy())
    return events


def substitution_table(matches):
    """Substitutions in the order of the raw match file."""
    rows = []
    for mid, match in matches.items():
        for team, d in match["teamsData"].items():
            subs = d["formation"]["substitutions"]
            for s in [] if subs == "null" else subs:
                rows.append({"match_id": mid, "team_id": int(team), "player_in": s["playerIn"],
                             "player_out": s["playerOut"], "minute": float(s["minute"])})
    subs = pd.DataFrame(rows, columns=["match_id", "team_id", "player_in", "player_out", "minute"])
    if subs[subs.player_in != 0].duplicated(["match_id", "player_in"]).any() or subs.duplicated(["match_id", "player_out"]).any():
        raise ValueError("a player enters or leaves more than once in a match")
    return subs


def main(a):
    cfg = json.loads(a.data.read_text())
    raw = a.raw
    manifest = load(a.manifest)
    kickoff = {r["match_id"]: r["kickoff"] for r in manifest}
    order = sorted(kickoff, key=lambda m: kickoff[m])
    matches = {x["wyId"]: x for x in load(raw / cfg["matches"]) if x["wyId"] in kickoff}
    if set(matches) != set(kickoff):
        raise ValueError("manifest matches missing from the raw matches")
    roles = {p["wyId"]: p["role"]["code2"] for p in load(raw / "entities/players.json")}
    fix = {p["event_id"]: (p["x"], p["y"]) for p in cfg["position_overrides"]}
    by_match = defaultdict(list)
    for e in load(raw / cfg["events"]):
        if e["matchId"] in kickoff:
            if e["id"] in fix:
                e["positions"][0] = {"x": fix[e["id"]][0], "y": fix[e["id"]][1]}
            by_match[e["matchId"]].append(e)
    if set(by_match) != set(kickoff):
        raise ValueError("matches without events")
    cards = set()
    for item in cfg["card_overrides"]:
        found = [e for e in by_match[item["match_id"]] if e["id"] == item["event_id"]]
        if len(found) != 1 or found[0]["playerId"] != item["player_id"]:
            raise ValueError(f"card override does not identify one event: {item['event_id']}")
        cards.add(item["event_id"])

    onpitch, player_match, home = [], [], {}
    for mid in order:
        match = matches[mid]
        home[mid] = next(int(t) for t, v in match["teamsData"].items() if v["side"] == "home")
        events = sorted(by_match[mid], key=lambda e: (PERIOD_ORDER[e["matchPeriod"]], e["eventSec"]))
        stats = player_match_roles(events, roles, cfg["fine_role_min_events"])
        intervals = onpitch_intervals(match, roles, events, cards)
        for r in intervals:
            s = stats.get(r["player_id"])
            r["fine_role"] = s["fine_role"] if s else ("GK" if r["role"] == "GK" else "unassigned")
        onpitch.extend(intervals)
        player_match.extend({"match_id": mid, "player_id": pid, "role": roles[pid], **s} for pid, s in stats.items())

    table = pd.DataFrame({"match_id": order, "kickoff": [kickoff[m] for m in order]})
    table["date"] = (table["kickoff"] // 86400).astype(np.int64)
    table["home_team_id"] = table.match_id.map(home)
    out = a.out
    write_parquet(out / "matches.parquet", table, index=False)
    write_parquet(out / "events.parquet", event_table(by_match), index=False)
    write_parquet(out / "substitutions.parquet", substitution_table(matches), index=False)
    write_parquet(out / "onpitch.parquet", pd.DataFrame(onpitch), index=False)
    write_parquet(out / "player_match.parquet", pd.DataFrame(player_match), index=False)
    print("Tables of", len(order), "matches", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "manifest", "raw", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    main(p.parse_args())
