# Data and task

## Source and matches

**Raw data**: the public Wyscout event data of Pappalardo et al. (2019), described in `data/README.md`.

**Matches**: the 2017/18 seasons of the Premier League (England), Ligue 1 (France), Bundesliga (Germany), Serie A
(Italy) and La Liga (Spain).
- The matches of `configs/manifests/<league>.json` are numbered by kickoff as games 0, 1, …
- Development blocks cover matches up to each league's sealed split. Each league's season tables and sealed forecasting inputs are written to `data/processed/<league>_season/` and `data/blocks/<league>_sealed/`.
- The England teammate confirmation uses games 323–379 and a reference model fitted on games 88–322.

| Games | Use |
|---|---|
| 0–69 | LEM pretraining |
| 70–87 | choice of the LEM pretraining epochs |
| 88–198 | England: training games of the internal split |
| 199–265 | England internal evaluation and model comparisons |
| 88 to the development start | training games of the development split (league stage) |

| League | Games | Internal training (pooled comparison) | Development training | Development | Sealed |
|---|---:|---|---|---|---|
| England | 380 | 88–198 | 88–265 | 266–322 | 323–379 |
| France | 380 | 88–189 | 88–261 | 262–321 | 322–379 |
| Germany | 306 | 88–152 | 88–213 | 214–259 | 260–305 |
| Italy | 380 | 88–177 | 88–263 | 264–321 | 322–379 |
| Spain | 380 | 88–168 | 88–265 | 266–322 | 323–379 |

The internal training games of the other leagues are their games from game 88 that kick off before England game 199
(2017-12-28 20:00).

**Earlier matches only**: the position groups and long-term profiles of a game come from the matches before the latest
cut at or before it. The cuts are games 70, 88, the first game kicking off on or after England game 199 (England 199,
France 190, Germany 153, Italy 178, Spain 169) and the development start (`configs/leagues/<league>.json`).

## Tables

`src/build_tables.py` writes the tables of `data/processed/<league>/`:

| Table | Content |
|---|---|
| `matches.parquet` | match, kickoff, date, home team |
| `events.parquet` | every record with its time, team, player, event type and subtype, and start location; starts of goal kicks, goalkeeper events and whistles are not locations |
| `substitutions.parquet` | substitutions of every match |
| `onpitch.parquet` | on-pitch interval of every player; a sent-off player's interval ends at the card |
| `player_match.parquet` | mean location of every player's events in a match and its depth relative to the team's outfield players |

## Ball chain, queries and targets

Built by `src/build_blocks.py` (`src/blocks/`).

**On-ball records**: records of the types Pass, Others on the ball, Shot, Free Kick, Save attempt and Goalkeeper
leaving line, and the attacking record of a ground duel. The on-ball records of both teams form one chain per half.

**Action classes** (18)

| Class | Subtypes |
|---|---|
| simple pass forward, backward, lateral, stationary | Simple pass, Hand pass, by the displacement (u, v) in metres on a 105 × 68 m pitch with u towards the opponent's goal: stationary if u = v = 0, forward if u ≥ \|v\|, backward if −u ≥ \|v\|, lateral otherwise |
| long pass | High pass, Launch |
| cross, through ball, head pass | Cross, Smart pass, Head pass |
| carry, take-on | Acceleration, Ground attacking duel |
| shot, clearance, touch | Shot, Clearance, Touch |
| throw-in, corner, goal kick | Throw in, Corner, Goal kick |
| other free kick | Free Kick, Free kick cross, Free kick shot, Penalty |
| goalkeeper | Reflexes, Save attempt, Goalkeeper leaving line |

**Queries and targets**
- **Query**: every distinct time of an on-ball record in the first 45 minutes of a half. The records at that time are
  the anchor records.
- **Target**: the next on-ball record of the half, of either team.
  - When several records share the next time, the query supervises only the waiting time; that time is the next
    query.
  - A query with no on-ball record before 45:00 is censored.
- **Waiting-time bins**: 8 bins with bounds at 1.1, 1.5, 2.0, 2.4, 3.0, 3.8 and 5.6 seconds. The bounds are the
  eighths of the 134,108 waits between consecutive query times in England games 88–198, rounded to 0.1 s, and serve
  every league.
- **Candidates**: 24 slots.
  - The home team's players on the pitch in slots 0–10 and its other slot 11; the away team's in slots 12–22 and its
    other slot 23.
  - Named slots are filled in player identifier order.
  - A substitute replaces the outgoing player at the earlier of the minute after the substitution record and the
    substitute's first visible record. A sent-off player leaves at the time of the card.
  - An actor outside the named candidates is assigned to the other slot of the actor's team.
- **Reference team**: the team of the anchor records, or the home team when both teams have an anchor record.
  - Records of the other team are mirrored (x ↦ 100 − x, y ↦ 100 − y).
  - The zone is the cell of the 3 × 3 grid with boundaries at one and two thirds of each axis.

## Visibility

At a query, the inputs read only records up to the query time:
- **On-ball records** of both teams are visible when they occur.
- **Off-ball duels** (ground defending, air and loose-ball duels) are paired with the reciprocal nearest compatible duel
  of the other team: attacking with defending, air with air, loose ball with loose ball.
  - A pair whose records are at most ε apart is visible from max(t, u) + |t − u|; an unpaired duel is never visible.
  - ε = 1.975 s is the 0.99 quantile of the time between the two records of a pair in England games 0–198; it serves
    every league.
- **Other records** (fouls, offsides, balls out of play) are visible when they occur.
- **Window**: the last 32 records. A time group cut by the left edge is dropped, and records not yet visible are masked.
- **Pass directions**: the direction of a simple pass or hand pass is visible once a later pass, shot or touch of the
  same half has occurred. This holds in the window, in the candidates' own records and in every baseline's inputs.
- **Own history**: every candidate's last 32 on-ball records up to the query time, in both halves.

## Position groups and long-term profiles

**Position groups** (`src/blocks/banks.py`)
- From the matches before the cut, a player's mean location gives the depth relative to the mean of the team's outfield
  players and the lateral position. These are averaged with the number of events as weights.
- Four depth bands (bounds −10, −2 and 8) and five lateral bands (bounds 22, 42, 58 and 78) map to six outfield groups:
  centre backs, full backs, defensive midfielders, central midfielders, wide players and forwards.
- Goalkeepers follow the role code of the data. A player without earlier position summaries has no group.

**Long-term profiles**
- For each of the 9 zones, the distribution of the player's on-ball records over the 18 classes in the matches before
  the cut, shrunk towards the group's distribution with 50 pseudo-counts.
- The group's distribution is itself shrunk towards that of all players with 50 pseudo-counts.
- The profile check of PLACE and the player-informed event forms read the difference between the centred
  log-probabilities of the player and of the group.

## Native inputs and actor features

- `src/build_native.py` writes the native inputs of Seq2Event, NMSTPP and LEM from the visible window of every query.
- `src/build_actor_features.py` writes the candidate features of the actor baselines (`docs/MODEL.md`).

## Checks

Written to `data/blocks/<league>/checks/` by `src/build_blocks.py`; the build stops when a record type is outside the
vocabulary, when a pass direction is visible before its confirmation, or when the recomputed waiting-time bounds or ε
of England differ from `configs/task.json`. England, games 0–322:

| Check | Result |
|---|---|
| on-ball records; queries | 386,249; 385,804 |
| unique targets; tied next times; censored queries | 384,721; 437 (882 records); 646 |
| queries with anchor records of both teams | 5 |
| next record by the other team | 26.39% of the 384,716 unique targets with a unique reference team |
| target partners visible in the window | 0 |
| inputs at the middle query of each half equal those built from the records up to the query, and after reversing the later records | 16 of 16 checks (games 0, 88, 199, 266) |
| anchor simple and hand passes whose direction is visible | 0 of 204,542 |
| fouls, offsides and balls out of play between the query and a restart target that are visible at the query | 0 of 29,176 |
| waiting-time bounds and ε recomputed from the data | equal to `configs/task.json` |

The other leagues, all non-sealed games:

| Check | France | Germany | Italy | Spain |
|---|---:|---:|---:|---:|
| games | 322 | 260 | 322 | 323 |
| on-ball records | 387,187 | 316,643 | 399,669 | 384,619 |
| queries | 386,757 | 316,314 | 399,287 | 384,298 |
| unique targets | 385,689 | 315,468 | 398,265 | 383,335 |
| tied next times (records) | 424 (852) | 326 (653) | 378 (758) | 317 (635) |
| censored queries | 644 | 520 | 644 | 646 |
| queries with anchor records of both teams | 9 | 1 | 4 | 5 |
| next record by the other team | 25.43% | 26.52% | 24.73% | 25.65% |
| target partners visible in the window | 0 | 0 | 0 | 0 |
| prefix and suffix checks (games 0, 88, the cut aligned with England 199, the development start) | 16 of 16 | 16 of 16 | 16 of 16 | 16 of 16 |
| anchor simple and hand passes whose direction is visible | 0 of 206,411 | 0 of 165,721 | 0 of 216,587 | 0 of 200,726 |
| fouls, offsides and balls out of play between the query and a restart target that are visible at the query | 1 of 31,293 | 1 of 25,342 | 2 of 30,281 | 1 of 31,121 |

The visible interruptions before a restart are balls out of play recorded at the same time as the last on-ball record,
which the records at the query time include.

**Queries of the splits**

| Matches | Queries | Unique targets | Named actor and known zone |
|---|---:|---:|---:|
| internal (199–265) | 79,853 | 79,618 | 76,465 |
| development (266–322) | 68,248 | 68,088 | 65,436 |
