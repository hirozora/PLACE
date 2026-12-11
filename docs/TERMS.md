# Terms and repository names

| Term | Repository name |
|---|---|
| PLACE (our model) | `place` (`src/models/place.py`, `configs/place.json`) |
| PLACE without the in-match read (position group only), with the anchor window only, without the actor–action coupling, without the time coupling, without both couplings (ablations) | `place_group_only`, `place_anchor_only`, `place_no_actor_action_coupling`, `place_no_time_coupling`, `place_uncoupled_decoder` (`configs/ablations/`) |
| an event form trained on the pooled internal scope | `<form>_pooled` |
| training scope (game ranges of one or more leagues) | `configs/training/<scope>.json`: `england_internal`, `england_development`, `pooled_internal`, `pooled_development`, `<league>_development` |
| reference model of IOE (PLACE without the in-match read) | `place_group_only` |
| involvement over expected; its parts by the relation to the anchor | IOE; `same`, `teammate`, `opponent`, `unidentified` |
| role prior, recency | `role_prior`, `recency` |
| role–recency–distance logit | `logit_distance` |
| transition logit | `logit_transition` |
| feature logit | `logit_features` |
| feature GBDT | `feature_gbdt` |
| action-conditioned feature GBDT | `feature_gbdt_given_action` |
| Seq2Event, NMSTPP, LEM in the original, tuned and player-informed forms | `<model>`, `<model>_tuned`, `<model>_player` with `<model>` = `seq2event`, `nmstpp`, `lem` |
| the strongest event model (lowest internal action NLL of the nine forms) | `lem_player` |
| independent product (feature GBDT × player-informed LEM) | `independent` |
| product of our marginals | `own_marginals` |
| event-then-actor pipeline | `two_stage` |
| player–action forecast | `player_action_forecast` |
| internal matches (England games 199–265), development and sealed matches of a league | splits `internal`, `development`, `sealed` |

## Metrics (`summary.json`)

| Term | Key |
|---|---|
| actor NLL; team NLL; actor NLL within the team | `actor`; `team`; `within` |
| actor–zone–action NLL | `joint` |
| action NLL | `action` |
| waiting-time NLL | `clock` |
| negative log-likelihood of the next on-ball record | `full` |
| player–action pair NLL; actor NLL given a shot, cross or through ball | `pair`; `given` |
| actor Top-1, action Top-1, action macro-F1 | `actor_top1`, `action_top1`, `macro_f1` |
| skill relative to the role prior | `actor_skill` |
| IOE queries with a unique target performed by a named candidate, including those with an unknown target zone | `comparable_queries` in `results/ioe/summary.json` |
| Scored IOE queries with an unknown target zone | `unknown_zone_queries` |
| Observed involvement, expected involvement and their difference for each player | `inv`, `xinv`, `ioe` in `results/ioe/players.csv` |

## Directed teammate connections

| Quantity | File and column |
|---|---|
| Directed edge within a club | `team, h, j` in `results/ioe_edges/match_edges.parquet`. Player h performed the current action, and teammate j was on the pitch. |
| Opportunities, observed next actions by j, expected count, working variance | `n, actual, expected, variance` |
| Total and interaction excess per 100 opportunities | `early_rate_total, early_rate_interaction` and the corresponding `late_` columns in `period_edges.parquet` |
| Incoming and source-by-destination-position margins fitted to the contextual reference | `early_margin, late_margin` (expected counts) |
| Early shrunken estimates and practical ranking per 90 shared minutes | `early_eb_total, early_eb_interaction, early_eb_per90` |

The [registration](../configs/registrations/2026-12-10_ioe_edges.json) specifies the study populations and tests.

## Published comparison tables

| Quantity | CSV field |
|---|---|
| Comparator and experimental model NLL on the same queries | `comparator_nll`, `model_nll` |
| Comparator NLL minus model NLL, with family-adjusted endpoints where specified | `gain`, `lower`, `upper` |
| Accuracy of the most probable prediction, stored as a fraction | `comparator_top1`, `model_top1` |
| Macro-F1 over the action classes or observed players, stored as a fraction | `comparator_macro_f1`, `model_macro_f1` |
| Model minus comparator in percentage points in the native-encoder tables | `top1_gain_pp`, `macro_f1_gain_pp` |
| Development actor scores conditional on a single observed action class | `conditional_actor_nll`, `actor_top1` in `results/player_action/by_action/scores.csv` |
