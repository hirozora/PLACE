# Model, baselines and evaluation

## PLACE

Code: `src/models/place.py` (`Place`), `src/models/likelihood.py`; trained by `src/train_place.py` with
`configs/place.json`.

**Tokens**
- **Scene token**: a linear map of the half, the match time, the length of the current run of on-ball records of one
  team and whether the reference team is unique.
- **Candidate tokens**: one per candidate slot. A named player carries:
  - the embedding of the position group;
  - an attention read of the player's own last 32 on-ball records, each with its action class, zone, half and the
    logarithm of its time to the query, queried by the group.

  Every candidate adds embeddings of its team (reference team or other) and of whether it performed a record at the
  query time. The other slot of each team is a learned token.
- **Record tokens**: one per window record, the sum of embeddings of its subtype, team, zone, confirmed pass direction
  and rank, and of linear maps of its within-zone position and the logarithm of its time to the query.

**Encoder**
- Two layers of width 64 with 4 heads; each layer is pre-normalized self-attention, then a feed-forward layer of width
  128 with GELU.
- The candidate tokens attend only to each other, and the scene token and the record tokens only to each other; the
  two parts meet in the decoder.
- Candidate tokens carry no slot order, so reordering candidates reorders their probabilities.

**Decoder**
- **Waiting time**: a non-negative rate for each of the 8 time bins from the scene output (piecewise-constant hazard),
  integrated up to the end of the 45 minutes of the half.
- **Cells**: given bin k, one softmax over the 24 × 9 (candidate, zone) cells. The score of a cell reads:
  - the candidate output;
  - the mean output of the records at the query time;
  - the scene output;
  - embeddings of the zone and the bin.
- **Action**: an 18-class softmax in every cell, from the same inputs.
- **Forecast**: the joint distribution P(k) · P(i, z | k) · P(a | k, i, z), conditioned on a record occurring before the
  end of the half. The remaining mass is the probability that none occurs.

**Training**
- One negative log-likelihood:
  - the waiting-time density of the observed wait, or the survival to the end of the half;
  - plus the cell and the action of a unique target;
  - the zone is summed out when unknown.
- Optimization: AdamW with learning rate 0.001 and weight decay 0.0001, for 120 epochs; the learning rate is multiplied
  by 0.3 after epochs 96 and 108.
- Data per epoch: 128 queries per training match, in batches of 256.
- The gradient norm is clipped at 5, and the final epoch is kept.
- Seeds: 20260715, 20260716 and 20260717, with deterministic algorithms.
- Before training, an audit (`audit.json`) checks that:
  - the probabilities sum to one and empty slots get no mass;
  - the output follows any reordering of the candidates;
  - the loss equals the likelihood of each type of observation;
  - the forecast ends at the end of the half.

**Ablations** (`configs/ablations/`; each removes one part of PLACE)

| Module | Variant | Removed |
|---|---|---|
| candidate information | `place_group_only` | the read of the candidate's in-match records; the candidate tokens keep the position group, team and anchor membership |
| match process | `place_anchor_only` | the window records before the query time |
| joint decoding | `place_no_actor_action_coupling` | the candidate in the action head |
| | `place_no_time_coupling` | the bin embedding in the cell and action context |
| | `place_uncoupled_decoder` | both couplings |

Every parameter is created in all settings, so a variant starts from the initial values of PLACE with the same seed and
sees the same training batches.

**Training scopes** (`configs/training/`): a scope lists game ranges of one or more leagues. The games of a league keep
their numbers plus an offset (England 0, France 1000, Germany 2000, Italy 3000, Spain 4000), every game reads the bank of
its own league, and every training match contributes 128 queries per epoch.

## Actor baselines

Code: `src/baselines/actors.py`, `src/fit_actor_baseline.py`, `configs/actor_baselines.json`. Every baseline gives one
softmax over the valid candidate slots of a query. The features are computed at the query time by
`src/build_actor_features.py`.

**Features**
- **Position group**: the group by team relation (reference team or other).
- **Recency**: the rank of the candidate's latest window record (1–6, 7 without one).
- **Distances** to the ball (the start of the records at the query time, in metres on 105 × 68 m):
  - from the candidate's long-term mean location;
  - from the in-match mean, shrunk to the long-term mean with weight 5;
  - from the latest location.
- **Transitions** from the players of the records at the query time to the candidate:
  - in-match counts and shares;
  - long-term log-rates, shrunk to the group-to-group rates with weight 20;
  - group-to-group log-rates.
- **Zone shares** of the candidate's on-ball records while on the pitch, shrunk to the group with weight 50.
- **Window record of the candidate**: the latest one's subtype and zone, its log age and the number of records.
- **Context**: the subtype and zone of the records at the query time, the half, the match time, the current run and
  whether the reference team is unique.

**Models**

| Model | Features | Fit |
|---|---|---|
| `role_prior` | position group | conditional logit, maximum likelihood with L2 0.0001 |
| `recency` | recency | same |
| `logit_distance` | group, recency, long-term distance | same; distances enter in 30 m units with hinge terms at 10, 25 and 40 m and a missing indicator |
| `logit_transition` | group, recency, whether the candidate performed a record at the query time, transitions | same |
| `logit_features` | all features | same |
| `feature_gbdt` | all features | LightGBM 4.6.0 with a per-query softmax objective: learning rate 0.05, 31 leaves, at least 100 rows per leaf |
| `feature_gbdt_given_action` | all features and the target's action class | as `feature_gbdt`; the forecast holds the candidate distribution of each of the 18 classes |

**Number of trees and temperature** (each seed and each training range)
- A booster is grown on the first 80% of the training matches in kickoff order.
- For the five-league comparison, the checkpoints are 50, 100, 200, 400, 800, 1,600, 3,200 and 6,400 trees.
  A temperature in [0.25, 4] is fitted on the remaining matches at each checkpoint.
- The action-conditioned booster uses a masked log-softmax to evaluate holdout NLL. LightGBM's
  `max_delta_step` is 200 during selection and refitting. At learning rate 0.05 each tree contributes at most
  10 in absolute logit units. The ordinary GBDT scores use three 6,400-tree fits with LightGBM's default
  leaf updates. Their fitted leaves satisfy the same bound. See the [boosting settings](../configs/actor_baselines.json).
- The fewest trees within 1e-12 of the lowest holdout NLL are kept, and the booster is refit on all training matches.

In the pooled five-league development experiment, LightGBM fits the conditional trees on CPU. The GPU export
uses nvForest in double precision to evaluate the saved trees for all 18 possible actions. The native and GPU
exports use the same temperature, candidate mask and NumPy softmax. Both store float32 probabilities. Each GPU
export checks 64 queries spread over the league segment against native LightGBM for every action and candidate.
Their zero entries must agree and their positive probabilities must agree within one float32 unit in the last place.
The native CPU exporter is selected with `--native-conditional`. Sealed forecasts use native LightGBM.

## Event models

Code: `src/models/{seq2event,nmstpp,lem,event_heads}.py`, `src/train_event_baseline.py`,
`configs/event_baselines.json`, `configs/baseline_encoders/england.json`. The three models are re-implemented from
their papers and public code and read their native inputs (`src/blocks/native.py`), built from the visible window of
every query: event tokens of both teams with team boundaries (Seq2Event, NMSTPP), and the match state and the three most
recent records (LEM). Each outputs a distribution over the 18 classes.

| Form | Training |
|---|---|
| original | fixed recipe: AdamW 0.001, weight decay 0.0001, 120 epochs, final epoch, temperature 1 |
| tuned | four recipes (Adam with learning rate 0.01 and class weights; AdamW with 0.0003, 0.001 and 0.0027 and weight decay 0.0001), 120 epochs each on the earlier training games; on the last 20% of the training games in kickoff order (England internal training: games 176–198), the checkpoint with the highest Top-1 accuracy among those whose action NLL lies within one match-clustered standard error of the lowest, and a temperature from 2^(k/32), k = −32…32; the recipe is refit on all training games |
| player-informed | the tuned form with a candidate head: every candidate-zone cell has a score from the encoder state, the candidate's position group, team, profile and own window records, and an action distribution that adds a cell term to the encoder's action logits; the action forecast sums over the cells; loss 0.75 × action NLL + 0.25 × the candidate–zone–action NLL |

- **LEM pretraining**: LEM starts from field-wise pretraining on games 0–69 of every league of the training scope,
  with the number of epochs chosen on games 70–87 and the weights refit on games 0–87.
- The comparator is the native form with the lowest three-seed action NLL on England games 199–265 after pooled internal training. [Scores of all nine forms](../results/five_leagues/baselines/selection.csv) select player-informed LEM. Its selected recipe, epochs and temperature are used for the pooled development refit.

## Player–action forecast

**Comparisons** with PLACE, on the same queries:
- **independent**: the strongest actor baseline (feature GBDT) times the strongest event model (player-informed LEM);
- **own_marginals**: the product of PLACE's actor and action marginals;
- **two_stage**: the strongest event model's action distribution times the action-conditioned feature GBDT's
  candidate distribution of every action (event-then-actor pipeline).

**Endpoints**
- the NLL of the true (actor, action) pair;
- the NLL of the true actor given the true action, over the targets that are shots, crosses or through balls.

For either endpoint, the point estimates in the [full league tables](../results/five_leagues/README.md) also give the loss decomposition. The marginal contribution is the NLL of the independent product minus that of the product of PLACE marginals. Subtract this contribution from the two-stage-minus-PLACE NLL to obtain the coupling contribution.

## Evaluation

Code: `src/evaluation/`, `src/report.py`, `configs/reports/`.

| Metric | Queries |
|---|---|
| action NLL, Top-1, macro-F1 over the 18 classes | every query with a unique target |
| actor NLL; team NLL; actor NLL within the team; actor Top-1 | unique targets whose actor is a named candidate and whose zone is known |
| actor–zone–action NLL | same |
| player–action pair NLL | same |
| actor NLL given a shot, cross or through ball | same, with one of these actions |
| waiting-time NLL | every query |
| `full`: negative log-likelihood of the next on-ball record (waiting time, and the cell and action of a unique target in the bin of the observed wait) | every query |
| skill | 1 − actor NLL / actor NLL of the role prior |

The actor NLL is the team NLL plus the actor NLL within the team. Goal kicks and goalkeeper actions carry placeholder
start locations, so their zone is unknown; they enter the marginal action metrics and the time and full event likelihoods. Individual IOE includes named actors with unknown zones.

**Statistics**
- Each query's log loss is averaged over the three seeds.
- An improvement is the loss of the comparator minus the loss of the model.
- Intervals are 95% percentile intervals from 10,000 paired resamples of whole matches (generator seed 20260715),
  weighted by queries; 100,000 resamples on the sealed games. Within a family of k comparisons the intervals are
  Bonferroni-adjusted (level 1 − 0.05/k). mde80 is the difference detectable with 80% power at the interval's level.

**Descriptive metrics** (`descriptive` in `summary.json`; each seed scored separately, then averaged):
- Top-1 accuracy;
- macro-F1 over the player identities (actor), the player–action combinations or the 18 classes;
- nDCG@3 and @5 with one relevant answer (tied scores share their discount).

## League stage

The [forecast protocol](PROTOCOL.md#forecast-comparisons) defines the comparisons. The [development](../configs/reports/leagues_development.json) and [sealed](../configs/reports/leagues_sealed.json) report settings specify the seeds and resample counts.

- **Training.** One two-layer PLACE is fitted to the 832 games of `configs/training/pooled_development.json`. Feature GBDT, the action-conditioned GBDT, the role prior and player-informed LEM are fitted to the same pooled scope. The development and sealed splits of each league use its bank at the development cut.
- **Families** (per league): the technical family (actor NLL against feature GBDT, action NLL against the strongest
  event model) and the player–action family (pair and given against independent, own_marginals and two_stage); every
  lower end above zero with Bonferroni intervals within the family.

## Involvement over expected (IOE)

[Implementation](../src/evaluation/ioe.py) · [Report settings](../configs/reports/ioe.json) · [Validity checks](PROTOCOL.md#individual-involvement)

- **Cross-fitting**: Premier League games 88–322 in five folds (game g in fold (g − 88) mod 5); PLACE and the
  reference model (`place_group_only`, PLACE without the in-match read) are trained on
  four folds with three seeds and score the fifth.
- **Scoring unit.** Each query with one target performed by a named on-pitch candidate contributes once, including
  targets whose zone is unknown. For each model, average the three seeds' player–action probabilities. Sum over
  actions for each named candidate and normalize these sums over the named candidates of both teams.
- **IOE.** Subtract a player's summed reference probabilities from their observed involvement count and report the
  difference per 90 minutes. Split it by the candidate's relation to the anchor at the query time (same player,
  teammate, opponent or unidentified anchor team). Draw the actors for the null distribution from the same named
  candidate probabilities used to compute the expectation.
- **Action classes.** For shots, crosses and through balls, actual count minus expected count equals participation
  plus location plus decision. Compute expected counts using each named candidate's involvement probability and the
  action probability given that candidate. When the target zone is unknown, sum over zones. Its contribution to
  location is zero.
- **Checks**: calibration, signal (dispersion against actors drawn from the reference model), split-half stability and
  the correlation of PLACE's uplift with IOE.
- For a position-group ratio, the match-bootstrap interval is undefined if a resampled set of matches contains
  zero expected involvement for that group.

## Transfer to native event encoders

The encoder-transfer experiment keeps the native history representation of Seq2Event, NMSTPP or LEM. A linear map of that representation supplies the scene and anchor contexts to the full PLACE decoder. The candidate representation and its two attention layers are shared architecturally with PLACE. Candidate information includes position group, team, membership in the anchor and the player's in-match records. The model is trained end to end with the same marked likelihood and final-epoch schedule. Each native encoder preserves its original visible event inputs. LEM retains its three-record input and its field-wise pretraining on the early matches. This experiment estimates the gain of this combination in the five development sets.

## Directed teammate interactions

A single named source gives each of its other on-pitch teammates one opportunity. Compute the contextual residual per 100 opportunities. Fit sender by receiver-position by relative-flank margins and receiver totals with contextual expectation as offset. The residual of this fit is the interaction. Keep a separate unassigned-source bucket to reconcile ambiguous anchors with the teammate component of player IOE.

The [connection protocol](PROTOCOL.md#teammate-connections) specifies shrinkage, eligibility, chronological windows and inference. The development analysis uses held-out matches in time-interleaved folds. The prospective England analysis freezes nominations and fits its reference entirely before the 57 confirmation matches. The estimand is the recurrence of interaction excess per 100 source opportunities.

## Measures used for each experiment

NLL scores the probability assigned to the observed outcome, in nats per query. Top-1 counts how often the most probable outcome is correct. Macro-F1 gives each scored class or player equal weight. The development tables give NLL gains as comparator minus model. Changes in Top-1 and macro-F1 are model minus comparator, in percentage points. Full-precision CSVs store absolute accuracies and F1 as fractions.

| Study | Main measure and population | Additional measures |
|---|---|---|
| Player information | Descriptive action NLL difference on all unique targets | Action Top-1 and macro-F1 over 18 classes |
| Encoder transfer | Six action NLL comparisons within each league, on all unique targets | Action Top-1 and macro-F1. Actor, action and actor–zone–action NLL against full PLACE are descriptive. |
| Next actor and next action | Two NLL comparisons within league. Actor requires a named player and a known zone. Action requires a unique target. | Top-1 for each endpoint. Macro-F1 over observed player identities or the 18 action classes. |
| Joint and two-stage forecasts | Pair NLL on named, known-zone targets. Conditional actor NLL on the shots, crosses and through balls in this set. Six comparisons within league. | Top-1 for each endpoint. Per-action NLL and Top-1 on development matches are descriptive. Pair macro-F1 and ranking scores appear in the full tables. |
| Individual IOE | Observed/expected by position, ECE, dispersion against the simulated null, split-half correlation and correlation with individual uplift | Minutes, exposure, position-group R², action decomposition and external references |
| Teammate connections | Cross-period persistence and the equal-club later interaction excess per 100 opportunities on the frozen lists | Confidence intervals, permutation p-values, numbers nominated, exposed and identifiable, contributing clubs |

| Appendix | Measures |
|---|---|
| [Module ablations](../results/ablations/README.md) | Full event NLL on every internal query, paired match intervals, and actor, team, within-team, action, joint and waiting-time losses |
| [Complete baseline comparison](../results/five_leagues/baselines/README.md) | NLL, Top-1, macro-F1 and nDCG@3 and @5 for the six actor baselines and nine native event predictors |
| [Full forecast tables](../results/five_leagues/README.md) | Absolute NLL, paired gains and intervals, query and match counts, calibration temperatures, tree counts and descriptive ranking scores |
| [Conditional actor by action](../results/player_action/by_action/README.md) | NLL, Top-1 and sample sizes for shots, crosses and through balls separately, per league |
| [Sources of involvement](../results/ioe/sources/README.md) | Observed and expected counts by source, split-half correlations, action decomposition, between-player variance explained by position and external rating correlations |
| [Connection controls](../results/ioe_edges/controls/README.md) | Later contextual excess per 100 opportunities, correlations, paired differences, network deviance explained and shortlist coverage |
| [Arsenal winter window](../results/ioe_edges/arsenal/README.md) | Observed and expected counts, rate per 100 opportunities and shared minutes in each direction, by period |
