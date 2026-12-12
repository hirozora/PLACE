# Experimental protocol

Match numbers start at zero in each league. Ranges below include both ends. The [split files](../configs/leagues/) use an exclusive upper bound. See [Data and task](DATA.md) for the match lists and [Model and metrics](MODEL.md) for the likelihood and scoring rules.

## Model selection

- **Event comparator.** Fit the original, tuned and player-informed forms of Seq2Event, NMSTPP and LEM on the [449 internal training matches](../configs/training/pooled_internal.json). Select the lowest mean action NLL across three seeds on England games 199–265. The [nine scores](../results/five_leagues/baselines/selection.csv) select player-informed LEM. Keep its recipe, epoch count and temperature for the [832-match refit](../configs/training/pooled_development.json).
- **PLACE.** League forecasts, English ablations and involvement estimates use the same [two-layer architecture](../configs/place.json). Depth was fixed after inspection of preliminary development comparisons and before the sealed forecasts.
- **Actor baselines.** Select the tree count and temperature on the last 20% of training matches in kickoff order. Refit on all training matches. Nonfinite holdout losses led to a bound of 10 logit units per tree for the action-conditioned model. The [boosting settings](../configs/actor_baselines.json) were fixed after development results and the separate England connection analysis were available, before five-league sealed scoring.

## Forecast comparisons

All models use the same 832 training matches and three seeds. The development evaluation covers 278 matches. The protocol specifies a single three-seed evaluation per league on the 276 sealed matches. [Development settings](../configs/reports/leagues_development.json) · [Sealed settings](../configs/reports/leagues_sealed.json) · [Five-league results for both splits](../results/five_leagues/README.md)

| Comparison | NLL endpoint | Inference within each league |
|---|---|---|
| Player-informed versus tuned event model | Action, for each of three encoders | Descriptive, development only |
| Each encoder with the PLACE candidate representation, decoder and likelihood versus its original and tuned forms | Action | Six comparisons, development only |
| PLACE versus feature GBDT and player-informed LEM, respectively | Actor and action | Two comparisons |
| PLACE versus the two-stage model, independent product and product of PLACE marginals | Actor–action pair and actor given a shot, cross or through ball | Six comparisons |

Action scores use unique targets. Actor and pair scores also require a named actor and known zone. Average each query's loss over seeds, then subtract the model loss from the comparator loss. Resample whole matches in pairs across models, weighting by query count. Use 10,000 resamples for development and 100,000 for sealed evaluation. Each row with formal comparisons forms a separate Bonferroni family. All lower limits of the adjusted 95% intervals must exceed zero. Top-1, macro-F1 and nDCG are descriptive.

**Ablations.** Train each [variant](../configs/reports/ablations.json) on England games 88–198 with the full model's initialization and batches for each seed. Evaluate full event NLL on every query in games 199–265. A positive lower limit of the 95% interval for variant minus PLACE indicates a gain from the component. Use 10,000 paired match resamples. These comparisons are descriptive.

## Individual involvement

The scoring population was defined on [cross-fitted England games 88–322](../configs/crossfit/England_folds.json). Each unique target with a named actor counts once, including unknown zones. Average the three seeds' probabilities, then normalize over named candidates on both teams. IOE is observed involvement minus summed reference probability.

The [four checks and thresholds](../configs/reports/ioe.json) were specified in advance.

| Check | Criterion |
|---|---|
| Calibration | Observed-to-expected ratios in [0.95, 1.05] for all seven position groups. Expected calibration error at most 0.01 over ten equal-frequency bins. Each participation, location and decision total within 5% of its action count in absolute value. |
| Signal | For players with at least 900 minutes, the mean of IOE² / Σπ(1 − π) exceeds the 99th percentile from 1,000 simulations drawing one named actor per query from the reference probabilities π. |
| Stability | Alternate each player's matches by kickoff. Require at least 450 minutes in each half and a positive lower 95% limit for the correlation of IOE per 90 between halves. |
| Individual information | For players with at least 900 minutes, the correlation between IOE and the full model's increase in expected involvement, both per 90, has a positive lower 95% limit. |

Use 10,000 resamples of matches for ratios and totals, and of players for correlations across players. The [source decomposition and external comparisons](../results/ioe/sources/README.md) are descriptive.

## Teammate connections

The [connection settings](../configs/reports/ioe_edges.json) define two English comparisons.

| Analysis | History | Evaluation | Reference probabilities |
|---|---|---|---|
| Development | 88–205 | 206–322 | Five interleaved match folds across both periods |
| Prospective confirmation | 88–322 | 323–379 | Freeze lists from historical cross-fits. [Refit the reference](../configs/training/england_ioe_refit.json) on history alone for the 57 later matches. |

**Opportunities.** Each single named source gives every other named teammate on the pitch one opportunity. Keep ambiguous sources separate. For each directed pair within a club, total excess is 100 × (observed − expected) / opportunities. For interaction excess, use contextual expectations as offsets and fit source-by-receiver-position-by-relative-flank margins and receiver totals within club and period.

**Position and flank.** Use the event-weighted mean lateral coordinate available at each match cutoff. Values below 42 and above 58 define the flanks. The centre includes both boundaries and goalkeepers. Missing outfield positions are unknown. Fit the [position controls](../results/ioe_edges/controls/README.md) on games 0–87.

**Historical ranking.** Require at least 100 opportunities and, for interactions, an identifiable pair. For each rate r with N opportunities use variance v = 10,000 × Σπ(1 − π) / N². Centre residuals at zero and raw frequency at the pooled eligible rate. For each ranking, estimate τ² = max(0, mean((r − centre)² − v)) with equal weight per eligible pair. Multiply deviations from the centre by τ² / (τ² + v). Evaluate unshrunk later rates.

**Persistence.** Require at least 100 opportunities in both periods and identifiability in both for interactions. Compute within-club Pearson correlations weighted by later opportunities, then average clubs equally. Shuffle later rates and opportunities together within club, receiver position group and relative flank fixed at the cutoff. Both total and interaction correlations must be positive with one-sided p < 0.025 each. Use (1 + permutations at or above the estimate) / 10,001.

**Intervals.** Delete one match at a time in each period, refitting margins and historical shrinkage. Keep the original exposure cohort and omit unsupported interactions. Sum the two jackknife variances on the Fisher z scale and transform the limits back. Paired differences use the same deletions.

**Frozen list.** Take each club's three highest historical interaction scores. Break ties by more opportunities, then ascending source and receiver IDs. Keep the nominations fixed. Pool excess counts and opportunities over identifiable, exposed nominations within club and average club rates equally. Resample whole later matches 10,000 times using the same weight for both teams and refit margins on each draw. The 2.5th percentile must exceed zero. Report coverage, loss of identifiability and undefined draws.
