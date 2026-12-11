# League scores for actor, action and joint forecasts

## Configuration

Score the three pooled training seeds within each league. The next-actor and next-action family has two NLL comparisons. The player–action family has six. Both use Bonferroni intervals from paired match resamples within league. See the [forecast protocol](../../configs/registrations/2026-12-10_leagues.json), [two-layer configuration](../../configs/registrations/2026-12-10_leagues_two_layers.json) and [boosting settings](../../configs/registrations/2026-12-11_actor_gbdt.json). Each split's tables use the same frozen training weights.

## Results

### Development

[Comparison table](development/forecast_comparisons.md) · [Absolute NLL, gains, intervals and samples](development/forecast_comparisons.csv)

| League | Complete report | Numerical scores |
|---|---|---|
| England | [Tables](development/England/RESULTS.md) | [JSON](development/England/summary.json) |
| France | [Tables](development/France/RESULTS.md) | [JSON](development/France/summary.json) |
| Germany | [Tables](development/Germany/RESULTS.md) | [JSON](development/Germany/summary.json) |
| Italy | [Tables](development/Italy/RESULTS.md) | [JSON](development/Italy/summary.json) |
| Spain | [Tables](development/Spain/RESULTS.md) | [JSON](development/Spain/summary.json) |

The reports include the actor loss by team and by player within team, the two-stage and marginal products, Top-1, macro-F1 and candidate rankings. The [baseline tables](baselines/README.md) include the other fitted event and actor models.

### Sealed

## Conclusions

### Development

All eight NLL differences in each of the five leagues had a positive family-adjusted lower limit.

### Sealed
