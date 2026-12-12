# League scores for actor, action and joint forecasts

## Configuration

Score the three pooled training seeds within each league. The next-actor and next-action family has two NLL comparisons. The player–action family has six. Both use Bonferroni intervals from paired match resamples within league. See the [forecast protocol](../../docs/PROTOCOL.md#forecast-comparisons), [two-layer configuration](../../configs/place.json) and [boosting settings](../../configs/actor_baselines.json). Each split's tables use the same frozen training weights.

## Results

### Sealed

The 276 sealed matches supplied 332,149 unique action targets. The actor and pair endpoints used the 319,208 targets with a named actor and known zone. The conditional endpoint used the shots, crosses and through balls among those targets. [Five-league comparison table](sealed/forecast_comparisons.md) · [Absolute NLL, gains, intervals and sample sizes](sealed/forecast_comparisons.csv)

| League | Matches | Action targets | Actor and pair targets | Conditional actor targets | Complete report | Numerical scores |
|---|---:|---:|---:|---:|---|---|
| England | 57 | 68,686 | 66,227 | 3,598 | [Tables](sealed/England/RESULTS.md) | [JSON](sealed/England/summary.json) |
| France | 58 | 69,554 | 66,916 | 3,888 | [Tables](sealed/France/RESULTS.md) | [JSON](sealed/France/summary.json) |
| Germany | 46 | 54,819 | 52,704 | 3,002 | [Tables](sealed/Germany/RESULTS.md) | [JSON](sealed/Germany/summary.json) |
| Italy | 58 | 69,823 | 66,947 | 3,664 | [Tables](sealed/Italy/RESULTS.md) | [JSON](sealed/Italy/summary.json) |
| Spain | 57 | 69,267 | 66,414 | 3,831 | [Tables](sealed/Spain/RESULTS.md) | [JSON](sealed/Spain/summary.json) |
| Total | 276 | 332,149 | 319,208 | 17,983 | | |

The experiment tables present the two next-event comparisons and the six player–action comparisons with Top-1 accuracy alongside NLL. [Next actor and next action](../next_actor_action/sealed/RESULTS.md) · [Joint and two-stage forecasts](../player_action/sealed/RESULTS.md)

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

## Conclusions

### Sealed

All 40 comparisons had positive lower bounds after 100,000 paired whole-match resamples and Bonferroni correction within each league's families of two and six. Against the two-stage model, the smallest adjusted lower bound for the pair gain was 0.1507 nats per query (Spain). For the conditional actor gain it was 0.0659 (Germany).

### Development

All eight NLL differences in each of the five leagues had a positive family-adjusted lower limit.
