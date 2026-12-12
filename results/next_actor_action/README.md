# Forecasting the next actor and the next action

## Configuration

Train two-layer PLACE, feature gradient-boosted trees (GBDT) and player-informed LEM on [832 matches](../../configs/training/pooled_development.json). Score three seeds separately within each league. For actor NLL, use unique events with a named actor and known zone. For action NLL, use every unique target. Report Top-1 and macro-F1 as descriptive measures. Actor macro-F1 averages over the observed player identities of each league and action macro-F1 over the 18 classes.

The [league protocol](../../docs/PROTOCOL.md#forecast-comparisons) groups the two NLL comparisons in one Bonferroni family per league. Use 10,000 paired whole-match resamples on 278 development matches and 100,000 on 276 sealed matches. Each query's loss is averaged over seeds before resampling.

## Results

### Sealed

The 276 matches supplied 319,208 targets with a named actor and known zone for the actor comparison, and 332,149 unique targets for the action comparison. The ranges below span the five leagues. NLL gains are in nats per query.

| Endpoint | Comparator | Comparator minus PLACE NLL | PLACE Top-1 | Comparator Top-1 |
|---|---|---:|---:|---:|
| Actor | Feature GBDT | 0.1253–0.1444 | 32.75–33.80% | 28.96–30.10% |
| Action | Player-informed LEM | 0.0362–0.0430 | 33.15–34.04% | 32.20–33.06% |

All ten Bonferroni-adjusted 95% intervals had positive lower bounds. [Per-league NLL, intervals, Top-1, macro-F1 and sample sizes](sealed/RESULTS.md) · [Full-precision scores](sealed/scores.csv)

### Development

| Endpoint | Comparator | Comparator minus PLACE NLL across leagues | PLACE Top-1 | Comparator Top-1 |
|---|---|---:|---:|---:|
| Actor | Feature GBDT | 0.1268–0.1399 | 32.27–33.31% | 28.37–29.99% |
| Action | Player-informed LEM | 0.0369–0.0414 | 32.38–34.05% | 31.44–33.06% |

All ten adjusted intervals had positive lower limits. [Per-league NLL, intervals, Top-1, macro-F1 and sample sizes](development/RESULTS.md) · [Numerical scores](development/scores.csv)

## Conclusions

### Sealed

In each league, PLACE reduced NLL and correctly identified more next actors and next actions with its top-ranked prediction. The smallest actor and action NLL gains both occurred in Spain, at 0.1253 and 0.0362 nats per query, respectively.

### Development

PLACE reduced actor NLL relative to feature GBDT and action NLL relative to player-informed LEM in each league. Its Top-1 accuracy was also higher for both endpoints in each league.
