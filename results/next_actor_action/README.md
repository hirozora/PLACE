# Forecasting the next actor and the next action

## Configuration

Train two-layer PLACE, feature gradient-boosted trees (GBDT) and player-informed LEM on [832 matches](../../configs/training/pooled_development.json). Score three seeds separately within each league. For actor NLL, use unique events with a named actor and known zone. For action NLL, use every unique target. Report Top-1 and macro-F1 as descriptive measures. Actor macro-F1 averages over the observed player identities of each league and action macro-F1 over the 18 classes.

The [league protocol](../../configs/registrations/2026-12-10_leagues.json) groups the two NLL comparisons in one Bonferroni family per league. Use 10,000 paired whole-match resamples on 278 development matches and 100,000 on 276 sealed matches. Each query's loss is averaged over seeds before resampling.

## Results

### Development

| Endpoint | Comparator | Comparator minus PLACE NLL across leagues | PLACE Top-1 | Comparator Top-1 |
|---|---|---:|---:|---:|
| Actor | Feature GBDT | 0.1268–0.1399 | 32.27–33.31% | 28.37–29.99% |
| Action | Player-informed LEM | 0.0369–0.0414 | 32.38–34.05% | 31.44–33.06% |

All ten adjusted intervals had positive lower limits. [Per-league NLL, intervals, Top-1, macro-F1 and sample sizes](development/RESULTS.md) · [Numerical scores](development/scores.csv)

### Sealed

## Conclusions

### Development

PLACE reduced actor NLL relative to feature GBDT and action NLL relative to player-informed LEM in each league. Its Top-1 accuracy was also higher for both endpoints in each league.

### Sealed
