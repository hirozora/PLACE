# Measuring individual involvement over expected

## Configuration

Cross-fit PLACE and its [reference model](../../configs/ablations/group_only.json) on England matches 88–322 in five match folds with three seeds. The reference uses the match situation and each candidate's position group, team and membership among the current actors. Average each model's forecasts over seeds, then normalize over the named on-pitch candidates of both teams. Each unique target with a named actor contributes once, including targets with unknown zones.

For a player, involvement over expected (IOE) is the observed count minus the sum of the reference probabilities. Report IOE per 90 minutes. The [four checks and thresholds](../../configs/registrations/2026-12-10_ioe.json) specify calibration, dispersion against a simulated reference, split-half stability and the correlation with the change in expected involvement when using the full model.

## Results

There were 276,715 scored events, including 6,146 with unknown zones, and 474 players. Teammates of the preceding actors performed 177,761 events (64.2%).

| Check | Measure | Result |
|---|---|---|
| Calibration | Observed / expected by position group, ten-bin expected calibration error | 0.992–1.011 across seven groups, ECE 0.000248. The three decomposition terms for each of shots, crosses and through balls were each within 5% of the action count. |
| Signal | Mean squared standardized IOE, 262 players with at least 900 minutes | 20.47, against a null 99th percentile of 1.23 |
| Stability | Correlation of IOE per 90 across two sets of alternating matches for each player, 247 players with at least 450 minutes in each set | 0.824 [0.768, 0.868] |
| Individual information | Correlation between per-90 IOE and the change in expected involvement from reference to full PLACE, 262 players | 0.811 [0.761, 0.851] |

[Detailed report](RESULTS.md) · [Numerical results](summary.json) · [Player table](players.csv) · [Calibration bins](reliability.csv) · [Sources of involvement](sources/README.md)

## Conclusions

All four checks passed. In this sample, players differed in how frequently they acted relative to the contextual expectation, and these differences persisted across alternating sets of matches. Player IOE was positively associated with the change in expected involvement when the model used personal match histories.
