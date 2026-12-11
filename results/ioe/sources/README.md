# Sources of individual involvement

## Configuration

Partition the 276,715 named involvements in England matches 88–322 by relation to the current on-ball records. Within each part compare actual and expected involvement and estimate the split-half correlation of IOE per 90. For shots, crosses and through balls, decompose the difference between actual and expected counts into participation, location and decision terms. The [reference model and folds](../README.md) are shared with the individual analysis.

## Results

| Relation | Actual count | Expected count | Split-half correlation [95% interval] |
|---|---:|---:|---:|
| Same player | 25,649 | 25,574.3 | 0.380 [0.237, 0.510] |
| Teammate | 177,761 | 177,357.0 | 0.804 [0.737, 0.857] |
| Opponent | 73,301 | 73,780.8 | 0.664 [0.562, 0.746] |
| Unidentified team at query | 4 | 2.9 | 0.003 [−0.074, 0.035] |

Position group explained 0.5% of the between-player variance in IOE per 90 and 24.2% in raw involvement per 90. The [detailed report](../RESULTS.md) gives the action decomposition, correlations between parts and within-position PlayeRank correlations. The [player](../players.csv) and [team](../teams.csv) tables give the component estimates. The [source counts](../../ioe_edges/sources.parquet) link these totals to individual senders.

## Conclusions

Teammate continuations accounted for 64.2% of named involvements and had the highest split-half correlation among the four sources of involvement.
