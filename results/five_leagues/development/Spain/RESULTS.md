# League stage, development matches: Spain

## Configuration

Games 266–322. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 10,000 paired whole-match resamples. Each family uses Bonferroni-adjusted 95% intervals.

The pooled training scope supplies PLACE, the feature GBDTs, the role prior and the event comparator `lem_player`.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 57 |
| queries | 68870 |
| unique targets | 68720 |
| tied | 36 |
| censored | 114 |
| other slot | 1188 |
| named unknown zone | 1585 |
| named known zone | 65947 |
| shot cross through ball | 3937 |
| shot cross through ball games | 57 |
| shot | 1165 |
| cross | 1893 |
| through ball | 879 |

### Models (seed means)

| Model | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 | actor_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 2.1246 | 0.3974 | 1.7271 | 1.9277 | 4.5783 | 2.0528 | 3.7989 | 1.2342 | 0.3290 | 0.3238 | 0.2104 | 0.2758 |
| feature_gbdt | 2.2514 | 0.4150 | 1.8363 | — | — | — | — | — | 0.2935 | — | — | 0.2326 |
| role_prior | 2.9337 | 0.5498 | 2.3839 | — | — | — | — | — | 0.0933 | — | — | 0.0000 |
| lem_player | — | — | — | 1.9646 | — | — | — | — | — | 0.3144 | 0.1775 | — |
| independent | — | — | — | — | — | — | 4.2072 | 1.8685 | — | — | — | — |
| own_marginals | — | — | — | — | — | — | 4.0481 | 1.7883 | — | — | — | — |
| two_stage | — | — | — | — | — | — | 3.9627 | 1.3241 | — | — | — | — |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| feature_gbdt | place | actor | 2 | +0.1268 [+0.1205, +0.1332] | 0.0088 | 65947 | 57 |
| lem_player | place | action | 2 | +0.0369 [+0.0335, +0.0403] | 0.0047 | 68720 | 57 |
| independent | place | pair | 6 | +0.4084 [+0.3893, +0.4267] | 0.0251 | 65947 | 57 |
| independent | place | given | 6 | +0.6343 [+0.5985, +0.6701] | 0.0461 | 3937 | 57 |
| own_marginals | place | pair | 6 | +0.2492 [+0.2349, +0.2641] | 0.0196 | 65947 | 57 |
| own_marginals | place | given | 6 | +0.5541 [+0.5267, +0.5830] | 0.0370 | 3937 | 57 |
| two_stage | place | pair | 6 | +0.1639 [+0.1542, +0.1735] | 0.0130 | 65947 | 57 |
| two_stage | place | given | 6 | +0.0899 [+0.0632, +0.1168] | 0.0350 | 3937 | 57 |

### Families

| Family | Comparisons | Lower end above zero |
|---|---:|---:|
| technical | 2 | 2 of 2 |
| player_action | 6 | 6 of 6 |

### Trees and temperatures of the boosted models

| Model | Seed | Trees | Temperature | Holdout NLL | Largest checkpoint |
|---|---:|---:|---:|---:|---:|
| feature_gbdt | 20260715 | 6400 | 1.0007 | 2.29471 | 6400 |
| feature_gbdt | 20260716 | 6400 | 1.0005 | 2.29436 | 6400 |
| feature_gbdt | 20260717 | 6400 | 1.0003 | 2.29422 | 6400 |
| feature_gbdt_given_action | 20260715 | 6400 | 0.9774 | 2.01872 | 6400 |
| feature_gbdt_given_action | 20260716 | 6400 | 0.9789 | 2.01813 | 6400 |
| feature_gbdt_given_action | 20260717 | 6400 | 0.9785 | 2.01783 | 6400 |

### Recipes of the tuned and player-informed event models

| Model | Seed | Recipe | Epochs | Temperature |
|---|---:|---:|---:|---:|
| lem_player | 20260715 | 2 | 120 | 1.0000 |
| lem_player | 20260716 | 2 | 120 | 0.9786 |
| lem_player | 20260717 | 2 | 116 | 1.0000 |

### Descriptive metrics (each seed scored separately, then averaged)

#### actor (65947 queries, 404 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1246 | 32.90% | 30.76% | 0.4885 | 0.5499 |
| feature_gbdt | 2.2514 | 29.35% | 26.32% | 0.4451 | 0.5110 |
| role_prior | 2.9337 | 9.33% | 2.13% | 0.1803 | 0.2428 |

#### action (68720 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9277 | 32.38% | 21.04% | 0.5164 | 0.5884 |
| lem_player | 1.9646 | 31.44% | 17.75% | 0.5039 | 0.5775 |

#### pair (65947 queries, 4442 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 3.7989 | 13.80% | 5.92% | 0.2280 | 0.2684 |
| independent | 4.2072 | 10.66% | 4.30% | 0.1817 | 0.2172 |
| own_marginals | 4.0481 | 12.58% | 5.63% | 0.2104 | 0.2472 |
| two_stage | 3.9627 | 11.96% | 4.60% | 0.2019 | 0.2412 |

#### given (3937 queries, 338 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.2342 | 56.29% | 47.89% | 0.7173 | 0.7578 |
| independent | 1.8685 | 44.53% | 36.80% | 0.5643 | 0.6148 |
| own_marginals | 1.7883 | 46.38% | 39.59% | 0.5871 | 0.6344 |
| two_stage | 1.3241 | 54.44% | 43.95% | 0.6941 | 0.7390 |

## Conclusions

For next actor and next action, 2 of 2 adjusted intervals had positive lower limits.
For joint player–action prediction, 6 of 6 adjusted intervals had positive lower limits.
