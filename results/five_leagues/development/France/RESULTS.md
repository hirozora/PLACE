# League stage, development matches: France

## Configuration

Games 262–321. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 10,000 paired whole-match resamples. Each family uses Bonferroni-adjusted 95% intervals.

The pooled training scope supplies PLACE, the feature GBDTs, the role prior and the event comparator `lem_player`.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 60 |
| queries | 73556 |
| unique targets | 73357 |
| tied | 79 |
| censored | 120 |
| other slot | 1191 |
| named unknown zone | 1678 |
| named known zone | 70488 |
| shot cross through ball | 4008 |
| shot cross through ball games | 60 |
| shot | 1285 |
| cross | 1841 |
| through ball | 882 |

### Models (seed means)

| Model | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 | actor_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 2.1068 | 0.3864 | 1.7204 | 1.9058 | 4.5451 | 2.0441 | 3.7673 | 1.2322 | 0.3331 | 0.3359 | 0.2028 | 0.2805 |
| feature_gbdt | 2.2369 | 0.4054 | 1.8314 | — | — | — | — | — | 0.2999 | — | — | 0.2361 |
| role_prior | 2.9282 | 0.5448 | 2.3834 | — | — | — | — | — | 0.0901 | — | — | 0.0000 |
| lem_player | — | — | — | 1.9427 | — | — | — | — | — | 0.3278 | 0.1747 | — |
| independent | — | — | — | — | — | — | 4.1697 | 1.8700 | — | — | — | — |
| own_marginals | — | — | — | — | — | — | 4.0068 | 1.7859 | — | — | — | — |
| two_stage | — | — | — | — | — | — | 3.9303 | 1.3304 | — | — | — | — |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| feature_gbdt | place | actor | 2 | +0.1301 [+0.1224, +0.1375] | 0.0103 | 70488 | 60 |
| lem_player | place | action | 2 | +0.0369 [+0.0342, +0.0398] | 0.0039 | 73357 | 60 |
| independent | place | pair | 6 | +0.4024 [+0.3879, +0.4169] | 0.0193 | 70488 | 60 |
| independent | place | given | 6 | +0.6378 [+0.6078, +0.6722] | 0.0417 | 4008 | 60 |
| own_marginals | place | pair | 6 | +0.2395 [+0.2295, +0.2500] | 0.0137 | 70488 | 60 |
| own_marginals | place | given | 6 | +0.5537 [+0.5276, +0.5827] | 0.0362 | 4008 | 60 |
| two_stage | place | pair | 6 | +0.1630 [+0.1518, +0.1734] | 0.0144 | 70488 | 60 |
| two_stage | place | given | 6 | +0.0982 [+0.0769, +0.1205] | 0.0288 | 4008 | 60 |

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

#### actor (70488 queries, 396 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1068 | 33.31% | 30.63% | 0.4912 | 0.5534 |
| feature_gbdt | 2.2369 | 29.99% | 27.42% | 0.4503 | 0.5161 |
| role_prior | 2.9282 | 9.01% | 1.95% | 0.1821 | 0.2415 |

#### action (73357 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9058 | 33.59% | 20.28% | 0.5262 | 0.5965 |
| lem_player | 1.9427 | 32.78% | 17.47% | 0.5155 | 0.5864 |

#### pair (70488 queries, 4469 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 3.7673 | 14.26% | 5.90% | 0.2350 | 0.2757 |
| independent | 4.1697 | 11.42% | 4.27% | 0.1917 | 0.2273 |
| own_marginals | 4.0068 | 13.22% | 5.53% | 0.2192 | 0.2561 |
| two_stage | 3.9303 | 12.68% | 4.79% | 0.2118 | 0.2502 |

#### given (4008 queries, 340 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.2322 | 55.78% | 48.05% | 0.7107 | 0.7530 |
| independent | 1.8700 | 44.74% | 38.18% | 0.5625 | 0.6125 |
| own_marginals | 1.7859 | 45.74% | 39.34% | 0.5788 | 0.6269 |
| two_stage | 1.3304 | 54.56% | 45.13% | 0.6908 | 0.7390 |

## Conclusions

For next actor and next action, 2 of 2 adjusted intervals had positive lower limits.
For joint player–action prediction, 6 of 6 adjusted intervals had positive lower limits.
