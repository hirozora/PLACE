# League stage, sealed matches: Germany

## Configuration

Games 260–305. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 100,000 paired whole-match resamples. Each family uses Bonferroni-adjusted 95% intervals.

The pooled training scope supplies PLACE, the feature GBDTs, the role prior and the event comparator `lem_player`.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 46 |
| queries | 55134 |
| unique targets | 54819 |
| tied | 223 |
| censored | 92 |
| other slot | 885 |
| named unknown zone | 1230 |
| named known zone | 52704 |
| shot cross through ball | 3002 |
| shot cross through ball games | 46 |
| shot | 970 |
| cross | 1355 |
| through ball | 677 |

### Models (seed means)

| Model | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 | actor_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 2.1418 | 0.3932 | 1.7487 | 1.9132 | 4.6237 | 2.0623 | 3.8149 | 1.2785 | 0.3296 | 0.3316 | 0.2148 | 0.2738 |
| feature_gbdt | 2.2863 | 0.4140 | 1.8723 | — | — | — | — | — | 0.2896 | — | — | 0.2248 |
| role_prior | 2.9492 | 0.5507 | 2.3985 | — | — | — | — | — | 0.0743 | — | — | 0.0000 |
| lem_player | — | — | — | 1.9563 | — | — | — | — | — | 0.3224 | 0.1823 | — |
| independent | — | — | — | — | — | — | 4.2338 | 1.9054 | — | — | — | — |
| own_marginals | — | — | — | — | — | — | 4.0502 | 1.8151 | — | — | — | — |
| two_stage | — | — | — | — | — | — | 4.0071 | 1.3769 | — | — | — | — |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| feature_gbdt | place | actor | 2 | +0.1444 [+0.1369, +0.1517] | 0.0102 | 52704 | 46 |
| lem_player | place | action | 2 | +0.0430 [+0.0400, +0.0460] | 0.0041 | 54819 | 46 |
| independent | place | pair | 6 | +0.4189 [+0.4041, +0.4331] | 0.0191 | 52704 | 46 |
| independent | place | given | 6 | +0.6268 [+0.5893, +0.6655] | 0.0506 | 3002 | 46 |
| own_marginals | place | pair | 6 | +0.2353 [+0.2222, +0.2485] | 0.0173 | 52704 | 46 |
| own_marginals | place | given | 6 | +0.5366 [+0.5030, +0.5715] | 0.0451 | 3002 | 46 |
| two_stage | place | pair | 6 | +0.1922 [+0.1824, +0.2019] | 0.0129 | 52704 | 46 |
| two_stage | place | given | 6 | +0.0983 [+0.0659, +0.1316] | 0.0435 | 3002 | 46 |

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

#### actor (52704 queries, 357 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1418 | 32.96% | 30.33% | 0.4819 | 0.5434 |
| feature_gbdt | 2.2863 | 28.96% | 26.36% | 0.4351 | 0.5001 |
| role_prior | 2.9492 | 7.43% | 1.98% | 0.1619 | 0.2224 |

#### action (54819 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9132 | 33.16% | 21.48% | 0.5221 | 0.5938 |
| lem_player | 1.9563 | 32.24% | 18.23% | 0.5095 | 0.5829 |

#### pair (52704 queries, 3916 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 3.8149 | 14.08% | 6.06% | 0.2307 | 0.2706 |
| independent | 4.2338 | 10.94% | 4.44% | 0.1833 | 0.2178 |
| own_marginals | 4.0502 | 12.94% | 5.74% | 0.2132 | 0.2497 |
| two_stage | 4.0071 | 12.06% | 4.62% | 0.2014 | 0.2398 |

#### given (3002 queries, 295 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.2785 | 54.52% | 46.86% | 0.6919 | 0.7409 |
| independent | 1.9054 | 43.52% | 38.71% | 0.5441 | 0.5973 |
| own_marginals | 1.8151 | 46.40% | 41.65% | 0.5758 | 0.6235 |
| two_stage | 1.3769 | 53.15% | 44.95% | 0.6707 | 0.7213 |

## Conclusions

For next actor and next action, 2 of 2 adjusted intervals had positive lower limits.
For joint player–action prediction, 6 of 6 adjusted intervals had positive lower limits.
