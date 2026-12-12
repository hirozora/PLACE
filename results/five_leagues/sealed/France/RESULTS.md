# League stage, sealed matches: France

## Configuration

Games 322–379. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 100,000 paired whole-match resamples. Each family uses Bonferroni-adjusted 95% intervals.

The pooled training scope supplies PLACE, the feature GBDTs, the role prior and the event comparator `lem_player`.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 58 |
| queries | 69980 |
| unique targets | 69554 |
| tied | 310 |
| censored | 116 |
| other slot | 1017 |
| named unknown zone | 1621 |
| named known zone | 66916 |
| shot cross through ball | 3888 |
| shot cross through ball games | 58 |
| shot | 1250 |
| cross | 1797 |
| through ball | 841 |

### Models (seed means)

| Model | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 | actor_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 2.0961 | 0.3804 | 1.7157 | 1.9009 | 4.5368 | 2.0479 | 3.7603 | 1.2258 | 0.3380 | 0.3345 | 0.2091 | 0.2842 |
| feature_gbdt | 2.2347 | 0.4007 | 1.8340 | — | — | — | — | — | 0.3010 | — | — | 0.2369 |
| role_prior | 2.9283 | 0.5443 | 2.3840 | — | — | — | — | — | 0.0914 | — | — | 0.0000 |
| lem_player | — | — | — | 1.9386 | — | — | — | — | — | 0.3258 | 0.1766 | — |
| independent | — | — | — | — | — | — | 4.1675 | 1.8765 | — | — | — | — |
| own_marginals | — | — | — | — | — | — | 3.9952 | 1.7764 | — | — | — | — |
| two_stage | — | — | — | — | — | — | 3.9367 | 1.3386 | — | — | — | — |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| feature_gbdt | place | actor | 2 | +0.1386 [+0.1321, +0.1454] | 0.0092 | 66916 | 58 |
| lem_player | place | action | 2 | +0.0377 [+0.0349, +0.0406] | 0.0039 | 69554 | 58 |
| independent | place | pair | 6 | +0.4072 [+0.3905, +0.4243] | 0.0223 | 66916 | 58 |
| independent | place | given | 6 | +0.6507 [+0.6205, +0.6815] | 0.0399 | 3888 | 58 |
| own_marginals | place | pair | 6 | +0.2348 [+0.2245, +0.2452] | 0.0137 | 66916 | 58 |
| own_marginals | place | given | 6 | +0.5506 [+0.5261, +0.5762] | 0.0330 | 3888 | 58 |
| two_stage | place | pair | 6 | +0.1764 [+0.1652, +0.1881] | 0.0152 | 66916 | 58 |
| two_stage | place | given | 6 | +0.1127 [+0.0914, +0.1339] | 0.0282 | 3888 | 58 |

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

#### actor (66916 queries, 396 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.0961 | 33.80% | 30.96% | 0.4960 | 0.5573 |
| feature_gbdt | 2.2347 | 30.10% | 27.51% | 0.4513 | 0.5175 |
| role_prior | 2.9283 | 9.14% | 1.93% | 0.1807 | 0.2418 |

#### action (69554 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9009 | 33.45% | 20.91% | 0.5270 | 0.5980 |
| lem_player | 1.9386 | 32.58% | 17.66% | 0.5157 | 0.5873 |

#### pair (66916 queries, 4295 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 3.7603 | 14.26% | 6.08% | 0.2355 | 0.2761 |
| independent | 4.1675 | 11.23% | 4.28% | 0.1899 | 0.2258 |
| own_marginals | 3.9952 | 13.12% | 5.72% | 0.2191 | 0.2565 |
| two_stage | 3.9367 | 12.54% | 4.65% | 0.2094 | 0.2482 |

#### given (3888 queries, 324 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.2258 | 55.54% | 48.62% | 0.7118 | 0.7547 |
| independent | 1.8765 | 44.54% | 39.13% | 0.5605 | 0.6121 |
| own_marginals | 1.7764 | 46.45% | 40.83% | 0.5851 | 0.6324 |
| two_stage | 1.3386 | 53.30% | 45.78% | 0.6890 | 0.7347 |

## Conclusions

For next actor and next action, 2 of 2 adjusted intervals had positive lower limits.
For joint player–action prediction, 6 of 6 adjusted intervals had positive lower limits.
