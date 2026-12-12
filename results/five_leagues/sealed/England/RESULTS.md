# League stage, sealed matches: England

## Configuration

Games 323–379. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 100,000 paired whole-match resamples. Each family uses Bonferroni-adjusted 95% intervals.

The pooled training scope supplies PLACE, the feature GBDTs, the role prior and the event comparator `lem_player`.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 57 |
| queries | 68922 |
| unique targets | 68686 |
| tied | 122 |
| censored | 114 |
| other slot | 1060 |
| named unknown zone | 1399 |
| named known zone | 66227 |
| shot cross through ball | 3598 |
| shot cross through ball games | 57 |
| shot | 1144 |
| cross | 1649 |
| through ball | 805 |

### Models (seed means)

| Model | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 | actor_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 2.1296 | 0.3869 | 1.7427 | 1.8917 | 4.5717 | 2.0309 | 3.7753 | 1.2690 | 0.3275 | 0.3404 | 0.2165 | 0.2762 |
| feature_gbdt | 2.2599 | 0.4060 | 1.8538 | — | — | — | — | — | 0.2899 | — | — | 0.2319 |
| role_prior | 2.9422 | 0.5567 | 2.3854 | — | — | — | — | — | 0.0838 | — | — | 0.0000 |
| lem_player | — | — | — | 1.9316 | — | — | — | — | — | 0.3306 | 0.1830 | — |
| independent | — | — | — | — | — | — | 4.1836 | 1.8964 | — | — | — | — |
| own_marginals | — | — | — | — | — | — | 4.0176 | 1.8150 | — | — | — | — |
| two_stage | — | — | — | — | — | — | 3.9467 | 1.3761 | — | — | — | — |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| feature_gbdt | place | actor | 2 | +0.1303 [+0.1239, +0.1363] | 0.0085 | 66227 | 57 |
| lem_player | place | action | 2 | +0.0399 [+0.0371, +0.0428] | 0.0039 | 68686 | 57 |
| independent | place | pair | 6 | +0.4083 [+0.3916, +0.4253] | 0.0222 | 66227 | 57 |
| independent | place | given | 6 | +0.6273 [+0.5882, +0.6672] | 0.0522 | 3598 | 57 |
| own_marginals | place | pair | 6 | +0.2423 [+0.2293, +0.2563] | 0.0178 | 66227 | 57 |
| own_marginals | place | given | 6 | +0.5460 [+0.5165, +0.5762] | 0.0393 | 3598 | 57 |
| two_stage | place | pair | 6 | +0.1714 [+0.1621, +0.1803] | 0.0120 | 66227 | 57 |
| two_stage | place | given | 6 | +0.1071 [+0.0791, +0.1354] | 0.0371 | 3598 | 57 |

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

#### actor (66227 queries, 383 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1296 | 32.75% | 30.15% | 0.4852 | 0.5465 |
| feature_gbdt | 2.2599 | 28.99% | 26.14% | 0.4415 | 0.5072 |
| role_prior | 2.9422 | 8.38% | 1.74% | 0.1789 | 0.2388 |

#### action (68686 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.8917 | 34.04% | 21.65% | 0.5300 | 0.6003 |
| lem_player | 1.9316 | 33.06% | 18.30% | 0.5171 | 0.5889 |

#### pair (66227 queries, 4186 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 3.7753 | 14.47% | 6.23% | 0.2364 | 0.2763 |
| independent | 4.1836 | 11.37% | 4.55% | 0.1887 | 0.2244 |
| own_marginals | 4.0176 | 13.31% | 5.88% | 0.2187 | 0.2552 |
| two_stage | 3.9467 | 12.65% | 4.89% | 0.2096 | 0.2482 |

#### given (3598 queries, 321 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.2690 | 55.49% | 47.26% | 0.7013 | 0.7461 |
| independent | 1.8964 | 43.89% | 38.17% | 0.5553 | 0.6052 |
| own_marginals | 1.8150 | 45.01% | 39.44% | 0.5775 | 0.6229 |
| two_stage | 1.3761 | 53.21% | 44.93% | 0.6782 | 0.7248 |

## Conclusions

For next actor and next action, 2 of 2 adjusted intervals had positive lower limits.
For joint player–action prediction, 6 of 6 adjusted intervals had positive lower limits.
