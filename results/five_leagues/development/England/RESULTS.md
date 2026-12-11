# League stage, development matches: England

## Configuration

Games 266–322. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 10,000 paired whole-match resamples. Each family uses Bonferroni-adjusted 95% intervals.

The pooled training scope supplies PLACE, the feature GBDTs, the role prior and the event comparator `lem_player`.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 57 |
| queries | 68248 |
| unique targets | 68088 |
| tied | 46 |
| censored | 114 |
| other slot | 1161 |
| named unknown zone | 1491 |
| named known zone | 65436 |
| shot cross through ball | 3662 |
| shot cross through ball games | 57 |
| shot | 1146 |
| cross | 1718 |
| through ball | 798 |

### Models (seed means)

| Model | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 | actor_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 2.1453 | 0.4029 | 1.7424 | 1.9045 | 4.5852 | 2.0443 | 3.7951 | 1.2647 | 0.3227 | 0.3363 | 0.2157 | 0.2747 |
| feature_gbdt | 2.2786 | 0.4229 | 1.8557 | — | — | — | — | — | 0.2859 | — | — | 0.2297 |
| role_prior | 2.9579 | 0.5719 | 2.3860 | — | — | — | — | — | 0.0821 | — | — | 0.0000 |
| lem_player | — | — | — | 1.9459 | — | — | — | — | — | 0.3266 | 0.1832 | — |
| independent | — | — | — | — | — | — | 4.2155 | 1.9103 | — | — | — | — |
| own_marginals | — | — | — | — | — | — | 4.0446 | 1.8216 | — | — | — | — |
| two_stage | — | — | — | — | — | — | 3.9661 | 1.3690 | — | — | — | — |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| feature_gbdt | place | actor | 2 | +0.1333 [+0.1272, +0.1393] | 0.0083 | 65436 | 57 |
| lem_player | place | action | 2 | +0.0414 [+0.0382, +0.0446] | 0.0044 | 68088 | 57 |
| independent | place | pair | 6 | +0.4204 [+0.4034, +0.4367] | 0.0225 | 65436 | 57 |
| independent | place | given | 6 | +0.6456 [+0.6094, +0.6817] | 0.0477 | 3662 | 57 |
| own_marginals | place | pair | 6 | +0.2495 [+0.2373, +0.2621] | 0.0166 | 65436 | 57 |
| own_marginals | place | given | 6 | +0.5569 [+0.5268, +0.5876] | 0.0397 | 3662 | 57 |
| two_stage | place | pair | 6 | +0.1710 [+0.1623, +0.1803] | 0.0120 | 65436 | 57 |
| two_stage | place | given | 6 | +0.1042 [+0.0790, +0.1287] | 0.0329 | 3662 | 57 |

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

#### actor (65436 queries, 374 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1453 | 32.27% | 30.12% | 0.4802 | 0.5423 |
| feature_gbdt | 2.2786 | 28.59% | 26.35% | 0.4373 | 0.5028 |
| role_prior | 2.9579 | 8.21% | 1.81% | 0.1741 | 0.2339 |

#### action (68088 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9045 | 33.63% | 21.57% | 0.5251 | 0.5959 |
| lem_player | 1.9459 | 32.66% | 18.32% | 0.5130 | 0.5846 |

#### pair (65436 queries, 4114 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 3.7951 | 14.51% | 6.08% | 0.2349 | 0.2742 |
| independent | 4.2155 | 11.13% | 4.37% | 0.1849 | 0.2207 |
| own_marginals | 4.0446 | 13.18% | 5.74% | 0.2150 | 0.2517 |
| two_stage | 3.9661 | 12.53% | 4.72% | 0.2087 | 0.2471 |

#### given (3662 queries, 312 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.2647 | 54.68% | 46.13% | 0.6960 | 0.7424 |
| independent | 1.9103 | 42.70% | 35.77% | 0.5407 | 0.5940 |
| own_marginals | 1.8216 | 43.91% | 37.63% | 0.5615 | 0.6124 |
| two_stage | 1.3690 | 53.06% | 43.07% | 0.6770 | 0.7244 |

## Conclusions

For next actor and next action, 2 of 2 adjusted intervals had positive lower limits.
For joint player–action prediction, 6 of 6 adjusted intervals had positive lower limits.
