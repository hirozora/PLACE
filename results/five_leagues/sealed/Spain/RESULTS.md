# League stage, sealed matches: Spain

## Configuration

Games 323–379. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 100,000 paired whole-match resamples. Each family uses Bonferroni-adjusted 95% intervals.

The pooled training scope supplies PLACE, the feature GBDTs, the role prior and the event comparator `lem_player`.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 57 |
| queries | 69645 |
| unique targets | 69267 |
| tied | 264 |
| censored | 114 |
| other slot | 1301 |
| named unknown zone | 1552 |
| named known zone | 66414 |
| shot cross through ball | 3831 |
| shot cross through ball games | 57 |
| shot | 1179 |
| cross | 1769 |
| through ball | 883 |

### Models (seed means)

| Model | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 | actor_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 2.1217 | 0.3859 | 1.7358 | 1.9099 | 4.5943 | 2.0492 | 3.7891 | 1.2660 | 0.3304 | 0.3315 | 0.2102 | 0.2736 |
| feature_gbdt | 2.2470 | 0.4047 | 1.8423 | — | — | — | — | — | 0.2968 | — | — | 0.2306 |
| role_prior | 2.9207 | 0.5368 | 2.3839 | — | — | — | — | — | 0.0937 | — | — | 0.0000 |
| lem_player | — | — | — | 1.9460 | — | — | — | — | — | 0.3220 | 0.1778 | — |
| independent | — | — | — | — | — | — | 4.1827 | 1.9101 | — | — | — | — |
| own_marginals | — | — | — | — | — | — | 4.0257 | 1.8283 | — | — | — | — |
| two_stage | — | — | — | — | — | — | 3.9526 | 1.3621 | — | — | — | — |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| feature_gbdt | place | actor | 2 | +0.1253 [+0.1172, +0.1335] | 0.0112 | 66414 | 57 |
| lem_player | place | action | 2 | +0.0362 [+0.0334, +0.0391] | 0.0039 | 69267 | 57 |
| independent | place | pair | 6 | +0.3936 [+0.3718, +0.4155] | 0.0288 | 66414 | 57 |
| independent | place | given | 6 | +0.6441 [+0.6030, +0.6827] | 0.0524 | 3831 | 57 |
| own_marginals | place | pair | 6 | +0.2366 [+0.2226, +0.2506] | 0.0185 | 66414 | 57 |
| own_marginals | place | given | 6 | +0.5623 [+0.5304, +0.5946] | 0.0424 | 3831 | 57 |
| two_stage | place | pair | 6 | +0.1635 [+0.1507, +0.1770] | 0.0172 | 66414 | 57 |
| two_stage | place | given | 6 | +0.0961 [+0.0715, +0.1202] | 0.0322 | 3831 | 57 |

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

#### actor (66414 queries, 434 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1217 | 33.04% | 31.22% | 0.4898 | 0.5512 |
| feature_gbdt | 2.2470 | 29.68% | 27.35% | 0.4470 | 0.5123 |
| role_prior | 2.9207 | 9.37% | 2.09% | 0.1829 | 0.2446 |

#### action (69267 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9099 | 33.15% | 21.02% | 0.5243 | 0.5956 |
| lem_player | 1.9460 | 32.20% | 17.78% | 0.5123 | 0.5854 |

#### pair (66414 queries, 4707 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 3.7891 | 13.89% | 6.02% | 0.2312 | 0.2707 |
| independent | 4.1827 | 10.93% | 4.33% | 0.1846 | 0.2207 |
| own_marginals | 4.0257 | 12.89% | 5.84% | 0.2145 | 0.2511 |
| two_stage | 3.9526 | 12.26% | 4.69% | 0.2054 | 0.2446 |

#### given (3831 queries, 355 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.2660 | 55.16% | 46.95% | 0.7008 | 0.7462 |
| independent | 1.9101 | 43.55% | 35.86% | 0.5499 | 0.5964 |
| own_marginals | 1.8283 | 45.72% | 39.39% | 0.5746 | 0.6209 |
| two_stage | 1.3621 | 53.87% | 43.61% | 0.6839 | 0.7308 |

## Conclusions

For next actor and next action, 2 of 2 adjusted intervals had positive lower limits.
For joint player–action prediction, 6 of 6 adjusted intervals had positive lower limits.
