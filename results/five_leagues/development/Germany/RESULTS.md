# League stage, development matches: Germany

## Configuration

Games 214–259. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 10,000 paired whole-match resamples. Each family uses Bonferroni-adjusted 95% intervals.

The pooled training scope supplies PLACE, the feature GBDTs, the role prior and the event comparator `lem_player`.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 46 |
| queries | 57255 |
| unique targets | 57070 |
| tied | 93 |
| censored | 92 |
| other slot | 943 |
| named unknown zone | 1162 |
| named known zone | 54965 |
| shot cross through ball | 2825 |
| shot cross through ball games | 46 |
| shot | 928 |
| cross | 1269 |
| through ball | 628 |

### Models (seed means)

| Model | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 | actor_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 2.1643 | 0.4060 | 1.7583 | 1.9064 | 4.6425 | 2.0334 | 3.8299 | 1.2863 | 0.3240 | 0.3328 | 0.2122 | 0.2701 |
| feature_gbdt | 2.3042 | 0.4285 | 1.8756 | — | — | — | — | — | 0.2837 | — | — | 0.2229 |
| role_prior | 2.9651 | 0.5643 | 2.4008 | — | — | — | — | — | 0.0759 | — | — | 0.0000 |
| lem_player | — | — | — | 1.9460 | — | — | — | — | — | 0.3230 | 0.1808 | — |
| independent | — | — | — | — | — | — | 4.2409 | 1.9319 | — | — | — | — |
| own_marginals | — | — | — | — | — | — | 4.0647 | 1.8376 | — | — | — | — |
| two_stage | — | — | — | — | — | — | 4.0048 | 1.3941 | — | — | — | — |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| feature_gbdt | place | actor | 2 | +0.1399 [+0.1300, +0.1481] | 0.0123 | 54965 | 46 |
| lem_player | place | action | 2 | +0.0396 [+0.0362, +0.0430] | 0.0046 | 57070 | 46 |
| independent | place | pair | 6 | +0.4110 [+0.3928, +0.4278] | 0.0235 | 54965 | 46 |
| independent | place | given | 6 | +0.6456 [+0.6063, +0.6813] | 0.0495 | 2825 | 46 |
| own_marginals | place | pair | 6 | +0.2348 [+0.2241, +0.2456] | 0.0143 | 54965 | 46 |
| own_marginals | place | given | 6 | +0.5513 [+0.5186, +0.5847] | 0.0436 | 2825 | 46 |
| two_stage | place | pair | 6 | +0.1749 [+0.1616, +0.1866] | 0.0163 | 54965 | 46 |
| two_stage | place | given | 6 | +0.1078 [+0.0760, +0.1362] | 0.0393 | 2825 | 46 |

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

#### actor (54965 queries, 352 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1643 | 32.40% | 30.32% | 0.4774 | 0.5388 |
| feature_gbdt | 2.3042 | 28.37% | 26.05% | 0.4301 | 0.4946 |
| role_prior | 2.9651 | 7.59% | 2.01% | 0.1592 | 0.2168 |

#### action (57070 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9064 | 33.28% | 21.22% | 0.5231 | 0.5956 |
| lem_player | 1.9460 | 32.30% | 18.08% | 0.5112 | 0.5850 |

#### pair (54965 queries, 3851 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 3.8299 | 14.15% | 6.19% | 0.2293 | 0.2686 |
| independent | 4.2409 | 10.74% | 4.32% | 0.1820 | 0.2168 |
| own_marginals | 4.0647 | 12.85% | 5.71% | 0.2122 | 0.2485 |
| two_stage | 4.0048 | 12.03% | 4.60% | 0.2009 | 0.2390 |

#### given (2825 queries, 293 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.2863 | 53.84% | 46.98% | 0.6949 | 0.7432 |
| independent | 1.9319 | 42.31% | 37.54% | 0.5372 | 0.5884 |
| own_marginals | 1.8376 | 44.78% | 40.63% | 0.5672 | 0.6142 |
| two_stage | 1.3941 | 51.75% | 42.94% | 0.6709 | 0.7220 |

## Conclusions

For next actor and next action, 2 of 2 adjusted intervals had positive lower limits.
For joint player–action prediction, 6 of 6 adjusted intervals had positive lower limits.
