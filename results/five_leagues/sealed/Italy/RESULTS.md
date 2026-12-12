# League stage, sealed matches: Italy

## Configuration

Games 322–379. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 100,000 paired whole-match resamples. Each family uses Bonferroni-adjusted 95% intervals.

The pooled training scope supplies PLACE, the feature GBDTs, the role prior and the event comparator `lem_player`.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 58 |
| queries | 70055 |
| unique targets | 69823 |
| tied | 116 |
| censored | 116 |
| other slot | 1277 |
| named unknown zone | 1599 |
| named known zone | 66947 |
| shot cross through ball | 3664 |
| shot cross through ball games | 58 |
| shot | 1226 |
| cross | 1659 |
| through ball | 779 |

### Models (seed means)

| Model | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 | actor_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 2.1157 | 0.3849 | 1.7308 | 1.8993 | 4.5640 | 2.0468 | 3.7784 | 1.2365 | 0.3279 | 0.3376 | 0.2122 | 0.2779 |
| feature_gbdt | 2.2479 | 0.4035 | 1.8445 | — | — | — | — | — | 0.2934 | — | — | 0.2328 |
| role_prior | 2.9300 | 0.5441 | 2.3859 | — | — | — | — | — | 0.0841 | — | — | 0.0000 |
| lem_player | — | — | — | 1.9388 | — | — | — | — | — | 0.3279 | 0.1798 | — |
| independent | — | — | — | — | — | — | 4.1763 | 1.8806 | — | — | — | — |
| own_marginals | — | — | — | — | — | — | 4.0088 | 1.7997 | — | — | — | — |
| two_stage | — | — | — | — | — | — | 3.9513 | 1.3532 | — | — | — | — |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| feature_gbdt | place | actor | 2 | +0.1323 [+0.1251, +0.1393] | 0.0098 | 66947 | 58 |
| lem_player | place | action | 2 | +0.0396 [+0.0368, +0.0423] | 0.0038 | 69823 | 58 |
| independent | place | pair | 6 | +0.3979 [+0.3838, +0.4121] | 0.0186 | 66947 | 58 |
| independent | place | given | 6 | +0.6440 [+0.6075, +0.6801] | 0.0483 | 3664 | 58 |
| own_marginals | place | pair | 6 | +0.2305 [+0.2198, +0.2418] | 0.0145 | 66947 | 58 |
| own_marginals | place | given | 6 | +0.5632 [+0.5332, +0.5929] | 0.0395 | 3664 | 58 |
| two_stage | place | pair | 6 | +0.1729 [+0.1626, +0.1833] | 0.0137 | 66947 | 58 |
| two_stage | place | given | 6 | +0.1167 [+0.0905, +0.1435] | 0.0350 | 3664 | 58 |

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

#### actor (66947 queries, 411 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1157 | 32.79% | 30.56% | 0.4901 | 0.5513 |
| feature_gbdt | 2.2479 | 29.34% | 26.06% | 0.4455 | 0.5116 |
| role_prior | 2.9300 | 8.41% | 1.73% | 0.1735 | 0.2366 |

#### action (69823 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.8993 | 33.76% | 21.22% | 0.5280 | 0.5985 |
| lem_player | 1.9388 | 32.79% | 17.98% | 0.5154 | 0.5871 |

#### pair (66947 queries, 4501 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 3.7784 | 14.00% | 6.19% | 0.2321 | 0.2721 |
| independent | 4.1763 | 11.08% | 4.43% | 0.1869 | 0.2229 |
| own_marginals | 4.0088 | 13.05% | 5.80% | 0.2165 | 0.2540 |
| two_stage | 3.9513 | 12.25% | 4.75% | 0.2052 | 0.2436 |

#### given (3664 queries, 327 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.2365 | 55.56% | 45.37% | 0.7049 | 0.7493 |
| independent | 1.8806 | 44.36% | 35.08% | 0.5582 | 0.6087 |
| own_marginals | 1.7997 | 46.50% | 37.98% | 0.5841 | 0.6285 |
| two_stage | 1.3532 | 53.52% | 41.47% | 0.6845 | 0.7279 |

## Conclusions

For next actor and next action, 2 of 2 adjusted intervals had positive lower limits.
For joint player–action prediction, 6 of 6 adjusted intervals had positive lower limits.
