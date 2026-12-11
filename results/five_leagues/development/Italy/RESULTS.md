# League stage, development matches: Italy

## Configuration

Games 264–321. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 10,000 paired whole-match resamples. Each family uses Bonferroni-adjusted 95% intervals.

The pooled training scope supplies PLACE, the feature GBDTs, the role prior and the event comparator `lem_player`.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 58 |
| queries | 72194 |
| unique targets | 72047 |
| tied | 31 |
| censored | 116 |
| other slot | 1246 |
| named unknown zone | 1572 |
| named known zone | 69229 |
| shot cross through ball | 3822 |
| shot cross through ball games | 58 |
| shot | 1160 |
| cross | 1776 |
| through ball | 886 |

### Models (seed means)

| Model | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 | actor_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 2.1010 | 0.3797 | 1.7213 | 1.8879 | 4.5147 | 2.0246 | 3.7468 | 1.2001 | 0.3325 | 0.3405 | 0.2102 | 0.2831 |
| feature_gbdt | 2.2409 | 0.3997 | 1.8412 | — | — | — | — | — | 0.2933 | — | — | 0.2353 |
| role_prior | 2.9306 | 0.5424 | 2.3881 | — | — | — | — | — | 0.0806 | — | — | 0.0000 |
| lem_player | — | — | — | 1.9277 | — | — | — | — | — | 0.3306 | 0.1801 | — |
| independent | — | — | — | — | — | — | 4.1570 | 1.8475 | — | — | — | — |
| own_marginals | — | — | — | — | — | — | 3.9814 | 1.7453 | — | — | — | — |
| two_stage | — | — | — | — | — | — | 3.9252 | 1.3177 | — | — | — | — |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| feature_gbdt | place | actor | 2 | +0.1399 [+0.1340, +0.1460] | 0.0082 | 69229 | 58 |
| lem_player | place | action | 2 | +0.0398 [+0.0371, +0.0426] | 0.0038 | 72047 | 58 |
| independent | place | pair | 6 | +0.4102 [+0.3972, +0.4227] | 0.0168 | 69229 | 58 |
| independent | place | given | 6 | +0.6475 [+0.6157, +0.6801] | 0.0431 | 3822 | 58 |
| own_marginals | place | pair | 6 | +0.2346 [+0.2246, +0.2452] | 0.0135 | 69229 | 58 |
| own_marginals | place | given | 6 | +0.5452 [+0.5177, +0.5729] | 0.0367 | 3822 | 58 |
| two_stage | place | pair | 6 | +0.1784 [+0.1691, +0.1880] | 0.0124 | 69229 | 58 |
| two_stage | place | given | 6 | +0.1177 [+0.0959, +0.1400] | 0.0292 | 3822 | 58 |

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

#### actor (69229 queries, 412 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1010 | 33.25% | 30.51% | 0.4942 | 0.5556 |
| feature_gbdt | 2.2409 | 29.33% | 26.13% | 0.4476 | 0.5132 |
| role_prior | 2.9306 | 8.06% | 1.76% | 0.1679 | 0.2300 |

#### action (72047 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.8879 | 34.05% | 21.02% | 0.5327 | 0.6024 |
| lem_player | 1.9277 | 33.06% | 18.01% | 0.5208 | 0.5913 |

#### pair (69229 queries, 4493 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 3.7468 | 14.42% | 5.92% | 0.2376 | 0.2783 |
| independent | 4.1570 | 11.23% | 4.29% | 0.1891 | 0.2252 |
| own_marginals | 3.9814 | 13.42% | 5.55% | 0.2212 | 0.2589 |
| two_stage | 3.9252 | 12.53% | 4.56% | 0.2099 | 0.2488 |

#### given (3822 queries, 344 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.2001 | 57.40% | 48.45% | 0.7180 | 0.7622 |
| independent | 1.8475 | 45.38% | 37.86% | 0.5701 | 0.6207 |
| own_marginals | 1.7453 | 47.52% | 40.46% | 0.5992 | 0.6423 |
| two_stage | 1.3177 | 54.91% | 45.11% | 0.6929 | 0.7409 |

## Conclusions

For next actor and next action, 2 of 2 adjusted intervals had positive lower limits.
For joint player–action prediction, 6 of 6 adjusted intervals had positive lower limits.
