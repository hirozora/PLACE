# Ablations of PLACE on the internal matches

## Configuration

Games 199–265. Seeds 20260715, 20260716, 20260717. NLL is in nats. Average each query's loss over seeds. The gain is comparator minus model NLL. Intervals use 10,000 paired whole-match resamples.

## Results

### Queries

| Item | Count |
|---|---:|
| games | 67 |
| queries | 79853 |
| unique targets | 79618 |
| tied | 101 |
| censored | 134 |
| other slot | 1379 |
| named unknown zone | 1774 |
| named known zone | 76465 |
| shot cross through ball | 4368 |
| shot cross through ball games | 67 |
| shot | 1390 |
| cross | 2003 |
| through ball | 975 |

### Models (seed means)

| Model | full | actor | team | within | action | joint | clock | pair | given | actor_top1 | action_top1 | macro_f1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| place | 6.5607 | 2.2188 | 0.4063 | 1.8125 | 1.9393 | 4.7631 | 2.0766 | 3.9153 | 1.3075 | 0.3058 | 0.3265 | 0.1964 |
| place_group_only | 6.9188 | 2.4197 | 0.4069 | 2.0128 | 1.9454 | 5.1362 | 2.0761 | 4.1452 | 1.5433 | 0.2279 | 0.3252 | 0.1951 |
| place_anchor_only | 6.6196 | 2.2589 | 0.4115 | 1.8474 | 1.9475 | 4.8185 | 2.0878 | 3.9613 | 1.3322 | 0.2937 | 0.3255 | 0.1892 |
| place_no_actor_action_coupling | 6.7441 | 2.2178 | 0.4064 | 1.8114 | 1.9456 | 4.9130 | 2.0761 | 4.0550 | 1.7129 | 0.3065 | 0.3255 | 0.1958 |
| place_no_time_coupling | 6.7957 | 2.2216 | 0.4069 | 1.8147 | 1.9386 | 4.7685 | 2.0759 | 3.9180 | 1.3121 | 0.3057 | 0.3270 | 0.1979 |
| place_uncoupled_decoder | 7.0341 | 2.2233 | 0.4074 | 1.8159 | 1.9431 | 4.9771 | 2.0755 | 4.1124 | 1.7812 | 0.3061 | 0.3264 | 0.1986 |

### Comparisons

| Comparator | Model | Metric | Family | Improvement [95% interval] | mde80 | Queries | Matches |
|---|---|---|---:|---:|---:|---:|---:|
| place_group_only | place | full | 1 | +0.3581 [+0.3437, +0.3731] | 0.0211 | 79853 | 67 |
| place_group_only | place | joint | 1 | +0.3732 [+0.3580, +0.3886] | 0.0219 | 76465 | 67 |
| place_group_only | place | actor | 1 | +0.2009 [+0.1914, +0.2102] | 0.0136 | 76465 | 67 |
| place_group_only | place | team | 1 | +0.0005 [-0.0002, +0.0013] | 0.0011 | 76465 | 67 |
| place_group_only | place | within | 1 | +0.2003 [+0.1908, +0.2098] | 0.0137 | 76465 | 67 |
| place_group_only | place | action | 1 | +0.0061 [+0.0042, +0.0080] | 0.0027 | 79618 | 67 |
| place_group_only | place | clock | 1 | -0.0005 [-0.0016, +0.0008] | 0.0017 | 79853 | 67 |
| place_group_only | place | pair | 1 | +0.2299 [+0.2186, +0.2413] | 0.0162 | 76465 | 67 |
| place_group_only | place | given | 1 | +0.2357 [+0.2113, +0.2590] | 0.0343 | 4368 | 67 |
| place_anchor_only | place | full | 1 | +0.0590 [+0.0552, +0.0627] | 0.0053 | 79853 | 67 |
| place_anchor_only | place | joint | 1 | +0.0554 [+0.0514, +0.0596] | 0.0058 | 76465 | 67 |
| place_anchor_only | place | actor | 1 | +0.0401 [+0.0368, +0.0434] | 0.0047 | 76465 | 67 |
| place_anchor_only | place | team | 1 | +0.0051 [+0.0042, +0.0061] | 0.0013 | 76465 | 67 |
| place_anchor_only | place | within | 1 | +0.0349 [+0.0319, +0.0380] | 0.0043 | 76465 | 67 |
| place_anchor_only | place | action | 1 | +0.0082 [+0.0068, +0.0097] | 0.0021 | 79618 | 67 |
| place_anchor_only | place | clock | 1 | +0.0112 [+0.0089, +0.0137] | 0.0035 | 79853 | 67 |
| place_anchor_only | place | pair | 1 | +0.0460 [+0.0421, +0.0499] | 0.0055 | 76465 | 67 |
| place_anchor_only | place | given | 1 | +0.0246 [+0.0159, +0.0336] | 0.0127 | 4368 | 67 |
| place_no_actor_action_coupling | place | full | 1 | +0.1834 [+0.1773, +0.1899] | 0.0090 | 79853 | 67 |
| place_no_actor_action_coupling | place | joint | 1 | +0.1499 [+0.1442, +0.1560] | 0.0084 | 76465 | 67 |
| place_no_actor_action_coupling | place | actor | 1 | -0.0011 [-0.0024, +0.0003] | 0.0019 | 76465 | 67 |
| place_no_actor_action_coupling | place | team | 1 | +0.0001 [-0.0004, +0.0007] | 0.0008 | 76465 | 67 |
| place_no_actor_action_coupling | place | within | 1 | -0.0012 [-0.0024, +0.0000] | 0.0017 | 76465 | 67 |
| place_no_actor_action_coupling | place | action | 1 | +0.0063 [+0.0045, +0.0082] | 0.0026 | 79618 | 67 |
| place_no_actor_action_coupling | place | clock | 1 | -0.0004 [-0.0014, +0.0005] | 0.0014 | 79853 | 67 |
| place_no_actor_action_coupling | place | pair | 1 | +0.1397 [+0.1346, +0.1451] | 0.0075 | 76465 | 67 |
| place_no_actor_action_coupling | place | given | 1 | +0.4053 [+0.3849, +0.4263] | 0.0295 | 4368 | 67 |
| place_no_time_coupling | place | full | 1 | +0.2350 [+0.2255, +0.2446] | 0.0135 | 79853 | 67 |
| place_no_time_coupling | place | joint | 1 | +0.0055 [+0.0031, +0.0078] | 0.0033 | 76465 | 67 |
| place_no_time_coupling | place | actor | 1 | +0.0028 [+0.0015, +0.0041] | 0.0019 | 76465 | 67 |
| place_no_time_coupling | place | team | 1 | +0.0006 [+0.0002, +0.0011] | 0.0007 | 76465 | 67 |
| place_no_time_coupling | place | within | 1 | +0.0022 [+0.0009, +0.0034] | 0.0018 | 76465 | 67 |
| place_no_time_coupling | place | action | 1 | -0.0006 [-0.0017, +0.0005] | 0.0016 | 79618 | 67 |
| place_no_time_coupling | place | clock | 1 | -0.0007 [-0.0017, +0.0002] | 0.0014 | 79853 | 67 |
| place_no_time_coupling | place | pair | 1 | +0.0027 [+0.0008, +0.0045] | 0.0027 | 76465 | 67 |
| place_no_time_coupling | place | given | 1 | +0.0046 [-0.0016, +0.0109] | 0.0090 | 4368 | 67 |
| place_uncoupled_decoder | place | full | 1 | +0.4734 [+0.4576, +0.4894] | 0.0226 | 79853 | 67 |
| place_uncoupled_decoder | place | joint | 1 | +0.2140 [+0.2060, +0.2226] | 0.0119 | 76465 | 67 |
| place_uncoupled_decoder | place | actor | 1 | +0.0045 [+0.0028, +0.0061] | 0.0024 | 76465 | 67 |
| place_uncoupled_decoder | place | team | 1 | +0.0011 [+0.0005, +0.0017] | 0.0009 | 76465 | 67 |
| place_uncoupled_decoder | place | within | 1 | +0.0034 [+0.0019, +0.0049] | 0.0021 | 76465 | 67 |
| place_uncoupled_decoder | place | action | 1 | +0.0038 [+0.0016, +0.0061] | 0.0032 | 79618 | 67 |
| place_uncoupled_decoder | place | clock | 1 | -0.0010 [-0.0023, +0.0002] | 0.0018 | 79853 | 67 |
| place_uncoupled_decoder | place | pair | 1 | +0.1971 [+0.1896, +0.2054] | 0.0113 | 76465 | 67 |
| place_uncoupled_decoder | place | given | 1 | +0.4736 [+0.4519, +0.4953] | 0.0311 | 4368 | 67 |

### Module gains (full: loss of the variant minus loss of PLACE)

| Variant | Lower end above zero |
|---|---|
| place_group_only | yes |
| place_anchor_only | yes |
| place_no_actor_action_coupling | yes |
| place_no_time_coupling | yes |
| place_uncoupled_decoder | yes |

### Descriptive metrics (each seed scored separately, then averaged)

#### actor (76465 queries, 409 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.2188 | 30.58% | 28.52% | 0.4578 | 0.5211 |
| place_group_only | 2.4197 | 22.79% | 21.63% | 0.3615 | 0.4320 |
| place_anchor_only | 2.2589 | 29.37% | 27.31% | 0.4428 | 0.5073 |
| place_no_actor_action_coupling | 2.2178 | 30.65% | 28.54% | 0.4582 | 0.5219 |
| place_no_time_coupling | 2.2216 | 30.57% | 28.47% | 0.4576 | 0.5208 |
| place_uncoupled_decoder | 2.2233 | 30.61% | 28.38% | 0.4572 | 0.5207 |

#### action (79618 queries, 18 classes)

| Model | NLL | Top-1 | Macro-F1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9393 | 32.65% | 19.64% | 0.5147 | 0.5860 |
| place_group_only | 1.9454 | 32.52% | 19.51% | 0.5126 | 0.5844 |
| place_anchor_only | 1.9475 | 32.55% | 18.92% | 0.5127 | 0.5846 |
| place_no_actor_action_coupling | 1.9456 | 32.55% | 19.58% | 0.5132 | 0.5845 |
| place_no_time_coupling | 1.9386 | 32.70% | 19.79% | 0.5150 | 0.5861 |
| place_uncoupled_decoder | 1.9431 | 32.64% | 19.86% | 0.5138 | 0.5856 |

## Conclusions

The full event NLL difference had a positive lower limit for 5 of 5 ablations.
