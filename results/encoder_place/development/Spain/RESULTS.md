# Joint player and action prediction with existing event encoders · Spain

## Configuration

The pooled training scope contains 832 matches. The development games are 266–322. Action uses 68,720 unique targets. Actor and joint scores use 65,947 named targets with known zones. Scores are averaged over three seeds.

Action NLL gains use 10,000 paired whole-match resamples and a Bonferroni family of six comparisons. Full PLACE comparisons are descriptive.

## Results

| Native predictor | Encoder with PLACE | Action NLL gain [95% interval] |
|---|---|---:|
| seq2event | seq2event_place | +0.0813 [+0.0762, +0.0873] |
| seq2event_tuned | seq2event_place | +0.0784 [+0.0732, +0.0843] |
| nmstpp | nmstpp_place | +0.0841 [+0.0790, +0.0899] |
| nmstpp_tuned | nmstpp_place | +0.0848 [+0.0795, +0.0908] |
| lem | lem_place | +0.0265 [+0.0227, +0.0304] |
| lem_tuned | lem_place | +0.0197 [+0.0160, +0.0236] |

| Model | Actor NLL | Action NLL | Actor–zone–action NLL |
|---|---:|---:|---:|
| place | 2.1246 | 1.9277 | 4.5783 |
| seq2event_place | 2.1511 | 1.9523 | 4.6266 |
| nmstpp_place | 2.1766 | 1.9630 | 4.6921 |
| lem_place | 2.1626 | 1.9497 | 4.6570 |

| Encoder minus full PLACE | Actor NLL | Action NLL | Joint NLL |
|---|---:|---:|---:|
| seq2event | +0.0265 | +0.0246 | +0.0484 |
| nmstpp | +0.0520 | +0.0353 | +0.1139 |
| lem | +0.0381 | +0.0220 | +0.0787 |

## Conclusions

The adjusted lower limit for the action NLL gain exceeded zero in 6 of six comparisons.
