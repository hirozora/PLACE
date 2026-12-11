# Joint player and action prediction with existing event encoders · England

## Configuration

The pooled training scope contains 832 matches. The development games are 266–322. Action uses 68,088 unique targets. Actor and joint scores use 65,436 named targets with known zones. Scores are averaged over three seeds.

Action NLL gains use 10,000 paired whole-match resamples and a Bonferroni family of six comparisons. Full PLACE comparisons are descriptive.

## Results

| Native predictor | Encoder with PLACE | Action NLL gain [95% interval] |
|---|---|---:|
| seq2event | seq2event_place | +0.0900 [+0.0846, +0.0955] |
| seq2event_tuned | seq2event_place | +0.0874 [+0.0822, +0.0928] |
| nmstpp | nmstpp_place | +0.0941 [+0.0888, +0.0994] |
| nmstpp_tuned | nmstpp_place | +0.0942 [+0.0889, +0.0996] |
| lem | lem_place | +0.0328 [+0.0291, +0.0372] |
| lem_tuned | lem_place | +0.0244 [+0.0208, +0.0287] |

| Model | Actor NLL | Action NLL | Actor–zone–action NLL |
|---|---:|---:|---:|
| place | 2.1453 | 1.9045 | 4.5852 |
| seq2event_place | 2.1743 | 1.9290 | 4.6393 |
| nmstpp_place | 2.1993 | 1.9402 | 4.7030 |
| lem_place | 2.1842 | 1.9265 | 4.6664 |

| Encoder minus full PLACE | Actor NLL | Action NLL | Joint NLL |
|---|---:|---:|---:|
| seq2event | +0.0290 | +0.0245 | +0.0541 |
| nmstpp | +0.0540 | +0.0357 | +0.1178 |
| lem | +0.0389 | +0.0220 | +0.0812 |

## Conclusions

The adjusted lower limit for the action NLL gain exceeded zero in 6 of six comparisons.
