# Joint player and action prediction with existing event encoders · France

## Configuration

The pooled training scope contains 832 matches. The development games are 262–321. Action uses 73,357 unique targets. Actor and joint scores use 70,488 named targets with known zones. Scores are averaged over three seeds.

Action NLL gains use 10,000 paired whole-match resamples and a Bonferroni family of six comparisons. Full PLACE comparisons are descriptive.

## Results

| Native predictor | Encoder with PLACE | Action NLL gain [95% interval] |
|---|---|---:|
| seq2event | seq2event_place | +0.0795 [+0.0744, +0.0846] |
| seq2event_tuned | seq2event_place | +0.0768 [+0.0718, +0.0818] |
| nmstpp | nmstpp_place | +0.0835 [+0.0785, +0.0888] |
| nmstpp_tuned | nmstpp_place | +0.0836 [+0.0789, +0.0886] |
| lem | lem_place | +0.0277 [+0.0243, +0.0311] |
| lem_tuned | lem_place | +0.0208 [+0.0173, +0.0243] |

| Model | Actor NLL | Action NLL | Actor–zone–action NLL |
|---|---:|---:|---:|
| place | 2.1068 | 1.9058 | 4.5451 |
| seq2event_place | 2.1316 | 1.9283 | 4.5906 |
| nmstpp_place | 2.1560 | 1.9399 | 4.6545 |
| lem_place | 2.1435 | 1.9268 | 4.6208 |

| Encoder minus full PLACE | Actor NLL | Action NLL | Joint NLL |
|---|---:|---:|---:|
| seq2event | +0.0248 | +0.0225 | +0.0456 |
| nmstpp | +0.0492 | +0.0341 | +0.1095 |
| lem | +0.0367 | +0.0210 | +0.0757 |

## Conclusions

The adjusted lower limit for the action NLL gain exceeded zero in 6 of six comparisons.
