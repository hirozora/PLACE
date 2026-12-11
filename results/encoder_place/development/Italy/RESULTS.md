# Joint player and action prediction with existing event encoders · Italy

## Configuration

The pooled training scope contains 832 matches. The development games are 264–321. Action uses 72,047 unique targets. Actor and joint scores use 69,229 named targets with known zones. Scores are averaged over three seeds.

Action NLL gains use 10,000 paired whole-match resamples and a Bonferroni family of six comparisons. Full PLACE comparisons are descriptive.

## Results

| Native predictor | Encoder with PLACE | Action NLL gain [95% interval] |
|---|---|---:|
| seq2event | seq2event_place | +0.0829 [+0.0776, +0.0884] |
| seq2event_tuned | seq2event_place | +0.0799 [+0.0746, +0.0853] |
| nmstpp | nmstpp_place | +0.0872 [+0.0818, +0.0929] |
| nmstpp_tuned | nmstpp_place | +0.0876 [+0.0823, +0.0931] |
| lem | lem_place | +0.0287 [+0.0257, +0.0317] |
| lem_tuned | lem_place | +0.0215 [+0.0186, +0.0244] |

| Model | Actor NLL | Action NLL | Actor–zone–action NLL |
|---|---:|---:|---:|
| place | 2.1010 | 1.8879 | 4.5147 |
| seq2event_place | 2.1288 | 1.9115 | 4.5638 |
| nmstpp_place | 2.1547 | 1.9230 | 4.6306 |
| lem_place | 2.1387 | 1.9091 | 4.5940 |

| Encoder minus full PLACE | Actor NLL | Action NLL | Joint NLL |
|---|---:|---:|---:|
| seq2event | +0.0278 | +0.0236 | +0.0491 |
| nmstpp | +0.0537 | +0.0351 | +0.1159 |
| lem | +0.0377 | +0.0212 | +0.0793 |

## Conclusions

The adjusted lower limit for the action NLL gain exceeded zero in 6 of six comparisons.
