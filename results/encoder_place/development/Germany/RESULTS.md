# Joint player and action prediction with existing event encoders · Germany

## Configuration

The pooled training scope contains 832 matches. The development games are 214–259. Action uses 57,070 unique targets. Actor and joint scores use 54,965 named targets with known zones. Scores are averaged over three seeds.

Action NLL gains use 10,000 paired whole-match resamples and a Bonferroni family of six comparisons. Full PLACE comparisons are descriptive.

## Results

| Native predictor | Encoder with PLACE | Action NLL gain [95% interval] |
|---|---|---:|
| seq2event | seq2event_place | +0.0861 [+0.0781, +0.0944] |
| seq2event_tuned | seq2event_place | +0.0831 [+0.0753, +0.0911] |
| nmstpp | nmstpp_place | +0.0896 [+0.0819, +0.0974] |
| nmstpp_tuned | nmstpp_place | +0.0894 [+0.0817, +0.0971] |
| lem | lem_place | +0.0271 [+0.0231, +0.0309] |
| lem_tuned | lem_place | +0.0198 [+0.0158, +0.0238] |

| Model | Actor NLL | Action NLL | Actor–zone–action NLL |
|---|---:|---:|---:|
| place | 2.1643 | 1.9064 | 4.6425 |
| seq2event_place | 2.1930 | 1.9288 | 4.6941 |
| nmstpp_place | 2.2166 | 1.9391 | 4.7557 |
| lem_place | 2.2007 | 1.9279 | 4.7203 |

| Encoder minus full PLACE | Actor NLL | Action NLL | Joint NLL |
|---|---:|---:|---:|
| seq2event | +0.0287 | +0.0224 | +0.0516 |
| nmstpp | +0.0523 | +0.0327 | +0.1132 |
| lem | +0.0363 | +0.0216 | +0.0778 |

## Conclusions

The adjusted lower limit for the action NLL gain exceeded zero in 6 of six comparisons.
