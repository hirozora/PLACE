# Actor and action baselines · Spain

## Configuration

The pooled training scope contains 832 matches. The development games are 266–322. Action uses 68,720 unique targets. Actor and joint scores use 65,947 named targets with known zones. Scores are averaged over three seeds.

Top-1 and macro-F1 are percentages. Macro-F1 uses the observed player identities or the 18 action classes. nDCG uses the rank of the observed outcome.

## Results

### Actor

| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1246 | 32.90 | 30.76 | 0.4885 | 0.5499 |
| role_prior | 2.9337 | 9.33 | 2.13 | 0.1803 | 0.2428 |
| recency | 3.0869 | 10.23 | 8.98 | 0.1966 | 0.2346 |
| logit_distance | 2.8221 | 11.86 | 10.15 | 0.2373 | 0.3083 |
| logit_transition | 2.8349 | 13.33 | 10.10 | 0.2548 | 0.3192 |
| logit_features | 2.6848 | 19.74 | 17.05 | 0.3279 | 0.3876 |
| feature_gbdt | 2.2514 | 29.35 | 26.32 | 0.4451 | 0.5110 |

### Action

| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9277 | 32.38 | 21.04 | 0.5164 | 0.5884 |
| seq2event | 2.0337 | 30.49 | 16.35 | 0.4879 | 0.5616 |
| seq2event_tuned | 2.0307 | 30.60 | 16.61 | 0.4888 | 0.5626 |
| seq2event_player | 2.0197 | 30.75 | 16.90 | 0.4929 | 0.5653 |
| nmstpp | 2.0471 | 30.35 | 16.04 | 0.4834 | 0.5580 |
| nmstpp_tuned | 2.0478 | 30.32 | 15.92 | 0.4831 | 0.5577 |
| nmstpp_player | 2.0355 | 30.58 | 16.32 | 0.4887 | 0.5619 |
| lem | 1.9762 | 31.02 | 17.25 | 0.4996 | 0.5735 |
| lem_tuned | 1.9694 | 31.37 | 17.96 | 0.5021 | 0.5763 |
| lem_player | 1.9646 | 31.44 | 17.75 | 0.5039 | 0.5775 |

## Conclusions

Among the baselines, `feature_gbdt` had the lowest actor NLL and `lem_player` the lowest action NLL.
