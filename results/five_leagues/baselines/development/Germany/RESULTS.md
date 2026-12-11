# Actor and action baselines · Germany

## Configuration

The pooled training scope contains 832 matches. The development games are 214–259. Action uses 57,070 unique targets. Actor and joint scores use 54,965 named targets with known zones. Scores are averaged over three seeds.

Top-1 and macro-F1 are percentages. Macro-F1 uses the observed player identities or the 18 action classes. nDCG uses the rank of the observed outcome.

## Results

### Actor

| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1643 | 32.40 | 30.32 | 0.4774 | 0.5388 |
| role_prior | 2.9651 | 7.59 | 2.01 | 0.1592 | 0.2168 |
| recency | 3.0890 | 10.41 | 9.54 | 0.1957 | 0.2350 |
| logit_distance | 2.8538 | 11.79 | 10.24 | 0.2321 | 0.2990 |
| logit_transition | 2.8647 | 13.12 | 10.95 | 0.2508 | 0.3111 |
| logit_features | 2.7282 | 18.70 | 16.88 | 0.3165 | 0.3752 |
| feature_gbdt | 2.3042 | 28.37 | 26.05 | 0.4301 | 0.4946 |

### Action

| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9064 | 33.28 | 21.22 | 0.5231 | 0.5956 |
| seq2event | 2.0149 | 31.16 | 16.36 | 0.4938 | 0.5665 |
| seq2event_tuned | 2.0119 | 31.20 | 16.51 | 0.4946 | 0.5673 |
| seq2event_player | 2.0064 | 31.19 | 16.75 | 0.4965 | 0.5690 |
| nmstpp | 2.0286 | 30.87 | 16.06 | 0.4887 | 0.5629 |
| nmstpp_tuned | 2.0285 | 30.87 | 16.02 | 0.4889 | 0.5632 |
| nmstpp_player | 2.0232 | 30.92 | 16.19 | 0.4906 | 0.5644 |
| lem | 1.9550 | 31.79 | 17.34 | 0.5082 | 0.5813 |
| lem_tuned | 1.9477 | 32.29 | 18.25 | 0.5115 | 0.5849 |
| lem_player | 1.9460 | 32.30 | 18.08 | 0.5112 | 0.5850 |

## Conclusions

Among the baselines, `feature_gbdt` had the lowest actor NLL and `lem_player` the lowest action NLL.
