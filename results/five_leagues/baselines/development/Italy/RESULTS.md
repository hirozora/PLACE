# Actor and action baselines · Italy

## Configuration

The pooled training scope contains 832 matches. The development games are 264–321. Action uses 72,047 unique targets. Actor and joint scores use 69,229 named targets with known zones. Scores are averaged over three seeds.

Top-1 and macro-F1 are percentages. Macro-F1 uses the observed player identities or the 18 action classes. nDCG uses the rank of the observed outcome.

## Results

### Actor

| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1010 | 33.25 | 30.51 | 0.4942 | 0.5556 |
| role_prior | 2.9306 | 8.06 | 1.76 | 0.1679 | 0.2300 |
| recency | 3.0855 | 10.22 | 8.99 | 0.1957 | 0.2343 |
| logit_distance | 2.8206 | 11.92 | 10.01 | 0.2392 | 0.3098 |
| logit_transition | 2.8151 | 13.94 | 10.61 | 0.2644 | 0.3302 |
| logit_features | 2.6695 | 19.88 | 17.39 | 0.3333 | 0.3949 |
| feature_gbdt | 2.2409 | 29.33 | 26.13 | 0.4476 | 0.5132 |

### Action

| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.8879 | 34.05 | 21.02 | 0.5327 | 0.6024 |
| seq2event | 1.9944 | 32.32 | 16.58 | 0.5061 | 0.5773 |
| seq2event_tuned | 1.9913 | 32.41 | 16.87 | 0.5070 | 0.5781 |
| seq2event_player | 1.9821 | 32.40 | 16.92 | 0.5101 | 0.5798 |
| nmstpp | 2.0101 | 32.14 | 16.35 | 0.5008 | 0.5730 |
| nmstpp_tuned | 2.0105 | 32.10 | 16.21 | 0.5005 | 0.5727 |
| nmstpp_player | 2.0017 | 32.16 | 16.40 | 0.5041 | 0.5746 |
| lem | 1.9378 | 32.73 | 17.62 | 0.5170 | 0.5887 |
| lem_tuned | 1.9306 | 33.00 | 18.26 | 0.5193 | 0.5910 |
| lem_player | 1.9277 | 33.06 | 18.01 | 0.5208 | 0.5913 |

## Conclusions

Among the baselines, `feature_gbdt` had the lowest actor NLL and `lem_player` the lowest action NLL.
