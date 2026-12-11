# Actor and action baselines · England

## Configuration

The pooled training scope contains 832 matches. The development games are 266–322. Action uses 68,088 unique targets. Actor and joint scores use 65,436 named targets with known zones. Scores are averaged over three seeds.

Top-1 and macro-F1 are percentages. Macro-F1 uses the observed player identities or the 18 action classes. nDCG uses the rank of the observed outcome.

## Results

### Actor

| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1453 | 32.27 | 30.12 | 0.4802 | 0.5423 |
| role_prior | 2.9579 | 8.21 | 1.81 | 0.1741 | 0.2339 |
| recency | 3.0793 | 10.69 | 9.63 | 0.1999 | 0.2411 |
| logit_distance | 2.8458 | 11.69 | 9.92 | 0.2333 | 0.3035 |
| logit_transition | 2.8472 | 13.48 | 10.87 | 0.2552 | 0.3170 |
| logit_features | 2.7131 | 19.12 | 16.83 | 0.3194 | 0.3794 |
| feature_gbdt | 2.2786 | 28.59 | 26.35 | 0.4373 | 0.5028 |

### Action

| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9045 | 33.63 | 21.57 | 0.5251 | 0.5959 |
| seq2event | 2.0190 | 31.38 | 16.97 | 0.4930 | 0.5654 |
| seq2event_tuned | 2.0164 | 31.50 | 17.27 | 0.4938 | 0.5664 |
| seq2event_player | 2.0057 | 31.62 | 17.49 | 0.4976 | 0.5687 |
| nmstpp | 2.0343 | 31.26 | 16.70 | 0.4880 | 0.5616 |
| nmstpp_tuned | 2.0345 | 31.27 | 16.63 | 0.4880 | 0.5617 |
| nmstpp_player | 2.0232 | 31.39 | 16.86 | 0.4924 | 0.5643 |
| lem | 1.9593 | 32.23 | 17.76 | 0.5087 | 0.5810 |
| lem_tuned | 1.9509 | 32.59 | 18.55 | 0.5115 | 0.5836 |
| lem_player | 1.9459 | 32.66 | 18.32 | 0.5130 | 0.5846 |

## Conclusions

Among the baselines, `feature_gbdt` had the lowest actor NLL and `lem_player` the lowest action NLL.
