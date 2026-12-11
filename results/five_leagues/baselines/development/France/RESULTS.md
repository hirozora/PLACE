# Actor and action baselines · France

## Configuration

The pooled training scope contains 832 matches. The development games are 262–321. Action uses 73,357 unique targets. Actor and joint scores use 70,488 named targets with known zones. Scores are averaged over three seeds.

Top-1 and macro-F1 are percentages. Macro-F1 uses the observed player identities or the 18 action classes. nDCG uses the rank of the observed outcome.

## Results

### Actor

| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 2.1068 | 33.31 | 30.63 | 0.4912 | 0.5534 |
| role_prior | 2.9282 | 9.01 | 1.95 | 0.1821 | 0.2415 |
| recency | 3.0752 | 10.66 | 9.89 | 0.2047 | 0.2444 |
| logit_distance | 2.8131 | 12.28 | 10.66 | 0.2425 | 0.3134 |
| logit_transition | 2.8183 | 14.11 | 11.16 | 0.2658 | 0.3290 |
| logit_features | 2.6646 | 20.25 | 17.70 | 0.3349 | 0.3966 |
| feature_gbdt | 2.2369 | 29.99 | 27.42 | 0.4503 | 0.5161 |

### Action

| Model | NLL | Top-1 (%) | Macro-F1 (%) | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| place | 1.9058 | 33.59 | 20.28 | 0.5262 | 0.5965 |
| seq2event | 2.0078 | 32.08 | 16.40 | 0.5018 | 0.5738 |
| seq2event_tuned | 2.0051 | 32.08 | 16.50 | 0.5027 | 0.5743 |
| seq2event_player | 1.9947 | 32.23 | 16.78 | 0.5062 | 0.5768 |
| nmstpp | 2.0234 | 31.74 | 15.81 | 0.4966 | 0.5688 |
| nmstpp_tuned | 2.0235 | 31.73 | 15.78 | 0.4971 | 0.5691 |
| nmstpp_player | 2.0128 | 31.94 | 16.02 | 0.5007 | 0.5719 |
| lem | 1.9545 | 32.26 | 16.96 | 0.5112 | 0.5828 |
| lem_tuned | 1.9475 | 32.59 | 17.59 | 0.5134 | 0.5850 |
| lem_player | 1.9427 | 32.78 | 17.47 | 0.5155 | 0.5864 |

## Conclusions

Among the baselines, `feature_gbdt` had the lowest actor NLL and `lem_player` the lowest action NLL.
