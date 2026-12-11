# Player information in existing event models on the development matches

## Configuration

Training uses 832 matches across five leagues and three seeds. Each league is scored separately. NLL is in nats per query. The gain is the comparator NLL minus the model NLL. Each pair of percentages lists the comparator followed by the model. The comparisons are descriptive.

## Results

[Full-precision scores and sample sizes](scores.csv).

| League | Comparison | Encoder | Queries | Comparator NLL | Model NLL | NLL gain | Top-1 (%) | Macro-F1 (%) |
|---|---|---|---|---|---|---|---|---|
| England | tuned → player-informed | Seq2Event | 68,088 | 2.0164 | 2.0057 | +0.0108 | 31.50 / 31.62 | 17.27 / 17.49 |
| England | tuned → player-informed | NMSTPP | 68,088 | 2.0345 | 2.0232 | +0.0112 | 31.27 / 31.39 | 16.63 / 16.86 |
| England | tuned → player-informed | LEM | 68,088 | 1.9509 | 1.9459 | +0.0051 | 32.59 / 32.66 | 18.55 / 18.32 |
| France | tuned → player-informed | Seq2Event | 73,357 | 2.0051 | 1.9947 | +0.0105 | 32.08 / 32.23 | 16.50 / 16.78 |
| France | tuned → player-informed | NMSTPP | 73,357 | 2.0235 | 2.0128 | +0.0107 | 31.73 / 31.94 | 15.78 / 16.02 |
| France | tuned → player-informed | LEM | 73,357 | 1.9475 | 1.9427 | +0.0048 | 32.59 / 32.78 | 17.59 / 17.47 |
| Germany | tuned → player-informed | Seq2Event | 57,070 | 2.0119 | 2.0064 | +0.0055 | 31.20 / 31.19 | 16.51 / 16.75 |
| Germany | tuned → player-informed | NMSTPP | 57,070 | 2.0285 | 2.0232 | +0.0052 | 30.87 / 30.92 | 16.02 / 16.19 |
| Germany | tuned → player-informed | LEM | 57,070 | 1.9477 | 1.9460 | +0.0017 | 32.29 / 32.30 | 18.25 / 18.08 |
| Italy | tuned → player-informed | Seq2Event | 72,047 | 1.9913 | 1.9821 | +0.0092 | 32.41 / 32.40 | 16.87 / 16.92 |
| Italy | tuned → player-informed | NMSTPP | 72,047 | 2.0105 | 2.0017 | +0.0089 | 32.10 / 32.16 | 16.21 / 16.40 |
| Italy | tuned → player-informed | LEM | 72,047 | 1.9306 | 1.9277 | +0.0029 | 33.00 / 33.06 | 18.26 / 18.01 |
| Spain | tuned → player-informed | Seq2Event | 68,720 | 2.0307 | 2.0197 | +0.0110 | 30.60 / 30.75 | 16.61 / 16.90 |
| Spain | tuned → player-informed | NMSTPP | 68,720 | 2.0478 | 2.0355 | +0.0122 | 30.32 / 30.58 | 15.92 / 16.32 |
| Spain | tuned → player-informed | LEM | 68,720 | 1.9694 | 1.9646 | +0.0048 | 31.37 / 31.44 | 17.96 / 17.75 |

## Conclusions

Player-informed models reduced action NLL in 15 of 15 comparisons.
