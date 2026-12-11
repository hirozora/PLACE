# Next actor and next action on the development matches

## Configuration

Training uses 832 matches across five leagues and three seeds. Each league is scored separately. NLL is in nats per query. The gain is the comparator NLL minus the model NLL. Each pair of percentages lists the comparator followed by the model. Intervals use 10,000 paired whole-match resamples with Bonferroni correction over 2 comparisons per league.

## Results

[Full-precision scores and sample sizes](scores.csv).

| League | Endpoint | Comparator | Queries | Comparator NLL | Model NLL | NLL gain [95% interval] | Top-1 (%) | Macro-F1 (%) |
|---|---|---|---|---|---|---|---|---|
| England | Actor | Feature GBDT | 65,436 | 2.2786 | 2.1453 | +0.1333 [+0.1272, +0.1393] | 28.59 / 32.27 | 26.35 / 30.12 |
| England | Action | Player-informed LEM | 68,088 | 1.9459 | 1.9045 | +0.0414 [+0.0382, +0.0446] | 32.66 / 33.63 | 18.32 / 21.57 |
| France | Actor | Feature GBDT | 70,488 | 2.2369 | 2.1068 | +0.1301 [+0.1224, +0.1375] | 29.99 / 33.31 | 27.42 / 30.63 |
| France | Action | Player-informed LEM | 73,357 | 1.9427 | 1.9058 | +0.0369 [+0.0342, +0.0398] | 32.78 / 33.59 | 17.47 / 20.28 |
| Germany | Actor | Feature GBDT | 54,965 | 2.3042 | 2.1643 | +0.1399 [+0.1300, +0.1481] | 28.37 / 32.40 | 26.05 / 30.32 |
| Germany | Action | Player-informed LEM | 57,070 | 1.9460 | 1.9064 | +0.0396 [+0.0362, +0.0430] | 32.30 / 33.28 | 18.08 / 21.22 |
| Italy | Actor | Feature GBDT | 69,229 | 2.2409 | 2.1010 | +0.1399 [+0.1340, +0.1460] | 29.33 / 33.25 | 26.13 / 30.51 |
| Italy | Action | Player-informed LEM | 72,047 | 1.9277 | 1.8879 | +0.0398 [+0.0371, +0.0426] | 33.06 / 34.05 | 18.01 / 21.02 |
| Spain | Actor | Feature GBDT | 65,947 | 2.2514 | 2.1246 | +0.1268 [+0.1205, +0.1332] | 29.35 / 32.90 | 26.32 / 30.76 |
| Spain | Action | Player-informed LEM | 68,720 | 1.9646 | 1.9277 | +0.0369 [+0.0335, +0.0403] | 31.44 / 32.38 | 17.75 / 21.04 |

## Conclusions

The adjusted lower limit for the NLL gain exceeded zero in 10 of 10 comparisons.
