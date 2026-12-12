# Next actor and next action on the sealed matches

## Configuration

Training uses 832 matches across five leagues and three seeds. Each league is scored separately. NLL is in nats per query. The gain is the comparator NLL minus the model NLL. Each pair of percentages lists the comparator followed by the model. Intervals use 100,000 paired whole-match resamples with Bonferroni correction over 2 comparisons per league.

## Results

[Full-precision scores and sample sizes](scores.csv).

| League | Endpoint | Comparator | Queries | Comparator NLL | Model NLL | NLL gain [95% interval] | Top-1 (%) | Macro-F1 (%) |
|---|---|---|---|---|---|---|---|---|
| England | Actor | Feature GBDT | 66,227 | 2.2599 | 2.1296 | +0.1303 [+0.1239, +0.1363] | 28.99 / 32.75 | 26.14 / 30.15 |
| England | Action | Player-informed LEM | 68,686 | 1.9316 | 1.8917 | +0.0399 [+0.0371, +0.0428] | 33.06 / 34.04 | 18.30 / 21.65 |
| France | Actor | Feature GBDT | 66,916 | 2.2347 | 2.0961 | +0.1386 [+0.1321, +0.1454] | 30.10 / 33.80 | 27.51 / 30.96 |
| France | Action | Player-informed LEM | 69,554 | 1.9386 | 1.9009 | +0.0377 [+0.0349, +0.0406] | 32.58 / 33.45 | 17.66 / 20.91 |
| Germany | Actor | Feature GBDT | 52,704 | 2.2863 | 2.1418 | +0.1444 [+0.1369, +0.1517] | 28.96 / 32.96 | 26.36 / 30.33 |
| Germany | Action | Player-informed LEM | 54,819 | 1.9563 | 1.9132 | +0.0430 [+0.0400, +0.0460] | 32.24 / 33.16 | 18.23 / 21.48 |
| Italy | Actor | Feature GBDT | 66,947 | 2.2479 | 2.1157 | +0.1323 [+0.1251, +0.1393] | 29.34 / 32.79 | 26.06 / 30.56 |
| Italy | Action | Player-informed LEM | 69,823 | 1.9388 | 1.8993 | +0.0396 [+0.0368, +0.0423] | 32.79 / 33.76 | 17.98 / 21.22 |
| Spain | Actor | Feature GBDT | 66,414 | 2.2470 | 2.1217 | +0.1253 [+0.1172, +0.1335] | 29.68 / 33.04 | 27.35 / 31.22 |
| Spain | Action | Player-informed LEM | 69,267 | 1.9460 | 1.9099 | +0.0362 [+0.0334, +0.0391] | 32.20 / 33.15 | 17.78 / 21.02 |

## Conclusions

The adjusted lower limit for the NLL gain exceeded zero in 10 of 10 comparisons.
