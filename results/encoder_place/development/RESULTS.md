# Joint prediction with existing event encoders on the development matches

## Configuration

Training uses 832 matches across five leagues and three seeds. Each league is scored separately. NLL is in nats per query. The gain is the comparator NLL minus the model NLL. Each pair of percentages lists the comparator followed by the model. Intervals use 10,000 paired whole-match resamples with Bonferroni correction over 6 comparisons per league.

## Results

[Full-precision scores and sample sizes](scores.csv).

| League | Comparison | Encoder | Queries | Comparator NLL | Model NLL | NLL gain [95% interval] | Top-1 (%) | Macro-F1 (%) |
|---|---|---|---|---|---|---|---|---|
| England | original → joint predictor | Seq2Event | 68,088 | 2.0190 | 1.9290 | +0.0900 [+0.0846, +0.0955] | 31.38 / 33.21 | 16.97 / 20.23 |
| England | tuned → joint predictor | Seq2Event | 68,088 | 2.0164 | 1.9290 | +0.0874 [+0.0822, +0.0928] | 31.50 / 33.21 | 17.27 / 20.23 |
| England | original → joint predictor | NMSTPP | 68,088 | 2.0343 | 1.9402 | +0.0941 [+0.0888, +0.0994] | 31.26 / 32.98 | 16.70 / 19.77 |
| England | tuned → joint predictor | NMSTPP | 68,088 | 2.0345 | 1.9402 | +0.0942 [+0.0889, +0.0996] | 31.27 / 32.98 | 16.63 / 19.77 |
| England | original → joint predictor | LEM | 68,088 | 1.9593 | 1.9265 | +0.0328 [+0.0291, +0.0372] | 32.23 / 33.08 | 17.76 / 18.31 |
| England | tuned → joint predictor | LEM | 68,088 | 1.9509 | 1.9265 | +0.0244 [+0.0208, +0.0287] | 32.59 / 33.08 | 18.55 / 18.31 |
| France | original → joint predictor | Seq2Event | 73,357 | 2.0078 | 1.9283 | +0.0795 [+0.0744, +0.0846] | 32.08 / 33.17 | 16.40 / 19.16 |
| France | tuned → joint predictor | Seq2Event | 73,357 | 2.0051 | 1.9283 | +0.0768 [+0.0718, +0.0818] | 32.08 / 33.17 | 16.50 / 19.16 |
| France | original → joint predictor | NMSTPP | 73,357 | 2.0234 | 1.9399 | +0.0835 [+0.0785, +0.0888] | 31.74 / 32.90 | 15.81 / 18.63 |
| France | tuned → joint predictor | NMSTPP | 73,357 | 2.0235 | 1.9399 | +0.0836 [+0.0789, +0.0886] | 31.73 / 32.90 | 15.78 / 18.63 |
| France | original → joint predictor | LEM | 73,357 | 1.9545 | 1.9268 | +0.0277 [+0.0243, +0.0311] | 32.26 / 33.04 | 16.96 / 17.35 |
| France | tuned → joint predictor | LEM | 73,357 | 1.9475 | 1.9268 | +0.0208 [+0.0173, +0.0243] | 32.59 / 33.04 | 17.59 / 17.35 |
| Germany | original → joint predictor | Seq2Event | 57,070 | 2.0149 | 1.9288 | +0.0861 [+0.0781, +0.0944] | 31.16 / 32.87 | 16.36 / 19.63 |
| Germany | tuned → joint predictor | Seq2Event | 57,070 | 2.0119 | 1.9288 | +0.0831 [+0.0753, +0.0911] | 31.20 / 32.87 | 16.51 / 19.63 |
| Germany | original → joint predictor | NMSTPP | 57,070 | 2.0286 | 1.9391 | +0.0896 [+0.0819, +0.0974] | 30.87 / 32.60 | 16.06 / 19.17 |
| Germany | tuned → joint predictor | NMSTPP | 57,070 | 2.0285 | 1.9391 | +0.0894 [+0.0817, +0.0971] | 30.87 / 32.60 | 16.02 / 19.17 |
| Germany | original → joint predictor | LEM | 57,070 | 1.9550 | 1.9279 | +0.0271 [+0.0231, +0.0309] | 31.79 / 32.66 | 17.34 / 17.78 |
| Germany | tuned → joint predictor | LEM | 57,070 | 1.9477 | 1.9279 | +0.0198 [+0.0158, +0.0238] | 32.29 / 32.66 | 18.25 / 17.78 |
| Italy | original → joint predictor | Seq2Event | 72,047 | 1.9944 | 1.9115 | +0.0829 [+0.0776, +0.0884] | 32.32 / 33.46 | 16.58 / 19.56 |
| Italy | tuned → joint predictor | Seq2Event | 72,047 | 1.9913 | 1.9115 | +0.0799 [+0.0746, +0.0853] | 32.41 / 33.46 | 16.87 / 19.56 |
| Italy | original → joint predictor | NMSTPP | 72,047 | 2.0101 | 1.9230 | +0.0872 [+0.0818, +0.0929] | 32.14 / 33.16 | 16.35 / 19.07 |
| Italy | tuned → joint predictor | NMSTPP | 72,047 | 2.0105 | 1.9230 | +0.0876 [+0.0823, +0.0931] | 32.10 / 33.16 | 16.21 / 19.07 |
| Italy | original → joint predictor | LEM | 72,047 | 1.9378 | 1.9091 | +0.0287 [+0.0257, +0.0317] | 32.73 / 33.39 | 17.62 / 17.92 |
| Italy | tuned → joint predictor | LEM | 72,047 | 1.9306 | 1.9091 | +0.0215 [+0.0186, +0.0244] | 33.00 / 33.39 | 18.26 / 17.92 |
| Spain | original → joint predictor | Seq2Event | 68,720 | 2.0337 | 1.9523 | +0.0813 [+0.0762, +0.0873] | 30.49 / 31.79 | 16.35 / 19.43 |
| Spain | tuned → joint predictor | Seq2Event | 68,720 | 2.0307 | 1.9523 | +0.0784 [+0.0732, +0.0843] | 30.60 / 31.79 | 16.61 / 19.43 |
| Spain | original → joint predictor | NMSTPP | 68,720 | 2.0471 | 1.9630 | +0.0841 [+0.0790, +0.0899] | 30.35 / 31.59 | 16.04 / 18.96 |
| Spain | tuned → joint predictor | NMSTPP | 68,720 | 2.0478 | 1.9630 | +0.0848 [+0.0795, +0.0908] | 30.32 / 31.59 | 15.92 / 18.96 |
| Spain | original → joint predictor | LEM | 68,720 | 1.9762 | 1.9497 | +0.0265 [+0.0227, +0.0304] | 31.02 / 31.73 | 17.25 / 17.84 |
| Spain | tuned → joint predictor | LEM | 68,720 | 1.9694 | 1.9497 | +0.0197 [+0.0160, +0.0236] | 31.37 / 31.73 | 17.96 / 17.84 |

## Conclusions

The adjusted lower limit for the NLL gain exceeded zero in 30 of 30 comparisons.
