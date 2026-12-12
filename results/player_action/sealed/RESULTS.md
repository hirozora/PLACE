# Joint and two-stage player–action forecasts on the sealed matches

## Configuration

Training uses 832 matches across five leagues and three seeds. Each league is scored separately. NLL is in nats per query. The gain is the comparator NLL minus the model NLL. Each pair of percentages lists the comparator followed by the model. Intervals use 100,000 paired whole-match resamples with Bonferroni correction over 6 comparisons per league.

## Results

[Full-precision scores and sample sizes](scores.csv).

| League | Endpoint | Comparator | Queries | Comparator NLL | Model NLL | NLL gain [95% interval] | Top-1 (%) |
|---|---|---|---|---|---|---|---|
| England | Actor and action | Independent product | 66,227 | 4.1836 | 3.7753 | +0.4083 [+0.3916, +0.4253] | 11.37 / 14.47 |
| England | Actor and action | Product of PLACE marginals | 66,227 | 4.0176 | 3.7753 | +0.2423 [+0.2293, +0.2563] | 13.31 / 14.47 |
| England | Actor and action | Two-stage model | 66,227 | 3.9467 | 3.7753 | +0.1714 [+0.1621, +0.1803] | 12.65 / 14.47 |
| England | Actor given action | Independent product | 3,598 | 1.8964 | 1.2690 | +0.6273 [+0.5882, +0.6672] | 43.89 / 55.49 |
| England | Actor given action | Product of PLACE marginals | 3,598 | 1.8150 | 1.2690 | +0.5460 [+0.5165, +0.5762] | 45.01 / 55.49 |
| England | Actor given action | Two-stage model | 3,598 | 1.3761 | 1.2690 | +0.1071 [+0.0791, +0.1354] | 53.21 / 55.49 |
| France | Actor and action | Independent product | 66,916 | 4.1675 | 3.7603 | +0.4072 [+0.3905, +0.4243] | 11.23 / 14.26 |
| France | Actor and action | Product of PLACE marginals | 66,916 | 3.9952 | 3.7603 | +0.2348 [+0.2245, +0.2452] | 13.12 / 14.26 |
| France | Actor and action | Two-stage model | 66,916 | 3.9367 | 3.7603 | +0.1764 [+0.1652, +0.1881] | 12.54 / 14.26 |
| France | Actor given action | Independent product | 3,888 | 1.8765 | 1.2258 | +0.6507 [+0.6205, +0.6815] | 44.54 / 55.54 |
| France | Actor given action | Product of PLACE marginals | 3,888 | 1.7764 | 1.2258 | +0.5506 [+0.5261, +0.5762] | 46.45 / 55.54 |
| France | Actor given action | Two-stage model | 3,888 | 1.3386 | 1.2258 | +0.1127 [+0.0914, +0.1339] | 53.30 / 55.54 |
| Germany | Actor and action | Independent product | 52,704 | 4.2338 | 3.8149 | +0.4189 [+0.4041, +0.4331] | 10.94 / 14.08 |
| Germany | Actor and action | Product of PLACE marginals | 52,704 | 4.0502 | 3.8149 | +0.2353 [+0.2222, +0.2485] | 12.94 / 14.08 |
| Germany | Actor and action | Two-stage model | 52,704 | 4.0071 | 3.8149 | +0.1922 [+0.1824, +0.2019] | 12.06 / 14.08 |
| Germany | Actor given action | Independent product | 3,002 | 1.9054 | 1.2785 | +0.6268 [+0.5893, +0.6655] | 43.52 / 54.52 |
| Germany | Actor given action | Product of PLACE marginals | 3,002 | 1.8151 | 1.2785 | +0.5366 [+0.5030, +0.5715] | 46.40 / 54.52 |
| Germany | Actor given action | Two-stage model | 3,002 | 1.3769 | 1.2785 | +0.0983 [+0.0659, +0.1316] | 53.15 / 54.52 |
| Italy | Actor and action | Independent product | 66,947 | 4.1763 | 3.7784 | +0.3979 [+0.3838, +0.4121] | 11.08 / 14.00 |
| Italy | Actor and action | Product of PLACE marginals | 66,947 | 4.0088 | 3.7784 | +0.2305 [+0.2198, +0.2418] | 13.05 / 14.00 |
| Italy | Actor and action | Two-stage model | 66,947 | 3.9513 | 3.7784 | +0.1729 [+0.1626, +0.1833] | 12.25 / 14.00 |
| Italy | Actor given action | Independent product | 3,664 | 1.8806 | 1.2365 | +0.6440 [+0.6075, +0.6801] | 44.36 / 55.56 |
| Italy | Actor given action | Product of PLACE marginals | 3,664 | 1.7997 | 1.2365 | +0.5632 [+0.5332, +0.5929] | 46.50 / 55.56 |
| Italy | Actor given action | Two-stage model | 3,664 | 1.3532 | 1.2365 | +0.1167 [+0.0905, +0.1435] | 53.52 / 55.56 |
| Spain | Actor and action | Independent product | 66,414 | 4.1827 | 3.7891 | +0.3936 [+0.3718, +0.4155] | 10.93 / 13.89 |
| Spain | Actor and action | Product of PLACE marginals | 66,414 | 4.0257 | 3.7891 | +0.2366 [+0.2226, +0.2506] | 12.89 / 13.89 |
| Spain | Actor and action | Two-stage model | 66,414 | 3.9526 | 3.7891 | +0.1635 [+0.1507, +0.1770] | 12.26 / 13.89 |
| Spain | Actor given action | Independent product | 3,831 | 1.9101 | 1.2660 | +0.6441 [+0.6030, +0.6827] | 43.55 / 55.16 |
| Spain | Actor given action | Product of PLACE marginals | 3,831 | 1.8283 | 1.2660 | +0.5623 [+0.5304, +0.5946] | 45.72 / 55.16 |
| Spain | Actor given action | Two-stage model | 3,831 | 1.3621 | 1.2660 | +0.0961 [+0.0715, +0.1202] | 53.87 / 55.16 |

## Conclusions

The adjusted lower limit for the NLL gain exceeded zero in 30 of 30 comparisons.
