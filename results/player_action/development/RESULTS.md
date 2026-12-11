# Joint and two-stage player–action forecasts on the development matches

## Configuration

Training uses 832 matches across five leagues and three seeds. Each league is scored separately. NLL is in nats per query. The gain is the comparator NLL minus the model NLL. Each pair of percentages lists the comparator followed by the model. Intervals use 10,000 paired whole-match resamples with Bonferroni correction over 6 comparisons per league.

## Results

[Full-precision scores and sample sizes](scores.csv).

| League | Endpoint | Comparator | Queries | Comparator NLL | Model NLL | NLL gain [95% interval] | Top-1 (%) |
|---|---|---|---|---|---|---|---|
| England | Actor and action | Independent product | 65,436 | 4.2155 | 3.7951 | +0.4204 [+0.4034, +0.4367] | 11.13 / 14.51 |
| England | Actor and action | Product of PLACE marginals | 65,436 | 4.0446 | 3.7951 | +0.2495 [+0.2373, +0.2621] | 13.18 / 14.51 |
| England | Actor and action | Two-stage model | 65,436 | 3.9661 | 3.7951 | +0.1710 [+0.1623, +0.1803] | 12.53 / 14.51 |
| England | Actor given action | Independent product | 3,662 | 1.9103 | 1.2647 | +0.6456 [+0.6094, +0.6817] | 42.70 / 54.68 |
| England | Actor given action | Product of PLACE marginals | 3,662 | 1.8216 | 1.2647 | +0.5569 [+0.5268, +0.5876] | 43.91 / 54.68 |
| England | Actor given action | Two-stage model | 3,662 | 1.3690 | 1.2647 | +0.1042 [+0.0790, +0.1287] | 53.06 / 54.68 |
| France | Actor and action | Independent product | 70,488 | 4.1697 | 3.7673 | +0.4024 [+0.3879, +0.4169] | 11.42 / 14.26 |
| France | Actor and action | Product of PLACE marginals | 70,488 | 4.0068 | 3.7673 | +0.2395 [+0.2295, +0.2500] | 13.22 / 14.26 |
| France | Actor and action | Two-stage model | 70,488 | 3.9303 | 3.7673 | +0.1630 [+0.1518, +0.1734] | 12.68 / 14.26 |
| France | Actor given action | Independent product | 4,008 | 1.8700 | 1.2322 | +0.6378 [+0.6078, +0.6722] | 44.74 / 55.78 |
| France | Actor given action | Product of PLACE marginals | 4,008 | 1.7859 | 1.2322 | +0.5537 [+0.5276, +0.5827] | 45.74 / 55.78 |
| France | Actor given action | Two-stage model | 4,008 | 1.3304 | 1.2322 | +0.0982 [+0.0769, +0.1205] | 54.56 / 55.78 |
| Germany | Actor and action | Independent product | 54,965 | 4.2409 | 3.8299 | +0.4110 [+0.3928, +0.4278] | 10.74 / 14.15 |
| Germany | Actor and action | Product of PLACE marginals | 54,965 | 4.0647 | 3.8299 | +0.2348 [+0.2241, +0.2456] | 12.85 / 14.15 |
| Germany | Actor and action | Two-stage model | 54,965 | 4.0048 | 3.8299 | +0.1749 [+0.1616, +0.1866] | 12.03 / 14.15 |
| Germany | Actor given action | Independent product | 2,825 | 1.9319 | 1.2863 | +0.6456 [+0.6063, +0.6813] | 42.31 / 53.84 |
| Germany | Actor given action | Product of PLACE marginals | 2,825 | 1.8376 | 1.2863 | +0.5513 [+0.5186, +0.5847] | 44.78 / 53.84 |
| Germany | Actor given action | Two-stage model | 2,825 | 1.3941 | 1.2863 | +0.1078 [+0.0760, +0.1362] | 51.75 / 53.84 |
| Italy | Actor and action | Independent product | 69,229 | 4.1570 | 3.7468 | +0.4102 [+0.3972, +0.4227] | 11.23 / 14.42 |
| Italy | Actor and action | Product of PLACE marginals | 69,229 | 3.9814 | 3.7468 | +0.2346 [+0.2246, +0.2452] | 13.42 / 14.42 |
| Italy | Actor and action | Two-stage model | 69,229 | 3.9252 | 3.7468 | +0.1784 [+0.1691, +0.1880] | 12.53 / 14.42 |
| Italy | Actor given action | Independent product | 3,822 | 1.8475 | 1.2001 | +0.6475 [+0.6157, +0.6801] | 45.38 / 57.40 |
| Italy | Actor given action | Product of PLACE marginals | 3,822 | 1.7453 | 1.2001 | +0.5452 [+0.5177, +0.5729] | 47.52 / 57.40 |
| Italy | Actor given action | Two-stage model | 3,822 | 1.3177 | 1.2001 | +0.1177 [+0.0959, +0.1400] | 54.91 / 57.40 |
| Spain | Actor and action | Independent product | 65,947 | 4.2072 | 3.7989 | +0.4084 [+0.3893, +0.4267] | 10.66 / 13.80 |
| Spain | Actor and action | Product of PLACE marginals | 65,947 | 4.0481 | 3.7989 | +0.2492 [+0.2349, +0.2641] | 12.58 / 13.80 |
| Spain | Actor and action | Two-stage model | 65,947 | 3.9627 | 3.7989 | +0.1639 [+0.1542, +0.1735] | 11.96 / 13.80 |
| Spain | Actor given action | Independent product | 3,937 | 1.8685 | 1.2342 | +0.6343 [+0.5985, +0.6701] | 44.53 / 56.29 |
| Spain | Actor given action | Product of PLACE marginals | 3,937 | 1.7883 | 1.2342 | +0.5541 [+0.5267, +0.5830] | 46.38 / 56.29 |
| Spain | Actor given action | Two-stage model | 3,937 | 1.3241 | 1.2342 | +0.0899 [+0.0632, +0.1168] | 54.44 / 56.29 |

## Conclusions

The adjusted lower limit for the NLL gain exceeded zero in 30 of 30 comparisons.
