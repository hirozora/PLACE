# Next-event and joint player–action prediction on the five sealed splits

## Configuration

The same two-layer PLACE was fitted on 832 matches. Each cell gives the comparator NLL minus PLACE NLL in nats and the family-adjusted interval from 100,000 paired whole-match resamples.

Each league has two comparisons for the next actor and next action and six for joint player–action prediction.

## Results

| Experiment | Endpoint | Comparator | England | France | Germany | Italy | Spain |
|---|---|---|---:|---:|---:|---:|---:|
| Next actor and next action | Next actor | Feature gradient-boosted trees | +0.1303 [+0.1239, +0.1363] | +0.1386 [+0.1321, +0.1454] | +0.1444 [+0.1369, +0.1517] | +0.1323 [+0.1251, +0.1393] | +0.1253 [+0.1172, +0.1335] |
| Next actor and next action | Next action | Player-informed LEM | +0.0399 [+0.0371, +0.0428] | +0.0377 [+0.0349, +0.0406] | +0.0430 [+0.0400, +0.0460] | +0.0396 [+0.0368, +0.0423] | +0.0362 [+0.0334, +0.0391] |
| Joint player and action prediction | Actor and action together | Independent actor and action models | +0.4083 [+0.3916, +0.4253] | +0.4072 [+0.3905, +0.4243] | +0.4189 [+0.4041, +0.4331] | +0.3979 [+0.3838, +0.4121] | +0.3936 [+0.3718, +0.4155] |
| Joint player and action prediction | Actor and action together | Product of PLACE marginals | +0.2423 [+0.2293, +0.2563] | +0.2348 [+0.2245, +0.2452] | +0.2353 [+0.2222, +0.2485] | +0.2305 [+0.2198, +0.2418] | +0.2366 [+0.2226, +0.2506] |
| Joint player and action prediction | Actor and action together | Action model followed by an action-conditioned actor model | +0.1714 [+0.1621, +0.1803] | +0.1764 [+0.1652, +0.1881] | +0.1922 [+0.1824, +0.2019] | +0.1729 [+0.1626, +0.1833] | +0.1635 [+0.1507, +0.1770] |
| Joint player and action prediction | Actor given a shot, cross or through ball | Independent actor and action models | +0.6273 [+0.5882, +0.6672] | +0.6507 [+0.6205, +0.6815] | +0.6268 [+0.5893, +0.6655] | +0.6440 [+0.6075, +0.6801] | +0.6441 [+0.6030, +0.6827] |
| Joint player and action prediction | Actor given a shot, cross or through ball | Product of PLACE marginals | +0.5460 [+0.5165, +0.5762] | +0.5506 [+0.5261, +0.5762] | +0.5366 [+0.5030, +0.5715] | +0.5632 [+0.5332, +0.5929] | +0.5623 [+0.5304, +0.5946] |
| Joint player and action prediction | Actor given a shot, cross or through ball | Action model followed by an action-conditioned actor model | +0.1071 [+0.0791, +0.1354] | +0.1127 [+0.0914, +0.1339] | +0.0983 [+0.0659, +0.1316] | +0.1167 [+0.0905, +0.1435] | +0.0961 [+0.0715, +0.1202] |

[Absolute NLLs and sample sizes](forecast_comparisons.csv).

## Conclusions

The adjusted lower limit exceeded zero for 40 of 40 comparisons.
