# Next-event and joint player–action prediction on the five development splits

## Configuration

The same two-layer PLACE was fitted on 832 matches. Each cell gives the comparator NLL minus PLACE NLL in nats and the family-adjusted interval from 10,000 paired whole-match resamples.

Each league has two comparisons for the next actor and next action and six for joint player–action prediction.

## Results

| Experiment | Endpoint | Comparator | England | France | Germany | Italy | Spain |
|---|---|---|---:|---:|---:|---:|---:|
| Next actor and next action | Next actor | Feature gradient-boosted trees | +0.1333 [+0.1272, +0.1393] | +0.1301 [+0.1224, +0.1375] | +0.1399 [+0.1300, +0.1481] | +0.1399 [+0.1340, +0.1460] | +0.1268 [+0.1205, +0.1332] |
| Next actor and next action | Next action | Player-informed LEM | +0.0414 [+0.0382, +0.0446] | +0.0369 [+0.0342, +0.0398] | +0.0396 [+0.0362, +0.0430] | +0.0398 [+0.0371, +0.0426] | +0.0369 [+0.0335, +0.0403] |
| Joint player and action prediction | Actor and action together | Independent actor and action models | +0.4204 [+0.4034, +0.4367] | +0.4024 [+0.3879, +0.4169] | +0.4110 [+0.3928, +0.4278] | +0.4102 [+0.3972, +0.4227] | +0.4084 [+0.3893, +0.4267] |
| Joint player and action prediction | Actor and action together | Product of PLACE marginals | +0.2495 [+0.2373, +0.2621] | +0.2395 [+0.2295, +0.2500] | +0.2348 [+0.2241, +0.2456] | +0.2346 [+0.2246, +0.2452] | +0.2492 [+0.2349, +0.2641] |
| Joint player and action prediction | Actor and action together | Action model followed by an action-conditioned actor model | +0.1710 [+0.1623, +0.1803] | +0.1630 [+0.1518, +0.1734] | +0.1749 [+0.1616, +0.1866] | +0.1784 [+0.1691, +0.1880] | +0.1639 [+0.1542, +0.1735] |
| Joint player and action prediction | Actor given a shot, cross or through ball | Independent actor and action models | +0.6456 [+0.6094, +0.6817] | +0.6378 [+0.6078, +0.6722] | +0.6456 [+0.6063, +0.6813] | +0.6475 [+0.6157, +0.6801] | +0.6343 [+0.5985, +0.6701] |
| Joint player and action prediction | Actor given a shot, cross or through ball | Product of PLACE marginals | +0.5569 [+0.5268, +0.5876] | +0.5537 [+0.5276, +0.5827] | +0.5513 [+0.5186, +0.5847] | +0.5452 [+0.5177, +0.5729] | +0.5541 [+0.5267, +0.5830] |
| Joint player and action prediction | Actor given a shot, cross or through ball | Action model followed by an action-conditioned actor model | +0.1042 [+0.0790, +0.1287] | +0.0982 [+0.0769, +0.1205] | +0.1078 [+0.0760, +0.1362] | +0.1177 [+0.0959, +0.1400] | +0.0899 [+0.0632, +0.1168] |

[Absolute NLLs and sample sizes](forecast_comparisons.csv).

## Conclusions

The adjusted lower limit exceeded zero for 40 of 40 comparisons.
