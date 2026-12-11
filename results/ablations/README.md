# Candidate histories, scene history and joint decoding

## Configuration

Train each [model variant](../../configs/ablations/) on England matches 88–198 and score matches 199–265. Each variant shares the full model's seed, initial parameter values and training batches. The [primary endpoint](../../configs/registrations/2026-12-10_ablations.json) is full event NLL over all 79,853 queries. Compare the variant minus PLACE using 10,000 paired match resamples. Actor, team, within-team actor, action and waiting-time NLL describe the components.

## Results

| Model change | Increase in full event NLL [95% interval] |
|---|---:|
| Candidate information limited to group, team and current actor membership | 0.3581 [0.3437, 0.3731] |
| Scene window limited to current records | 0.0590 [0.0552, 0.0627] |
| Remove candidate input to the action head | 0.1834 [0.1773, 0.1899] |
| Remove time-bin input to the cell and action heads | 0.2350 [0.2255, 0.2446] |
| Remove both decoder inputs | 0.4734 [0.4576, 0.4894] |

Removing personal in-match histories increased actor NLL by 0.2009, including 0.2003 in the within-team component. [All components, accuracy and class scores](RESULTS.md) · [Numerical results](summary.json)

## Conclusions

Each variant increased full event NLL on the English internal matches. The personal-history gain in actor NLL came chiefly from identifying the player within the acting team.
