# Conditional actor scores for shots, crosses and through balls

## Configuration

Use the three saved development forecasts of PLACE and the two-stage model from the [joint prediction study](../README.md). Condition each forecast on the observed action. Use that study's named-actor and known-zone mask and score each class separately within league. Report conditional actor NLL and Top-1 averaged over seeds. These class-specific scores are descriptive.

## Results

| Given action | Queries across five leagues | Two-stage minus PLACE NLL across leagues | PLACE minus two-stage Top-1, percentage points |
|---|---:|---:|---:|
| Shot | 5,684 | 0.1003 to 0.1354 | +0.65 to +2.50 |
| Cross | 8,497 | 0.0846 to 0.1268 | +1.54 to +2.93 |
| Through ball | 4,073 | 0.0412 to 0.1175 | −0.98 to +4.46 |

[Per-class counts and absolute scores by league](scores.csv) · [Calculation from saved probabilities](../../../src/conditional_actor_by_action.py)

## Conclusions

PLACE had lower conditional actor NLL in all 15 league–action combinations. Its Top-1 was higher for shots and crosses in all five leagues and for through balls in three leagues.
