# Player information in existing event models

## Configuration

Fit Seq2Event, NMSTPP and LEM on the same 832 training matches. For each architecture compare its tuned form with its player-informed form on the five league development splits (278 matches). The latter adds position group, team, pre-match profile and in-match observations to a candidate–zone head. Its training loss weights action NLL by 0.75 and actor–zone–action NLL by 0.25.

Score the next action on every unique target. Average action NLL, Top-1 and macro-F1 over three seeds. Macro-F1 gives equal weight to the 18 action classes. All differences in this experiment are descriptive. The [event model settings](../../configs/event_baselines.json) and [training script](../../scripts/league_event_seed.sh) give the two fits.

## Results

Ranges across the five development splits. NLL gain is tuned minus player-informed, in nats per query. Accuracy and F1 changes are player-informed minus tuned, in percentage points.

| Encoder | Action NLL gain | Top-1 change | Macro-F1 change |
|---|---:|---:|---:|
| Seq2Event | 0.0055 to 0.0110 | −0.01 to +0.15 | +0.06 to +0.29 |
| NMSTPP | 0.0052 to 0.0122 | +0.06 to +0.26 | +0.18 to +0.40 |
| LEM | 0.0017 to 0.0051 | +0.01 to +0.18 | −0.25 to −0.12 |

[All 15 comparisons](development/RESULTS.md) · [Numerical scores](development/scores.csv)

## Conclusions

The player-informed models reduced next-action NLL in all 15 encoder–league combinations. Top-1 increased in 13 and macro-F1 in 10. The NLL differences measure the combined change in candidate inputs, prediction head and training loss.
