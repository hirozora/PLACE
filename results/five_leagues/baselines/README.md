# Actor and action baselines by league

## Configuration

Use the 832 pooled training matches and score each league's development matches. The six actor controls are the position-group prior, recency, three conditional logits (distance, transitions and the complete features), and feature GBDT. The nine event controls are Seq2Event, NMSTPP and LEM in their original, tuned and player-informed forms. The [model definitions](../../../docs/MODEL.md) give their features and fitting procedures.

Select the event comparator by mean action NLL on 67 English internal matches after fitting the nine native forms on 449 pooled internal training matches.

Report NLL, Top-1, macro-F1 and nDCG@3 and @5. Action uses all unique targets and 18 classes. Actor scores require a named target with a known zone. Actor macro-F1 averages over observed player identities. Each league report has a sibling `summary.json` with the unrounded scores.

## Results

Player-informed LEM had the lowest internal action NLL (1.9571 on 79,618 unique targets). [Scores of all nine selection candidates](selection.csv).

| Development split | Actor and action scores | GBDT actor NLL | Player-informed LEM action NLL |
|---|---|---:|---:|
| England | [Full table](development/England/RESULTS.md) | 2.2786 | 1.9459 |
| France | [Full table](development/France/RESULTS.md) | 2.2369 | 1.9427 |
| Germany | [Full table](development/Germany/RESULTS.md) | 2.3042 | 1.9460 |
| Italy | [Full table](development/Italy/RESULTS.md) | 2.2409 | 1.9277 |
| Spain | [Full table](development/Spain/RESULTS.md) | 2.2514 | 1.9646 |

## Conclusions

Feature GBDT had the lowest actor NLL among the six actor baselines in each league. Player-informed LEM had the lowest action NLL among the nine event baselines in each league.
