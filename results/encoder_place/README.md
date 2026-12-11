# Joint prediction with three event encoders

## Configuration

Keep the native history and event encoder of Seq2Event, NMSTPP or LEM. Attach the PLACE candidate representation, time model and joint decoder. Train end to end on 832 pooled matches with the PLACE likelihood and three seeds. Compare each encoder with its original and tuned action predictors on 278 development matches across five leagues.

The endpoint is action NLL on unique targets. The six original and tuned comparisons in each league share a Bonferroni 95% interval procedure using 10,000 paired whole-match resamples. Action Top-1 and 18-class macro-F1 are descriptive. The full PLACE comparison uses actor, action and actor–zone–action NLL. See the [protocol](../../configs/registrations/2026-12-10_encoder_place.json) and [encoder training script](../../scripts/encoder_place_seed.sh).

## Results

Action NLL reductions across the five leagues, in nats per query.

| Encoder fitted with PLACE | Relative to original | Relative to tuned |
|---|---:|---:|
| Seq2Event | 0.0795–0.0900 | 0.0768–0.0874 |
| NMSTPP | 0.0835–0.0941 | 0.0836–0.0942 |
| LEM | 0.0265–0.0328 | 0.0197–0.0244 |

All 30 adjusted intervals had positive lower limits. Action Top-1 increased in 30 comparisons and macro-F1 in 25. Full PLACE recorded lower actor, action and actor–zone–action NLL than each of the three transferred encoders in each league.

[All action comparisons](development/RESULTS.md) · [Numerical scores](development/scores.csv) · Full PLACE comparisons for [England](development/England/RESULTS.md), [France](development/France/RESULTS.md), [Germany](development/Germany/RESULTS.md), [Italy](development/Italy/RESULTS.md) and [Spain](development/Spain/RESULTS.md).

## Conclusions

The PLACE candidate representation, decoder and likelihood together improved the next-action probabilities of all three event encoders on the development matches.
