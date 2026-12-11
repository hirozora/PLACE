# Recurrence of teammate connections over expected

## Configuration

After an on-ball action by a single named player, each other named teammate on the pitch has one opportunity to perform the next on-ball action. Count each directed pair within its club. Use the contextual actor probabilities from the IOE reference to obtain expected counts. The interaction excess also adjusts for each source's connections to the receiver's position group and relative flank, and for each receiver's total involvement.

Rank the shrunken historical interaction excess per 100 source opportunities. Freeze three routes per club. The [protocol](../../configs/registrations/2026-12-10_ioe_edges.json) tests persistence across periods and the later interaction excess of the frozen list. Correlations use routes with at least 100 opportunities in each period and identifiable interactions for the interaction endpoint. Clubs have equal weight in the list mean. Correlation intervals omit one match at a time. The frozen-list interval uses 10,000 later whole-match resamples. Each primary test uses a one-sided level of 0.025.

The England development comparison uses games 88–205 and 206–322 with match-level cross-fitting. For prospective confirmation, freeze nominations using games 88–322, fit the three reference seeds entirely on those matches, and evaluate once on games 323–379.

## Results

| Endpoint | Development | Prospective confirmation |
|---|---:|---:|
| Correlation of total excess across periods | 0.556 [0.506, 0.602] | 0.575 [0.523, 0.623] |
| Correlation of adjusted interaction excess | 0.237 [0.163, 0.308] | 0.329 [0.255, 0.400] |
| Later interaction excess per 100 source opportunities on the frozen list | +1.397 [0.887, 2.029] | +2.674 [1.808, 3.659] |
| Evaluable nominations / frozen nominations | 45 / 60 | 31 / 60 |
| Contributing clubs / clubs nominating routes | 19 / 20 | 15 / 20 |

In the confirmation period 18 nominated routes had no opportunity and 11 exposed routes had an unidentifiable interaction. Of the 31 evaluable routes, 23 had positive later interactions. [Development report](RESULTS.md) · [Confirmation report](confirmation/RESULTS.md) · [Frozen nominations and outcomes](confirmation/primary_shortlist.csv) · [Club coverage](confirmation/primary_teams.csv)

## Conclusions

Both primary tests passed in the prospective English matches. The three historical nominations per club identified evaluable routes with positive later interaction excess on average. The list gives analysts specific player pairs to prioritize for video review.
