# Directed teammate connections over expected

## Configuration

A connection occurs when a named teammate performs the next recorded on-ball action after a unique named source. The source may have completed any on-ball action. The reference assigns probability across all named players on both teams.

England games 88–205 were used to score and freeze the lines. Games 206–322 measured their recurrence. 2,715 directed club–player pairs had at least 100 opportunities in each period. 1,788 of them had identifiable interactions in both periods.

## Results

### Primary tests

| Endpoint | Estimate [95% interval] | One-sided permutation p |
|---|---:|---:|
| Persistence of total excess | 0.556 [0.506, 0.602] | 0.00010 |
| Persistence of flank-adjusted interaction | 0.237 [0.163, 0.308] | 0.00010 |
| Frozen interaction list, later excess per 100 | 1.397 [0.887, 2.029] | — |

Both correlations must be positive and pass a one-sided permutation test at 0.025 within club, cutoff receiver group and relative flank. The second test requires the 2.5th percentile of the whole-match bootstrap for later interaction on the early top three to exceed zero. Clubs receive equal weight.

The cutoff supplied 4,275 eligible pairs and 60 nominated lines. In the evaluation period 5 nominated lines had no opportunity and 12 had 1–99 opportunities. 10 exposed lines lacked identifiable later interactions. 19 clubs contributed to the frozen-list estimate.

The interaction compares observed counts with contextual expectations adjusted to reproduce each source's counts to each destination position group and relative flank, and each recipient's total. The two periods use their own margins. Cells fixed by these margins supply no identifiable pair interaction. Correlation intervals use the stratified delete-one-match jackknife on Fisher z. The list interval uses 10,000 later match resamples with nominations fixed and marginal expectations refitted.

### Which historical score predicts the same later contextual excess?

| Early score | Shrunken correlation | Without shrinkage | Paired difference, shrunken PLACE minus score |
|---|---:|---:|---:|
| Contextual excess (PLACE) | 0.556 [0.506, 0.602] | 0.547 [0.495, 0.595] | — |
| Observed frequency | 0.429 [0.385, 0.470] | 0.431 [0.386, 0.473] | 0.128 [0.109, 0.146] |
| Strength residual | 0.399 [0.351, 0.445] | 0.398 [0.348, 0.445] | 0.157 [0.136, 0.178] |
| Position residual | 0.524 [0.476, 0.568] | 0.517 [0.469, 0.563] | 0.032 [0.017, 0.047] |
| Position and flank residual | 0.341 [0.293, 0.387] | 0.336 [0.287, 0.384] | 0.215 [0.182, 0.249] |

The common later target is the observed contextual excess per 100 opportunities. The interaction test above uses its own margin-adjusted target. Comparator differences and all comparator lists are descriptive.

### Reconstruction of the observed networks

| Period | Directed strengths | Position groups | Position and flank | PLACE |
|---|---:|---:|---:|---:|
| Early | 0.280 | 0.294 | 0.418 | 0.464 |
| Late | 0.277 | 0.318 | 0.416 | 0.457 |

Entries are mean team fractions of Poisson deviance explained relative to a constant rate per opportunity. The strength reference conditions on realized outgoing and incoming counts in the same period. The position prior was fitted on games 0–87. Every exposed zero-count line enters the calculation.

### What the lists captured

| Frozen ranking | Lines with exposure | Positive total lines | Clubs with a positive total | Actual later connections | Mean team excess per 100 |
|---|---:|---:|---:|---:|---:|
| interaction | 55/60 | 37/55 | 15/20 | 1,262 | 2.322 |
| position | 52/60 | 46/52 | 19/19 | 1,475 | 6.584 |
| position_side | 53/60 | 40/53 | 18/20 | 1,427 | 3.125 |
| practical | 56/60 | 49/56 | 20/20 | 1,760 | 4.923 |
| raw | 52/60 | 36/52 | 17/20 | 1,834 | 3.580 |
| strength | 52/60 | 42/52 | 18/20 | 1,809 | 3.981 |
| total | 53/60 | 45/53 | 18/20 | 1,637 | 5.211 |

On the interaction-ranked list 32/45 identifiable lines had positive later interaction. The equal-team interaction rate was 1.397 per 100 opportunities.

Of the 60 lines ranked highest by total excess, 47 linked two players on the same flank at the cutoff.

### Arsenal and Mesut Özil

Both directions are recorded separately. January is the transition month. The examples cover three partners involved in winter transfers and the two continuing partners with the most pre-January opportunities across both directions. Each cell gives observed / expected and the excess per 100 source opportunities. The full table includes the remaining partners, opportunities and shared minutes.

| Line | Before January | January | February through game 322 |
|---|---:|---:|---:|
| M. Özil → A. Sánchez | 140 / 79.2 (+6.21, central) | 21 / 8.7 (+11.95, central) | no opportunity |
| A. Sánchez → M. Özil | 89 / 55.9 (+4.29, central) | 10 / 5.6 (+7.93, central) | no opportunity |
| M. Özil → H. Mkhitaryan | no opportunity | 7 / 2.7 (+16.10, central) | 23 / 30.5 (-2.14, central) |
| H. Mkhitaryan → M. Özil | no opportunity | 3 / 4.3 (-3.35, central) | 32 / 19.7 (+4.13, central) |
| M. Özil → P. Aubameyang | no opportunity | no opportunity | 22 / 33.9 (-2.49, central / unknown) |
| P. Aubameyang → M. Özil | no opportunity | no opportunity | 20 / 10.8 (+5.83, central / unknown) |
| M. Özil → G. Xhaka | 108 / 96.1 (+1.26, central) | 30 / 32.1 (-0.68, central) | 44 / 34.7 (+2.37, central) |
| G. Xhaka → M. Özil | 114 / 68.3 (+5.11, central) | 51 / 32.5 (+6.94, central) | 68 / 31.3 (+8.75, central) |
| M. Özil → L. Koscielny | 45 / 49.9 (-0.49, central) | 11 / 10.6 (+0.21, central) | 14 / 13.3 (+0.22, central) |
| L. Koscielny → M. Özil | 97 / 39.3 (+7.11, central) | 11 / 14.3 (-2.07, central) | 18 / 10.8 (+2.98, central) |

A route with zero source opportunities has an undefined rate. Exposure and rates are reported separately for each direction.

### Numerical files

- [Connection protocol](../../docs/PROTOCOL.md#teammate-connections) and [report settings](../../configs/reports/ioe_edges.json)
- [Period counts, opportunities, margins and scores](period_edges.parquet) and [match-level lines](match_edges.parquet)
- [Frozen lists with later outcomes](shortlists.csv), [team summaries](list_teams.csv) and [starting-XI examples](starting_xi.csv)
- [Arsenal routes](arsenal_ozil.csv), [team reconstructions](network_reconstruction.csv) and [within-team statistics](team_statistics.csv)
- [Numerical results](summary.json), [whole-match draws](bootstrap.parquet) and [source conservation](audit.json)

## Conclusions

The persistence test passed. The frozen-list test passed. The later equal-club mean interaction excess was 1.397 [0.887, 2.029] per 100 source opportunities.
