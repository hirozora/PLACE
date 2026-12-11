# Involvement over expected (IOE): Premier League games 88–322, cross-fitted by match

## Configuration

Of 282,431 queries, 276,715 have a unique target performed by a named candidate. These include 6,146 targets with an unknown zone. The analysis covers 474 players and 6,080,920 query–candidate pairs. Expected involvement comes from PLACE with the position group as its player information. For each query, average the forecasts over seeds and normalize the player probabilities over the named candidates of both teams. An unknown zone is integrated out of the action probabilities and contributes zero to the location term.

Brackets give 95% intervals from 10,000 resamples of whole matches or, for correlations across players, of players.

## Results

### Calibration (passed)

The acceptable actual-to-expected ratio for each position group is 0.95–1.05.

| Position group | Actual / expected |
|---|---|
| CM | 0.999 [0.985, 1.013] |
| GK | 1.004 [0.987, 1.022] |
| CB | 1.004 [0.989, 1.018] |
| FB | 1.001 [0.984, 1.018] |
| DM | 1.011 [0.995, 1.026] |
| WIDE | 0.995 [0.974, 1.015] |
| FW | 0.992 [0.979, 1.005] |

The expected calibration error of π across ten equal-frequency bins is 0.000248 (limit 0.01). Each action term must be within 5% of the observed count.

| Action | Actual count | Participation / actual | Location / actual | Decision / actual |
|---|---:|---|---|---|
| shot | 4839 | 0.000 [-0.011, 0.011] | -0.000 [-0.010, 0.010] | 0.026 [0.001, 0.050] |
| cross | 7017 | 0.005 [-0.002, 0.013] | 0.006 [-0.001, 0.013] | -0.020 [-0.051, 0.010] |
| through_ball | 3470 | 0.000 [-0.005, 0.005] | -0.001 [-0.004, 0.002] | 0.048 [-0.003, 0.095] |

### Signal (passed)

262 players with at least 900 minutes.

| Model | D | Null mean | Null 99% quantile |
|---|---:|---:|---:|
| Reference model | 20.473 | 1.004 | 1.226 |
| PLACE | 9.671 | 1.002 | 1.246 |

### Stability (passed)

247 players with at least 450 minutes in both halves of their matches.

| Measure per 90 | Split-half correlation | Franks stability | Group R² |
|---|---|---:|---:|
| IOE | 0.824 [0.768, 0.868] | 0.889 | 0.005 |
| Raw involvement | 0.908 [0.882, 0.928] | 0.952 | 0.242 |
| Group-adjusted involvement | 0.881 [0.847, 0.907] | — | — |

### Individual information (passed)

Across 262 players the correlation between the uplift of PLACE, Σ(π_F − π_R), and IOE per 90 minutes is 0.811 [0.761, 0.851]

### Parts by the relation to the anchor (descriptive)

| Part | Pairs | Actual | Expected | D | Null 99% quantile | Split-half correlation | Group R² |
|---|---:|---:|---:|---:|---:|---|---:|
| same | 272,633 | 25649 | 25574.3 | 2.062 | 1.225 | 0.380 [0.237, 0.510] | 0.012 |
| teammate | 2,768,548 | 177761 | 177357.0 | 18.898 | 1.205 | 0.804 [0.737, 0.857] | 0.006 |
| opponent | 3,039,657 | 73301 | 73780.8 | 7.214 | 1.214 | 0.664 [0.562, 0.746] | 0.008 |
| unidentified | 82 | 4 | 2.9 | 1.692 | 3.895 | 0.003 [-0.074, 0.035] | 0.025 |

| Parts | Correlation across players (per 90) |
|---|---|
| same / teammate | 0.171 [0.033, 0.303] |
| same / opponent | 0.125 [0.001, 0.247] |
| teammate / opponent | 0.414 [0.310, 0.517] |

| Action | Participation (same) | Participation (teammate) | Participation (opponent) | Participation (unidentified) |
|---|---:|---:|---:|---:|
| shot | 9.0 | -3.6 | -4.4 | -0.0 |
| cross | 19.0 | 22.0 | -5.0 | -0.0 |
| through_ball | -0.6 | 1.3 | -0.6 | 0.0 |

### External references (descriptive)

| Position group | Players | Spearman correlation with PlayeRank |
|---|---:|---:|
| CM | 40 | -0.289 |
| CB | 52 | 0.230 |
| FB | 28 | 0.315 |
| DM | 34 | 0.413 |
| WIDE | 23 | -0.542 |
| FW | 60 | -0.335 |

The season total of the shot participation term has a Spearman correlation of 0.007 with goals and 0.066 with points.

### 10 players with the highest IOE per 90

| Player | Team | Group | Minutes | IOE / 90 | Same / 90 | Teammate / 90 | Opponent / 90 | Actual / expected |
|---|---|---|---:|---|---:|---:|---:|---:|
| M. Özil | Arsenal | FW | 1766 | 28.48 [20.52, 36.46] | 1.17 | 26.12 | 1.14 | 1.440 |
| Fàbregas | Chelsea | CM | 1238 | 20.27 [12.99, 27.36] | -0.40 | 16.03 | 4.64 | 1.281 |
| R. Mahrez | Leicester City | FW | 1714 | 20.07 [15.27, 24.86] | 0.35 | 15.55 | 4.18 | 1.437 |
| E. Hazard | Chelsea | FW | 1656 | 17.39 [11.73, 22.95] | 2.07 | 16.32 | -1.01 | 1.277 |
| David Silva | Manchester City | CM | 1384 | 17.28 [12.22, 22.19] | 1.26 | 18.19 | -2.17 | 1.184 |
| Juan Mata | Manchester United | FW | 1164 | 16.87 [10.61, 22.86] | 0.14 | 13.60 | 3.13 | 1.325 |
| Azpilicueta | Chelsea | CB | 1890 | 16.74 [9.18, 24.66] | -0.14 | 14.09 | 2.80 | 1.248 |
| M. Lanzini | West Ham United | CM | 1442 | 15.89 [11.16, 20.95] | 0.23 | 15.45 | 0.22 | 1.315 |
| A. Sánchez | Arsenal | FW | 1919 | 13.98 [10.03, 18.32] | 0.64 | 12.33 | 1.00 | 1.230 |
| A. Doucouré | Watford | DM | 2065 | 13.84 [10.25, 17.42] | 0.21 | 12.28 | 1.36 | 1.249 |

### 10 players with the lowest IOE per 90

| Player | Team | Group | Minutes | IOE / 90 | Same / 90 | Teammate / 90 | Opponent / 90 | Actual / expected |
|---|---|---|---:|---|---:|---:|---:|---:|
| T. Bakayoko | Chelsea | DM | 1180 | -23.05 [-31.24, -15.47] | 0.02 | -18.98 | -4.09 | 0.717 |
| A. Lacazette | Arsenal | FW | 1310 | -19.98 [-24.92, -15.26] | 0.36 | -18.01 | -2.33 | 0.669 |
| J. Vardy | Leicester City | FW | 1926 | -19.69 [-22.12, -17.33] | 0.04 | -15.74 | -3.99 | 0.516 |
| H. Kane | Tottenham Hotspur | FW | 1842 | -18.76 [-23.30, -14.18] | -0.31 | -15.15 | -3.30 | 0.676 |
| R. Lukaku | Manchester United | FW | 1891 | -16.50 [-19.59, -13.70] | 0.97 | -13.09 | -4.39 | 0.675 |
| C. Wilson | AFC Bournemouth | FW | 1696 | -15.58 [-20.11, -11.09] | -0.55 | -10.48 | -4.55 | 0.675 |
| C. Smalling | Manchester United | CB | 1800 | -15.48 [-21.74, -9.68] | -0.07 | -13.57 | -1.84 | 0.727 |
| S. Clucas | Swansea City | DM | 1491 | -14.55 [-20.76, -8.50] | -0.39 | -11.51 | -2.65 | 0.727 |
| C. Kouyaté | West Ham United | DM | 1658 | -14.41 [-18.43, -10.24] | -0.55 | -11.89 | -1.97 | 0.719 |
| Álvaro Morata | Chelsea | FW | 1195 | -14.21 [-18.68, -9.10] | -0.88 | -10.77 | -2.55 | 0.764 |

### Teams (season totals of the three shot terms)

| Team | Matches | Goals | Points | Participation | Location | Decision |
|---|---:|---:|---:|---:|---:|---:|
| Manchester City | 23 | 58 | 59 | 0.10 | -10.97 | -24.38 |
| Liverpool | 25 | 62 | 54 | -5.49 | 8.61 | 14.49 |
| Manchester United | 23 | 41 | 51 | 2.87 | -1.80 | -29.75 |
| Tottenham Hotspur | 24 | 49 | 50 | -20.92 | 11.61 | 33.57 |
| Arsenal | 24 | 49 | 41 | 2.13 | 12.92 | -35.95 |
| Chelsea | 22 | 36 | 40 | 9.76 | 0.02 | 2.17 |
| Burnley | 23 | 23 | 36 | 9.88 | -0.63 | 23.11 |
| Leicester City | 23 | 36 | 34 | 2.16 | -0.05 | -3.00 |
| Everton | 25 | 33 | 33 | -2.18 | 4.17 | -12.29 |
| AFC Bournemouth | 24 | 35 | 31 | 10.06 | -4.36 | 4.43 |
| Crystal Palace | 24 | 31 | 28 | 1.24 | 1.68 | 1.24 |
| West Ham United | 22 | 31 | 25 | 4.08 | -4.56 | -0.71 |
| Swansea City | 23 | 20 | 24 | -9.37 | -8.10 | 11.48 |
| Brighton & Hove Albion | 23 | 20 | 24 | 19.62 | -6.35 | 26.11 |
| Newcastle United | 23 | 23 | 24 | -2.33 | 5.43 | 45.62 |
| Watford | 24 | 27 | 22 | 3.48 | 2.48 | 3.93 |
| Huddersfield Town | 24 | 19 | 20 | -12.23 | -9.52 | 16.51 |
| Stoke City | 24 | 20 | 19 | -9.44 | 6.31 | 23.77 |
| Southampton | 23 | 23 | 16 | -5.46 | -5.88 | 9.69 |
| West Bromwich Albion | 24 | 19 | 11 | 3.08 | -3.04 | 16.45 |

## Conclusions

The reference and full model forecasts met 4 of the four IOE criteria.
