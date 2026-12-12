# PLACE

PLACE forecasts the next on-ball event in a football match. It assigns probabilities to the on-pitch players of both teams and jointly predicts the actor, action class, start zone and waiting time. The experiments use public Wyscout event data from the English, French, German, Italian and Spanish first divisions in 2017/18.

The six experiments test whether learning the next actor improves event prediction and whether the resulting probabilities identify recurring player involvement and teammate connections.

## Task and model

| Item | Definition |
|---|---|
| Query | Each distinct time of an on-ball record from either team in the first 45 minutes of a half |
| Target | The next on-ball record of either team in the half. A tied next time supplies the waiting time only. A half ending before the next event supplies a censored observation. |
| Actor | 24 slots, with up to 11 on-pitch players and one other slot per team |
| Action and location | 18 action classes and a 3 × 3 grid of start zones |
| Waiting time | A piecewise-constant hazard over eight time bins |
| Inputs | The visible match records, lineup, position groups and each candidate's on-ball history through the query |

Two attention layers of width 64 encode the candidates and the scene in separate groups. The decoder joins them. It predicts a time distribution, a candidate–zone distribution in each time bin and an action distribution in each cell, trained with one likelihood. [Data and match splits](docs/DATA.md) · [Model and metrics](docs/MODEL.md) · [Experimental protocol](docs/PROTOCOL.md) · [Architecture diagram](docs/figures/place_overview.pdf) · [Paper terms and repository names](docs/TERMS.md)

## Experiments and results

| Paper section | Experiment | Evaluation |
|---|---|---|
| Learning players with existing event models | 1. [Player information in existing event models](results/player_information/README.md) | Action forecasts of the tuned and player-informed forms of Seq2Event, NMSTPP and LEM |
| | 2. [Joint prediction with three event encoders](results/encoder_place/README.md) | The same encoders with the PLACE candidate representation, decoder and likelihood |
| Forecasting who does what | 3. [Next actor and next action](results/next_actor_action/README.md) | PLACE against feature GBDT for the actor and player-informed LEM for the action |
| | 4. [Joint and two-stage player–action forecasts](results/player_action/README.md) | The true actor–action pair and the actor given a shot, cross or through ball |
| Match analysis using actor probabilities | 5. [Measuring individual involvement over expected](results/ioe/README.md) | Calibration, signal, stability and individual information on English cross-fitted matches |
| | 6. [Recurrence of teammate connections over expected](results/ioe_edges/README.md) | Historical nominations and their later excess in English development and prospective matches |

Experiments 1–4 use 832 pooled training matches and 278 development matches. The English teammate study has a separate prospective evaluation on games 323–379.

On the 276 sealed matches in experiments 3–4, PLACE predicted the next actor more accurately than feature GBDT and the next action more accurately than player-informed LEM in all five leagues, as measured by negative log-likelihood (NLL). Compared with predicting the action first and then the actor, joint prediction reduced actor–action NLL by 0.1635–0.1922 nats per query across leagues. Given the observed action on 17,983 shots, crosses and through balls, it reduced actor NLL by 0.0961–0.1167. All 40 comparisons had positive lower bounds after correction within each league's two comparison families. [Five-league sealed results](results/five_leagues/sealed/forecast_comparisons.md)

### Appendix

| Analysis | Report |
|---|---|
| In-match histories, scene history and decoder ablations | [English internal matches](results/ablations/README.md) |
| Six actor baselines and nine native event model forms | [Per-league scores](results/five_leagues/baselines/README.md) |
| Forecast comparisons, sample sizes, fit parameters and ranking metrics | [Five-league tables](results/five_leagues/README.md) |
| Actor identification within each of three given actions | [Shots, crosses and through balls](results/player_action/by_action/README.md) |
| Sources of player IOE, action decomposition and external references | [Individual involvement](results/ioe/sources/README.md) |
| Route rankings, network reconstruction and shortlist coverage | [Teammate connection controls](results/ioe_edges/controls/README.md) |
| Exposure and direction across Arsenal's winter transfer window | [Özil and his teammates](results/ioe_edges/arsenal/README.md) |

## Repository layout

| Directory | Contents |
|---|---|
| `src/eventdata/`, `src/blocks/` | Match tables, event chain, roster, visibility and model inputs |
| `src/models/`, `src/baselines/`, `src/training/` | PLACE, event encoders, actor baselines and fitting procedures |
| `src/evaluation/` | Scoring, uncertainty intervals and involvement analyses |
| `src/`, `scripts/` | Python entry programs and shell commands for building inputs, training, forecasting and reporting |
| `configs/` | Match manifests, model settings, training splits and report settings |
| `results/` | Experiment descriptions, numerical reports, tables and application data |
| `docs/`, `tests/` | Definitions, experimental protocol, reproduction commands and tests |
| `data/`, `runs/` | Local raw data, processed inputs, fitted weights and match forecasts |

## Reproduction

The published scores and tables are in `results/`. With Python, NumPy and pandas, the following commands regenerate the four development tables and the two sealed experiment tables from the included league summaries.

```bash
python src/experiment_tables.py native --split development --results results
python src/experiment_tables.py forecast --split development --results results
python src/experiment_tables.py forecast --split sealed --results results
```

[Reproduction commands](docs/REPRODUCTION.md) cover the environment, raw data build, training, evaluation and application analyses. [Data file layout](data/README.md) lists the required inputs.

The [five-league weights (ZIP)](https://github.com/hirozora/PLACE/archive/refs/heads/five-league-weights.zip) contain the fitted models for the next-actor, next-action and joint comparisons. The [extraction commands](docs/REPRODUCTION.md#league-development-experiments) place them under `runs/leagues/pooled/`.

## Data and baseline sources

The [Wyscout event dataset](https://doi.org/10.6084/m9.figshare.c.4415000) was released by Pappalardo and Massucco under CC BY 4.0. The event baselines implement Seq2Event (Simpson et al.), NMSTPP (Yeung et al.) and LEM (Mendes-Neves et al.) on the event chain defined above.
