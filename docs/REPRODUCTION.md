# Reproducing the experiments

Run commands from the repository root. Published tables and numerical summaries are in [results](../README.md#experiments-and-results). The pooled forecasting weights are available for download. Data inputs and per-match forecasts are built locally.

## Environment

The experiments used Python 3.13.5 and the CUDA 12.1 PyTorch development build pinned in [requirements.txt](../requirements.txt). Install that build from a matching wheel or use an environment that already provides it before installing the remaining dependencies. The pooled action-conditioned development export uses double-precision nvForest on the four devices assigned in the [execution configuration](../configs/execution/conditional_development.json). Each tree fit uses native CPU LightGBM. The sealed tree forecasts use native CPU inference.

```bash
python -m pip install -r requirements.txt
python -m venv --system-site-packages .deps/forest-gpu
.deps/forest-gpu/bin/python -m pip install -r requirements-gpu-inference.txt
PYTHONPATH=.deps:src python -m pytest tests
```

To regenerate the [model diagram](figures/place_overview.pdf), install Matplotlib 3.10.0 and run `python docs/figures/draw_place_overview.py`.

## Data

Place the league and entity files and PlayeRank scores in the [raw data layout](../data/README.md). Build the non-sealed blocks.

```bash
for league in England France Germany Italy Spain; do
    bash scripts/build_data.sh "$league"
done
```

## League development experiments

The [five-league weights](https://github.com/hirozora/PLACE/tree/five-league-weights) contain the fitted PLACE, player-informed LEM, feature GBDT, action-conditioned GBDT and position prior. They supply all weights and tree selection curves needed for experiments 3–4. In a fresh copy of the repository with the development blocks built, download the archive and extract its `runs/` directory at the repository root.

```bash
curl --fail --location --output ../PLACE-five-league-weights.tar.gz \
    https://github.com/hirozora/PLACE/archive/refs/heads/five-league-weights.tar.gz
tar -xzf ../PLACE-five-league-weights.tar.gz --strip-components=1
bash scripts/forecast_leagues.sh cuda:0 development
python src/conditional_actor_by_action.py --runs runs/leagues/pooled \
    --results results/five_leagues/development --out results/player_action/by_action/scores.csv
```

### Training the pooled models

Select native event recipes on the pooled internal training matches. Fit the native event models and three transferred encoders for experiments 1–2, and the two-layer PLACE model and its comparators for experiments 3–4. Each scope is listed in [configs/training](../configs/training/).

```bash
for seed in 20260715 20260716 20260717; do
    bash scripts/select_pooled_event_seed.sh "$seed" cuda:0
done
python src/select_event_comparator.py --runs runs/internal --baselines configs/event_baselines.json \
    --league configs/leagues/England.json --out results/five_leagues/baselines/selection.csv
bash scripts/train_league_models.sh cuda:0
bash scripts/forecast_leagues.sh cuda:0 development
bash scripts/league_actor_appendix.sh
for seed in 20260715 20260716 20260717; do
    for encoder in seq2event nmstpp lem; do
        bash scripts/encoder_place_seed.sh "$encoder" "$seed" cuda:0
        for form in original tuned; do
            bash scripts/league_event_seed.sh "$encoder" "$form" "$seed" cuda:0
        done
    done
    for encoder in seq2event nmstpp; do
        bash scripts/league_event_seed.sh "$encoder" player "$seed" cuda:0
    done
done
bash scripts/report_paper_development.sh baseline_inventory
bash scripts/report_paper_development.sh encoder_transfer
python src/experiment_tables.py native --split development --results results
python src/conditional_actor_by_action.py --runs runs/leagues/pooled \
    --results results/five_leagues/development --out results/player_action/by_action/scores.csv
```

The [model configuration](../configs/place.json) specifies the two-layer network. The [selection protocol](PROTOCOL.md#model-selection) defines the training and evaluation matches for choosing the event comparator. The [development report settings](../configs/reports/leagues_development.json) list the encoders, seeds and resample count.

The [actor baseline configuration](../configs/actor_baselines.json) gives the tree grid and temperature range. The ordinary GBDT uses LightGBM's default `max_delta_step=0`. The action-conditioned GBDT uses `max_delta_step=200` at learning rate 0.05. The scoring code checks that each saved tree contributes at most 10 in absolute logit units for both models. The detailed league reports give the selected temperatures and tree counts.

## English internal and cross-fitted experiments

```bash
bash scripts/train_ablations.sh cuda:0
bash scripts/crossfit.sh cuda:0
bash scripts/report_all.sh
```

These commands reproduce the five ablations, individual IOE and its source decomposition (experiment 5), and the development connection study, route controls and Arsenal case (experiment 6). The per-match tables in `results/ioe_edges/` supply the historical scores for the prospective study.

## Prospective teammate connections

The [published frozen list](../results/ioe_edges/confirmation/frozen_lists.csv) and [later outcomes](../results/ioe_edges/confirmation/primary_shortlist.csv) can be inspected directly. For an independent reproduction, freeze the historical nominations, fit the three pre-cutoff reference models, build the confirmation blocks, forecast, and write the confirmation to a fresh output directory.

```bash
export PYTHONPATH=.deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m evaluation.ioe_confirmation freeze \
    --report configs/reports/ioe_edges.json \
    --development results/ioe_edges --out runs/ioe_confirmation/frozen
for seed in 20260715 20260716 20260717; do
    bash scripts/ioe_reference_seed.sh "$seed" cuda:0
done
bash scripts/ioe_confirmation.sh build
bash scripts/ioe_confirmation.sh forecast cuda:0
bash scripts/ioe_confirmation.sh score runs/ioe_confirmation/report 8
```

## Five-league sealed forecasts

The five published league summaries contain the scores for all 40 comparisons. From the repository root, regenerate the combined table and the two experiment tables with the following commands. Both commands read the saved summaries. [Five-league results and samples](../results/five_leagues/README.md#sealed) · [Next actor and action](../results/next_actor_action/sealed/RESULTS.md) · [Joint and two-stage forecasts](../results/player_action/sealed/RESULTS.md)

```bash
python src/paper_league_table.py --split sealed --folder results/five_leagues/sealed
python src/experiment_tables.py forecast --split sealed --results results
```

For an independent run from match events, use the environment above, populate `data/raw/` and download the weights archive as described under [League development experiments](#league-development-experiments). Start in the repository root. The commands below create a separate scoring directory, link the raw data and extract fresh weights there. The scoring script audits all five inputs and writes its marker in the new results directory before forecasting. [Sealed report settings](../configs/reports/leagues_sealed.json)

```bash
mkdir ../PLACE-sealed-run
cp -R configs scripts src ../PLACE-sealed-run/
mkdir ../PLACE-sealed-run/data
ln -s "$PWD/data/raw" ../PLACE-sealed-run/data/raw
cd ../PLACE-sealed-run
tar -xzf ../PLACE-five-league-weights.tar.gz --strip-components=1
for league in England France Germany Italy Spain; do
    bash scripts/build_sealed.sh "$league"
done
bash scripts/forecast_leagues.sh cuda:0 sealed
```
