# Data

The data folders are built locally by the scripts.

## raw/

The [public Wyscout event data](https://doi.org/10.6084/m9.figshare.c.4415000) are described in Pappalardo et al., 2019, *A public data set of spatio-temporal match events in soccer
competitions*, Scientific Data 6, 236 (CC BY 4.0, figshare). After download, the files are placed as follows:

```
raw/
  events/events_England.json  (and France, Germany, Italy, Spain)
  matches/matches_England.json
  entities/players.json  entities/teams.json
  ratings/playerank.json     (external reference for individual involvement)
```

## processed/<league>/

Written by `src/build_tables.py` (`bash scripts/build_data.sh <league>`): matches, events, substitutions, onpitch and
player_match tables ([docs/DATA.md](../docs/DATA.md)).

## blocks/<league>/

Written by `bash scripts/build_data.sh <league>`:

| Path | Content |
|---|---|
| `events.parquet` | records of the matches with game number, action class and zone |
| `bank<cut>.npz` | position groups, counts and long-term profiles from the matches before game cut |
| `queries/<game>.npz` | queries, targets, candidates, window records and own histories of a game |
| `native/<game>.npz` | native inputs of Seq2Event, NMSTPP and LEM |
| `actor/<game>.npz` | candidate features of the actor baselines (games from 88 on) |
| `checks/` | coverage, interruptions before restarts, subtype and bank counts, input checks (`audit.json`) |
