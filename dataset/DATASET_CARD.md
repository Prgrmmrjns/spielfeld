# Spielfeld — Open Bundesliga Matchday, Lineups, Coaches & Events Dataset

An open-source, Kaggle-ready relational dataset of German **1. Bundesliga** matches curated for football analytics, match-outcome modeling, and **what-if lineup ("Best XI") optimization**.

## Files Included

| File | Granularity | Key Columns |
| :--- | :--- | :--- |
| `matches.parquet` / `matches.csv` | 1 row per match | `match_uid`, `season_year`, `matchday`, `kickoff`, `home_slug`, `away_slug`, `home_goals`, `away_goals`, `result`, `home_coach`, `away_coach`, `home_formation`, `away_formation`, `referee`, `venue`, `attendance`, 28 home & 28 away boxscore stats (possession, pass accuracy, shots, SoT, tackles, interceptions, clearances, corners, crosses, long balls, fouls, cards, saves), bookmaker odds (`AvgH/D/A`, `PSH/D/A`, `B365H/D/A`, `MaxH/D/A`), xG |
| `appearances.parquet` / `appearances.csv` | 1 row per player-match (starters, subs & bench) | `match_uid`, `player_id`, `player_name`, `team_slug`, `side`, `position`, `position_group` (`GK`/`DEF`/`MID`/`FWD`), `starter`, `subbed_in`, `subbed_out`, `minute_in`, `minute_out`, `minutes_played`, `goals`, `assists`, `shots`, `shots_on_target`, `yellow_cards`, `red_cards`, `fouls_committed`, `fouls_suffered`, `saves` |
| `events.parquet` / `events.csv` | 1 row per match event | `match_uid`, `minute`, `event_type` (Goal, Assist, Substitution, Yellow Card, Red Card), `team_slug`, `player_id`, `player_name`, `related_player_id`, `related_player_name`, `is_injury_sub`, `text` |
| `coaches.parquet` / `coaches.csv` | 1 row per match | `match_uid`, `home_coach_id`, `home_coach`, `away_coach_id`, `away_coach`, `home_formation`, `away_formation` |
| `features.parquet` / `features.csv` | 1 row per match (140+ engineered pre-match features) | Strictly pre-kickoff (leakage-free) Elo, form, live league table, 5-match playstyle rolling stats, Starting XI strength & 14d/30d fatigue, **Teammate Synergy (Chemistry) Matrix** (`C(11,2)` pairs), **Player-vs-Player (PvP / Nemesis) Duel Matrix** (`11x11` pairs), Head Coach tenure/bounce/H2H, and Referee Card Chaos Index |

## Quickstart (Python)

```python
import pandas as pd

matches = pd.read_parquet("dataset/matches.parquet")
apps = pd.read_parquet("dataset/appearances.parquet")
features = pd.read_parquet("dataset/features.parquet")

print(matches.shape, apps.shape, features.shape)
```

## Publishing to Kaggle

This folder includes `dataset-metadata.json`. Once you have the Kaggle CLI (`pip install kaggle`) authenticated:

```bash
kaggle datasets create -p dataset/ --dir-mode zip
```

## Sources & Attribution

- **ESPN Public Soccer API** (`ger.1`) — match rosters, exact minutes, events, formations, referees, and team boxscore stats.
- **weltfussball.de** — match-level head coaches (*Trainer*).
- **football-data.co.uk** — historical Bundesliga closing/average odds & xG (non-commercial / research use).
- **OpenLigaDB** — Bundesliga matchday numbers & fixtures (community API).

## License

Code and curated schema released under **MIT** / **CC-BY-4.0** for hobby, educational, and open-source analytics use. Please respect the attribution and non-commercial terms of upstream data sources.
