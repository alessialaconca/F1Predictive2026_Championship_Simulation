# 🏎️ F1 Predictive Analytics & 2026 Championship Simulation

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LGBMRanker%20(LambdaRank)-green.svg)](https://lightgbm.readthedocs.io/)
[![FastF1](https://img.shields.io/badge/Data-FastF1%20%2B%20Ergast%20API-orange.svg)](https://github.com/theOehrly/Fast-F1)

> 🚧 **The 2026 season is over, but this project isn't finished.** The data stops at round 14 (Madrid), so rounds 15–22 are still the model's predictions, not real results, and they have not been compared with how the season actually ended.

Can a model predict who wins a Grand Prix, and who takes the 2026 title? This project treats Formula 1 race prediction as a **Learning-to-Rank** problem: a LightGBM ranker is trained on race data from 2018 to round 14 of 2026 (Madrid), tested race by race, and then used to simulate the last eight rounds of the 2026 championship.

**Main results**

- In a race-by-race backtest, the previous version picked the winner in **27 of 38 races (71%)** across 2025 and the first 14 rounds of 2026. This figure is **probably too high** and is being recomputed: see [Limitations](#%EF%B8%8F-limitations).
- In the same runs, all three versions of the simulation end with **Kimi Antonelli** as drivers' champion and **Mercedes** as constructors' champion.

> The notebooks' comments and printed output are in Italian. They are saved with their outputs, so they can be read on GitHub without running anything.

---

## 🧠 How It Works

```text
 FastF1 & Ergast API            Pirelli race previews
 results, grid, standings       laps, length, compounds
          │                               │
          ▼                               ▼
 Feature engineering            Circuit clustering
 form, team, reliability        K-Means, K = 4
          │                               │
          └───────────────┬───────────────┘
                          ▼
              LGBMRanker (LambdaRank)
                one group per race
                          │
            ┌─────────────┴─────────────┐
            ▼                           ▼
  Walk-forward evaluation     Simulation, rounds 15–22
  2025 and 2026 races         predict → award points →
                              update standings → repeat
```

### 1. Data
The dataset has one row per driver per race (3,766 rows), with grid position, result, team and the championship situation *before* the race.

### 2. Circuit clustering
23 circuits are grouped by number of laps, race distance, track length and tyre compounds, all taken from Pirelli's race previews. K-Means with K = 4 gives these groups (PCA is used to plot them):

| Cluster | Profile | Examples |
|:---:|:---|:---|
| 0 | Medium-long tracks, softer compounds | Monza, Baku, Singapore |
| 1 | Long tracks, harder compounds | Silverstone, Suzuka, Spa |
| 2 | Shortest track, most laps, softest compounds | Monaco |
| 3 | Short tracks, many laps | Red Bull Ring, Hungaroring, Interlagos |

### 3. Features
- **Driver form:** recent points, average grid position over the last 3 races, gap to the teammate, average points at the circuit
- **Championship:** points, position and wins before the race, reigning champion flag
- **Team and reliability:** team points over the last 3 races, retirement rates
- **Experience:** career race starts, including those before 2018

`driverId` is left out of the model, because drivers with a long history would otherwise be favoured over newcomers such as Antonelli.

### 4. Ranking model
Only one driver can win a race, so drivers are ranked against each other within each race instead of being classified one at a time. The target has four levels: winner (3), podium (2), points (1), outside the points (0).

Hyperparameters are chosen by random search over 30 combinations. For evaluation and final training, recent races count more: a race's weight halves every two years.

$$w = 0.5^{\,\Delta t / 2}$$

where $\Delta t$ is the age of the race in years.

### 5. Championship simulation
For each remaining round the model ranks the drivers, awards the points (25 to 1), updates standings and recent form, then moves on to the next race.

---

## 🏁 Results

### Predicting the winner

| Season | Races | Correct winners | Accuracy |
|:---|:---:|:---:|:---:|
| 2025 | 24 | 17 | 71% |
| 2026 (rounds 1–14) | 14 | 10 | 71% |
| **Total** | **38** | **27** | **71%** |

These figures come from the previous run of notebook `03`, where hyperparameters are selected on 2022–2024. They are provisional, because tied scores were resolved in favour of the actual winner (see [Limitations](#%EF%B8%8F-limitations)).

The variant in notebook `04` got 28 of 38 (74%) and had the same issue. So did notebook `05`, which reported 9 of 14 (64%) on 2026 and also tunes its hyperparameters on 2025–2026.

### Simulated 2026 championship

Final standings from the previous run of notebook `03`:

| Pos | Driver | Team | Points | Wins |
|:---:|:---|:---|:---:|:---:|
| **1** | Kimi Antonelli | Mercedes | **389** | 9 |
| **2** | Lewis Hamilton | Ferrari | **322** | 4 |
| **3** | George Russell | Mercedes | **319** | 4 |
| 4 | Charles Leclerc | Ferrari | 312 | 3 |
| 5 | Max Verstappen | Red Bull | 268 | 0 |

The order behind Antonelli changes between versions: notebook `04` puts Russell second with 319 points, notebook `05` puts Hamilton second with 346.

---

## 📁 Repository Structure

### `notebooks/` – the main project, in reading order

| Notebook | Content |
|:---|:---|
| [`01_telemetry_exploration`](notebooks/01_telemetry_exploration.ipynb) | First look at FastF1 data: qualifying gaps, position changes, grid vs. result in Miami, speed maps |
| [`02_circuit_clustering`](notebooks/02_circuit_clustering.ipynb) | Builds the circuit table and groups the tracks with K-Means |
| [`03_ranker_evaluation_2025_2026`](notebooks/03_ranker_evaluation_2025_2026.ipynb) | **Start here.** Features, tuning, evaluation on 38 races and season simulation. Average points at the circuit are blended with current form (20/80) |
| [`04_ranker_circuit_history_variant`](notebooks/04_ranker_circuit_history_variant.ipynb) | Same pipeline, using only the driver's past points at the circuit |
| [`05_ranker_production_2026`](notebooks/05_ranker_production_2026.ipynb) | Version tuned on 2025–2026, with a round-by-round 2026 backtest and season simulation |

### Other folders

| Path | Content |
|:---|:---|
| `data/f1_dataset_2018_hungary_2026.csv` | Main dataset. Despite the name, it now runs to round 14 of 2026 (Madrid) |
| `data/circuiti_cluster.csv` | Circuits with their cluster, produced by notebook `02` |
| `assets/pirelli_previews/` | Pirelli race previews used as the source for the circuit table |
| `scripts/update_dataset.py` | Adds newly completed races, sprint points included, to the main dataset |
| `f1-race-replay/` | Reference to a separate race replay project; its code is not included here |
| `requirements.txt` | Python libraries used |

### `extra/` – earlier experiments and unused files

| Path | Content |
|:---|:---|
| `notebooks/dataset_creation_and_classifier.ipynb` | Original dataset creation code (commented out) and first LightGBM classifier; the last cells are unfinished |
| `notebooks/classifier_balanced.ipynb` | Classifier with balanced class weights |
| `notebooks/ranker_baseline.ipynb` | First ranker, without tuning |
| `notebooks/ranker_2026_only.ipynb` | Ranker trained on 2026 races only |
| `notebooks/azerbaijan.ipynb` | Empty placeholder |
| `data/` | Feature-enriched dataset, circuit characteristics, future race entries and a dataset backup, none of them used by the main notebooks |
| `images/` | Duplicate image |

---

## 🚀 Getting Started

Python 3.12 or later is required.

```bash
pip install -r requirements.txt
jupyter lab
```

Notebooks use paths relative to their own folder. Notebook `01` downloads its data through FastF1; the others work from the files in the repository.

To add new races to the dataset, run this from the repository root:

```bash
mkdir -p cache
python scripts/update_dataset.py
```

---

## ⚠️ Limitations

- **Results still to be updated:** the figures in this README and the outputs saved in notebooks `03`–`05` come from before these corrections:
  - *Tied scores:* rows were sorted by finishing position, so ties for first place went to the actual winner. Ties are now resolved by championship position before the race.
  - *Recent form:* `points_last_5_races` mixed different drivers. It is now computed separately for each driver.
  - *Team reliability:* `perc_mech_dnf_team` could include the teammate's retirement in the same race. It now uses earlier races only.
- **Missing simulation inputs:** `team_points_last_3_races` and `total_career_races` are used in training but left empty in the simulation of future races.
- **Small test set:** 38 races are few, so a difference of one or two correct winners between versions says little.
- **Simplified simulation:** each race has a single predicted order. Retirements, sprint points and qualifying are not simulated, and prediction errors carry over to later rounds.
- **Driver line-ups:** notebooks `03` and `04` correct the Lawson and Hadjar seats after Madrid, while notebook `05` keeps both at Red Bull.

---

*Unofficial project, not affiliated with Formula 1, the FIA or Pirelli. Pirelli images belong to their respective owners.*
