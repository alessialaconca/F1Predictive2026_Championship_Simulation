# 🏎️ F1 Predictive Analytics & 2026 Championship Simulation

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LGBMRanker%20(LambdaMART)-green.svg)](https://lightgbm.readthedocs.io/)
[![FastF1](https://img.shields.io/badge/Data-FastF1%20%2B%20Ergast%20API-orange.svg)](https://github.com/theOehrly/Fast-F1)

An end-to-end Machine Learning pipeline that frames Formula 1 race outcome prediction as a **Learning-to-Rank (LTR)** problem. Built on historical telemetry and race data (2018–2026), it features track clustering, sample-bias mitigation for rookies, time-decay sample weighting, and an **autonomous walk-forward simulator** with closed-loop FIA point propagation for the 2026 season.

---

## ⚡ Key Highlights

- **Learning-to-Rank Architecture**: Replaces naive regression/classification with `LGBMRanker` (LambdaRank objective grouped by race grid), accurately modeling F1 as a zero-sum relative ranking competition.
- **Dynamic Walk-Forward Simulation**: Sequentially simulates future 2026 rounds (e.g., Baku, Madrid, Monza). Each simulated race awards real FIA points, updating rolling driver form and championship standings before predicting the next round.
- **Cold-Start & Regulation Reset Modeling**: Handles massive aerodynamic/power unit resets (2022 ground effect & 2026 active aero) and rookie sample distortion (mitigating experience imbalance between veteran drivers and debutants like Kimi Antonelli).
- **Circuit DNA Clustering ($K=4$)**: Unsupervised clustering (PCA + K-Means) classifying circuits by length, downforce requirements, race distances, and Pirelli tire compound allocations ($C_1$ to $C_6$).
- **Telemetry Replay Module**: Submodule with FastF1 telemetry integration and 2D PySide/Arcade track replay.

---

## 🧠 Machine Learning Architecture

              ┌────────────────────────┐
              │ FastF1 & Ergast API    │
              │ Telemetry + Race Data  │
              └───────────┬────────────┘
                          │
           ┌──────────────┴──────────────┐
           ▼                             ▼
 ┌───────────────────┐         ┌───────────────────┐
 │  Circuit Profiler │         │ Feature Engineer  │
 │  • PCA + K-Means  │         │  • Pre-2018 Stats │
 │  • Pirelli Comps  │         │  • Rolling Form   │
 │  • Track DNA (K=4)│         │  • Time Decay     │
 └─────────┬─────────┘         └─────────┬─────────┘
           │                             │
           └──────────────┬──────────────┘
                          │
                          ▼
              ┌────────────────────────┐
              │   LGBMRanker Model     │
              │ (LambdaMART Objective) │
              │ Grouped by [Year, Rnd] │
              └───────────┬────────────┘
                          │
                          ▼
        ┌────────────────────────────────────┐
        │   Sequential Walk-Forward Engine   │
        │   1. Predict Grand Prix Grid       │
        │   2. Distribute FIA Points (25..1) │
        │   3. Propagate State & Standings   │
        │   4. Advance to Next Round         │
        └────────────────────────────────────┘


---

## 🔬 Modeling Strategy

### 1. Learning-to-Rank over Regression
Traditional regression predicts arbitrary finishing numbers, ignoring the fact that only one driver can occupy P1, P2, etc. By grouping data by `(Year, Round)` and optimizing NDCG / pairwise ranking losses, the model learns relative intra-race dynamics.

### 2. Time-Decay Sample Weighting
F1 car performance evolves rapidly within and across seasons. Training instances are weighted using an exponential half-life decay function:
$$\text{Weight} = \exp\left( -\frac{\Delta t}{\tau} \right)$$
where $\tau$ is calibrated ($2.0 - 3.0$ years) so that recent performance reflects current constructor hierarchies while preserving historical driver racecraft patterns.

### 3. Mitigating Rookie & Veteran Bias
A driver with 200+ GP starts (e.g., Hamilton, Alonso) creates heavy historical bias compared to a rookie with under 20 starts (e.g., Antonelli). To prevent the model from assigning structural disadvantages to rookies:
- Career totals are tracked via explicit pre-2018 history mappings.
- Raw historical `driverId` overfitting is stripped in favor of rolling form metrics (`points_last_5_races`, `team_points_last_3_races`, `is_rookie_season`).
- Regulation discontinuities (`is_new_regulations` for 2022 & 2026) act as performance levelers.

---

## 🏁 Sample Simulation: Baku 2026 (Round 15)

Example output from the sequential simulation engine:

| Pos | Driver | Constructor | FIA Points | Notes |
|:---:|:---|:---|:---:|:---|
| **1** | L. Hamilton | Scuderia Ferrari | **25** | ★ Race Winner |
| **2** | G. Russell | Mercedes AMG F1 | **18** | Podium |
| **3** | O. Piastri | McLaren | **15** | Podium |
| **4** | C. Leclerc | Scuderia Ferrari | **12** | Solid Team Points |
| **5** | M. Verstappen | Red Bull Racing | **10** | Top 5 Finish |
| **6** | K. Antonelli | Mercedes AMG F1 | **8** | Strong Rookie Points |
| **7** | L. Norris | McLaren | **6** | Points finish |
| **8** | A. Albon | Williams | **4** | Points finish |

*Standings and rolling constructor metrics are updated automatically before simulating Round 16.*

---

## 📁 Repository Structure

```text
├── f1_ranker_production_2026.ipynb   # Full production LGBMRanker & walk-forward engine
├── f1_ranker_antonelli_wins.ipynb   # Simulation runs & Antonelli trajectory tests
├── f1_ranker_tuned.ipynb            # Hyperparameter optimization & validation
├── clusteeer.ipynb                  # Circuit DNA clustering (K-Means + PCA)
├── circuit_characteristics.csv      # Track telemetry & aerodynamic profiles
├── circuiti_cluster.csv             # Clustered track assignments
├── f1_dataset_2018_hungary_2026.csv # Engineered dataset (2018 to mid-2026)
├── future_races_2026.csv            # Calendar & metadata for remaining 2026 GPs
├── f1-race-replay/                  # 2D interactive telemetry replay module
└── choose_lfs.py                    # Git LFS management & cache isolation tool
