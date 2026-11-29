# Combined waterlogging model (Stage 1 terrain/drain + Stage 2 ward-day)

Separate working repo, derived from nishachari-here/WaterLoggingLog (branch stage1-graphsage-improvements). Nothing here is pushed to the team repo.

## Question
Which of Bengaluru's 198 wards gets a water-stagnation complaint on a given day? Same split as the team repo: train 2020-2023, test Jan 2024 to Jun 2025. Hyper-parameters tuned on 2023 only (train 2020-2022); the test period is scored once.

## Results (test set, 106,128 ward-days, 2,223 flood ward-days)
| model | auc | avg_precision | recall_at_5pct_far | precision_at_5pct_far | within_day_auc | n_features |
|---|---|---|---|---|---|---|
| A. repo best (stage2 baseline features) | 0.808 | 0.106 | 0.331 | 0.124 | 0.722 | 17 |
| B. A + rain history (lags 1-7, 14/30d totals) | 0.807 | 0.108 | 0.327 | 0.123 | 0.723 | 32 |
| C. B + richer terrain/drain (Stage-1-style) | 0.807 | 0.109 | 0.324 | 0.122 | 0.724 | 45 |
| D. C + ward complaint history (past only) | 0.82 | 0.121 | 0.339 | 0.127 | 0.74 | 54 |
| E. D + neighbour wards + city-wide previous day | 0.832 | 0.148 | 0.395 | 0.145 | 0.743 | 59 |

A is the team repo's best Stage 2 feature set (our rerun: AUC 0.808, repo CSV says 0.806). E is the combined model.
precision_at_5pct_far = share of alerts that are real when alarms are set to fire on 5% of non-flood ward-days.

## What each step adds
- B rain history: nothing. Lags and 14/30 day totals do not help beyond what A has.
- C richer terrain and drain features (slope, TPI, upstream area, drain length per km2, per-layer flood points): nothing.
- D each ward's own past complaints (flood 7/30/90/365 days, drain, other, days since last flood, all shifted one day): +0.013 AUC.
- E previous-day flood complaints in neighbouring wards and city-wide: +0.012 AUC, AP 0.121 to 0.148, recall at 5% false alarms 34% to 40%.

## Honest limits
- Krishna's Stage 1 graph CSVs (data/graph/gnn_graph_nodes.csv, edges.csv) are gitignored and not in the shared Drive, so his GraphSAGE risk score could not be fed in. Section C uses ward-level terrain/drain aggregates as a stand-in. Once the CSVs exist, add a per-ward mean/max Stage 1 score as a feature and re-run.
- E uses complaints from the previous day, so it needs the complaint feed to be current at prediction time.
- Still a weak alert system: about 1 in 7 alerts is real at 5% false alarms. Complaints are a noisy label for flooding.
- Ward-level mean features hide spots, and one test period (18 months) has few flood days.

## Run
1. Clone the team repo and run its run_terrain.py (builds data/processed rasters).
2. WL_DATA_ROOT=/path/to/team/repo python run.py N for N in 0..4 (one feature set each), results in outputs/metrics_N.json.
Needs: pandas numpy geopandas rasterio scikit-learn lightgbm shapely.
