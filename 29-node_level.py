"""Node/street-level test of Stage 1 within wards.
Node label: within 150 m of an official BBMP/KSRSAC flood point (same 399 points Stage 1 trained on;
scores are out-of-fold by zone, so the check is fair). Protocol: test period = Jan 2024-Jun 2025 for ward-day parts.
"""
import numpy as np, pandas as pd, geopandas as gpd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from src import labels, config

nodes = pd.read_csv("data_small/stage1_node_risk_scores.csv")
wards = labels.wards()
g = gpd.GeoDataFrame(nodes, geometry=gpd.points_from_xy(nodes.lon, nodes.lat), crs="EPSG:4326")
j = gpd.sjoin(g, wards[["ward", "zone", "geometry"]], predicate="within").drop(columns="index_right")
pts = labels.flood_points()  # metric CRS
jm = j.to_crs(config.CRS_METRIC)
tree = cKDTree(np.c_[pts.geometry.x, pts.geometry.y])
d, _ = tree.query(np.c_[jm.geometry.x, np.full(len(jm), 0)] if False else np.c_[jm.geometry.x, jm.geometry.y])
j["y_node"] = (d <= 150).astype(int)
print("nodes", len(j), "labelled flood nodes", int(j.y_node.sum()), "(%.1f%%)" % (100 * j.y_node.mean()))

# 1) within-ward AUC of Stage 1 score vs node label
rows = []
for w_, d_ in j.groupby("ward"):
    if d_.y_node.sum() >= 3 and d_.y_node.sum() < len(d_) - 3:
        s = d_.risk_score.to_numpy(); y = d_.y_node.to_numpy()
        thr = np.quantile(s, 0.8)
        rows.append({"ward": w_, "zone": d_.zone.iloc[0], "n": len(d_), "n_pos": int(y.sum()),
                     "auc": roc_auc_score(y, s), "top20_capture": float(y[s >= thr].mean())})
ww = pd.DataFrame(rows)
print("\nwithin-ward AUC: wards %d, mean %.3f, median %.3f, share>0.5 %.2f" % (
    len(ww), ww.auc.mean(), ww.auc.median(), (ww.auc > .5).mean()))
print("top-20%% capture: mean %.3f (random = 0.20)" % ww.top20_capture.mean())
print(ww.groupby("zone").agg(wards=("ward", "size"), mean_auc=("auc", "mean"), capture=("top20_capture", "mean")).round(3).to_string())

# 2) node-day ranking on the test period: combined = ward-day risk (E) x within-ward share of Stage 1
t = pd.read_csv("/tmp/final_scores.csv", parse_dates=["date"])  # test ward-days with score_E
j = j.merge(ww[["ward"]], on="ward", how="inner")
j["share"] = j.risk_score / j.groupby("ward").risk_score.transform("sum")
flood_days = t[t.y == 1][["date", "ward"]]
fd = flood_days.merge(t[["date", "ward", "score_E"]], on=["date", "ward"])
nd = fd.merge(j[["ward", "node_id", "y_node", "risk_score", "share"]], on="ward")
nd["s_comb"] = nd.score_E * nd.share
# within flooded ward on its flood day: does combined rank labelled nodes up? (uniform-in-ward baseline = 0.5)
aucs = []
for (dt, w_), d_ in nd.groupby(["date", "ward"]):
    if d_.y_node.sum() >= 1 and d_.y_node.sum() < len(d_):
        aucs.append(roc_auc_score(d_.y_node, d_.s_comb))
aucs = np.array(aucs)
print("\nnode-day test: %d flood ward-days (wards with node labels)" % len(aucs))
print("within-ward-day AUC of Stage2 x Stage1-share: mean %.3f median %.3f (Stage 2 alone = 0.500 uniform)" % (aucs.mean(), np.median(aucs)))
# top-20% city-wide capture on flood days vs all test days
thr_all = np.quantile(j.risk_score.to_numpy(), .8)  # static part identical; capture by s_comb within flood days
cap_f = np.mean([d_.y_node[d_.s_comb >= np.quantile(d_.s_comb, .8)].mean() for _, d_ in nd.groupby(["date", "ward"]) if d_.y_node.sum() >= 1])
print("within flooded wards, top-20%% of combined score captures %.3f of labelled nodes (random .20, static s1 %.3f)" % (cap_f, ww.top20_capture.mean()))
j[["node_id", "ward", "y_node", "risk_score", "share"]].to_csv("outputs/node_labels_scores.csv", index=False)
ww.to_csv("outputs/node_level_within_ward.csv", index=False)
import json; json.dump({"within_ward_auc_mean": float(ww.auc.mean()), "within_ward_auc_median": float(ww.auc.median()),
                       "top20_capture_mean": float(ww.top20_capture.mean()), "node_day_auc_mean": float(aucs.mean()),
                       "node_day_auc_median": float(np.median(aucs)), "n_flood_ward_days": int(len(aucs)),
                       "label_rule": "node within 150 m of an official flood point"}, open("outputs/node_level_metrics.json", "w"), indent=1)
print("DONE")
