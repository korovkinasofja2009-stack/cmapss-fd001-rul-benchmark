import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def rmse(yt: np.ndarray, yp: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(yt, yp)))


def eval_metrics(yt: np.ndarray, yp: np.ndarray) -> dict:
    err = yp - yt
    return {
        "MAE": round(float(mean_absolute_error(yt, yp)), 2),
        "RMSE": round(rmse(yt, yp), 2),
        "R2": round(float(r2_score(yt, yp)), 3),
        "Bias": round(float(np.mean(err)), 2),
        "MedianErr": round(float(np.median(err)), 2),
        "MinErr": round(float(np.min(err)), 2),
        "MaxErr": round(float(np.max(err)), 2),
        "NegPreds": int(np.sum(yp < 0)),
        "Within20": int(np.sum(np.abs(err) <= 20)),
    }


def main():
    cols = ["engine_id", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    files = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]

    print("=== 1. DATA INTEGRITY & CHECKSUMS ===")
    for fn in files:
        print(f"{fn}: SHA256={sha256_file(fn)}")

    f1 = pd.read_csv("train_FD001.txt", sep=r"\s+", header=None)
    f2 = pd.read_csv("test_FD001.txt", sep=r"\s+", header=None)
    test_rul_df = pd.read_csv("RUL_FD001.txt", sep=r"\s+", header=None)

    assert f1.shape[1] == 26 and f2.shape[1] == 26, "Expected 26 columns"
    f1.columns, f2.columns = cols, cols
    test_rul = test_rul_df.iloc[:, 0].to_numpy()

    train, test = (f1, f2) if len(f1) > len(f2) else (f2, f1)
    assert len(train) == 20631 and len(test) == 13096 and len(test_rul) == 100

    train = train.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    test = test.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    assert sorted(train["engine_id"].unique()) == list(range(1, 101))
    assert sorted(test["engine_id"].unique()) == list(range(1, 101))
    print("Verified: 26 columns, 100 train engines, 100 test engines aligned with 100 RUL labels.\n")

    train["RUL"] = train.groupby("engine_id")["cycle"].transform("max") - train["cycle"]
    test_last = test.groupby("engine_id", sort=True).tail(1).sort_values("engine_id").reset_index(drop=True)

    # 2. All 14 active sensor channels
    sensor_meta = {
        "s2": ("Total temperature at LPC outlet (T24)", "°R"),
        "s3": ("Total temperature at HPC outlet (T30)", "°R"),
        "s4": ("Total temperature at LPT outlet (T50)", "°R"),
        "s7": ("Total pressure at HPC outlet (P30)", "psia"),
        "s8": ("Physical fan speed (Nf)", "rpm"),
        "s9": ("Physical core speed (Nc)", "rpm"),
        "s11": ("Static pressure at HPC outlet (Ps30)", "psia"),
        "s12": ("Ratio of fuel flow to Ps30 (phi)", "pps/psi"),
        "s13": ("Corrected fan speed (NRf)", "rpm"),
        "s14": ("Corrected core speed (NRc)", "rpm"),
        "s15": ("Bypass ratio (BPR)", "dimensionless"),
        "s17": ("Bleed enthalpy (htBleed)", "unitless index"),
        "s20": ("HPT coolant bleed (W31)", "lbm/s"),
        "s21": ("LPT coolant bleed (W32)", "lbm/s"),
    }
    sensors = list(sensor_meta.keys())

    print("=== 2. ALL 14 SENSORS CORRELATION TABLE ===")
    corr_s = train[sensors + ["RUL"]].corr()["RUL"].drop("RUL")
    corr_df = pd.DataFrame({
        "Sensor": sensors,
        "Description": [sensor_meta[s][0] for s in sensors],
        "Units": [sensor_meta[s][1] for s in sensors],
        "r": [round(float(corr_s[s]), 3) for s in sensors],
        "abs_r": [round(float(abs(corr_s[s])), 3) for s in sensors],
    }).sort_values("abs_r", ascending=False).reset_index(drop=True)
    print(corr_df.to_string(index=False))

    # Figure 3: Inter-sensor correlation heatmap
    corr_mat = train[sensors].corr().abs()
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=300)
    im = ax.imshow(corr_mat.values, cmap="Reds", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(sensors)))
    ax.set_yticks(range(len(sensors)))
    ax.set_xticklabels(sensors, fontsize=8)
    ax.set_yticklabels(sensors, fontsize=8)
    for i in range(len(sensors)):
        for j in range(len(sensors)):
            val = corr_mat.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if val > 0.55 else "black")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Inter-Sensor Absolute Correlation Matrix (14 Active Channels)", fontsize=10)
    plt.tight_layout()
    plt.savefig("figure3_corr.png")
    plt.close()

    # 3. Hyperparameter search on logarithmic grid & leakage-free 5-fold GroupKFold CV
    ALPHAS = [0.1, 1.0, 10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0]
    X, y, groups = train[sensors], train["RUL"], train["engine_id"]
    gkf = GroupKFold(n_splits=5)

    print("\n=== 3. HYPERPARAMETER SEARCH (LOG GRID) & LEAKAGE-FREE CV ===")
    cv_results = {"Cycle_Ridge": {}, "Sensor14_Ridge": {}, "Top3_Ridge": {}}
    for a in ALPHAS:
        oof_cyc = np.full(len(train), np.nan)
        oof_14 = np.full(len(train), np.nan)
        oof_top3 = np.full(len(train), np.nan)

        for tr, va in gkf.split(X, y, groups):
            m_c = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(train[["cycle"]].iloc[tr], y.iloc[tr])
            oof_cyc[va] = m_c.predict(train[["cycle"]].iloc[va])

            m_14 = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X.iloc[tr], y.iloc[tr])
            oof_14[va] = m_14.predict(X.iloc[va])

            fold_corr = train.iloc[tr][sensors + ["RUL"]].corr()["RUL"].drop("RUL").abs()
            fold_top3 = fold_corr.sort_values(ascending=False).head(3).index.tolist()
            m_3 = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(train[fold_top3].iloc[tr], y.iloc[tr])
            oof_top3[va] = m_3.predict(train[fold_top3].iloc[va])

        cv_results["Cycle_Ridge"][a] = rmse(y, oof_cyc)
        cv_results["Sensor14_Ridge"][a] = rmse(y, oof_14)
        cv_results["Top3_Ridge"][a] = rmse(y, oof_top3)

    for mname, res in cv_results.items():
        best_a = min(res, key=res.get)
        print(f"{mname}: best_alpha={best_a}, CV_RMSE={res[best_a]:.3f}")

    # Figure 4: CV RMSE vs alpha
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    ax.plot(ALPHAS, [cv_results["Sensor14_Ridge"][a] for a in ALPHAS], marker="o", label="14-Sensor Ridge")
    ax.plot(ALPHAS, [cv_results["Top3_Ridge"][a] for a in ALPHAS], marker="s", label="Top-3 Sensor Ridge")
    ax.plot(ALPHAS, [cv_results["Cycle_Ridge"][a] for a in ALPHAS], marker="^", label="Cycle-Only Ridge")
    ax.set_xscale("log")
    ax.set_xlabel("Regularization Penalty alpha (log scale)")
    ax.set_ylabel("5-Fold Grouped CV RMSE (cycles)")
    ax.set_title("Cross-Validation RMSE Across Logarithmic Alpha Grid")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    plt.savefig("figure4_alpha.png")
    plt.close()

    best_a_cyc = min(cv_results["Cycle_Ridge"], key=cv_results["Cycle_Ridge"].get)
    best_a_14 = min(cv_results["Sensor14_Ridge"], key=cv_results["Sensor14_Ridge"].get)
    best_a_3 = min(cv_results["Top3_Ridge"], key=cv_results["Top3_Ridge"].get)
    top3_full_train = corr_df["Sensor"].head(3).tolist()

    # 4. Fair 6-model comparison on untouched 100-engine test set
    models = {
        "Mean Baseline": np.full(len(test_rul), y.mean()),
        "Cycle-Only OLS": LinearRegression().fit(train[["cycle"]], y).predict(test_last[["cycle"]]),
        f"Cycle-Only Ridge (a={best_a_cyc})": make_pipeline(StandardScaler(), Ridge(alpha=best_a_cyc)).fit(train[["cycle"]], y).predict(test_last[["cycle"]]),
        "14-Sensor OLS": make_pipeline(StandardScaler(), LinearRegression()).fit(X, y).predict(test_last[sensors]),
        f"Top-3 Sensor Ridge (a={best_a_3})": make_pipeline(StandardScaler(), Ridge(alpha=best_a_3)).fit(train[top3_full_train], y).predict(test_last[top3_full_train]),
        f"14-Sensor Ridge (a={best_a_14})": make_pipeline(StandardScaler(), Ridge(alpha=best_a_14)).fit(X, y).predict(test_last[sensors]),
    }

    print("\n=== 4. TEST SET COMPARISON (100 ENGINES) ===")
    summary_rows = []
    for name, pred in models.items():
        m = eval_metrics(test_rul, pred)
        m["Model"] = name
        summary_rows.append(m)
    summary_df = pd.DataFrame(summary_rows)[
        ["Model", "MAE", "RMSE", "R2", "Bias", "MedianErr", "MinErr", "MaxErr", "NegPreds", "Within20"]
    ]
    print(summary_df.to_string(index=False))

    # Save complete 100-engine test predictions
    pred_out = pd.DataFrame({"engine_id": test_last["engine_id"], "true_RUL": test_rul})
    for name, pred in models.items():
        pred_out[name] = np.round(pred, 4)
    pred_out.to_csv("test_predictions_100_engines.csv", index=False)

    # Figure 5: Model comparison bar chart
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=300)
    x_pos = np.arange(len(summary_df))
    w = 0.36
    ax.bar(x_pos - w / 2, summary_df["MAE"], width=w, label="Test MAE (cycles)")
    ax.bar(x_pos + w / 2, summary_df["RMSE"], width=w, label="Test RMSE (cycles)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(summary_df["Model"], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Error (cycles)")
    ax.set_title("Independent 100-Engine Test-Set Performance Across 6 Models")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    plt.savefig("figure5_models.png")
    plt.close()

    # 5. Paired Bootstrap 95% CI
    p_base = models["Cycle-Only OLS"]
    p_ridge = models[f"14-Sensor Ridge (a={best_a_14})"]
rng = np.random.default_rng(42)
diffs = []
for _ in range(10000):
idx = rng.choice(len(test_rul), size=len(test_rul), replace=True)
diffs.append(rmse(test_rul[idx], p_base[idx]) - rmse(test_rul[idx], p_ridge[idx]))
ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
print("\n=== 5. BOOTSTRAP 95% CI (Cycle-Only OLS minus 14-Sensor Ridge) ===")
print(f"Delta RMSE = {rmse(test_rul, p_base) - rmse(test_rul, p_ridge):.2f} cycles, 95% CI = [{ci_low:.2f}, {ci_high:.2f}]")
# 6. Degradation-stage stratification
print("\n=== 6. DEGRADATION STAGE STRATIFICATION (14-Sensor Ridge) ===")
stages = [
("0-30 cycles", (test_rul >= 0) & (test_rul <= 30)),
("31-60 cycles", (test_rul >= 31) & (test_rul <= 60)),
("61-90 cycles", (test_rul >= 61) & (test_rul <= 90)),
(">90 cycles", test_rul > 90),
("All engines", np.ones(len(test_rul), dtype=bool)),
]
stage_rows = []
for label, mask in stages:
yt, yp = test_rul[mask], p_ridge[mask]
err = yp - yt
stage_rows.append({
"Stage": label,
"n": len(yt),
"MAE": mean_absolute_error(yt, yp),
"RMSE": rmse(yt, yp),
"SignedErr": float(np.mean(err)),
"Under": int(np.sum(err < 0)),
"Over": int(np.sum(err > 0)),
})
print(f"{label:12s} | n={len(yt):3d} | MAE={mean_absolute_error(yt, yp):.2f} | RMSE={rmse(yt, yp):.2f} | SignedErr={np.mean(err):+.2f} | Under={np.sum(err<0)} | Over={np.sum(err>0)}")
# Figure 6: Stage stratification bar chart
st_df = pd.DataFrame(stage_rows[:-1])
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
xs = np.arange(len(st_df))
bw = 0.26
ax.bar(xs - bw, st_df["MAE"], width=bw, label="MAE (cycles)")
ax.bar(xs, st_df["RMSE"], width=bw, label="RMSE (cycles)")
ax.bar(xs + bw, st_df["SignedErr"], width=bw, label="Mean Signed Error (cycles)")
ax.set_xticks(xs)
ax.set_xticklabels([f"{r['Stage']}\n(n={r['n']})" for _, r in st_df.iterrows()], fontsize=8.5)
ax.set_ylabel("Error (cycles)")
ax.set_title("14-Sensor Ridge Prediction Error Across True-RUL Degradation Stages")
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend()
plt.tight_layout()
plt.savefig("figure6_stages.png")
plt.close()
# Figure 7: Diagnostic parity plot
fig, ax = plt.subplots(figsize=(6.0, 5.5), dpi=300)
ax.scatter(test_rul, p_ridge, alpha=0.82, edgecolors="k", linewidths=0.5, label="Test Engines (n = 100)")
lims = [min(0, float(np.min(p_ridge)) - 5), max(float(test_rul.max()), float(p_ridge.max())) + 10]
ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal Parity (Predicted = True)")
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel("True Remaining Useful Life (cycles)")
ax.set_ylabel("Predicted Remaining Useful Life (cycles)")
ax.set_title("Diagnostic Parity Plot: 14-Sensor Ridge (Uncapped Test Set)")
ax.legend(loc="upper left")
ax.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig("figure7_parity.png")
plt.close()
if name == "main":
main()
