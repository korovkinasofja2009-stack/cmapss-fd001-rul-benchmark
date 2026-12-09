import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = [0.1, 1.0, 10.0, 50.0, 100.0]
cols = ["engine_id", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

f1 = pd.read_csv("train_FD001.txt", sep=r"\s+", header=None, names=cols)
f2 = pd.read_csv("test_FD001.txt", sep=r"\s+", header=None, names=cols)
test_rul = pd.read_csv("RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])["RUL"].to_numpy()

# 1. Structural verification (20,631 train rows vs. 13,096 test rows)
train, test = (f1, f2) if len(f1) > len(f2) else (f2, f1)
assert len(train) == 20631 and len(test) == 13096 and len(test_rul) == 100

train = train.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
test = test.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
train["RUL"] = train.groupby("engine_id")["cycle"].transform("max") - train["cycle"]

# 2. Empirical variance of operating settings
for c in ["op1", "op2", "op3"]:
    print(f"{c}: var={train[c].var():.2e}, std={train[c].std():.6f}")

# 3. Training-set Pearson correlations & Top-3 selection
sensors = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
corr = train[sensors + ["RUL"]].corr()["RUL"].drop("RUL")
top3 = corr.abs().sort_values(ascending=False).head(3).index.tolist()  # ['s11', 's4', 's12']

def rmse(yt, yp):
    return float(np.sqrt(mean_squared_error(yt, yp)))

X, y, groups = train[sensors], train["RUL"], train["engine_id"]
test_last = test.groupby("engine_id", sort=True).tail(1).sort_values("engine_id")
gkf = GroupKFold(n_splits=5)

def tune_alpha(X_mat):
    scores = {}
    for a in ALPHAS:
        oof = np.full(len(train), np.nan)
        for tr, va in gkf.split(X_mat, y, groups):
            m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X_mat.iloc[tr], y.iloc[tr])
            oof[va] = m.predict(X_mat.iloc[va])
        scores[a] = rmse(y, oof)
    return min(scores, key=scores.get)

a14, a3 = tune_alpha(X), tune_alpha(train[top3])

# 4. Fit final models & evaluate on untouched 100-engine test set
mA = LinearRegression().fit(train[["cycle"]], y)
mB = make_pipeline(StandardScaler(), Ridge(alpha=a14)).fit(X, y)
mC = make_pipeline(StandardScaler(), Ridge(alpha=a3)).fit(train[top3], y)

pA = mA.predict(test_last[["cycle"]])
pB = mB.predict(test_last[sensors])
pC = mC.predict(test_last[top3])

for name, pred in [("Model A", pA), ("Model B", pB), ("Model C", pC)]:
    print(f"{name}: MAE={mean_absolute_error(test_rul, pred):.2f}, RMSE={rmse(test_rul, pred):.2f}, R2={r2_score(test_rul, pred):.3f}")

# 5. Paired Bootstrap 95% CI for RMSE Reduction (Model B vs Model A)
rng = np.random.default_rng(42)
diffs = []
for _ in range(10000):
    idx = rng.choice(len(test_rul), size=len(test_rul), replace=True)
    diffs.append(rmse(test_rul[idx], pA[idx]) - rmse(test_rul[idx], pB[idx]))
ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
print(f"RMSE Reduction (Model A - Model B): {rmse(test_rul, pA) - rmse(test_rul, pB):.2f} cycles (95% CI: [{ci_low:.2f}, {ci_high:.2f}])")

# 6. Degradation-stage error analysis for Model B
stages = [
    ("0-30 cycles", (test_rul >= 0) & (test_rul <= 30)),
    ("31-60 cycles", (test_rul >= 31) & (test_rul <= 60)),
    ("61-90 cycles", (test_rul >= 61) & (test_rul <= 90)),
    (">90 cycles", test_rul > 90),
]
for label, mask in stages:
    yt, yp = test_rul[mask], pB[mask]
    err = yp - yt
    print(f"{label}: n={len(yt)}, MAE={mean_absolute_error(yt, yp):.2f}, RMSE={rmse(yt, yp):.2f}, "
          f"SignedErr={np.mean(err):.2f}, Under={np.sum(err<0)}, Over={np.sum(err>0)}")

# 7. Generate corrected Figure 7 (Test-set Parity Plot)
plt.figure(figsize=(6.5, 6.0), dpi=300)
plt.scatter(test_rul, pB, alpha=0.8, edgecolors="k", linewidths=0.5, color="#1f77b4", label="Test Engines (n = 100)")
lims = [0, max(test_rul.max(), pB.max()) + 10]
plt.plot(lims, lims, "r--", linewidth=1.5, label="Ideal Parity (Predicted = True)")
plt.xlim(lims)
plt.ylim(lims)
plt.xlabel("True Remaining Useful Life (cycles)")
plt.ylabel("Predicted Remaining Useful Life (cycles)")
plt.title("Diagnostic Parity Plot: Model B (14-Sensor Ridge, Test Set)")
plt.legend(loc="upper left")
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig("figure7_parity_test.png")
