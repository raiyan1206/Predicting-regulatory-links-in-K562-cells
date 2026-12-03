python - <<'PY'
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/calibration.tsv", sep="\t")
q = df.loc[(df["group"] == "all") & (df["model"] == "quantum")].sort_values("mean_p")

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
ax.scatter(q["mean_p"], q["observed"], label="Quantum model")

for row in q.itertuples():
    ax.annotate(f"n={row.n}", (row.mean_p, row.observed),
                xytext=(4, 5), textcoords="offset points", fontsize=8)

ax.set(xlabel="Mean predicted probability", ylabel="Observed positive fraction",
       title="Calibration on external K562 pairs", xlim=(-0.05, 1.05), ylim=(-0.05, 1.05))
ax.legend()
fig.tight_layout()
fig.savefig("results/calibration_quantum.png", dpi=300)
PY
