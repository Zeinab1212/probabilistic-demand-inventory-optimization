"""Visualize the cost of using a fixed safety buffer across penalty regimes."""
import matplotlib.pyplot as plt
import pandas as pd

m = pd.read_csv("retail_metrics.csv")
s = m.query("lead == 3 and model == 'Weekly naive'")
fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
for i, (policy, label, color) in enumerate([
    ("fixed90", "Fixed 90th percentile", "#ad4929"),
    ("selected", "Validation-selected percentile", "#086863")]):
    d = s[s.policy == policy]
    x = d.penalty.to_numpy()
    y = 100 * d.delta / (d.cost - d.delta)
    ax.plot(x, y, marker="o" if i else "s", label=label, color=color, lw=2.3)
ax.axhline(0, color="#526779", ls="--", lw=1)
ax.set(xticks=x, xlabel="Assumed cost per lost unit", ylabel="Cost change vs. point target (%)")
ax.set_title("Extra stock pays off as shortages get more expensive", loc="left", pad=14, weight="bold")
ax.spines[["right", "top"]].set_visible(False)
ax.legend(frameon=False)
fig.savefig("retail_cost.png", dpi=160)
