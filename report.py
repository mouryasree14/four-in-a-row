import json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = [json.load(open(f"results/seed_{i}.json")) for i in range(3)]
arms = ["base", "normal", "disagreement"]
get = lambda a, f: np.array([f(r[a]) for r in runs]) * 100
print("arm           match%  (std)  early middle late | mistakes: high-disagreement vs other")
for a in arms:
    m = get(a, lambda x: x["match"])
    s = [get(a, lambda x: x["by_stage"][k]).mean() for k in ("early", "middle", "late")]
    print(f"{a:13s} {m.mean():5.1f}  ({m.std(ddof=1):.1f})  {s[0]:.1f}  {s[1]:.1f}  {s[2]:.1f} | "
          f"{get(a, lambda x: x['mistakes_high_disagreement']).mean():.1f} vs {get(a, lambda x: x['mistakes_other']).mean():.1f}")
d = get("disagreement", lambda x: x["match"]) - get("normal", lambda x: x["match"])
print("disagreement - normal, per seed:", d.round(1).tolist())
fig, ax = plt.subplots(figsize=(7, 4))
for i, a in enumerate(arms):
    ax.bar(np.arange(3) + (i - 1) * .27, [get(a, lambda x: x["by_stage"][k]).mean() for k in ("early", "middle", "late")], .27, label=a)
ax.set_xticks(range(3), ["early", "middle", "late"])
ax.set_ylabel("perfect-outcome moves (%)")
ax.set_ylim(0, 100)
ax.legend()
fig.tight_layout()
fig.savefig("results/mistake_map.png", dpi=150)
