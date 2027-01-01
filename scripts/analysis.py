"""Recompute confidence intervals and draw detailed figures from the saved runs.

Usage: python scripts/analysis.py <folder with the score files> <output folder for figures>
The score folder is searched recursively for:
  reasoningbank_No_Memory.json, reasoningbank_ReasoningBank.json   (public WebArena rerun, GitHub issue 6)
  scores_3_trials.csv, scores_wide_partial.csv                     (our SWE-Bench scores)
  learned_utility_development_pairs.csv, learned_utility_quick_results.json   (our test A)
"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
find = lambda name: next(SRC.rglob(name))
rng = np.random.default_rng(0)
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
GRAY, BLUE, ORANGE, AQUA = "#8c8c8c", "#257de0", "#f47230", "#00b894"
installed = {f.name for f in font_manager.fontManager.ttflist}
FONTS = [f for f in ("Calibri", "Carlito", "DejaVu Sans") if f in installed]
plt.rcParams.update({"font.family": FONTS, "font.size": 11,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False})


def boot(x, n=20000):
    return np.percentile(rng.choice(x, (n, len(x))).mean(1), [2.5, 97.5])


# 1. Public WebArena Shopping rerun -----------------------------------------
cold, warm = [{t["task_id"]: t for t in json.load(open(find(f"reasoningbank_{n}.json")))["tasks"]}
              for n in ("No_Memory", "ReasoningBank")]
d = np.array([int(warm[i]["cum_reward_success"]) - int(cold[i]["cum_reward_success"]) for i in cold])
se = d.std(ddof=1) / len(d) ** .5
shop = 100 * np.array([d.mean(), d.mean() - 1.96 * se, d.mean() + 1.96 * se])
print("Shopping rerun gain, 95% CI:", shop.round(1), "| memory only", (d > 0).sum(), "| no memory only", (d < 0).sum())
judged = [t for t in warm.values() if t["autoeval_success"] is not None]
agree = sum(t["autoeval_success"] == t["cum_reward_success"] for t in judged)
print(f"Self-judge agrees with the reward on {agree}/{len(judged)} = {100 * agree / len(judged):.1f}%")

# 2. Our SWE-Bench trials, resampling tasks (not runs) -----------------------
rows = list(csv.DictReader(open(find("scores_3_trials.csv"))))
val = lambda r, k, m: r[f"trial{k}_{m}"] == "True"
per_task = np.array([np.mean([val(r, k, "reasoningbank") - int(val(r, k, "no_memory")) for k in (1, 2, 3)]) for r in rows])
swe = 100 * np.array([per_task.mean(), *boot(per_task)])
print("SWE-Bench trials gain, 95% CI:", swe.round(1))

# 3. Test A -------------------------------------------------------------------
logs = json.load(open(find("learned_utility_quick_results.json")))["logs"]
arms = ["No Memory", "ReasoningBank", "Gated retrieval", "Learned gate (similarity only)"]
ssr = {a: np.array([t["ssr"] for t in logs[a]]) for a in logs}
for a in logs:
    z = ssr[a] - ssr["No Memory"]
    print(f"{a}: all {100*ssr[a].mean():.1f} Service {100*ssr[a][:6].mean():.1f} Info {100*ssr[a][6:].mean():.1f}"
          f" | vs No Memory {100*z.mean():+.1f}", (100 * boot(z)).round(1))

# 4. What the learned gate learned -------------------------------------------
pairs = list(csv.DictReader(open(find("learned_utility_development_pairs.csv"))))
x, y = [np.array([float(p[c]) for p in pairs]) for c in ("similarity", "ssr_gain")]
gate = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x[:, None], y)
s = np.linspace(0, .4, 4001)
zero = s[np.argmax(gate.predict(s[:, None]) <= 0)]
print(f"Learned gate accepts a memory only when similarity < {zero:.3f}")


# Figure 1: the loop ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 2.75)); ax.set(xlim=(-1, 101), ylim=(0, 40)); ax.axis("off")
def box(x0, y0, w, h, title, sub, face="#f3f4f6", edge="#c4c7cc"):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=face, ec=edge, lw=1))
    ax.text(x0 + w / 2, y0 + h * .66, title, ha="center", va="center", weight="bold", fontsize=10.5)
    ax.text(x0 + w / 2, y0 + h * .30, sub, ha="center", va="center", color=MUTED, fontsize=8.8, linespacing=1.15)
def arrow(a, b, **k): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=MUTED, lw=1.2, **k))
box(0, 22, 15, 15, "New task", "next in\nthe stream")
box(21, 22, 16, 15, "Retrieve", "most similar\npast experience")
box(43, 22, 16, 15, "Gate", "use the memory\nor ignore it?", "#fdeade", ORANGE)
box(65, 22, 14, 15, "Act", "agent solves\nthe task")
box(85, 22, 15, 15, "Judge", "the model rates\nits own attempt")
box(21, 1, 38, 12, "ReasoningBank", "lessons: title, description, content", "#e3effc", BLUE)
box(70, 1, 30, 12, "Distill", "up to 3 lessons, from\nsuccess or failure")
for a, b in (((15, 29.5), (21, 29.5)), ((37, 29.5), (43, 29.5)), ((59, 29.5), (65, 29.5)), ((79, 29.5), (85, 29.5)),
             ((92.5, 22), (92.5, 13)), ((70, 7), (59, 7)), ((29, 13), (29, 22))): arrow(a, b)
ax.text(51, 38.6, "our extension", ha="center", color="#b8470f", fontsize=9, style="italic")
fig.savefig(OUT / "fig1_loop.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# Figure 2: gains -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 2.7))
items = [("WebArena Shopping, paper (187 tasks)", 10.7, None, GRAY), ("WebArena Shopping, public rerun (187 tasks)", shop[0], shop[1:], BLUE),
         ("SWE-Bench, paper (500 tasks)", 4.6, None, GRAY), ("SWE-Bench, ours: 3 × 19 pytest tasks", swe[0], swe[1:], BLUE),
         ("SWE-Bench, ours: 17 tasks, other projects", 0, None, BLUE)]
for i, (name, v, ci, c) in enumerate(items):
    yy = -i - (.45 if i > 1 else 0)
    if ci is not None: ax.plot(ci, [yy, yy], color=c, lw=2, solid_capstyle="round")
    ax.plot(v, yy, "o", ms=9, color=c, mec="white", mew=1.5)
    ax.text(v, yy + .27, f"{v:+.1f}".replace("+0.0", "0").replace("-", "−"), ha="center", fontsize=9.5)
ax.axvline(0, color="#999999", lw=1, zorder=0); ax.set_yticks([0, -1, -2.45, -3.45, -4.45], [i[0] for i in items])
ax.set_xlim(-10, 14); ax.set_ylim(-5, .7); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
ax.tick_params(length=0); ax.spines["left"].set_visible(False)
ax.set_xlabel("Gain from memory (percentage points)")
fig.savefig(OUT / "fig2_gains.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# Figure 3: test A before and after the domain change -------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.25), sharey=True)
names = ["No Memory", "ReasoningBank", "Fixed threshold", "Learned filter"]
for ax, (t, sl) in zip(axes, (("All 12 tasks", slice(None)), ("First 6 tasks (Service)", slice(0, 6)), ("After the change, 6 tasks (Info)", slice(6, 12)))):
    v = [100 * ssr[a][sl].mean() for a in arms]
    ax.barh(range(4), v, color=[GRAY, BLUE, ORANGE, AQUA], height=.6)
    for i, q in enumerate(v): ax.text(q + .8, i, f"{q:.1f}", va="center", fontsize=9.5)
    ax.set_title(t, fontsize=10, loc="left", color=INK); ax.set_xlim(0, 38); ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks(range(4), names); ax.tick_params(length=0); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
axes[0].invert_yaxis(); fig.supxlabel("Step success (%), mean per task", fontsize=10, color=MUTED, y=.02); fig.tight_layout(w_pad=1.2)
fig.savefig(OUT / "fig3_test_a.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# Figure 4: training data of the learned gate ---------------------------------
fig, ax = plt.subplots(figsize=(7.2, 2.5))
ax.axvspan(zero, .4, color="#f3f4f6"); ax.axhline(0, color="#999999", lw=1)
ax.plot(s, 100 * gate.predict(s[:, None]), color=AQUA, lw=2)
ax.plot(x, 100 * y, "o", ms=8, color=BLUE, mec="white", mew=1.2)
ax.plot([.16, .16], [-4, 15], color=ORANGE, lw=1.5, ls=(0, (4, 3)))
ax.text(.163, 11.5, "fixed threshold:\nuse at or above 0.16", fontsize=9, va="center")
ax.text(zero + .004, 11.5, f"learned filter refuses\nmemories above {zero:.2f}", fontsize=9, va="center")
ax.text(x[y > 0][0] + .006, 20, "the only example where memory changed the score", fontsize=9, va="center")
ax.text(.002, 5.4, "fitted gain", fontsize=9)
ax.set(xlim=(-.008, .4), ylim=(-4, 23), xlabel="Similarity between the new task and the retrieved memory", ylabel="Gain in step\nsuccess (points)")
ax.tick_params(length=0); fig.savefig(OUT / "fig4_gate.png", dpi=220, bbox_inches="tight")
