"""Rebuild the main result tables and figures from the saved runs. Needs no GPU and no API key."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SWE = ROOT / "results" / "swebench"
WEB = ROOT / "results" / "mind2web"
FIGURES = ROOT / "figures"
BLUE, GRAY = "#2a6fb0", "#9aa5b1"


def swebench():
    """Notebook 1: issues resolved with and without memory."""
    trials = pd.read_csv(SWE / "scores_3_trials.csv").set_index("task")
    wide = pd.read_csv(SWE / "scores_17_tasks.csv").set_index("task")
    rows = []
    for number in (1, 2, 3):
        rows.append((f"Trial {number}, pytest", len(trials), trials[f"trial{number}_no_memory"].sum(),
                     trials[f"trial{number}_reasoningbank"].sum()))
    rows.append(("Three trials together", 3 * len(trials), sum(row[2] for row in rows), sum(row[3] for row in rows)))
    rows.append(("Other projects", len(wide), wide["no_memory"].sum(), wide["reasoningbank"].sum()))
    table = pd.DataFrame(rows, columns=["run", "attempts", "no_memory", "reasoningbank"])
    for name in ("no_memory", "reasoningbank"):
        table[f"{name}_pct"] = (100 * table[name] / table["attempts"]).round(1)
    print("SWE-Bench Verified, issues resolved\n" + table.to_string(index=False) + "\n")
    return table


def mind2web():
    """Notebook 2, test A: five ways to use memory on 12 held-out tasks."""
    results = json.loads((WEB / "learned_utility_quick_results.json").read_text(encoding="utf-8"))
    baseline = results["logs"]["No Memory"]
    rows = []
    for row in results["table"]:
        gains = [log["ssr"] - base["ssr"] for log, base in zip(results["logs"][row["condition"]], baseline)]
        rows.append({
            "method": row["condition"],
            "step_success_pct": round(row["ssr"], 1),
            "correct_steps": f"{round(row['ssr_micro'] * row['steps'] / 100)}/{row['steps']}",
            "element_accuracy_pct": round(row["ea"], 1),
            "action_f1_pct": round(row["af1"], 1),
            "memory_used_pct": round(row["retrieved_pct"], 1),
            "better": sum(gain > 0 for gain in gains),
            "worse": sum(gain < 0 for gain in gains),
        })
    table = pd.DataFrame(rows)
    print("Mind2Web, test A\n" + table.to_string(index=False) + "\n")
    return table


def bars(labels, values, colors, title, axis, path):
    """Horizontal bars with the value written at the end of each bar."""
    figure, plot = plt.subplots(figsize=(7.5, 0.55 * len(labels) + 1.3))
    drawn = plot.barh(labels, values, color=colors, height=0.62)
    plot.bar_label(drawn, fmt="%.1f%%", padding=4)
    plot.invert_yaxis()
    plot.set_xlim(0, max(values) * 1.18)
    plot.set_xlabel(axis)
    plot.set_title(title, loc="left", fontsize=11)
    plot.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    FIGURES.mkdir(exist_ok=True)
    swe, web = swebench(), mind2web()
    swe.to_csv(ROOT / "results" / "table_swebench.csv", index=False)
    web.to_csv(ROOT / "results" / "table_test_a.csv", index=False)
    labels, values = [], []
    for name in ("Three trials together", "Other projects"):
        row = swe[swe["run"].eq(name)].iloc[0]
        labels += [f"{name}: no memory", f"{name}: ReasoningBank"]
        values += [row["no_memory_pct"], row["reasoningbank_pct"]]
    bars(labels, values, [GRAY, BLUE] * 2, "SWE-Bench Verified: no measurable gain from memory",
         "Issues resolved", FIGURES / "swebench.png")
    bars(web["method"], web["step_success_pct"], [GRAY] + [BLUE] * 4,
         "Mind2Web test A: step success on 12 tasks (34 steps)", "Steps correct, mean per task", FIGURES / "test_a.png")
    print("Tables saved in results/, figures saved in figures/")


if __name__ == "__main__":
    main()
