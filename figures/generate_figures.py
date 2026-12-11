import json
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

TEAL = "#087F8C"
NAVY = "#253B56"
GOLD = "#D69E36"
RED = "#B54545"
GRAY = "#8292A6"


def load_json(path):
    return json.loads((ROOT / path).read_text())


def save(fig, name):
    fig.savefig(
        OUT / f"{name}.png",
        dpi=250,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        OUT / f"{name}.svg",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print("Generated:", name)


def diagram(title, labels, name, colors=None):

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ys = np.linspace(0.88, 0.12, len(labels))

    for i, (label, y) in enumerate(zip(labels, ys)):

        color = colors[i] if colors else TEAL

        ax.text(
            0.5, y, label,
            ha="center",
            va="center",
            color=color,
            fontsize=11,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.65",
                facecolor="#F4F7FA",
                edgecolor=color,
                linewidth=1.5,
            ),
        )

        if i < len(labels) - 1:
            ax.annotate(
                "",
                xy=(0.5, ys[i+1] + 0.045),
                xytext=(0.5, y - 0.045),
                arrowprops=dict(
                    arrowstyle="->",
                    color=GRAY,
                    lw=1.6,
                ),
            )

    ax.set_title(title, fontsize=15,
                 fontweight="bold", pad=18)

    save(fig, name)


# Figure 1: Conceptual workflow

diagram(
    "CP2K-rs for AI-driven computational catalysis",
    [
        "ASE | Atomic configuration generation",
        "MACE | Fast energy and force predictions",
        "Active learning | Candidate acquisition",
        "CP2K-rs | DFT reference labelling",
        "Physical validation | Evidence-based decisions",
    ],
    "01_workflow",
)


# Figure 2: Numerical diagnostics

d = load_json(
    "03_DFT/Pt111_diagnostics/comparison.json"
)

expected = d["linear_force_prediction_eV"]

labels = [
    "Reused environment",
    "Fresh environment",
    "Translated structure",
]

errors = [
    abs(d["reused_delta_E_eV"] - expected),
    abs(d["fresh_delta_E_eV"] - expected),
    abs(d["shifted_delta_E_eV"] - expected),
]

fig, ax = plt.subplots(figsize=(8, 4.5))

bars = ax.bar(
    labels, errors,
    color=[RED, TEAL, NAVY]
)

ax.set_yscale("log")
ax.set_ylabel("Energy consistency residual (eV)")
ax.set_title("Periodic DFT: numerical consistency")

ax.axhline(
    0.02,
    color=GOLD,
    linestyle="--",
    label="Diagnostic tolerance",
)

for bar, value in zip(bars, errors):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        value * 1.2,
        f"{value:.6f}",
        ha="center",
        fontsize=10,
    )

ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.15)

save(fig, "02_diagnostics")


# Figure 3: DFT versus MACE relative energies

with open(
    ROOT / "05_MACE/pretrained_comparison/comparison.csv"
) as f:
    rows = list(csv.DictReader(f))

sites = [r["site"] for r in rows]

dft = np.array([
    float(r["DFT_relative_energy_eV"])
    for r in rows
]) * 1000

mace = np.array([
    float(r["MACE_relative_energy_eV"])
    for r in rows
]) * 1000

x = np.arange(len(sites))

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.bar(
    x - 0.19, dft, 0.38,
    color=NAVY, label="CP2K-rs"
)

ax.bar(
    x + 0.19, mace, 0.38,
    color=TEAL, label="MACE-MPA-0"
)

ax.set_xticks(x, sites)
ax.set_ylabel("Relative energy (meV)")
ax.set_title("Pretrained MACE versus DFT")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.15)

save(fig, "03_mace_comparison")


# Figure 4: Active learning acquisition

a = load_json(
    "06_active_learning/single_cycle/acquisition.json"
)

ranking = a["ranking"]

names = [
    r["candidate"].replace("_dz", " ")
    for r in ranking
]

scores = [
    r["H_force_disagreement_eV_per_A"]
    for r in ranking
]

fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    names, scores,
    color=[TEAL] + [GRAY]*(len(scores)-1)
)

ax.invert_yaxis()

for i, value in enumerate(scores):
    ax.text(value + 0.012, i,
            f"{value:.3f}", va="center")

ax.set_xlim(0, max(scores)*1.2)
ax.set_xlabel("Hydrogen force disagreement (eV/A)")
ax.set_title("Active learning: candidate acquisition")
ax.grid(axis="x", alpha=0.15)

save(fig, "04_active_learning")


# Figure 5: Agentic decision replay

trace = load_json(
    "07_agentic_workflow/diagnostic_replay/"
    "decision_trace.json"
)

labels = [
    f"{r['step']}. {r['action']}"
    for r in trace
]

diagram(
    "Rule-based diagnostic replay",
    labels,
    "05_agentic_workflow",
    colors=[NAVY, RED, RED, GOLD, TEAL, TEAL],
)

print("\nAll five figures generated successfully.")
