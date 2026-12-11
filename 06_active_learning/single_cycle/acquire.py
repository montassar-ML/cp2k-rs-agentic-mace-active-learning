import json
import csv
import numpy as np
import torch

from pathlib import Path
from ase.io import read, write
from mace.calculators import mace_mp

PROJECT = Path(__file__).resolve().parents[2]

SCREEN = (
    PROJECT / "03_DFT/H_adsorption_screening/"
    "run_20261210_180537"
)

sites = ["FCC", "Top", "HCP", "Bridge"]

models = ["medium-mpa-0", "medium"]

candidates = {}
predictions = {}

# Generate eight unlabelled configurations.

for site in sites:

    base = read(SCREEN / site / "result.extxyz")
    base.calc = None
    base.set_constraint()

    for dz in [-0.10, 0.10]:

        atoms = base.copy()
        atoms.positions[-1, 2] += dz

        name = f"{site}_dz{dz:+.2f}"

        atoms.info["candidate_id"] = name
        atoms.info["displacement_A"] = dz

        candidates[name] = atoms
        predictions[name] = {}

write(
    "candidate_pool.extxyz",
    list(candidates.values()),
)

print("Generated candidates:", len(candidates))

# Predict with two official pretrained models.

for model in models:

    print("\nLoading model:", model, flush=True)

    calc = mace_mp(
        model=model,
        device="cuda",
        default_dtype="float64",
        dispersion=False,
    )

    for name, atoms in candidates.items():

        structure = atoms.copy()

        calc.reset()
        structure.calc = calc

        energy = float(
            structure.get_potential_energy()
        )

        forces = structure.get_forces()

        assert np.isfinite(energy)
        assert np.all(np.isfinite(forces))

        predictions[name][model] = {
            "energy_eV": energy,
            "forces": forces.copy(),
        }

        print(
            model, name,
            "E =", energy,
            flush=True,
        )

    del structure
    del calc
    torch.cuda.empty_cache()

# Calculate acquisition scores.

results = []

for name in candidates:

    f1 = predictions[name][models[0]]["forces"]
    f2 = predictions[name][models[1]]["forces"]

    difference = f1 - f2

    h_disagreement = float(
        np.linalg.norm(difference[-1])
    )

    force_disagreement = float(
        np.sqrt(np.mean(difference**2))
    )

    results.append({
        "candidate": name,
        "H_force_disagreement_eV_per_A":
            h_disagreement,
        "overall_force_disagreement_RMSE":
            force_disagreement,
    })

results.sort(
    key=lambda row:
        row["H_force_disagreement_eV_per_A"],
    reverse=True,
)

selected = results[0]["candidate"]

write(
    "selected.extxyz",
    candidates[selected],
)

np.savez_compressed(
    "selected_predictions.npz",
    MPA0_forces=predictions[selected][models[0]]["forces"],
    MP0_forces=predictions[selected][models[1]]["forces"],
)

with open("acquisition.csv", "w") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys()),
    )

    writer.writeheader()
    writer.writerows(results)

summary = {
    "models": models,
    "candidate_count": len(candidates),
    "selected_count": 1,
    "selected_candidate": selected,
    "acquisition_score":
        "Hydrogen force disagreement",
    "selected_score_eV_per_A":
        results[0]["H_force_disagreement_eV_per_A"],
    "ranking": results,
}

Path("acquisition.json").write_text(
    json.dumps(summary, indent=4)
)

print("\n" + "=" * 60)
print("ACQUISITION RESULTS")
print("=" * 60)

for rank, row in enumerate(results, 1):

    print(
        rank,
        row["candidate"],
        f"{row['H_force_disagreement_eV_per_A']:.6f}"
        " eV/A",
    )

print("\nSELECTED CANDIDATE:", selected)
print("ACQUISITION COMPLETED SUCCESSFULLY")
