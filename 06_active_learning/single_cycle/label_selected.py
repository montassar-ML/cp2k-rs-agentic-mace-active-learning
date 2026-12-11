import os
import json
import time
import numpy as np
import cp2k_rs

from pathlib import Path
from ase.io import read, write
from cp2k_rs import CP2KSettings
from cp2k_rs.ase import CP2K

ROOT = Path.cwd().resolve()

PROJECT = Path(__file__).resolve().parents[2]

SCREEN = (
    PROJECT / "03_DFT/H_adsorption_screening/"
    "run_20261210_180537"
)

NPROC = 16

# Load automatically selected candidate.

with open(ROOT / "acquisition.json") as f:
    acquisition = json.load(f)

candidate = acquisition["selected_candidate"]

atoms = read(ROOT / "selected.extxyz")
atoms.calc = None
atoms.set_constraint()

assert atoms.get_chemical_symbols() == (
    ["Pt"] * 16 + ["H"]
)

predictions = np.load(
    ROOT / "selected_predictions.npz"
)

F_MPA0 = predictions["MPA0_forces"]
F_MP0 = predictions["MP0_forces"]

assert F_MPA0.shape == (17, 3)
assert F_MP0.shape == (17, 3)

print("=" * 60)
print("ACTIVE LEARNING: DFT LABELLING")
print("=" * 60)

print("Selected candidate:", candidate)
print("Software:", cp2k_rs.versions())
print("MPI ranks:", NPROC)

print(
    "Hydrogen force disagreement:",
    np.linalg.norm(F_MPA0[-1] - F_MP0[-1]),
    "eV/A",
)

# Same DFT methodology as previous Pt-H screening.

settings = CP2KSettings(
    functional="PBE",
    basis_set="DZVP-MOLOPT-GTH",
    potential="GTH-PBE",
    kinds={
        "Pt": (
            "DZVP-MOLOPT-SR-GTH-q18",
            "GTH-PBE-q18",
        ),
        "H": (
            "DZVP-MOLOPT-GTH",
            "GTH-PBE-q1",
        ),
    },
    cutoff=600.0,
    rel_cutoff=60.0,
    max_scf=200,
    eps_scf=1e-7,
    diagonalization=True,
    added_mos=40,
    smearing_k=300.0,
    mixing_alpha=0.2,
    kpts=(3, 3, 1),
    scf_guess="ATOMIC",
)

directory = ROOT / "dft_label"

# Protect previous results from accidental overwrite.

directory.mkdir(exist_ok=False)

start = time.perf_counter()

try:

    os.chdir(directory)

    write("initial.extxyz", atoms)

    with CP2K(
        settings=settings,
        nproc=NPROC,
        charge=0,
        multiplicity=2,
        uks=True,
        output="cp2k_output.log",
    ) as calc:

        atoms.calc = calc

        E_DFT = float(
            atoms.get_potential_energy()
        )

        F_DFT = atoms.get_forces()

        write("result.extxyz", atoms)

    log = Path("cp2k_output.log").read_text(
        errors="replace"
    )

    if (
        "SCF run converged" not in log
        or "SCF run NOT converged" in log
    ):
        raise RuntimeError(
            "DFT electronic convergence failed"
        )

finally:

    os.chdir(ROOT)

elapsed = time.perf_counter() - start

assert np.isfinite(E_DFT)
assert np.all(np.isfinite(F_DFT))

# Compare both pretrained models against DFT.

def force_metrics(prediction):

    error = prediction - F_DFT

    return {
        "force_MAE_eV_per_A": float(
            np.mean(np.abs(error))
        ),
        "force_RMSE_eV_per_A": float(
            np.sqrt(np.mean(error**2))
        ),
        "hydrogen_force_error_eV_per_A": float(
            np.linalg.norm(error[-1])
        ),
        "hydrogen_force_vector_eV_per_A":
            prediction[-1].tolist(),
    }

comparison = {
    "MACE_MPA_0": force_metrics(F_MPA0),
    "MACE_MP_0": force_metrics(F_MP0),
}

best_model = min(
    comparison,
    key=lambda model:
        comparison[model][
            "hydrogen_force_error_eV_per_A"
        ],
)

# Assemble the existing four DFT-labelled structures.

dataset = []

for site in ["FCC", "Top", "HCP", "Bridge"]:

    structure = read(
        SCREEN / site / "result.extxyz"
    )

    structure.calc = None
    structure.set_constraint()

    with open(
        SCREEN / site / "results.json"
    ) as f:
        ref = json.load(f)

    assert ref["scf_converged"]

    structure.info["candidate_id"] = site

    structure.info["DFT_energy"] = (
        ref["energy_eV"]
    )

    structure.arrays["DFT_forces"] = np.asarray(
        ref["forces_eV_per_A"]
    )

    dataset.append(structure)

# Append the newly acquired DFT-labelled structure.

labelled = atoms.copy()

labelled.info["candidate_id"] = candidate
labelled.info["DFT_energy"] = E_DFT
labelled.arrays["DFT_forces"] = F_DFT

dataset.append(labelled)

assert len(dataset) == 5

write(
    ROOT / "updated_DFT_dataset.extxyz",
    dataset,
)

np.savez_compressed(
    ROOT / "force_comparison.npz",
    DFT=F_DFT,
    MPA0=F_MPA0,
    MP0=F_MP0,
)

results = {
    "selected_candidate": candidate,
    "acquisition_score_eV_per_A":
        acquisition["selected_score_eV_per_A"],
    "DFT_energy_eV": E_DFT,
    "DFT_hydrogen_force_eV_per_A":
        F_DFT[-1].tolist(),
    "SCF_converged": True,
    "model_comparison": comparison,
    "lowest_hydrogen_force_error_model":
        best_model,
    "initial_dataset_size": 4,
    "new_DFT_labels": 1,
    "updated_dataset_size": len(dataset),
    "model_retraining": False,
    "geometry_optimization": False,
    "mpi_ranks": NPROC,
    "elapsed_seconds": elapsed,
    "acquisition_labelling_successful": True,
}

Path("labelling_results.json").write_text(
    json.dumps(results, indent=4)
)

print("\n" + "=" * 60)
print("FINAL ACTIVE LEARNING RESULTS")
print("=" * 60)

print(json.dumps(results, indent=4))

print("\nDATASET UPDATED: 4 -> 5")
print("ACQUISITION AND LABELLING COMPLETED")
