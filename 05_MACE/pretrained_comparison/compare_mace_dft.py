import csv
import json
import time
import numpy as np
import torch
import importlib.metadata as md

from pathlib import Path
from ase.io import read, write
from mace.calculators import mace_mp

PROJECT = Path(__file__).resolve().parents[2]

SCREEN = (
    PROJECT / "03_DFT/H_adsorption_screening/"
    "run_20261210_180537"
)

MODEL = "medium-mpa-0"

SITES = ["FCC", "Top", "HCP", "Bridge"]

assert torch.cuda.is_available()

print("=" * 60)
print("MACE vs CP2K-rs COMPARISON")
print("=" * 60)

print("MACE:", md.version("mace-torch"))
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("Model:", MODEL)

# Load official pretrained model.

start = time.perf_counter()

calc = mace_mp(
    model=MODEL,
    device="cuda",
    default_dtype="float64",
    dispersion=False,
)

torch.cuda.synchronize()

loading_time = time.perf_counter() - start

print(f"Model loading time: {loading_time:.3f} s")

# GPU warm-up, excluded from inference timing.

warmup = read(SCREEN / "FCC/result.extxyz")
warmup.calc = calc
warmup.get_potential_energy()
warmup.get_forces()

torch.cuda.synchronize()
calc.reset()

print("GPU warm-up completed.")

results = []
all_force_errors = []
dataset = []

for site in SITES:

    print("\n" + "=" * 60)
    print("SYSTEM:", site)
    print("=" * 60)

    with open(SCREEN / site / "results.json") as f:
        ref = json.load(f)

    assert ref["scf_converged"]

    atoms = read(SCREEN / site / "result.extxyz")

    atoms.set_constraint()

    assert atoms.get_chemical_symbols() == (
        ["Pt"] * 16 + ["H"]
    )

    E_dft = float(ref["energy_eV"])

    F_dft = np.asarray(
        ref["forces_eV_per_A"]
    )

    assert F_dft.shape == (17, 3)

    calc.reset()
    atoms.calc = calc

    torch.cuda.synchronize()
    start = time.perf_counter()

    E_mace = float(atoms.get_potential_energy())

    F_mace = atoms.get_forces()

    torch.cuda.synchronize()

    mace_time = time.perf_counter() - start

    assert np.isfinite(E_mace)
    assert np.all(np.isfinite(F_mace))

    error = F_mace - F_dft

    force_mae = float(
        np.mean(np.abs(error))
    )

    force_rmse = float(
        np.sqrt(np.mean(error**2))
    )

    hydrogen_force_error = float(
        np.linalg.norm(error[-1])
    )

    all_force_errors.append(error)

    np.savez_compressed(
        f"{site}_forces.npz",
        DFT=F_dft,
        MACE=F_mace,
        error=error,
    )

    saved = atoms.copy()

    saved.info["site"] = site
    saved.info["DFT_energy"] = E_dft
    saved.info["MACE_energy"] = E_mace

    saved.arrays["DFT_forces"] = F_dft
    saved.arrays["MACE_forces"] = F_mace

    dataset.append(saved)

    row = {
        "site": site,
        "DFT_energy_eV": E_dft,
        "MACE_energy_eV": E_mace,
        "force_MAE_eV_per_A": force_mae,
        "force_RMSE_eV_per_A": force_rmse,
        "H_force_error_eV_per_A": (
            hydrogen_force_error
        ),
        "DFT_time_seconds": ref["elapsed_seconds"],
        "MACE_inference_seconds": mace_time,
    }

    results.append(row)

    print(json.dumps(row, indent=4))


# Compare relative energies using the same FCC reference.

E0_dft = results[0]["DFT_energy_eV"]
E0_mace = results[0]["MACE_energy_eV"]

for row in results:

    row["DFT_relative_energy_eV"] = (
        row["DFT_energy_eV"] - E0_dft
    )

    row["MACE_relative_energy_eV"] = (
        row["MACE_energy_eV"] - E0_mace
    )

    row["relative_energy_error_eV"] = (
        row["MACE_relative_energy_eV"]
        - row["DFT_relative_energy_eV"]
    )


DFT_ranking = sorted(
    results,
    key=lambda x: x["DFT_energy_eV"]
)

MACE_ranking = sorted(
    results,
    key=lambda x: x["MACE_energy_eV"]
)

# FCC is excluded from the relative-energy error
# metric because its error is zero by definition.

relative_errors = np.array([
    row["relative_energy_error_eV"]
    for row in results
    if row["site"] != "FCC"
])

force_errors = np.concatenate(
    all_force_errors,
    axis=0,
)

summary = {
    "model": MODEL,
    "MACE_version": md.version("mace-torch"),
    "PyTorch_version": torch.__version__,
    "GPU": torch.cuda.get_device_name(0),
    "precision": "float64",
    "number_of_structures": len(results),
    "model_loading_seconds": loading_time,
    "energy_reference_site": "FCC",
    "relative_energy_MAE_eV": float(
        np.mean(np.abs(relative_errors))
    ),
    "relative_energy_RMSE_eV": float(
        np.sqrt(np.mean(relative_errors**2))
    ),
    "overall_force_MAE_eV_per_A": float(
        np.mean(np.abs(force_errors))
    ),
    "overall_force_RMSE_eV_per_A": float(
        np.sqrt(np.mean(force_errors**2))
    ),
    "mean_MACE_inference_seconds": float(
        np.mean([
            r["MACE_inference_seconds"]
            for r in results
        ])
    ),
    "DFT_ranking": [
        r["site"] for r in DFT_ranking
    ],
    "MACE_ranking": [
        r["site"] for r in MACE_ranking
    ],
    "strongest_binding_site_agreement": (
        DFT_ranking[0]["site"]
        == MACE_ranking[0]["site"]
    ),
    "full_ranking_agreement": (
        [r["site"] for r in DFT_ranking]
        == [r["site"] for r in MACE_ranking]
    ),
    "integration_successful": True,
}

Path("summary.json").write_text(
    json.dumps(summary, indent=4)
)

Path("comparison.json").write_text(
    json.dumps(results, indent=4)
)

with open("comparison.csv", "w") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys()),
    )

    writer.writeheader()
    writer.writerows(results)

write(
    "PtH_DFT_MACE_dataset.extxyz",
    dataset,
)

print("\n" + "=" * 60)
print("FINAL MACE vs CP2K-rs RESULTS")
print("=" * 60)

print(json.dumps(summary, indent=4))

print("\nMACE COMPARISON COMPLETED SUCCESSFULLY")
