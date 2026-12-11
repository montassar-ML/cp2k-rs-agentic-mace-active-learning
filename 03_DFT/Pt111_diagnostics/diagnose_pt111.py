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
NPROC = 16

frames = read(
    "../Pt111_clean_optimization/Pt111_optimization.traj",
    index=":"
)

assert len(frames) >= 2

a0 = frames[0].copy()
a1 = frames[1].copy()

a0.calc = None
a1.calc = None

settings = CP2KSettings(
    functional="PBE",
    basis_set="DZVP-MOLOPT-SR-GTH-q18",
    potential="GTH-PBE-q18",
    cutoff=600.0,
    rel_cutoff=60.0,
    max_scf=200,
    eps_scf=1e-7,
    diagonalization=True,
    added_mos=40,
    smearing_k=300.0,
    mixing_alpha=0.2,
    kpts=(3, 3, 1),
)

results = {}

print("Software:", cp2k_rs.versions())
print("MPI ranks:", NPROC)

def evaluate(atoms, calc, label):

    atoms.calc = calc

    start = time.perf_counter()

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces(
        apply_constraint=False
    )

    elapsed = time.perf_counter() - start

    assert np.isfinite(energy)
    assert np.all(np.isfinite(forces))

    result = {
        "energy_eV": float(energy),
        "forces_eV_per_A": forces.tolist(),
        "fmax_eV_per_A": float(
            np.linalg.norm(forces, axis=1).max()
        ),
        "elapsed_seconds": elapsed,
    }

    results[label] = result

    print(f"\n========== {label} ==========")
    print(f"Energy: {energy:.12f} eV")
    print(f"Fmax: {result['fmax_eV_per_A']:.8f} eV/A")
    print(f"Time: {elapsed:.2f} s", flush=True)

    write(f"{label}.extxyz", atoms)

    with open(ROOT / "results.json", "w") as f:
        json.dump(results, f, indent=4)

def run_case(name, geometries):

    directory = ROOT / name

    # Prevent accidental reuse of old restart files.
    directory.mkdir(exist_ok=False)

    os.chdir(directory)

    try:
        with CP2K(
            settings=settings,
            nproc=NPROC,
            output="cp2k_output.log",
        ) as calc:

            for label, atoms in geometries:
                evaluate(atoms.copy(), calc, label)

    finally:
        os.chdir(ROOT)

# TEST A:
# Independent force environments and restart directories.

run_case("A0_fresh", [
    ("A0", a0)
])

run_case("A1_fresh", [
    ("A1", a1)
])

# TEST B:
# Reuse the same calculator across both geometries.

run_case("B_reuse", [
    ("B0", a0),
    ("B1", a1)
])

# TEST C:
# Translate both geometries identically in x and y.
# This changes their positions relative to cell boundaries
# without changing the physical periodic structure.

b0 = a0.copy()
b1 = a1.copy()

shift = (
    0.125 * a0.cell[0] +
    (1.0 / 12.0) * a0.cell[1]
)

for atoms in [b0, b1]:
    atoms.positions += shift

run_case("C_shifted_reuse", [
    ("C0", b0),
    ("C1", b1)
])

# COMPARISON

def energy(label):
    return results[label]["energy_eV"]

def forces(label):
    return np.array(
        results[label]["forces_eV_per_A"]
    )

delta_r = a1.positions - a0.positions

predicted_delta_E = -np.sum(
    forces("A0") * delta_r
)

delta_A = energy("A1") - energy("A0")
delta_B = energy("B1") - energy("B0")
delta_C = energy("C1") - energy("C0")

print("\n" + "=" * 60)
print("FINAL DIAGNOSTIC COMPARISON")
print("=" * 60)

print(f"Linear force prediction: {predicted_delta_E:.10f} eV")

print(f"\nA: Fresh calculations: {delta_A:.10f} eV")
print(f"B: Reused calculator:  {delta_B:.10f} eV")
print(f"C: Shifted geometry:   {delta_C:.10f} eV")

print(f"\nA0-B0 difference: {energy('A0')-energy('B0'):.10e} eV")
print(f"A1-B1 difference: {energy('A1')-energy('B1'):.10e} eV")

summary = {
    "mpi_ranks": NPROC,
    "linear_force_prediction_eV": float(
        predicted_delta_E
    ),
    "fresh_delta_E_eV": delta_A,
    "reused_delta_E_eV": delta_B,
    "shifted_delta_E_eV": delta_C,
}

with open(ROOT / "comparison.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nDIAGNOSTIC TESTS COMPLETED")
