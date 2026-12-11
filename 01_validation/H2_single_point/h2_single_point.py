import time
import json
import numpy as np
import cp2k_rs

from ase.build import molecule
from ase.io import write
from cp2k_rs import CP2KSettings
from cp2k_rs.ase import CP2K

start = time.perf_counter()

print("=" * 60)
print("H2 SINGLE-POINT DFT CALCULATION")
print("=" * 60)

print("\nSoftware versions:")
print(cp2k_rs.versions())

# 1. Build the molecular structure
atoms = molecule("H2")
atoms.center(vacuum=6.0)
atoms.pbc = False

write("H2_initial.xyz", atoms)

print("\nInitial geometry:")
print(atoms)

print("\nAtomic coordinates (Angstrom):")
print(atoms.positions)

print("\nSimulation cell (Angstrom):")
print(atoms.cell.array)

print("\nH-H bond distance (Angstrom):")
print(atoms.get_distance(0, 1))

# 2. Define DFT parameters
settings = CP2KSettings(
    functional="PBE",
    basis_set="DZVP-MOLOPT-GTH",
    cutoff=400.0,
    max_scf=100,
    eps_scf=1e-7,
)

# 3. Execute CP2K using four MPI ranks
with CP2K(settings=settings, nproc=4) as calc:

    atoms.calc = calc

    print("\nStarting DFT calculation...", flush=True)

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()

    fmax = float(
        np.linalg.norm(forces, axis=1).max()
    )

    assert np.isfinite(energy)
    assert np.all(np.isfinite(forces))

    write("H2_result.extxyz", atoms)

# 4. Store and display results
elapsed = time.perf_counter() - start

results = {
    "system": "H2",
    "method": "PBE",
    "basis_set": "DZVP-MOLOPT-GTH",
    "cutoff_Ry": 400.0,
    "eps_scf": 1e-7,
    "mpi_ranks": 4,
    "energy_eV": float(energy),
    "forces_eV_per_A": forces.tolist(),
    "maximum_force_eV_per_A": fmax,
    "bond_distance_A": atoms.get_distance(0, 1),
    "elapsed_seconds": elapsed,
    "versions": cp2k_rs.versions(),
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("CALCULATION RESULTS")
print("=" * 60)

print(f"Total energy: {energy:.10f} eV")

print("\nAtomic forces (eV/Angstrom):")
print(forces)

print(f"\nMaximum force: {fmax:.8f} eV/Angstrom")
print(f"Elapsed time: {elapsed:.2f} seconds")

print("\nCALCULATION COMPLETED SUCCESSFULLY")
