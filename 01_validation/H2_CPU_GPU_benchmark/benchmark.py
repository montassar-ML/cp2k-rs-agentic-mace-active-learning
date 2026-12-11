import os
import time
import json
import numpy as np
import cp2k_rs

from ase.io import read, write
from cp2k_rs import CP2KSettings
from cp2k_rs.ase import CP2K

backend = os.environ.get("CP2K_RS_VARIANT", "cpu")
versions = cp2k_rs.versions()

print("=" * 60)
print("H2 CPU-GPU BENCHMARK")
print("=" * 60)

print("Requested backend:", backend)
print("Software versions:", versions)

if backend == "cuda12":
    assert versions["worker_variant"] == "cuda"
else:
    assert versions["worker_variant"] == "v4"

atoms = read("../H2_reference.extxyz")
atoms.calc = None

print("H-H distance:", atoms.get_distance(0, 1))

settings = CP2KSettings(
    functional="PBE",
    basis_set="DZVP-MOLOPT-GTH",
    cutoff=400.0,
    max_scf=100,
    eps_scf=1e-7,
)

start = time.perf_counter()

with CP2K(settings=settings, nproc=4) as calc:

    atoms.calc = calc

    print("Starting DFT calculation...", flush=True)

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()

    fmax = float(
        np.linalg.norm(forces, axis=1).max()
    )

    assert np.isfinite(energy)
    assert np.all(np.isfinite(forces))

    write("H2_result.extxyz", atoms)

elapsed = time.perf_counter() - start

results = {
    "backend": backend,
    "versions": versions,
    "mpi_ranks": 4,
    "energy_eV": float(energy),
    "forces_eV_per_A": forces.tolist(),
    "maximum_force_eV_per_A": fmax,
    "elapsed_seconds": elapsed,
    "bond_distance_A": float(atoms.get_distance(0, 1)),
    "visible_gpus": os.environ.get(
        "CUDA_VISIBLE_DEVICES", "not specified"
    ),
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n========== RESULTS ==========")
print(f"Energy: {energy:.12f} eV")
print("Forces:")
print(forces)
print(f"Fmax: {fmax:.10f} eV/A")
print(f"Elapsed: {elapsed:.3f} seconds")
print("\nCALCULATION COMPLETED SUCCESSFULLY")
