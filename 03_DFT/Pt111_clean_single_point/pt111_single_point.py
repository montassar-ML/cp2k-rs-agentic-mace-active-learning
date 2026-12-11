import time
import json
import numpy as np
import cp2k_rs

from ase.build import fcc111
from ase.io import write
from cp2k_rs import CP2KSettings
from cp2k_rs.ase import CP2K

print("=" * 60)
print("Pt(111) SINGLE-POINT DFT")
print("=" * 60)

versions = cp2k_rs.versions()
print("\nSoftware versions:", versions)

# 1. Construct Pt(111) surface
atoms = fcc111(
    "Pt",
    size=(2, 2, 4),
    a=3.92,
    vacuum=10.0,
    orthogonal=True,
    periodic=True,
)

atoms.pbc = True

write("Pt111_initial.extxyz", atoms)
write("Pt111_initial.cif", atoms)

print("\nStructure:", atoms)
print("Number of atoms:", len(atoms))

print("\nCell vectors (Angstrom):")
print(atoms.cell.array)

print("\nAtomic positions:")
print(atoms.positions)

# 2. Metallic DFT settings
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

# 3. Single-point calculation
start = time.perf_counter()

with CP2K(
    settings=settings,
    nproc=8,
    output="cp2k_output.log",
) as calc:

    atoms.calc = calc

    print("\nStarting periodic DFT...", flush=True)

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()

    fmax = float(
        np.linalg.norm(forces, axis=1).max()
    )

    assert np.isfinite(energy)
    assert np.all(np.isfinite(forces))

    write("Pt111_result.extxyz", atoms)

elapsed = time.perf_counter() - start

# 4. Save structured results
results = {
    "system": "Pt111",
    "number_of_atoms": len(atoms),
    "functional": "PBE",
    "basis_set": "DZVP-MOLOPT-SR-GTH-q18",
    "potential": "GTH-PBE-q18",
    "cutoff_Ry": 600.0,
    "rel_cutoff_Ry": 60.0,
    "kpoints": [3, 3, 1],
    "smearing_K": 300.0,
    "eps_scf": 1e-7,
    "mpi_ranks": 8,
    "energy_eV": float(energy),
    "energy_per_atom_eV": float(
        energy / len(atoms)
    ),
    "forces_eV_per_A": forces.tolist(),
    "maximum_force_eV_per_A": fmax,
    "elapsed_seconds": elapsed,
    "geometry_optimized": False,
    "versions": versions,
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("CALCULATION RESULTS")
print("=" * 60)

print(f"Total energy: {energy:.10f} eV")
print(f"Energy per atom: {energy/len(atoms):.10f} eV")
print(f"Maximum force: {fmax:.8f} eV/A")
print(f"Elapsed time: {elapsed:.2f} seconds")

print("\nCALCULATION COMPLETED SUCCESSFULLY")
