import time
import json
import numpy as np
import cp2k_rs

from ase.build import molecule
from ase.io import write
from ase.optimize import BFGS
from cp2k_rs import CP2KSettings
from cp2k_rs.ase import CP2K

start = time.perf_counter()

print("=" * 60)
print("H2 GEOMETRY OPTIMIZATION")
print("=" * 60)

print("\nSoftware versions:")
print(cp2k_rs.versions())

# Initial geometry
atoms = molecule("H2")
atoms.center(vacuum=6.0)
atoms.pbc = False

initial_bond = atoms.get_distance(0, 1)

write("H2_initial.xyz", atoms)

# DFT settings
settings = CP2KSettings(
    functional="PBE",
    basis_set="DZVP-MOLOPT-GTH",
    cutoff=400.0,
    max_scf=100,
    eps_scf=1e-7,
)

with CP2K(settings=settings, nproc=4) as calc:

    atoms.calc = calc

    initial_energy = atoms.get_potential_energy()

    initial_fmax = float(
        np.linalg.norm(
            atoms.get_forces(), axis=1
        ).max()
    )

    print("\nInitial energy:", initial_energy)
    print("Initial bond length:", initial_bond)
    print("Initial maximum force:", initial_fmax)

    # Geometry optimization
    optimizer = BFGS(
        atoms,
        trajectory="H2_optimization.traj",
        logfile="optimization.log",
        maxstep=0.05,
    )

    converged = optimizer.run(
        fmax=0.01,
        steps=50
    )

    # Final properties
    final_energy = atoms.get_potential_energy()
    final_forces = atoms.get_forces()

    final_fmax = float(
        np.linalg.norm(
            final_forces, axis=1
        ).max()
    )

    final_bond = atoms.get_distance(0, 1)

    write("H2_optimized.extxyz", atoms)
    write("H2_optimized.xyz", atoms)

elapsed = time.perf_counter() - start

validated = bool(
    converged
    and np.isfinite(final_energy)
    and np.all(np.isfinite(final_forces))
    and final_fmax <= 0.01
)

results = {
    "system": "H2",
    "functional": "PBE",
    "basis_set": "DZVP-MOLOPT-GTH",
    "cutoff_Ry": 400.0,
    "eps_scf": 1e-7,
    "optimizer": "BFGS",
    "mpi_ranks": 4,
    "initial_energy_eV": float(initial_energy),
    "final_energy_eV": float(final_energy),
    "energy_change_eV": float(
        final_energy - initial_energy
    ),
    "initial_bond_A": float(initial_bond),
    "final_bond_A": float(final_bond),
    "initial_fmax_eV_per_A": initial_fmax,
    "final_fmax_eV_per_A": final_fmax,
    "force_threshold_eV_per_A": 0.01,
    "optimization_steps": optimizer.nsteps,
    "geometry_converged": validated,
    "elapsed_seconds": elapsed,
    "versions": cp2k_rs.versions(),
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("OPTIMIZATION RESULTS")
print("=" * 60)

print(f"Initial energy: {initial_energy:.10f} eV")
print(f"Final energy:   {final_energy:.10f} eV")
print(f"Energy change:  {final_energy-initial_energy:.10f} eV")

print(f"\nInitial bond: {initial_bond:.8f} A")
print(f"Final bond:   {final_bond:.8f} A")

print(f"\nInitial Fmax: {initial_fmax:.8f} eV/A")
print(f"Final Fmax:   {final_fmax:.8f} eV/A")

print(f"\nOptimization steps: {optimizer.nsteps}")
print(f"Geometry converged: {validated}")
print(f"Elapsed time: {elapsed:.2f} seconds")

if validated:
    print("\nOPTIMIZATION COMPLETED SUCCESSFULLY")
else:
    print("\nOPTIMIZATION NOT VALIDATED")
    raise SystemExit(1)
