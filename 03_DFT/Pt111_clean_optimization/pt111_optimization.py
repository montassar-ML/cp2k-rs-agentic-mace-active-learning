import time
import json
import numpy as np
import cp2k_rs

from ase.io import read, write
from ase.constraints import FixAtoms
from ase.optimize import BFGS
from cp2k_rs import CP2KSettings
from cp2k_rs.ase import CP2K

start = time.perf_counter()

print("=" * 60)
print("Pt(111) SURFACE GEOMETRY OPTIMIZATION")
print("=" * 60)

versions = cp2k_rs.versions()
print("Software versions:", versions)

# Load the previously calculated structure
atoms = read(
    "../Pt111_clean_single_point/Pt111_result.extxyz"
)
atoms.calc = None

# Identify the four atomic layers
z = atoms.positions[:, 2]
layers = np.unique(np.round(z, 5))

assert len(atoms) == 16
assert len(layers) == 4

# Fix the bottom two layers
fixed = np.where(
    z < (layers[1] + layers[2]) / 2
)[0]

mobile = np.array([
    i for i in range(len(atoms))
    if i not in fixed
])

assert len(fixed) == 8
assert len(mobile) == 8

atoms.set_constraint(FixAtoms(indices=fixed))

initial_positions = atoms.positions.copy()

print("\nLayer heights:", layers)
print("Fixed atoms:", fixed.tolist())
print("Mobile atoms:", mobile.tolist())

write("Pt111_initial.traj", atoms)

# DFT settings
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

with CP2K(
    settings=settings,
    nproc=8,
    output="cp2k_output.log",
) as calc:

    atoms.calc = calc

    initial_energy = atoms.get_potential_energy()

    initial_fmax = float(
        np.linalg.norm(
            atoms.get_forces()[mobile], axis=1
        ).max()
    )

    print("\nInitial energy:", initial_energy)
    print("Initial mobile Fmax:", initial_fmax)

    optimizer = BFGS(
        atoms,
        trajectory="Pt111_optimization.traj",
        logfile="optimization.log",
        maxstep=0.08,
    )

    converged = optimizer.run(
        fmax=0.03,
        steps=60,
    )

    final_energy = atoms.get_potential_energy()

    raw_forces = atoms.get_forces(
        apply_constraint=False
    )

    final_fmax = float(
        np.linalg.norm(
            raw_forces[mobile], axis=1
        ).max()
    )

    fixed_fmax = float(
        np.linalg.norm(
            raw_forces[fixed], axis=1
        ).max()
    )

    write("Pt111_optimized.traj", atoms)
    write("Pt111_optimized.extxyz", atoms)
    write("Pt111_optimized.cif", atoms)

elapsed = time.perf_counter() - start

displacements = np.linalg.norm(
    atoms.positions - initial_positions,
    axis=1,
)

fixed_displacement = float(
    displacements[fixed].max()
)

validated = bool(
    converged
    and np.isfinite(final_energy)
    and np.all(np.isfinite(raw_forces))
    and final_fmax <= 0.03
    and fixed_displacement < 1e-10
)

results = {
    "system": "Pt111",
    "number_of_atoms": len(atoms),
    "fixed_atoms": fixed.tolist(),
    "mobile_atoms": mobile.tolist(),
    "initial_energy_eV": float(initial_energy),
    "final_energy_eV": float(final_energy),
    "relaxation_energy_eV": float(
        final_energy - initial_energy
    ),
    "initial_mobile_fmax_eV_per_A": initial_fmax,
    "final_mobile_fmax_eV_per_A": final_fmax,
    "final_fixed_fmax_eV_per_A": fixed_fmax,
    "maximum_mobile_displacement_A": float(
        displacements[mobile].max()
    ),
    "maximum_fixed_displacement_A": fixed_displacement,
    "force_threshold_eV_per_A": 0.03,
    "optimization_steps": optimizer.nsteps,
    "geometry_converged": validated,
    "elapsed_seconds": elapsed,
    "versions": versions,
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("OPTIMIZATION RESULTS")
print("=" * 60)

print(f"Initial energy: {initial_energy:.10f} eV")
print(f"Final energy:   {final_energy:.10f} eV")
print(f"Relaxation energy: {final_energy-initial_energy:.8f} eV")

print(f"\nInitial mobile Fmax: {initial_fmax:.8f} eV/A")
print(f"Final mobile Fmax:   {final_fmax:.8f} eV/A")
print(f"Residual fixed Fmax: {fixed_fmax:.8f} eV/A")

print(f"\nFixed displacement: {fixed_displacement:.8e} A")
print(f"Optimization steps: {optimizer.nsteps}")
print(f"Geometry converged: {validated}")
print(f"Elapsed time: {elapsed:.2f} seconds")

if validated:
    print("\nOPTIMIZATION COMPLETED SUCCESSFULLY")
else:
    print("\nOPTIMIZATION NOT VALIDATED")
    raise SystemExit(1)
