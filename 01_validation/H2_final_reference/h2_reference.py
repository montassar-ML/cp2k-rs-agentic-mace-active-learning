import json
import time
import numpy as np
import cp2k_rs

from ase.io import read, write
from ase.optimize import BFGS
from cp2k_rs import CP2KSettings
from cp2k_rs.ase import CP2K

start = time.perf_counter()

atoms = read(
    "../H2_optimization/H2_optimized.extxyz"
)

atoms.calc = None
atoms.pbc = False

settings = CP2KSettings(
    functional="PBE",
    basis_set="DZVP-MOLOPT-GTH",
    potential="GTH-PBE-q1",
    cutoff=600.0,
    rel_cutoff=60.0,
    max_scf=100,
    eps_scf=1e-7,
)

with CP2K(
    settings=settings,
    nproc=16,
    output="cp2k_output.log",
) as calc:

    atoms.calc = calc

    optimizer = BFGS(
        atoms,
        trajectory="H2_optimization.traj",
        logfile="optimization.log",
        maxstep=0.02,
    )

    converged = optimizer.run(
        fmax=0.001,
        steps=50,
    )

    energy = float(
        atoms.get_potential_energy()
    )

    forces = atoms.get_forces()

    fmax = float(
        np.linalg.norm(forces, axis=1).max()
    )

    bond = float(
        atoms.get_distance(0, 1)
    )

    write("H2_final.extxyz", atoms)

validated = bool(
    converged
    and np.isfinite(energy)
    and np.all(np.isfinite(forces))
    and fmax <= 0.001
)

results = {
    "system": "H2",
    "functional": "PBE",
    "basis_set": "DZVP-MOLOPT-GTH",
    "potential": "GTH-PBE-q1",
    "cutoff_Ry": 600.0,
    "rel_cutoff_Ry": 60.0,
    "mpi_ranks": 16,
    "energy_eV": energy,
    "half_H2_energy_eV": energy / 2,
    "bond_distance_A": bond,
    "maximum_force_eV_per_A": fmax,
    "geometry_converged": validated,
    "optimization_steps": optimizer.nsteps,
    "elapsed_seconds": time.perf_counter() - start,
    "versions": cp2k_rs.versions(),
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))

if not validated:
    raise SystemExit(1)

print("\nH2 REFERENCE COMPLETED SUCCESSFULLY")
