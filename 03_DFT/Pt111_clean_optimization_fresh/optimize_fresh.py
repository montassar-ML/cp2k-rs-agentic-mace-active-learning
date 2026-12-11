import os
import json
import time
import numpy as np
import cp2k_rs

from pathlib import Path

from ase.io import read, write
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from ase.calculators.calculator import (
    Calculator,
    all_changes,
)

from cp2k_rs import CP2KSettings
from cp2k_rs.ase import CP2K

ROOT = Path.cwd().resolve()
NPROC = 16
FMAX = 0.03

start = time.perf_counter()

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


class FreshCP2K(Calculator):

    implemented_properties = [
        "energy",
        "forces",
    ]

    def __init__(self):
        super().__init__()
        self.counter = 0
        self.history = []

    def calculate(
        self,
        atoms=None,
        properties=None,
        system_changes=all_changes,
    ):

        super().calculate(
            atoms,
            properties,
            system_changes,
        )

        self.counter += 1

        directory = (
            ROOT / f"evaluation_{self.counter:04d}"
        )

        directory.mkdir(exist_ok=False)

        structure = atoms.copy()
        structure.set_constraint()
        structure.calc = None

        original_directory = Path.cwd()

        try:

            os.chdir(directory)

            with CP2K(
                settings=settings,
                nproc=NPROC,
                output="cp2k_output.log",
            ) as calc:

                structure.calc = calc

                energy = float(
                    structure.get_potential_energy()
                )

                forces = structure.get_forces()

                write("structure.extxyz", structure)

            log = Path("cp2k_output.log").read_text(
                errors="replace"
            )

            if (
                "SCF run converged" not in log
                or "SCF run NOT converged" in log
            ):
                raise RuntimeError(
                    "SCF convergence not validated"
                )

        finally:

            os.chdir(original_directory)

        if not (
            np.isfinite(energy)
            and np.all(np.isfinite(forces))
        ):
            raise RuntimeError(
                "Non-finite DFT results"
            )

        mobile_forces = forces[8:16]

        fmax = float(
            np.linalg.norm(
                mobile_forces, axis=1
            ).max()
        )

        record = {
            "evaluation": self.counter,
            "energy_eV": energy,
            "mobile_fmax_eV_per_A": fmax,
            "scf_converged": True,
        }

        self.history.append(record)

        with open(ROOT / "history.json", "w") as f:
            json.dump(self.history, f, indent=4)

        print(
            f"Evaluation {self.counter:03d} | "
            f"E = {energy:.10f} eV | "
            f"Fmax = {fmax:.8f} eV/A",
            flush=True,
        )

        # Reject an unusually large uphill energy jump.
        if len(self.history) > 1:

            previous_energy = self.history[-2][
                "energy_eV"
            ]

            if energy - previous_energy > 0.1:
                raise RuntimeError(
                    "Energy jump exceeds diagnostic "
                    "threshold of 0.1 eV"
                )

        self.results = {
            "energy": energy,
            "forces": forces,
        }


# Load original undistorted Pt slab
atoms = read(
    "../Pt111_clean_single_point/Pt111_result.extxyz"
)

atoms.calc = None

fixed = list(range(8))
mobile = list(range(8, 16))

assert len(atoms) == 16

atoms.set_constraint(
    FixAtoms(indices=fixed)
)

initial_positions = atoms.positions.copy()

calculator = FreshCP2K()
atoms.calc = calculator

print("=" * 60)
print("Pt(111) FRESH-ENVIRONMENT OPTIMIZATION")
print("=" * 60)

print("Software:", cp2k_rs.versions())
print("MPI ranks:", NPROC)
print("Fixed atoms:", fixed)
print("Mobile atoms:", mobile)

initial_energy = atoms.get_potential_energy()

optimizer = BFGS(
    atoms,
    trajectory="Pt111_optimization.traj",
    logfile="optimization.log",
    maxstep=0.05,
)

converged = optimizer.run(
    fmax=FMAX,
    steps=60,
)

final_energy = atoms.get_potential_energy()

forces = atoms.get_forces(
    apply_constraint=False
)

final_fmax = float(
    np.linalg.norm(
        forces[mobile], axis=1
    ).max()
)

fixed_displacement = float(
    np.linalg.norm(
        atoms.positions[fixed] -
        initial_positions[fixed],
        axis=1,
    ).max()
)

validated = bool(
    converged
    and final_fmax <= FMAX
    and fixed_displacement < 1e-10
)

write("Pt111_final.traj", atoms)
write("Pt111_final.extxyz", atoms)

if validated:
    write("Pt111_optimized.cif", atoms)
    write("Pt111_optimized.extxyz", atoms)

results = {
    "system": "Pt111",
    "mpi_ranks": NPROC,
    "fresh_environment": True,
    "initial_energy_eV": initial_energy,
    "final_energy_eV": final_energy,
    "relaxation_energy_eV": (
        final_energy - initial_energy
    ),
    "final_mobile_fmax_eV_per_A": final_fmax,
    "fixed_displacement_A": fixed_displacement,
    "geometry_converged": validated,
    "optimization_steps": optimizer.nsteps,
    "dft_evaluations": calculator.counter,
    "elapsed_seconds": (
        time.perf_counter() - start
    ),
    "versions": cp2k_rs.versions(),
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("FINAL OPTIMIZATION RESULTS")
print("=" * 60)

print(json.dumps(results, indent=4))

if not validated:
    raise SystemExit(1)

print("\nOPTIMIZATION COMPLETED SUCCESSFULLY")
