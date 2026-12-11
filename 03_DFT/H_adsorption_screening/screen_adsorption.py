import os
import csv
import json
import time
import numpy as np
import cp2k_rs

from pathlib import Path
from datetime import datetime
from ase.build import fcc111, add_adsorbate
from ase.io import read, write
from cp2k_rs import CP2KSettings
from cp2k_rs.ase import CP2K

PROJECT = Path(__file__).resolve().parents[2]

ROOT = Path.cwd().resolve()
NPROC = 16

RUN = ROOT / datetime.now().strftime(
    "run_%Y%m%d_%H%M%S"
)

RUN.mkdir()

# Load validated reference structures and energies

slab = read(
    PROJECT / "03_DFT/Pt111_clean_optimization_fresh/"
    "Pt111_optimized.extxyz"
)

slab.calc = None
slab.set_constraint()

with open(
    PROJECT / "01_validation/H2_final_reference/results.json"
) as f:
    h2 = json.load(f)

assert h2["geometry_converged"]

E_H2 = h2["energy_eV"]

with open(
    PROJECT / "03_DFT/Pt111_clean_optimization_fresh/results.json"
) as f:
    pt_reference = json.load(f)

assert pt_reference["geometry_converged"]

E_Pt_RKS = pt_reference["final_energy_eV"]

assert len(slab) == 16

# Explicit element-specific DFT settings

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

print("=" * 60)
print("AUTOMATED Pt(111) HYDROGEN ADSORPTION")
print("=" * 60)

print("Run directory:", RUN)
print("Software:", cp2k_rs.versions())
print("MPI ranks per calculation:", NPROC)
print("H2 reference energy:", E_H2)
print("Previous Pt reference:", E_Pt_RKS)


def evaluate(name, atoms, multiplicity):

    directory = RUN / name
    directory.mkdir()

    os.chdir(directory)

    structure = atoms.copy()
    structure.calc = None
    structure.set_constraint()

    write("initial.extxyz", structure)
    write("initial.cif", structure)

    start = time.perf_counter()

    try:

        with CP2K(
            settings=settings,
            nproc=NPROC,
            charge=0,
            multiplicity=multiplicity,
            uks=True,
            output="cp2k_output.log",
        ) as calc:

            structure.calc = calc

            energy = float(
                structure.get_potential_energy()
            )

            forces = structure.get_forces()

            write("result.extxyz", structure)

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

        assert np.isfinite(energy)
        assert np.all(np.isfinite(forces))

        result = {
            "system": name,
            "number_of_atoms": len(structure),
            "energy_eV": energy,
            "forces_eV_per_A": forces.tolist(),
            "maximum_force_eV_per_A": float(
                np.linalg.norm(forces, axis=1).max()
            ),
            "scf_converged": True,
            "geometry_optimized": False,
            "multiplicity": multiplicity,
            "uks": True,
            "mpi_ranks": NPROC,
            "elapsed_seconds": (
                time.perf_counter() - start
            ),
        }

        with open("results.json", "w") as f:
            json.dump(result, f, indent=4)

        print(f"\n{name}")
        print(f"Energy: {energy:.10f} eV")
        print("SCF converged: True")
        print(
            f"Time: {result['elapsed_seconds']:.2f} s",
            flush=True,
        )

        return result

    finally:
        os.chdir(ROOT)


# Step 1: Spin-polarized clean-surface reference

clean = evaluate(
    "Pt111_UKS_reference",
    slab,
    multiplicity=1,
)

E_Pt = clean["energy_eV"]

print(
    "\nUKS-RKS clean slab energy difference:",
    E_Pt - E_Pt_RKS,
    "eV",
)

# Step 2: Generate adsorption sites using ASE

sites = {
    "Top": ("ontop", 1.65),
    "Bridge": ("bridge", 1.25),
    "FCC": ("fcc", 1.00),
    "HCP": ("hcp", 1.00),
}

results = []

for name, (site, height) in sites.items():

    template = fcc111(
        "Pt",
        size=(2, 2, 4),
        a=3.92,
        vacuum=10.0,
        orthogonal=True,
        periodic=True,
    )

    add_adsorbate(
        template,
        "H",
        height=height,
        position=site,
    )

    # Transfer the adsorption position to the
    # actual optimized Pt slab.

    h_position = template.positions[-1].copy()

    h_position[2] = (
        slab.positions[:, 2].max() + height
    )

    atoms = slab.copy()

    from ase import Atom

    atoms.append(
        Atom("H", position=h_position)
    )

    assert len(atoms) == 17

    distances = atoms.get_distances(
        16,
        list(range(16)),
        mic=True,
    )

    print(f"\nPreparing {name} site")
    print("H coordinates:", h_position)
    print("Nearest Pt-H distance:", distances.min())

    try:

        result = evaluate(
            name,
            atoms,
            multiplicity=2,
        )

        adsorption_energy = (
            result["energy_eV"]
            - E_Pt
            - 0.5 * E_H2
        )

        result["adsorption_energy_eV"] = (
            adsorption_energy
        )

        result["initial_site"] = name

        print(
            f"Adsorption energy: "
            f"{adsorption_energy:.8f} eV"
        )

        results.append(result)

    except Exception as exc:

        results.append({
            "system": name,
            "scf_converged": False,
            "error": str(exc),
        })

        print(
            f"CALCULATION FAILED: {name}: {exc}",
            flush=True,
        )

    # Save results after every candidate.

    with open(RUN / "screening_results.json", "w") as f:
        json.dump(results, f, indent=4)


# Step 3: Rank successful configurations

valid = [
    row for row in results
    if row.get("scf_converged")
]

valid.sort(
    key=lambda row: row["adsorption_energy_eV"]
)

print("\n" + "=" * 60)
print("HYDROGEN ADSORPTION SCREENING RESULTS")
print("=" * 60)

print(f"Pt reference: {E_Pt:.10f} eV")
print(f"H2 reference: {E_H2:.10f} eV")

for rank, row in enumerate(valid, 1):

    print(
        f"{rank}. {row['system']:8s} "
        f"Delta E_H = "
        f"{row['adsorption_energy_eV']:+.8f} eV"
    )

with open(RUN / "ranking.csv", "w") as f:

    writer = csv.writer(f)

    writer.writerow([
        "rank",
        "site",
        "total_energy_eV",
        "adsorption_energy_eV",
        "scf_converged",
        "geometry_optimized",
    ])

    for rank, row in enumerate(valid, 1):

        writer.writerow([
            rank,
            row["system"],
            row["energy_eV"],
            row["adsorption_energy_eV"],
            True,
            False,
        ])

print(f"\nSuccessful candidates: {len(valid)}/4")
print("Results directory:", RUN)

if len(valid) != 4:
    raise SystemExit(1)

print("\nSCREENING COMPLETED SUCCESSFULLY")
