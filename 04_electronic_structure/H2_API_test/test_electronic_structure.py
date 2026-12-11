import json
import time
import numpy as np
import cp2k_rs

from pathlib import Path
from ase.io import read

START = time.perf_counter()

HARTREE = 27.211386245988
NPROC = 16

PROJECT = (
    Path(__file__).resolve().parents[2]
)

atoms = read(
    PROJECT /
    "01_validation/H2_final_reference/H2_final.extxyz"
)

assert atoms.get_chemical_symbols() == ["H", "H"]

cell = atoms.cell.lengths()

coords = "\n".join(
    f"      {s} {x:.12f} {y:.12f} {z:.12f}"
    for s, (x, y, z) in zip(
        atoms.get_chemical_symbols(),
        atoms.positions,
    )
)

# Explicit CP2K input for the lower-level API.

cp2k_input = f"""
&GLOBAL
  PROJECT H2_electronic
  RUN_TYPE ENERGY_FORCE
  PRINT_LEVEL MEDIUM
&END GLOBAL

&FORCE_EVAL
  METHOD QUICKSTEP

  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT
    POTENTIAL_FILE_NAME GTH_POTENTIALS
    CHARGE 0
    MULTIPLICITY 1

    &MGRID
      CUTOFF 600
      REL_CUTOFF 60
    &END MGRID

    &SCF
      EPS_SCF 1.0E-7
      MAX_SCF 100
      SCF_GUESS ATOMIC
      ADDED_MOS 4

      &DIAGONALIZATION
        ALGORITHM STANDARD
      &END DIAGONALIZATION

    &END SCF

    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC

    &POISSON
      PERIODIC NONE
      PSOLVER MT
    &END POISSON

  &END DFT

  &SUBSYS

    &CELL
      ABC {cell[0]} {cell[1]} {cell[2]}
      PERIODIC NONE
    &END CELL

    &COORD
{coords}
    &END COORD

    &KIND H
      ELEMENT H
      BASIS_SET DZVP-MOLOPT-GTH
      POTENTIAL GTH-PBE-q1
    &END KIND

  &END SUBSYS

&END FORCE_EVAL
"""

Path("H2.inp").write_text(cp2k_input)

summary = {
    "system": "H2",
    "software": cp2k_rs.versions(),
    "mpi_ranks": NPROC,
    "properties": {},
    "checks": {},
    "errors": {},
}

arrays = {}


def extract(name, method, *args, **kwargs):

    try:
        result = method(*args, **kwargs)

        print(
            f"EXTRACTED: {name}",
            flush=True,
        )

        return result

    except Exception as exc:

        summary["errors"][name] = str(exc)

        print(
            f"FAILED: {name}: {exc}",
            flush=True,
        )

        return None


print("=" * 60)
print("CP2K-rs ELECTRONIC STRUCTURE API TEST")
print("=" * 60)

print("Software:", cp2k_rs.versions())
print("MPI ranks:", NPROC)

cp2k_rs.init_cp2k(nproc=NPROC)

try:

    fe = cp2k_rs.PyForceEnv(
        "H2.inp",
        "cp2k_output.log",
    )

    fe.calc_energy_force()

    summary["properties"]["energy_eV"] = float(
        fe.get_potential_energy() * HARTREE
    )

    methods = [
        "get_nelectron",
        "get_eigenvalues",
        "get_occupation_numbers",
        "get_homo_lumo",
        "get_band_gap",
        "get_mulliken_charges",
        "get_hirshfeld_charges",
        "get_electron_density",
        "get_mo_coefficients",
        "get_overlap_matrix",
        "get_ks_matrix",
    ]

    print("\nAVAILABLE API METHODS")

    for name in methods:

        available = callable(
            getattr(fe, name, None)
        )

        print(f"{name}: {available}")

        if not available:
            summary["errors"][name] = (
                "Method unavailable"
            )

    def call(name, *args, **kwargs):

        method = getattr(fe, name, None)

        if method is None:
            return None

        return extract(
            name, method, *args, **kwargs
        )

    ne = call("get_nelectron")

    eps = call("get_eigenvalues", spin=1)

    occ = call(
        "get_occupation_numbers", spin=1
    )

    homo_lumo = call("get_homo_lumo", spin=1)

    gap = call("get_band_gap", spin=1)

    mulliken = call("get_mulliken_charges")

    hirshfeld = call("get_hirshfeld_charges")

    S = call("get_overlap_matrix")

    H = call("get_ks_matrix", spin=1)

    C = call("get_mo_coefficients", spin=1)

    density = call("get_electron_density", spin=1)

finally:

    cp2k_rs.finalize_cp2k()


p = summary["properties"]
checks = summary["checks"]


if ne is not None:

    p["electron_count"] = int(ne)

    checks["electron_count"] = bool(ne == 2)


if eps is not None:

    eps = np.asarray(eps)

    arrays["eigenvalues_Hartree"] = eps

    p["eigenvalues_eV"] = (
        eps * HARTREE
    ).tolist()


if occ is not None:

    occ = np.asarray(occ)

    arrays["occupation_numbers"] = occ

    p["occupation_sum"] = float(occ.sum())

    checks["occupation_sum"] = bool(
        abs(occ.sum() - 2.0) < 1e-6
    )


if homo_lumo is not None:

    homo, lumo, hi, li = homo_lumo

    p["HOMO_eV"] = float(homo * HARTREE)

    p["LUMO_eV"] = float(lumo * HARTREE)

    p["HOMO_index"] = int(hi)

    p["LUMO_index"] = int(li)

    p["calculated_gap_eV"] = float(
        (lumo - homo) * HARTREE
    )


if gap is not None:

    p["API_gap_eV"] = float(gap)

    if homo_lumo is not None:

        checks["gap_consistency"] = bool(
            abs(
                gap - p["calculated_gap_eV"]
            ) < 1e-6
        )


if mulliken is not None:

    q = np.asarray(
        mulliken["net_charges"]
    )

    arrays["mulliken_charges"] = q

    p["mulliken_charges"] = q.tolist()

    p["mulliken_charge_sum"] = float(q.sum())

    checks["mulliken_charge_conservation"] = bool(
        abs(q.sum()) < 1e-5
    )


if hirshfeld is not None:

    q = np.asarray(hirshfeld)

    arrays["hirshfeld_charges"] = q

    p["hirshfeld_charges"] = q.tolist()

    p["hirshfeld_charge_sum"] = float(q.sum())

    checks["hirshfeld_charge_conservation"] = bool(
        abs(q.sum()) < 1e-3
    )


if S is not None:

    S = np.asarray(S)

    arrays["overlap_matrix"] = S

    p["overlap_shape"] = list(S.shape)

    p["overlap_symmetry_error"] = float(
        np.max(np.abs(S - S.T))
    )

    p["overlap_min_eigenvalue"] = float(
        np.linalg.eigvalsh(
            (S + S.T) / 2
        ).min()
    )

    checks["overlap_symmetric"] = bool(
        p["overlap_symmetry_error"] < 1e-8
    )

    checks["overlap_positive_definite"] = bool(
        p["overlap_min_eigenvalue"] > 0
    )


if H is not None:

    H = np.asarray(H)

    arrays["hamiltonian_Hartree"] = H

    p["hamiltonian_shape"] = list(H.shape)

    p["hamiltonian_symmetry_error"] = float(
        np.max(np.abs(H - H.T))
    )

    checks["hamiltonian_symmetric"] = bool(
        p["hamiltonian_symmetry_error"] < 1e-8
    )


if C is not None:

    C = np.asarray(C)

    arrays["MO_coefficients"] = C

    p["MO_coefficients_shape"] = list(C.shape)


if S is not None and C is not None:

    overlap = C.T @ S @ C

    error = np.max(
        np.abs(
            overlap - np.eye(C.shape[1])
        )
    )

    p["MO_orthonormality_error"] = float(error)

    checks["MO_orthonormality"] = bool(
        error < 1e-6
    )


if all(x is not None for x in [H, S, C, eps]):

    residual = H @ C - (S @ C) * eps

    p["eigenproblem_max_residual_Hartree"] = float(
        np.max(np.abs(residual))
    )

    checks["generalized_eigenproblem"] = bool(
        p["eigenproblem_max_residual_Hartree"]
        < 1e-5
    )


if density is not None:

    info, rho = density

    rho = np.asarray(rho)

    dh = np.asarray(info["dh"])

    dv = abs(np.linalg.det(dh))

    integrated = float(rho.sum() * dv)

    arrays["electron_density"] = rho

    arrays["density_grid_dh_Bohr"] = dh

    arrays["density_grid_origin_Bohr"] = (
        np.asarray(info["origin"])
    )

    p["density_grid_shape"] = list(rho.shape)

    p["integrated_electron_density"] = integrated

    checks["density_normalization"] = bool(
        abs(integrated - 2.0) < 1e-3
    )


log = Path("cp2k_output.log").read_text(
    errors="replace"
)

checks["SCF_converged"] = (
    "SCF run converged" in log
    and "SCF run NOT converged" not in log
)

summary["elapsed_seconds"] = (
    time.perf_counter() - START
)

summary["all_checks_passed"] = bool(
    all(checks.values())
    and not summary["errors"]
)

np.savez_compressed(
    "electronic_structure.npz",
    **arrays,
)

Path("results.json").write_text(
    json.dumps(summary, indent=4)
)

print("\n" + "=" * 60)
print("FINAL ELECTRONIC STRUCTURE RESULTS")
print("=" * 60)

print(json.dumps(summary, indent=4))

print("\nVALIDATION SUMMARY")

for name, passed in checks.items():

    print(
        f"{name}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

print(
    "\nAll checks passed:",
    summary["all_checks_passed"],
)
