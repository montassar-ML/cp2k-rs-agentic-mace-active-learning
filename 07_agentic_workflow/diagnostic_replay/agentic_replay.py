import json
import math
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]

DIAG = PROJECT / "03_DFT/Pt111_diagnostics"

OPT = PROJECT / "03_DFT/Pt111_clean_optimization_fresh"

# This threshold is specific to the small displacement
# used in our diagnostic experiment.

TOLERANCE = 0.02  # eV

comparison = json.loads(
    (DIAG / "comparison.json").read_text()
)

expected = comparison["linear_force_prediction_eV"]

trace = []


def record(state, action, **evidence):

    entry = {
        "step": len(trace) + 1,
        "state": state,
        "action": action,
        "evidence": evidence,
    }

    trace.append(entry)

    print(json.dumps(entry, indent=4))


def scf_ok(path, expected_count):

    log = path.read_text(errors="replace")

    return (
        log.count("SCF run converged")
        == expected_count
        and "SCF run NOT converged" not in log
    )


def assess(delta, converged):

    residual = abs(delta - expected)

    consistent = (
        converged
        and math.isfinite(delta)
        and residual <= TOLERANCE
    )

    return consistent, residual


print("=" * 60)
print("CP2K-rs AGENTIC DIAGNOSTIC REPLAY")
print("=" * 60)

record(
    "INITIALIZED",
    "Inspect existing diagnostic evidence",
    execution_mode="historical_replay",
    expected_energy_change_eV=expected,
    tolerance_eV=TOLERANCE,
)

# CASE 1: Inspect the reused force environment.

reused_scf = scf_ok(
    DIAG / "B_reuse/cp2k_output.log",
    2,
)

reused_delta = comparison["reused_delta_E_eV"]

reused_valid, reused_residual = assess(
    reused_delta,
    reused_scf,
)

record(
    "REUSED_ENVIRONMENT_INSPECTED",
    "Evaluate physical consistency",
    scf_converged=reused_scf,
    observed_delta_E_eV=reused_delta,
    expected_delta_E_eV=expected,
    residual_eV=reused_residual,
)

recovery_success = False

if not reused_valid:

    record(
        "INCONSISTENCY_DETECTED",
        "Reject result and select fresh environment",
        reason="Energy-force consistency check failed",
    )

    # CASE 2: Inspect independent calculations.

    fresh_scf = (
        scf_ok(
            DIAG / "A0_fresh/cp2k_output.log",
            1,
        )
        and scf_ok(
            DIAG / "A1_fresh/cp2k_output.log",
            1,
        )
    )

    fresh_delta = comparison["fresh_delta_E_eV"]

    fresh_valid, fresh_residual = assess(
        fresh_delta,
        fresh_scf,
    )

    record(
        "CORRECTIVE_STRATEGY_EVALUATED",
        "Validate independent DFT calculations",
        scf_converged=fresh_scf,
        observed_delta_E_eV=fresh_delta,
        residual_eV=fresh_residual,
        accepted=fresh_valid,
    )

    if fresh_valid:

        record(
            "NUMERICAL_CONSISTENCY_RECOVERED",
            "Accept independent force environment",
        )

        # Examine the completed optimization.

        opt = json.loads(
            (OPT / "results.json").read_text()
        )

        final_fmax = opt[
            "final_mobile_fmax_eV_per_A"
        ]

        fixed_displacement = opt[
            "fixed_displacement_A"
        ]

        recovery_success = bool(
            opt["geometry_converged"]
            and final_fmax <= 0.03
            and fixed_displacement < 1e-10
        )

        record(
            "GEOMETRY_OPTIMIZATION_VERIFIED",
            (
                "Accept recovered structure"
                if recovery_success
                else "Reject recovered structure"
            ),
            final_energy_eV=opt["final_energy_eV"],
            maximum_force_eV_per_A=final_fmax,
            fixed_displacement_A=fixed_displacement,
            geometry_converged=recovery_success,
        )

else:

    record(
        "CONSISTENT_RESULT",
        "Accept reused environment",
    )

summary = {
    "workflow": "Rule-based computational decision controller",
    "execution_mode": "historical_replay",
    "scf_convergence_checked": True,
    "physical_inconsistency_detected": not reused_valid,
    "corrective_strategy_selected": not reused_valid,
    "recovery_verified": recovery_success,
    "new_DFT_calculations": 0,
    "external_LLM_used": False,
    "decision_count": len(trace),
    "test_passed": bool(
        not reused_valid and recovery_success
    ),
}

Path("decision_trace.json").write_text(
    json.dumps(trace, indent=4)
)

Path("summary.json").write_text(
    json.dumps(summary, indent=4)
)

print("\n" + "=" * 60)
print("FINAL AGENTIC WORKFLOW RESULTS")
print("=" * 60)

print(json.dumps(summary, indent=4))

if not summary["test_passed"]:
    raise SystemExit(1)

print("\nAGENTIC DIAGNOSTIC REPLAY COMPLETED")
