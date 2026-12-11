# CP2K-rs for Agentic Computational Catalysis

### Integrating DFT, MACE and Active Learning

![Python](https://img.shields.io/badge/Python-3.12-blue)
![CP2K-rs](https://img.shields.io/badge/CP2K--rs-2026.2.0-blue)
![MACE](https://img.shields.io/badge/MACE-0.3.17-green)
![ASE](https://img.shields.io/badge/ASE-3.30.0-orange)
![CUDA](https://img.shields.io/badge/CUDA-12.8%2F12.9-green)
![Status](https://img.shields.io/badge/Status-Proof%20of%20Concept-success)

## Project overview

This repository presents an independent functional evaluation
of CP2K-rs for AI-driven computational chemistry and catalysis.

Using molecular hydrogen and hydrogen adsorption on Pt(111)
as representative systems, the project investigates:

- Molecular and periodic DFT calculations.
- CPU and CUDA worker execution.
- Direct electronic-structure extraction through Python.
- Interoperability with pretrained MACE potentials.
- Model-disagreement-based active learning.
- Evidence-driven computational error detection and recovery.

The objective is software and workflow evaluation, rather
than a comprehensive investigation of hydrogen evolution
reaction mechanisms.

## Workflow architecture

![Workflow](figures/01_workflow.png)

The components were demonstrated through separate, connected
proof-of-concept tests, rather than a fully autonomous
end-to-end platform.

## Computational environment

| Component | Configuration |
|---|---|
| CPU | 104 vCPUs |
| RAM | Approximately 920 GiB |
| GPU | 4 NVIDIA H100 80 GB |
| Python | 3.12.3 |
| CP2K-rs | 2026.2.0 |
| CP2K | 2026.2 |
| MPI | Open MPI 4.1.5 |
| MACE | 0.3.17 |
| PyTorch | 2.8.0+cu128 |
| ASE | 3.30.0 |
| DFT functional | PBE |
| Default MPI allocation | 16 ranks |
| OpenMP threads per rank | 1 |

Separate Python environments were used for CP2K-rs and
MACE to preserve dependency compatibility.

## 1. Molecular and periodic DFT validation

Successful tests included:

- H2 single-point energy calculations.
- H2 geometry optimization.
- CPU-CUDA numerical agreement for H2.
- Periodic metallic Pt(111) calculations.
- Spin-polarized Pt-H calculations.
- Constrained Pt(111) geometry optimization.

| Quantity | Result |
|---|---:|
| H2 reference energy | -31.72965674 eV |
| H-H bond length | 0.751158 A |
| Optimized Pt(111) energy | -52324.164433 eV |
| Final mobile-atom force | 0.028462 eV/A |

The CPU-CUDA comparison established numerical agreement
for the tested molecule, not a general GPU acceleration
benchmark.

## 2. Numerical consistency investigation

During periodic Pt(111) optimization, a small atomic
displacement produced a substantial energy discrepancy
when the force environment was reused, despite successful
SCF convergence.

Controlled diagnostic calculations produced:

| Strategy | Energy change (eV) |
|---|---:|
| Linear force prediction | -0.009930 |
| Independent force environments | -0.008946 |
| Reused force environment | +3.693242 |
| Translated structure with reuse | -0.009517 |

The fresh and reused calculations differed by 3.702188 eV
for the same displaced geometry.

Creating an independent force environment at every
optimization step allowed successful constrained
geometry convergence.

![Numerical diagnostics](figures/02_diagnostics.png)

The observations suggest an interaction between periodic
coordinate handling and force-environment reuse.
The precise implementation-level cause remains unconfirmed.

Diagnostic structures, scripts and calculation logs
are retained for reproducibility.

## 3. Electronic-structure API

Direct extraction through the CP2K-rs Python API provided:

- Kohn-Sham Hamiltonian.
- Atomic-orbital overlap matrix.
- Molecular orbital coefficients.
- Orbital eigenvalues and occupations.
- Mulliken and Hirshfeld charges.
- Real-space electron density.

All 12 numerical validation checks passed for H2.

| Metric | Result |
|---|---:|
| Integrated electron density | 1.999999999994 |
| Kohn-Sham HOMO-LUMO gap | 12.292770 eV |
| Hamiltonian symmetry error | 1.51e-15 |
| MO orthonormality error | 6.67e-16 |
| Generalized eigenproblem residual | 5.22e-10 Hartree |
| Execution time | 6.50 s |

These results demonstrate internal numerical consistency
for the tested molecular system.

## 4. Automated hydrogen adsorption screening

Four initial hydrogen adsorption configurations were
successfully evaluated using periodic spin-polarized DFT.

| Initial configuration | Adsorption energy (eV) |
|---|---:|
| FCC | -0.406971 |
| Top | -0.368318 |
| HCP | -0.361306 |
| Bridge | -0.307643 |

These are single-point calculations on unrelaxed
adsorbate configurations, not equilibrium adsorption
free energies or validated HER activity predictions.

## 5. MACE interoperability

The pretrained MACE-MPA-0 model was evaluated against
CP2K-rs energies and forces for the four Pt-H structures.

| Metric | Result |
|---|---:|
| Relative energy MAE | 0.077011 eV |
| Relative energy RMSE | 0.113726 eV |
| Force-component MAE | 0.048758 eV/A |
| Force-component RMSE | 0.075785 eV/A |
| Mean DFT execution time | 48.37 s |
| Mean MACE inference time | 0.321 s |

![MACE comparison](figures/03_mace_comparison.png)

Both methods identified FCC as the lowest-energy
configuration among the four tested structures.
However, their complete rankings differed.

The observed execution-time ratio was approximately 150x.
This comparison used different hardware and excluded
MACE model loading and warm-up; it is not a controlled
hardware speedup benchmark.

## 6. Active learning acquisition and DFT labelling

A minimal acquisition-and-labelling cycle was demonstrated:

1. Generate eight perturbed Pt-H configurations.
2. Predict forces using MACE-MPA-0 and MACE-MP-0.
3. Rank candidates by hydrogen-force disagreement.
4. Select the maximum-disagreement configuration.
5. Obtain a new DFT reference label using CP2K-rs.
6. Expand the reference dataset from four to five structures.

![Active learning](figures/04_active_learning.png)

The automatically selected candidate was Top_dz-0.10,
with a model disagreement of 0.854019 eV/A.

| Model | Hydrogen force error (eV/A) |
|---|---:|
| MACE-MPA-0 | 0.022226 |
| MACE-MP-0 | 0.832475 |

The selected candidate was successfully labelled in
42.79 seconds using 16 MPI ranks.

This was a single acquisition-and-labelling demonstration.
No model retraining or calibrated uncertainty estimation
was performed.

## 7. Agentic computational workflow

A rule-based decision controller was implemented to
evaluate physical consistency beyond SCF convergence.

![Agentic workflow](figures/05_agentic_workflow.png)

The controller:

- Inspected existing computational evidence.
- Detected an energy-force inconsistency.
- Rejected the unreliable result.
- Selected an independent force environment.
- Verified numerical recovery.
- Accepted the previously recovered optimized structure.

| Metric | Result |
|---|---:|
| Initial consistency residual | 3.703172 eV |
| Recovered consistency residual | 0.000983 eV |
| Decision steps | 6 |
| Additional DFT calculations | 0 |

This demonstration used historical replay of real
computational results. It did not use an external LLM
or autonomously launch corrective DFT calculations.

## Repository structure

    00_environment/          Environment records
    01_validation/           Molecular and CPU-GPU tests
    03_DFT/                  Periodic DFT and diagnostics
    04_electronic_structure/ Electronic-structure extraction
    05_MACE/                 Pretrained model comparisons
    06_active_learning/      Candidate acquisition and labelling
    07_agentic_workflow/      Decision controller and audit trace
    figures/                 Result visualizations

## Reproducibility

Exact installed Python package versions are recorded in:

- 00_environment/requirements.txt
- 00_environment/requirements-mace.txt

The original experiments used Python 3.12 on Linux,
with separate CP2K-rs and MACE environments.

The CP2K-rs environment requires a compatible worker,
MPI implementation and associated runtime libraries.

The supplied activation scripts reflect the original
NVIDIA HPC SDK configuration. Adjust MPI_ROOT and
NVIDIA_SDK for other installations.

For the MACE environment, the original PyTorch
installation used the CUDA 12.8 wheel index:

    https://download.pytorch.org/whl/cu128

Run individual computational scripts from their
respective directories. Some scripts depend on results
from preceding stages and recorded screening paths.

Use a separate working copy for new calculations to avoid
overwriting the archived results. Full reproduction on an
independent machine has not yet been verified.

The historical decision replay can be executed without
launching additional DFT calculations:

    cd 07_agentic_workflow/diagnostic_replay
    python3 agentic_replay.py

## Limitations

- Small molecular and catalytic test systems.
- No systematic DFT convergence study.
- Unrelaxed hydrogen adsorption configurations.
- Limited validation of pretrained MACE accuracy.
- Single acquisition-and-labelling cycle without retraining.
- Rule-based historical replay, rather than autonomous
  live computational recovery.
- Unconfirmed root cause of the periodic numerical issue.

## Research perspective

The results motivate future research into mechanism-aware,
falsification-driven agentic workflows that combine DFT,
machine learning potentials, active learning and automated
scientific validation.

The present project establishes technical feasibility,
not general predictive superiority or scientific novelty.

## Acknowledgments

This independent evaluation acknowledges the developers of
CP2K-rs, CP2K, MACE, ASE and PyTorch.

- CP2K-rs: https://uni-ms.pages.git.nrw/ag-salinga/cp2k-rs/
- CP2K: https://www.cp2k.org/
- MACE: https://github.com/ACEsuit/mace
- ASE: https://ase-lib.org/
- PyTorch: https://pytorch.org/

## Author

Montassar T. Bouzidi

Independent computational software and workflow evaluation.
