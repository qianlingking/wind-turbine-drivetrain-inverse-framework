# Separating Persistent Structure from Transient Dynamics in Wind Turbine Drivetrains

Research data and numerical implementations for a two-stage inverse framework under sparse observations. The first stage estimates equivalent stiffness by information-weighted joint profiling (IWJP). The second uses a five-mass augmented Kalman filter with 12 s Rauch–Tung–Striebel smoothing (AKF–RTS). This repository contains simulation data. No field measurements are included.

## Quick start

Tested with Python 3.11.4 on Windows. Use a fresh virtual environment. From the repository root, run

    python -m pip install -r requirements.txt
    python src/verify.py
    python src/five_mass.py
    python src/reproduce.py

The default case is MC-G. Outputs go into runs/ under configuration, condition, channel, solver and group. Repeating the same command replaces its generated outputs. No GitHub Release attachments are required for these commands.

## Reproduce the main analyses

    python src/reproduce.py --group all
    python src/diagnostics.py
    python src/resolution.py
    python src/reproduce.py --group all --offset --solver horizons
    python src/verify.py --rerun

Run in order. Diagnostics and the five-mass resolution comparison read the first command's fitted profiles. The final check compares both clean runs against the archived replay for stiffness, aerodynamic torque and first-shaft metrics. The checksum check alone only verifies packaged files and selected stored summaries.

| Configuration | Quantity | Expected value (%) |
|---|---|---:|
| Reference | Five-mass mean stiffness error, 8 trajectories | 6.8078 |
| Reference | Nominal native shared stiffness error | 0.6084 |
| Reference | Native D80 / D90 stiffness errors | 0.4463 / 0.6879 |
| Reference | Native aerodynamic torque / first shaft | 4.4228 / 0.1711 |
| Offset | Five-mass mean stiffness error | 2.7234 |
| Offset | Native aerodynamic torque / first shaft, local smoothing | 4.4875 / 0.2130 |

The lower five-mass stiffness error with an elevated assumed inertia is consistent with compensation for reduction bias. See the nine parameter combinations before drawing robustness conclusions.

## Additional commands

    python src/reproduce.py --group nominal14 --condition noise1_seed11 --channel rotor
    python src/reproduce.py --group all --condition noise3_seed33
    python src/reproduce.py --group all --factors 1.10 0.95
    python src/reproduce.py --group MC-G --solver wbi_recursive
    python src/reproduce.py --group nominal14 --offset --solver wbi_fixed
    python src/diagnostics.py --mc

Use exact structural_group and condition strings in data/index.csv. Channel rotor or generator injects noise in that channel alone and runs Stage I only. For the two-channel sweep, use noise1_seed11, noise1_seed22, noise1_seed33 and the corresponding noise3 cases. A fit with no eligible windows has no load prediction. WBI is a guarded adaptation of Valikhani et al. (2023). The recursive and fixed-prior solvers differ in their use of the prior within each window. Both CLI variants use a speed likelihood of 1% RMS for clean data and the injected fraction for noisy records. The fixed-prior ablation in the paper concerns OF-01. The nominal group command fits the shared stiffness and then processes each record, which can take considerable time.

## Files

- data/ contains the input inventory, observation arrays and separate scoring references.
- parameters/ contains the reference inertias, damping and stiffness templates.
- src/ contains the forward and inverse implementations, scoring, diagnostics and checks.
- results/ contains archived evidence, replay outputs, sensitivity analyses and 32 table fragments in source order. See [the data guide](docs/DATA.md).
- [Optional release files](docs/ASSETS.md) contain raw OpenFAST outputs, wind fields, input snapshots and trajectories.

## Attribution and reuse

Cite the associated manuscript by title and identify the release tag or commit used. This snapshot includes no blanket license. Contact the authors for reuse permissions where necessary. Upstream OpenFAST, NREL 5-MW and TurbSim materials remain subject to their own terms. No simulator binaries or controller DLLs are bundled.
