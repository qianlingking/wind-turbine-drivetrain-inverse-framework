# Data and analysis guide

## Sampling and labels

Each 120 s record contains 2,401 samples at 20 Hz including both endpoints. Ten half-open 12 s structural windows use samples 0–2399. The final dynamic window retains the endpoint. The common scoring grid uses 0 to 119.95 s. Columns with full in their names use the complete available record. Rate controls at 10 and 5 Hz have their own grids. Relative errors are 100 times the Euclidean norm of the difference divided by the reference norm. Multichannel scores concatenate channels before normalization. Family means average trajectory scores.

The 121 observation files comprise 25 clean labels and 96 noisy native records. MC-G, MC-MS, MC-ST and MC-LE use a gust-like torque, multisine, transition and weak forcing. MS-0.8 through MS-1.2 scale stiffness for a shared transition. MS-1.0 duplicates MC-ST and is omitted from independent summaries. Eight independent five-mass trajectories remain. Their forward simulation uses a 0.005 s step, prescribed torque inputs and common initial states. Five-mass observations test a two-mass structural inverse. Stage II shares the five-mass structure.

OF-01 to OF-08 include three seeds each for OF-04, OF-05 and OF-06. These 14 nominal records share one stiffness estimate. OF-01-D80-native and OF-01-D90-native are separate structural fits. Avoid treating the shared estimate as 14 independent stiffness estimates. Load means include all 16 native records. Clean means no added measurement noise. Noise levels are percentages of clean speed RMS, with seeds 11, 22 and 33. At each noise level the reference two-channel fit abstains for D90 seed 33, giving 47 of 48 load results. Preserve these rows as missing. Reference clean/noisy paired means are in reference_load_paired_change.csv.

## Variables

NPZ arrays are numerical and load with allow_pickle=False. time_s is elapsed time, omega1_obs_rad_s and omega5_obs_rad_s are rotor and generator speeds in rad/s, and Tg_lss_Nm is known generator torque in N m. The low-speed reference frame is used throughout. Native generator speed is divided by 97 and generator torque in kN m is multiplied by 97,000. The native processing script filters the 240 s, 160 Hz signals at 8 Hz before decimation and discards the first 120 s.

JSON baseline_J, baseline_C and K0 are in kg m², N m s/rad and N m/rad. Stage I uses the last inertia and series equivalents. Keq = 1/sum(1/K0), Ceq = Keq² sum(C/K0²). Stage II uses alpha_hat times K0. The reference factors are 1 and 1. Offset factors are 0.90 for damping and 1.05 for the last inertia. The factorial grid crosses 0.90, 1.00, 1.10 with 0.95, 1.00, 1.05. Both stages share the assumed factors. Generating data remain fixed. The separate one-at-a-time inertia controls in table 24 use 0.90 and 1.10.

Scoring files are held outside the observation tree. Ta and Ts are in N m, omega in rad/s and delta in rad. Native Ta uses RtAeroMxh and shaft1 uses RotTorq. In the five-mass benchmark, shaft1 and other states use generating histories. The native auxiliary.csv uses a 33-node torsional model. D234_aux compares the predicted torques to Ts2_mean_Nm through Ts4_mean_Nm. These low-frequency estimates depend on mechanical assumptions. They do not independently validate internal shaft loads. Native endpoint identification is a consistency check since the conditioned dynamics may closely match the inverse.

## Results index

| Folder | Contents |
|---|---|
| reference | Resolution and WBI comparisons, aggregation rules, projected sensitivities, raw curvature, encoder and Monte Carlo diagnostics, noise fits and load scores. The shaft_compact_summary file explicitly reports offset results. |
| profiles | Local objectives, eligibility and weights for the reference, offset and channel-specific experiments. |
| parameter_grid | 99 structural fits and corresponding load controls. Check the mode column before combining results. |
| kalman | Common-stiffness filtering, local smoothing and full-record smoothing under offsets. |
| offset | 264 scenario rows linked by experiment_id to 230 distinct prediction folders. Includes sampling, timing, missingness, sensor, process covariance and mechanical controls. |
| replay | Independent clean replays and time-aligned scores from the trajectory archive. |
| plot_data | Selected figure source series, with historical file identifiers. |
| paper_tables | LaTeX table excerpts, not standalone documents. Use index.csv labels for traceability. Rounded manuscript entries and experiment exports have different precision. |

Legacy names matched and SPPSI denote the five-mass benchmark and finite-window AKF–RTS. In results/offset/all_cases.csv the common-grid D234_aux column uses nearest-time matching within 1e-8 s. This avoids a one-sample shift possible with a one-sided search on floating-point timestamps. The two lower sampling rates have no 20 Hz common score. Keep full-record intervention scores separate. Archived runtime values depend on hardware.

The raw curvature diagnostic uses unnormalized per-window information multiplied by sample count. Its local standard deviation factor is sqrt(2/sum(N I)). The Gaussian conditional calculation assumes a prescribed rotor input. It cannot describe input noise as independent output noise. The Monte Carlo cases test local calibration on a model-consistent surrogate. They are separate from physical validation.
