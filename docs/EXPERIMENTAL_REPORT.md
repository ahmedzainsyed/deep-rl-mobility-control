# Experimental Report: Simulation-Based Deep Reinforcement Learning for Intelligent Mobility Control

## Executive summary

This repository implements a reproducible Double DQN study for longitudinal vehicle speed regulation. It compares the learned policy with a continuous and quantized validation-tuned PD controllers, bang-bang reference and zero-command coast baseline on identical held-out vehicle/road scenarios. The report intentionally presents negative or mixed findings as well as positive ones; it does not assume that reinforcement learning must outperform conventional control.

## Research question

Can a discrete-action Double Deep Q-Network learn speed regulation in a simplified longitudinal vehicle model under randomized target speeds, vehicle parameters and road grades? How does it compare with conventional reference controllers on tracking, smoothness and a limited propulsion-energy proxy?

## Experimental protocol

- Independent training seeds: 17, 29, 41, 53, 67.
- Training episodes per seed: 200.
- Total training environment steps: 160,000.
- Total gradient updates: 19,255.
- Nominal held-out scenarios: 50.
- Out-of-distribution stress scenarios: 30.
- PD baseline gains were selected only on 20 independent validation scenarios: Kp=0.28, Kd=0.04.
- DQN has 21 discrete signed drive/brake levels from -1 (brake) to +1 (drive).
- Gymnasium installed in the experiment runtime: False; the experiment was executed through the repository's API-compatible fallback. The project dependency and CI workflow install Gymnasium; the local official checker test was skipped.
- PD gains are selected on a separate 20-scenario validation set; Quantized PD projects the same PD command onto the DQN's 21-level action set.
- Coast is a zero signed-command sanity baseline. DQN checkpoints are trained independently by seed. All policies are evaluated on identical held-out scenarios.
- Paired confidence intervals use a two-way hierarchical bootstrap over scenario seeds and independent DQN policy-training seeds.

## Nominal held-out results

Values below are means across all policy-seed and test-scenario combinations for DQN, and across test scenarios for each deterministic baseline.

| Controller | MAE (m/s) | RMSE (m/s) | RMS jerk (m/s³) | Within ±1 m/s | Overspeed fraction | Propulsion proxy (Wh/km) |
|---|---:|---:|---:|---:|---:|---:|
| Double DQN | 1.709 | 2.198 | 5.413 | 46.2% | 61.0% | 460.2 |
| Tuned PD | 0.997 | 1.667 | 1.244 | 87.1% | 1.2% | 208.8 |
| Quantized PD | 0.996 | 1.668 | 1.318 | 87.1% | 1.3% | 205.8 |
| Bang-bang | 0.876 | 1.579 | 3.087 | 89.6% | 0.7% | 221.5 |
| Coast | 6.191 | 6.357 | 0.232 | 11.3% | 14.4% | 0.0 |

## Stress-test results

Stress tests expand randomized vehicle and road parameters beyond training ranges. These are synthetic robustness probes, not certified operational limits.

| Controller | MAE (m/s) | RMSE (m/s) | RMS jerk (m/s³) | Within ±1 m/s | Propulsion proxy (Wh/km) |
|---|---:|---:|---:|---:|---:|
| Double DQN | 2.319 | 2.750 | 5.232 | 25.4% | 397.3 |
| Tuned PD | 0.940 | 1.566 | 1.539 | 87.2% | 177.2 |
| Quantized PD | 0.938 | 1.564 | 1.622 | 87.3% | 174.9 |
| Bang-bang | 0.821 | 1.458 | 3.621 | 91.0% | 191.8 |
| Coast | 5.691 | 5.925 | 0.276 | 12.5% | 0.0 |

## Paired comparisons

Differences are DQN minus comparator on matched scenario seeds; negative is favourable for error and cost metrics. The 95% intervals use a two-way hierarchical bootstrap that resamples held-out scenarios and independent DQN training seeds.

### Double DQN minus Tuned PD

| Metric | Mean paired difference | 95% bootstrap interval | Scenarios |
|---|---:|---:|---:|
| mae_mps | 0.7130 | [0.4719, 0.9661] | 50 |
| rmse_mps | 0.5314 | [0.3388, 0.7412] | 50 |
| rms_jerk_mps3 | 4.1690 | [3.3932, 4.9311] | 50 |
| propulsion_energy_proxy_wh_per_km | 251.4208 | [198.3808, 301.3321] | 50 |

### Double DQN minus Quantized PD

| Metric | Mean paired difference | 95% bootstrap interval | Scenarios |
|---|---:|---:|---:|
| mae_mps | 0.7136 | [0.4722, 0.9663] | 50 |
| rmse_mps | 0.5308 | [0.3386, 0.7403] | 50 |
| rms_jerk_mps3 | 4.0950 | [3.3210, 4.8537] | 50 |
| propulsion_energy_proxy_wh_per_km | 254.4012 | [201.4297, 304.3828] | 50 |

### Double DQN minus Bang-bang

| Metric | Mean paired difference | 95% bootstrap interval | Scenarios |
|---|---:|---:|---:|
| mae_mps | 0.8331 | [0.5952, 1.0771] | 50 |
| rmse_mps | 0.6194 | [0.4302, 0.8247] | 50 |
| rms_jerk_mps3 | 2.3263 | [1.5536, 3.0857] | 50 |
| propulsion_energy_proxy_wh_per_km | 238.7297 | [185.5042, 288.9482] | 50 |

### Double DQN minus Coast

| Metric | Mean paired difference | 95% bootstrap interval | Scenarios |
|---|---:|---:|---:|
| mae_mps | -4.4814 | [-5.6120, -3.3822] | 50 |
| rmse_mps | -4.1588 | [-5.0772, -3.2441] | 50 |
| rms_jerk_mps3 | 5.1813 | [4.3900, 5.9709] | 50 |
| propulsion_energy_proxy_wh_per_km | 460.2367 | [397.5632, 519.8321] | 50 |

## Vehicle model

The plant is a transparent lumped-mass longitudinal point-mass model in SI units. The force balance is `m dv/dt = F_drive - F_brake - F_aero - F_roll - F_grade`. Aerodynamic drag is `0.5*rho*CdA*v^2`; rolling resistance is proportional to vehicle weight and road normal load; grade resistance is the gravity component along the road. Drive force is bounded by peak traction force and the maximum-power envelope. Throttle and brake commands pass through separate first-order actuator lags.

Parameters are illustrative generic passenger-vehicle assumptions, not Yamaha specifications, not identified from a real car, and not calibrated against measured data. The model excludes wheel/tire rotational dynamics, tire slip, gears, detailed engine/motor maps, lateral motion, steering, ABS/ESC, suspension, traffic interaction, battery state and thermal dynamics.

## Observation, action and reward

The observation contains 13 normalized values: vehicle speed, target speed, speed error, longitudinal acceleration, road grade, vehicle mass offset, actual throttle, actual brake, previous signed command, drag-area offset, rolling-resistance offset, maximum-power offset and maximum-brake-force offset. All randomized plant parameters are therefore supplied as scenario context. Small independent observation noise is applied to the first four normalized channels, including the target-reference and derived error channels; this is a simple signal-perturbation model, not a calibrated sensor-noise model.

DQN selects one of 21 discrete signed commands uniformly spanning -1 to +1. Negative commands request braking; positive commands request drive; zero requests neither. The actuator model prevents instantaneous jumps in applied throttle/brake state. The tuned PD reference is also evaluated in continuous form and after projection onto the same 21 action levels (Quantized PD), separating actuator-resolution effects from learned-policy quality.

The exact per-step reward is `r = -(2.0*|e_norm| + 0.02*a_norm^2 + 0.02*(j/20)^2 + 0.01*|u|^2 + 0.015*(u-u_prev)^2 + 0.50*max(0,-e_norm)) + 3.0*(0.99*Phi_next-Phi_prev)`, where `Phi=-|e|/v_max`. The coefficients are explicit design choices, not validated human-comfort thresholds or formal safety constraints. See `src/mobility_control/env.py` for the implementation.

## Algorithm

The agent is Double DQN. It uses an online Q-network to choose the next action and a lagged target network to evaluate that action, reducing the overestimation associated with standard max-target DQN. Training uses epsilon-greedy exploration, experience replay, Huber loss, gradient clipping and soft target-network updates. Time-limit truncation is distinguished from true terminal transitions so that the value target can bootstrap correctly.

## Metric definitions and caveats

- MAE/RMSE/P95 absolute error: speed tracking errors in m/s.
- Within ±1 m/s: fraction of simulated samples whose absolute speed error is no more than 1 m/s.
- Overspeed fraction: fraction of samples where speed exceeds target by more than 0.5 m/s.
- RMS jerk: root mean square of finite-difference longitudinal acceleration derivative, in m/s³. It is a numerical smoothness proxy, not a certified ride-comfort metric.
- Propulsion energy proxy: positive tractive wheel power integrated over time with a fixed nominal drivetrain-efficiency divisor, normalized by distance. It is not measured fuel economy, battery consumption, range or well-to-wheel energy. Braking work is recorded as dissipated; no regenerative energy is credited.

## Limitations and responsible claims

This is a software simulation study only. No physical vehicle, vehicle ECU, hardware-in-the-loop setup, ROS 2 stack, SUMO/CARLA connection or production controller was built or tested. The model and its results do not establish safety, deployment readiness or real-world vehicle performance. The fixed target is held for each episode; this is speed regulation, not trajectory planning or autonomous driving.

A real R&D extension should identify/validate the plant from measured data; add realistic powertrain, tire and actuator models; evaluate time-varying speed references; add formal safety constraints and fallback control; perform sensitivity/ablation studies; and progress through SIL, HIL and controlled vehicle tests.

## Reproducibility

- Configuration: `configs/experiment.json`.
- Training checkpoints: `artifacts/double_dqn_seed_*.pt`.
- Training logs: `results/tables/training_seed_*.csv`.
- Held-out results: `results/tables/evaluation_test.csv` and `evaluation_stress.csv`.
- Paired comparison statistics: `results/tables/paired_comparisons.json`.
- Figures: `results/figures/`; open `results/index.html` for the gallery.
- Unit tests: run `pytest -q`.
- Re-run all experiments: `python -m mobility_control.experiment --config configs/experiment.json --output . --force`.
