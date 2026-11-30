# Simulation-Based Deep Reinforcement Learning for Intelligent Mobility Control

**Python · PyTorch · Double DQN · Gymnasium API · Longitudinal Vehicle Dynamics**

A reproducible research prototype that trains a Double Deep Q-Network (Double DQN) to regulate the speed of a simplified simulated road vehicle. The agent observes vehicle and road-load context, selects one of 21 signed acceleration/braking commands, and receives a reward for target-speed tracking with penalties for acceleration, jerk, actuation effort, command changes and overspeed.

> **Scope:** This is a software simulation study, not a physical-vehicle controller. The plant uses illustrative generic parameters and has not been calibrated against a real vehicle. The DQN learns to improve tracking relative to a zero-command coast baseline, but the current experiments show that it does **not** outperform the continuous or quantized PD and bang-bang controllers. That negative result is reported rather than hidden.

> **API validation note:** The experiment-generation runtime did not have Gymnasium installed, so the run used a small compatibility fallback implementing the same reset/step contract. Gymnasium is declared as an install dependency; the included CI workflow installs it and runs the official environment checker. The local test run therefore skips that one checker test.

## Headline results

The saved experiment was run on CPU with five independent DQN training seeds (17, 29, 41, 53, 67), 200 episodes per seed, 160,000 total environment steps and 19,255 gradient updates. Each trained policy was evaluated on the same 50 nominal held-out scenarios and 30 wider-range stress scenarios. A PD baseline was tuned on a separate 20-scenario validation set; a quantized version was also tested on the DQN's exact action grid. The observation exposes all randomized plant parameters, and the benchmark includes both continuous PD and PD projected onto the DQN's 21-action grid.

### Nominal held-out evaluation

| Controller | MAE (m/s) | RMSE (m/s) | RMS jerk (m/s³) | Samples within ±1 m/s | Overspeed fraction | Propulsion proxy (Wh/km) |
|---|---:|---:|---:|---:|---:|---:|
| Double DQN | 1.710 | 2.198 | 5.413 | 46.2% | 61.0% | 460.2 |
| Tuned PD (continuous) | 0.997 | 1.667 | 1.244 | 87.1% | 1.2% | 208.8 |
| Quantized PD (21 levels) | 0.996 | 1.668 | 1.318 | 87.1% | 1.3% | 205.8 |
| Bang-bang | 0.876 | 1.579 | 3.087 | 89.6% | 0.7% | 221.5 |
| Coast (zero command) | 6.191 | 6.357 | 0.232 | 11.3% | 14.4% | 0.0 |

### What the results support

- **Learning vs. no actuation:** DQN mean speed MAE was 72.4% lower than the zero-command coast baseline on the 50 held-out nominal scenarios. The paired mean difference was −4.481 m/s, with a hierarchical 95% interval of [−5.612, −3.382].
- **Comparison with conventional control:** DQN mean MAE was 1.710 m/s versus 0.997 m/s for tuned PD. The paired DQN-minus-PD MAE difference was +0.713 m/s (hierarchical 95% interval [+0.472, +0.966]); DQN was better on only 2% of matched scenarios. DQN also had substantially higher jerk and a higher positive-propulsion energy proxy.
- **Action-resolution check:** Quantized PD, restricted to the DQN's same 21 signed action levels, achieved 0.996 m/s MAE. The DQN still underperformed this baseline, so coarse action resolution alone does not explain the performance gap.
- **Robustness probe:** On 30 stress scenarios drawn from wider parameter ranges, DQN mean MAE was 2.319 m/s versus 0.940 m/s for tuned PD. Stress tests are synthetic probes, not validated operating limits.
- **Training trend:** Across the five training runs, first-50-episode MAE averaged 9.99 m/s and final-20-episode MAE averaged 2.16 m/s. These are different randomized training episodes, so this is a descriptive learning-curve trend, not a paired test-set improvement claim.

**Interpretation:** The implementation demonstrates a complete Double DQN workflow and a measurable improvement over doing nothing. It also exposes a significant performance gap versus conventional feedback control. It should not be described as a better, safer, more efficient or deployment-ready vehicle controller.

## CV-safe project wording

Use wording that describes the engineering work and measured evaluation, not a control-performance win:

- Constructed a 13-state vehicle simulator and PyTorch Double DQN with 21 drive/brake actions across 5 seeds and 160K steps.
- Quantified five DQN policies on 50 held-out cases versus tuned PD and bang-bang, with 1.71 m/s MAE and 5.41 m/s³ RMS jerk.

The measured results show that this DQN configuration did not outperform conventional baselines. Do not describe it as improving vehicle stability, comfort, energy efficiency or control accuracy.

## Research question

Can a discrete-action Double DQN learn longitudinal speed regulation under randomized target speeds, vehicle parameters and road grades? How does its tracking and control behaviour compare with continuous and quantized validation-tuned PD controllers, a bang-bang controller and a zero-command reference?

## System architecture

```text
Scenario sampler
  ├── target speed (one constant setpoint per episode)
  ├── vehicle mass, drag area, rolling resistance and max power
  └── road grade and actuator parameters
            │
            ▼
Longitudinal vehicle model
  ├── traction and braking forces
  ├── aerodynamic, rolling and grade resistance
  ├── power-limited tractive force
  └── first-order throttle/brake actuator lag
            │
            ▼
Gymnasium-style environment
  ├── 13-element normalized observation with randomized plant context
  ├── 21 discrete signed drive/brake actions
  ├── tracking + smoothness + effort reward
  └── time-limit truncation and diagnostics
            │
            ▼
PyTorch Double DQN
  ├── online and target Q-networks
  ├── epsilon-greedy exploration
  ├── replay buffer
  ├── Double-DQN target selection/evaluation
  └── Huber loss, gradient clipping and soft target updates
            │
            ▼
Held-out evaluation
  ├── tuned continuous PD baseline
  ├── quantized PD using the DQN's 21 action levels
  ├── bang-bang reference
  ├── zero-command coast reference
  └── nominal + stress scenario metrics, bootstrap intervals and plots
```

## Vehicle model

The simulator uses a lumped-mass longitudinal point-mass force balance:

\[
 m\dot v = F_{drive}-F_{brake}-F_{aero}-F_{roll}-F_{grade}.
\]

- Aerodynamic drag: \(F_{aero}=\frac{1}{2}\rho C_dA v^2\).
- Rolling resistance: \(F_{roll}=C_{rr}mg\cos(\theta)\).
- Grade resistance: \(F_{grade}=mg\sin(\theta)\), with positive grade meaning uphill.
- Drive force is limited by peak traction force and a maximum-power envelope.
- Drive and brake commands pass through separate first-order actuator lags.

All parameters are explicit generic assumptions in `configs/experiment.json` and `src/mobility_control/vehicle.py`; they are **not Yamaha specifications** and were not identified from measured vehicle data.

### Training and stress randomization

| Parameter | Training range | Stress range |
|---|---:|---:|
| Vehicle mass | 1,200–1,800 kg | 1,000–2,000 kg |
| Road grade | −5% to +5% | −7% to +7% |
| Rolling resistance coefficient | 0.009–0.015 | 0.008–0.017 |
| Drag area (CdA) | 0.55–0.75 m² | 0.48–0.84 m² |
| Maximum power | 85–125 kW | 75–135 kW |
| Maximum brake force | 7.5–10.5 kN | 6.8–11.2 kN |

The target speed is sampled from 7–25 m/s and remains constant within an episode. Initial speed is sampled either near the target (65% of episodes, with a ±5 m/s offset) or from 0–5 m/s. This creates both acceleration and braking cases.

## Reinforcement-learning formulation

### Observation

The observation has thirteen normalized float32 elements, in this order:

1. Current vehicle speed.
2. Target speed.
3. Target-speed error (target minus current speed).
4. Longitudinal acceleration.
5. Road grade.
6. Vehicle-mass offset from 1,500 kg.
7. Actual throttle state.
8. Actual brake state.
9. Previous signed command.
10. Drag-area offset from 0.66 m².
11. Rolling-resistance offset from 0.0125.
12. Maximum-power offset from 105 kW.
13. Maximum-brake-force offset from 9,000 N.

All randomized plant parameters are supplied as normalized context to avoid hidden changes in vehicle mass, road grade, drag area, rolling resistance, maximum power and maximum brake force. Small independent observation noise (standard deviation 0.005 in normalized units) is applied to the first four normalized channels, including the commanded target-speed reference and derived error. This is a signal-perturbation model, not a calibrated sensor-noise model.

### Action

The DQN chooses one of 21 discrete values uniformly spanning −1 to +1:

- Negative: braking request.
- Zero: no drive or braking request.
- Positive: throttle request.

This is why DQN is appropriate for the current discrete-action formulation. It does not directly output a continuous throttle percentage. A continuous-action method would be a separate extension.

### Reward

The implemented reward is in `src/mobility_control/env.py`. It penalizes absolute normalized speed error, acceleration, jerk, command effort, command change and overspeed. It adds potential-based shaping using \(\Phi(s)=-|e|/v_{max}\):

\[
 r = -\left(2|e_n|+0.02a_n^2+0.02(j/20)^2+0.01|u|^2
 +0.015(u-u_{prev})^2+0.50\max(0,-e_n)\right)
 +3\left(0.99\Phi(s')-\Phi(s)\right).
\]

The weights are engineering design choices for this simulator, not certified comfort thresholds, safety constraints or a validated optimal reward.

### Double DQN update

The online network selects the next action; the target network evaluates it. Baseline controls are also compared in both continuous form and after projection to the same 21 discrete action values, so the analysis can distinguish continuous-actuator advantage from the learned policy itself:

\[
 y=r+\gamma(1-d)Q_{target}\left(s',\arg\max_a Q_{online}(s',a)\right).
\]

Training uses a replay buffer, epsilon-greedy exploration, Huber loss, gradient clipping and soft target-network updates. The replay transition stores `terminated`, not `terminated or truncated`, so the value target can bootstrap across the artificial episode time limit.

## Metrics and definitions

- **MAE / RMSE / P95 absolute error:** speed tracking errors in m/s.
- **Within ±1 m/s:** fraction of simulated time steps with absolute speed error ≤1 m/s.
- **Overspeed fraction:** fraction of samples where speed exceeds target by more than 0.5 m/s.
- **RMS jerk:** RMS of the finite-difference derivative of longitudinal acceleration, in m/s³. This is a numerical smoothness proxy, not a certified passenger-comfort metric.
- **Propulsion energy proxy:** positive tractive wheel power integrated over time with a fixed nominal drivetrain-efficiency divisor, then divided by distance. It is not measured fuel economy, battery energy, range or well-to-wheel energy. Braking work is recorded as dissipated; regenerative braking is not modelled.

## Reproduce the project

### 1. Install

Python 3.10 or newer is required. Install the project and development tools:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Run tests

```bash
pytest -q
```

The test suite covers vehicle force calculations, braking/traction behaviour, environment reset/step behaviour, normalized context observations, action validation, replay-buffer shapes, DQN optimization and hierarchical paired evaluation statistics. The official Gymnasium environment checker test runs when Gymnasium is installed.

### 3. Re-run training and evaluation

```bash
python -m mobility_control.experiment --config configs/experiment.json --output . --force
```

Omit `--force` to load the included checkpoints and re-run validation, held-out evaluation, tables and figures without retraining.

### 4. Inspect outputs

Open `results/index.html` in a browser for the graph gallery. Raw data is in `results/tables/`; model checkpoints are in `artifacts/`.

## Repository structure

```text
mobility-control-dqn/
├── .github/workflows/tests.yml
├── artifacts/                 # Five trained policy checkpoints and training metadata
├── configs/experiment.json    # All environment, agent and evaluation settings
├── docs/
│   ├── EXPERIMENTAL_REPORT.md  # Full results and limitations
│   └── INTERVIEW_NOTES.md      # Accurate technical explanation and Q&A
├── results/
│   ├── figures/                # Training, trajectory and benchmark plots
│   ├── tables/                 # Training logs, held-out episodes and statistics
│   └── index.html              # Visual report gallery
├── src/mobility_control/
│   ├── agent.py                # Double DQN, replay buffer and Q-network
│   ├── controllers.py          # PD, quantized PD, bang-bang and coast baselines
│   ├── env.py                  # Gymnasium-style discrete and evaluation environments
│   ├── evaluate.py             # Metrics, tuning and paired bootstrap
│   ├── experiment.py           # End-to-end experiment orchestration
│   ├── plots.py                # Publication-style plots
│   ├── train.py                # Seeded DQN training loop
│   └── vehicle.py              # Longitudinal plant
├── tests/
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── SOURCES.md
```

## Limitations and next research steps

This is not a production controller. It does not simulate a full engine/motor map, gear box, wheel rotation, tire slip, battery state, regeneration, lateral dynamics, steering, ABS/ESC, suspension, traffic interactions or hardware latency. The target speed is fixed within each 16-second episode. There is no physical vehicle, ECU, hardware-in-the-loop, ROS 2, SUMO/CARLA integration or road test.

The benchmark shows that the current DQN policy is inferior to the tuned PD, quantized PD and bang-bang references. Sensible next steps are: more training and checkpoint selection using a separately fixed validation protocol; reward and action-resolution ablations; partial observations and time-varying disturbances; time-varying speed targets; continuous-control comparisons such as PPO/SAC; explicit safety shielding and fallback control; system identification from measured data; and then SIL/HIL/controlled physical validation. Any real deployment would require substantially more evidence.

## References

See [`SOURCES.md`](SOURCES.md) for the literature and software documentation used to design the algorithm, environment API and vehicle model.
