# Interview Notes: Simulation-Based Deep Reinforcement Learning for Intelligent Mobility Control

These notes are deliberately tied to the code and saved results in this repository. Do not claim physical-vehicle testing or that DQN outperformed conventional controllers.

## One-line purpose

Explore whether a simulated vehicle can learn longitudinal speed-regulation actions through reward-based interaction, using a PyTorch Double DQN.

## 60-second explanation

I built a simplified longitudinal vehicle simulator in Python using a force-balance model with traction, braking, aerodynamic drag, rolling resistance, road grade and actuator lag. I wrapped it in a Gymnasium-compatible environment API. The agent observes thirteen normalized variables: speed, target speed, target-speed error, acceleration, road grade, mass offset, actuator state, prior command, drag-area offset, rolling-resistance offset, maximum-power offset and maximum-brake-force offset. This exposes the randomized plant context to the policy. It selects one of 21 discrete signed drive/brake commands. I trained a Double DQN in PyTorch using experience replay, a target network, epsilon-greedy exploration and Huber loss. I evaluated five independent training seeds on 50 nominal and 30 stress scenarios against a PD controller tuned on 20 separate validation scenarios, a quantized-PD reference using the same 21 action levels, a bang-bang reference and a zero-command coast baseline. The learned policy improves speed tracking substantially versus doing nothing, but it does not beat the conventional controllers on this task. This is a simulation study, not a physical-vehicle controller.

## What exactly is the state?

The thirteen observation values, in code order, are:

1. Current speed divided by maximum speed.
2. Target speed divided by maximum speed.
3. Target-minus-current speed error divided by maximum speed.
4. Longitudinal acceleration normalized by the larger acceleration/deceleration limit.
5. Road grade normalized by the stress grade bound.
6. Vehicle-mass offset from 1,500 kg, divided by 500 kg.
7. Actual throttle actuator state.
8. Actual brake actuator state.
9. Previous signed command.
10. Drag-area offset from its nominal centre.
11. Rolling-resistance offset from its nominal centre.
12. Maximum-power offset from 105 kW.
13. Maximum-brake-force offset from 9,000 N.

Small independent Gaussian observation noise is added to the first four normalized channels, including the commanded target-speed reference and derived error. This is a simple signal-perturbation model, not a calibrated physical sensor model. Mass, road grade, drag area, rolling resistance, maximum power and maximum brake force are supplied as normalized scenario context.

## What are the actions?

The DQN output is a discrete index into 21 equally spaced float32 values from −1 to +1. A negative signed command requests braking, zero requests neither drive nor braking, and a positive command requests throttle. The model cannot choose a continuous throttle value; it chooses from the fixed discrete set. The simulator applies first-order actuator lag to throttle and brake state.

## How is the vehicle model built?

The plant uses a longitudinal point-mass force balance:

`m * dv/dt = F_drive - F_brake - F_aero - F_roll - F_grade`

Aerodynamic drag is quadratic in speed, rolling resistance scales with mass and normal load, and grade resistance is the gravity component along the road. Drive force is bounded by a peak force and a maximum-power envelope. The state is integrated at 0.1-second steps. This is a simplified educational model, not a vehicle-specific plant.

## What is the reward?

The reward is a negative weighted sum of speed-error, acceleration, jerk, command-effort, command-change and overspeed costs, plus potential-based shaping based on the change in negative absolute speed error. Exact coefficients and the formula are in `README.md` and `src/mobility_control/env.py`. These weights are chosen for the experiment; they are not certified passenger-comfort thresholds or safety constraints.

## Why Double DQN?

The environment has a finite discrete action set. DQN estimates action values with a neural network rather than a table. Double DQN uses the online network to select the next action and a lagged target network to evaluate it, which addresses the action-value overestimation problem discussed by van Hasselt et al. The implementation also uses replay memory, epsilon-greedy exploration, Huber loss, gradient clipping and soft target updates.

## Why not just use PID/PD?

A PD controller is a strong and interpretable baseline for a simple fixed-setpoint longitudinal speed-regulation problem. I included both continuous PD and a PD version quantized to the DQN’s 21 action levels to examine whether the gap came only from discrete action resolution. I used it deliberately rather than claiming RL automatically replaces conventional control. In the held-out results, the DQN did not outperform the tuned PD or bang-bang baselines. The experiment therefore highlights the need for more training, action/reward studies, better plant modelling and robust validation before considering any real machine application. In a real system, a learning policy would also need safety constraints and a conventional fallback controller.

## What are the numerical results?

On 50 nominal held-out scenarios, pooling the five independently trained DQN policies:

- DQN: MAE 1.710 m/s, RMSE 2.198 m/s, RMS jerk 5.413 m/s³, 46.2% of samples within ±1 m/s, overspeed fraction 61.0%, propulsion proxy 460.2 Wh/km.
- Tuned PD: MAE 0.997 m/s, RMSE 1.667 m/s, RMS jerk 1.244 m/s³, 87.1% within ±1 m/s, overspeed fraction 1.2%, propulsion proxy 208.8 Wh/km.
- Quantized PD: MAE 0.996 m/s, RMSE 1.668 m/s, RMS jerk 1.318 m/s³, 87.1% within ±1 m/s, overspeed fraction 1.3%, propulsion proxy 205.8 Wh/km.
- Bang-bang: MAE 0.876 m/s, RMSE 1.579 m/s, RMS jerk 3.087 m/s³, 89.6% within ±1 m/s, overspeed fraction 0.7%, propulsion proxy 221.5 Wh/km.
- Coast: MAE 6.191 m/s and zero positive-propulsion proxy.

DQN MAE was 72.4% lower than coast, but its MAE was 71.5% higher than tuned PD. Its RMS jerk was about 4.4 times the tuned PD value, and its propulsion proxy was about 2.2 times higher. It would be misleading to present the result as a better or smoother controller.

## What would you improve next?

I would evaluate checkpoint selection using a validation set, train more independent seeds, run reward/action ablations, add changing target-speed profiles, and investigate whether a continuous-control policy is more suitable. I would then increase model fidelity, identify parameters from measured data, add actuator/sensor uncertainty and safety constraints, and progress through software-in-the-loop, hardware-in-the-loop and carefully controlled physical tests. No deployment claim can be made from this simulator alone.

## What did you learn?

I learned that a policy can show a falling training error without generalizing well to held-out scenarios. Reward weights, action granularity, exploration schedule and plant assumptions all influence the learned behaviour. I also learned to compare with tuned conventional controllers and report negative results instead of relying on reward curves alone.


## CV-safe wording

- Constructed a 13-state vehicle simulator and PyTorch Double DQN with 21 drive/brake actions across 5 seeds and 160K steps.
- Quantified five DQN policies on 50 held-out cases versus tuned PD and bang-bang, with 1.71 m/s MAE and 5.41 m/s³ RMS jerk.

These bullets quantify implementation and evaluation scope. They do not claim that the DQN outperformed the conventional controllers.
