"""End-to-end reproducible Double DQN vehicle speed-control experiment."""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .agent import DoubleDQNAgent
from .env import VehicleSpeedEnv, GYMNASIUM_AVAILABLE
from .evaluate import tune_pd, run_evaluation, paired_bootstrap
from .plots import make_all_plots, write_gallery
from .train import train_one


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def _summary(frame: pd.DataFrame) -> pd.DataFrame:
    cols = ["mae_mps", "rmse_mps", "p95_abs_error_mps", "overspeed_fraction",
            "within_1mps_fraction", "rms_acceleration_mps2", "rms_jerk_mps3",
            "command_switches", "propulsion_energy_proxy_wh_per_km", "episode_return"]
    return frame.groupby("controller")[cols].agg(["mean", "std"]).round(5)


def _write_report(out: Path, cfg: dict, metadata: list[dict], pd_gains: dict,
                  test_df: pd.DataFrame, stress_df: pd.DataFrame, comparisons: dict):
    def f(x, n=3): return f"{float(x):.{n}f}"
    def group(frame):
        return frame.groupby("controller").agg(
            mae=("mae_mps", "mean"), rmse=("rmse_mps", "mean"),
            p95=("p95_abs_error_mps", "mean"), jerk=("rms_jerk_mps3", "mean"),
            within=("within_1mps_fraction", "mean"),
            overspeed=("overspeed_fraction", "mean"),
            energy=("propulsion_energy_proxy_wh_per_km", "mean"),
            ret=("episode_return", "mean"))
    nominal, stress = group(test_df), group(stress_df)
    controllers = ["Double DQN", "Tuned PD", "Quantized PD", "Bang-bang", "Coast"]
    total_steps = sum(int(m["environment_steps"]) for m in metadata)
    total_updates = sum(int(m["gradient_updates"]) for m in metadata)
    rows = [
        "# Experimental Report: Simulation-Based Deep Reinforcement Learning for Intelligent Mobility Control", "",
        "## Executive summary", "",
        "This repository implements a reproducible Double DQN study for longitudinal vehicle speed regulation. It compares the learned policy with continuous and quantized validation-tuned PD controllers, a bang-bang reference and a zero-command coast baseline on identical held-out vehicle/road scenarios. The report intentionally presents negative or mixed findings as well as positive ones; it does not assume that reinforcement learning must outperform conventional control.", "",
        "## Research question", "",
        "Can a discrete-action Double Deep Q-Network learn speed regulation in a simplified longitudinal vehicle model under randomized target speeds, vehicle parameters and road grades? How does it compare with conventional reference controllers on tracking, smoothness and a limited propulsion-energy proxy?", "",
        "## Experimental protocol", "",
        f"- Independent training seeds: {', '.join(str(m['seed']) for m in metadata)}.",
        f"- Training episodes per seed: {cfg['experiment']['training_episodes_per_seed']}.",
        f"- Total training environment steps: {total_steps:,}.",
        f"- Total gradient updates: {total_updates:,}.",
        f"- Nominal held-out scenarios: {cfg['experiment']['test_episodes']}.",
        f"- Out-of-distribution stress scenarios: {cfg['experiment']['stress_episodes']}.",
        f"- PD baseline gains were selected only on {(int(cfg['experiment']['validation_seeds'][1]) - int(cfg['experiment']['validation_seeds'][0]) + 1)} independent validation scenarios: Kp={pd_gains['kp']}, Kd={pd_gains['kd']}.",
        f"- DQN has {len(__import__('mobility_control.env', fromlist=['ACTION_LEVELS']).ACTION_LEVELS)} discrete signed drive/brake levels from -1 (brake) to +1 (drive).",
        f"- Gymnasium installed in the experiment runtime: {GYMNASIUM_AVAILABLE}.",
        "- PD gains are selected on a separate 20-scenario validation set; Quantized PD projects the same PD command onto the DQN's 21-level action set.",
        "- Coast is a zero signed-command sanity baseline. DQN checkpoints are trained independently by seed. All policies are evaluated on identical held-out scenarios.",
        "- Paired confidence intervals use a two-way hierarchical bootstrap over scenario seeds and independent DQN policy-training seeds.", "",
        "## Nominal held-out results", "",
        "Values below are means across all policy-seed and test-scenario combinations for DQN, and across test scenarios for each deterministic baseline.",
        "", "| Controller | MAE (m/s) | RMSE (m/s) | RMS jerk (m/s³) | Within ±1 m/s | Overspeed fraction | Propulsion proxy (Wh/km) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in controllers:
        if c in nominal.index:
            r = nominal.loc[c]
            rows.append(f"| {c} | {f(r.mae)} | {f(r.rmse)} | {f(r.jerk)} | {f(100*r.within,1)}% | {f(100*r.overspeed,1)}% | {f(r.energy,1)} |")
    rows += ["", "## Stress-test results", "",
             "Stress tests expand randomized vehicle and road parameters beyond training ranges. These are synthetic robustness probes, not certified operational limits.",
             "", "| Controller | MAE (m/s) | RMSE (m/s) | RMS jerk (m/s³) | Within ±1 m/s | Propulsion proxy (Wh/km) |",
             "|---|---:|---:|---:|---:|---:|"]
    for c in controllers:
        if c in stress.index:
            r = stress.loc[c]
            rows.append(f"| {c} | {f(r.mae)} | {f(r.rmse)} | {f(r.jerk)} | {f(100*r.within,1)}% | {f(r.energy,1)} |")
    rows += ["", "## Paired comparisons", "",
             "Differences are DQN minus comparator on matched scenario seeds; negative is favourable for error and cost metrics. The 95% intervals use a two-way hierarchical bootstrap that resamples held-out scenarios and independent DQN training seeds.", ""]
    for comparator in ["Tuned PD", "Quantized PD", "Bang-bang", "Coast"]:
        rows += [f"### Double DQN minus {comparator}", "", "| Metric | Mean paired difference | 95% bootstrap interval | Scenarios |",
                 "|---|---:|---:|---:|"]
        for metric in ["mae_mps", "rmse_mps", "rms_jerk_mps3", "propulsion_energy_proxy_wh_per_km"]:
            key = f"Double DQN|{comparator}|{metric}|test"
            if key in comparisons:
                r = comparisons[key]; lo, hi = r["ci95_hierarchical_bootstrap"]
                rows.append(f"| {metric} | {f(r['mean_paired_difference'],4)} | [{f(lo,4)}, {f(hi,4)}] | {r['n_paired_scenarios']} |")
        rows.append("")
    rows += [
        "## Vehicle model", "",
        "The plant is a transparent lumped-mass longitudinal point-mass model in SI units. The force balance is `m dv/dt = F_drive - F_brake - F_aero - F_roll - F_grade`. Aerodynamic drag is `0.5*rho*CdA*v^2`; rolling resistance is proportional to vehicle weight and road normal load; grade resistance is the gravity component along the road. Drive force is bounded by peak traction force and the maximum-power envelope. Throttle and brake commands pass through separate first-order actuator lags.", "",
        "Parameters are illustrative generic passenger-vehicle assumptions, not Yamaha specifications, not identified from a real car, and not calibrated against measured data. The model excludes wheel/tire rotational dynamics, tire slip, gears, detailed engine/motor maps, lateral motion, steering, ABS/ESC, suspension, traffic interaction, battery state and thermal dynamics.", "",
        "## Observation, action and reward", "",
        "The observation contains 13 normalized values: vehicle speed, target speed, speed error, longitudinal acceleration, road grade, vehicle mass offset, actual throttle, actual brake, previous signed command, drag-area offset, rolling-resistance offset, maximum-power offset and maximum-brake-force offset. All randomized plant parameters are therefore supplied as scenario context. Small independent observation noise is applied to the first four normalized channels, including the commanded target-speed reference and derived error; this is a signal-perturbation model, not calibrated sensor noise.", "",
        "DQN selects one of 21 discrete signed commands uniformly spanning -1 to +1. Negative commands request braking; positive commands request drive; zero requests neither. The actuator model prevents instantaneous jumps in applied throttle/brake state. The tuned PD reference is also evaluated in continuous form and after projection onto the same 21 action levels (Quantized PD), separating actuator-resolution effects from learned-policy quality.", "",
        "The exact per-step reward is `r = -(2.0*|e_norm| + 0.02*a_norm^2 + 0.02*(j/20)^2 + 0.01*|u|^2 + 0.015*(u-u_prev)^2 + 0.50*max(0,-e_norm)) + 3.0*(0.99*Phi_next-Phi_prev)`, where `Phi=-|e|/v_max`. The coefficients are explicit design choices, not validated human-comfort thresholds or formal safety constraints. See `src/mobility_control/env.py` for the implementation.", "",
        "## Algorithm", "",
        "The agent is Double DQN. It uses an online Q-network to choose the next action and a lagged target network to evaluate that action, reducing the overestimation associated with standard max-target DQN. Training uses epsilon-greedy exploration, experience replay, Huber loss, gradient clipping and soft target-network updates. Time-limit truncation is distinguished from true terminal transitions so that the value target can bootstrap correctly.", "",
        "## Metric definitions and caveats", "",
        "- MAE/RMSE/P95 absolute error: speed tracking errors in m/s.",
        "- Within ±1 m/s: fraction of simulated samples whose absolute speed error is no more than 1 m/s.",
        "- Overspeed fraction: fraction of samples where speed exceeds target by more than 0.5 m/s.",
        "- RMS jerk: root mean square of finite-difference longitudinal acceleration derivative, in m/s³. It is a numerical smoothness proxy, not a certified ride-comfort metric.",
        "- Propulsion energy proxy: positive tractive wheel power integrated over time with a fixed nominal drivetrain-efficiency divisor, normalized by distance. It is not measured fuel economy, battery consumption, range or well-to-wheel energy. Braking work is recorded as dissipated; no regenerative energy is credited.", "",
        "## Limitations and responsible claims", "",
        "This is a software simulation study only. No physical vehicle, vehicle ECU, hardware-in-the-loop setup, ROS 2 stack, SUMO/CARLA connection or production controller was built or tested. The model and its results do not establish safety, deployment readiness or real-world vehicle performance. The fixed target is held for each episode; this is speed regulation, not trajectory planning or autonomous driving.", "",
        "A real R&D extension should identify/validate the plant from measured data; add realistic powertrain, tire and actuator models; evaluate time-varying speed references; add formal safety constraints and fallback control; perform sensitivity/ablation studies; and progress through SIL, HIL and controlled vehicle tests.", "",
        "## Reproducibility", "",
        "- Configuration: `configs/experiment.json`.",
        "- Training checkpoints: `artifacts/double_dqn_seed_*.pt`.",
        "- Training logs: `results/tables/training_seed_*.csv`.",
        "- Held-out results: `results/tables/evaluation_test.csv` and `evaluation_stress.csv`.",
        "- Paired comparison statistics: `results/tables/paired_comparisons.json`.",
        "- Figures: `results/figures/`; open `results/index.html` for the gallery.",
        "- Unit tests: run `pytest -q`.",
        "- Re-run all experiments: `python -m mobility_control.experiment --config configs/experiment.json --output . --force`.",
    ]
    (out / "docs" / "EXPERIMENTAL_REPORT.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def run(config_path: Path, out: Path, force: bool = False):
    cfg = load_config(config_path)
    out.mkdir(parents=True, exist_ok=True)
    artifacts = out / "artifacts"
    tables = out / "results" / "tables"
    figures = out / "results" / "figures"
    artifacts.mkdir(exist_ok=True); tables.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)
    (out / "configs").mkdir(exist_ok=True)
    (out / "configs" / "experiment.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    training_frames, loss_files, agents, metadata = [], [], {}, []
    for seed in cfg["experiment"]["training_seeds"]:
        ckpt = artifacts / f"double_dqn_seed_{seed}.pt"
        log = tables / f"training_seed_{seed}.csv"
        if ckpt.exists() and log.exists() and not force:
            print(f"Loading existing DQN seed {seed}", flush=True)
            env = VehicleSpeedEnv(cfg, regime="train"); obs, _ = env.reset(seed=int(seed))
            agent = DoubleDQNAgent(len(obs), env.action_space.n, cfg["agent"], int(seed))
            checkpoint = agent.load(ckpt); frame = pd.read_csv(log); meta = checkpoint.get("metadata", {})
            env.close()
        else:
            agent, frame, meta = train_one(int(seed), cfg, artifacts)
            generated_log = artifacts / f"training_seed_{seed}.csv"
            if generated_log.exists(): generated_log.replace(log)
        frame = frame.copy(); frame["algorithm"] = "Double DQN"
        agents[int(seed)] = agent; training_frames.append(frame); metadata.append(meta)
        loss_path = artifacts / f"loss_seed_{seed}.npy"
        if loss_path.exists(): loss_files.append(loss_path)
        write_json(artifacts / f"metadata_seed_{seed}.json", meta)

    val_range = cfg["experiment"]["validation_seeds"]
    validation_seeds = list(range(int(val_range[0]), int(val_range[1]) + 1))
    pd_gains = tune_pd(cfg, validation_seeds)
    write_json(tables / "pd_validation_tuning.json", pd_gains)
    print(f"PD gains selected on validation set: Kp={pd_gains['kp']}, Kd={pd_gains['kd']}", flush=True)

    evaluation_agents = {("Double DQN", seed): agent for seed, agent in agents.items()}
    test_df, _ = run_evaluation(evaluation_agents, cfg, out / "results", "test",
        int(cfg["experiment"]["test_seed_start"]), int(cfg["experiment"]["test_episodes"]), pd_gains)
    stress_df, _ = run_evaluation(evaluation_agents, cfg, out / "results", "stress",
        int(cfg["experiment"]["stress_seed_start"]), int(cfg["experiment"]["stress_episodes"]), pd_gains)

    # Seed-level summaries make policy-training variability visible.
    learned_test = test_df[test_df.controller == "Double DQN"]
    learned_test.groupby("policy_seed").agg(
        mae_mean=("mae_mps", "mean"), rmse_mean=("rmse_mps", "mean"),
        jerk_mean=("rms_jerk_mps3", "mean"), within_1mps_mean=("within_1mps_fraction", "mean"),
        energy_proxy_mean=("propulsion_energy_proxy_wh_per_km", "mean")).reset_index().to_csv(
            tables / "dqn_training_seed_test_summary.csv", index=False)
    training_summary = []
    for frame in training_frames:
        training_summary.append({
            "seed": int(frame.seed.iloc[0]),
            "first_50_episode_mae_mps": float(frame.head(50).mae_mps.mean()),
            "last_20_episode_mae_mps": float(frame.tail(20).mae_mps.mean()),
            "last_20_episode_return": float(frame.tail(20)["return"].mean()),
        })
    pd.DataFrame(training_summary).to_csv(tables / "training_seed_summary.csv", index=False)

    comparisons = {}
    for regime, frame in [("test", test_df), ("stress", stress_df)]:
        learned_df = frame[frame.controller == "Double DQN"]
        for baseline in ["Tuned PD", "Quantized PD", "Bang-bang", "Coast"]:
            base_df = frame[frame.controller == baseline]
            for metric in ["mae_mps", "rmse_mps", "rms_jerk_mps3", "propulsion_energy_proxy_wh_per_km"]:
                key = f"Double DQN|{baseline}|{metric}|{regime}"
                comparisons[key] = paired_bootstrap(
                    learned_df, base_df, metric, int(cfg["experiment"]["bootstrap_resamples"]))
    write_json(tables / "paired_comparisons.json", comparisons)
    _summary(test_df).to_csv(tables / "summary_test.csv")
    _summary(stress_df).to_csv(tables / "summary_stress.csv")
    make_all_plots(out / "results", training_frames, loss_files, test_df, stress_df)
    write_gallery(out / "results")
    _write_report(out, cfg, metadata, pd_gains, test_df, stress_df, comparisons)

    manifest = {
        "project": "Simulation-Based Deep Reinforcement Learning for Intelligent Mobility Control",
        "algorithm": "Double DQN", "python": platform.python_version(),
        "platform": platform.platform(), "torch": torch.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
        "gymnasium_available_at_execution": GYMNASIUM_AVAILABLE, "device": "cpu",
        "training_seeds": cfg["experiment"]["training_seeds"],
        "training_episodes_per_seed": cfg["experiment"]["training_episodes_per_seed"],
        "test_scenarios": cfg["experiment"]["test_episodes"],
        "stress_scenarios": cfg["experiment"]["stress_episodes"],
        "validation_scenarios": len(validation_seeds),
        "observation_dimensions": len(__import__('mobility_control.env', fromlist=['OBSERVATION_NAMES']).OBSERVATION_NAMES),
        "action_dimensions": len(__import__('mobility_control.env', fromlist=['ACTION_LEVELS']).ACTION_LEVELS),
    }
    write_json(artifacts / "run_manifest.json", manifest)
    print("Experiment complete. Read docs/EXPERIMENTAL_REPORT.md before quoting any metric.", flush=True)
    return test_df, stress_df, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--force", action="store_true", help="Retrain even if checkpoints already exist")
    args = parser.parse_args()
    run(args.config, args.output, args.force)


if __name__ == "__main__":
    main()
