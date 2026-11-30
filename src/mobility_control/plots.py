"""Plots generated from the saved training and held-out evaluation tables."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def save_figure(fig, path: Path):
    fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def make_all_plots(out_dir: Path, training_frames: list[pd.DataFrame], loss_files: list[Path],
                   test_df: pd.DataFrame, stress_df: pd.DataFrame):
    fig_dir = out_dir / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    for d in training_frames:
        ax.plot(d.episode, d["return"].rolling(20, min_periods=1).mean(),
                alpha=.85, label=f"training seed {int(d.seed.iloc[0])}")
    ax.set(title="Double DQN episode return (20-episode moving average)",
           xlabel="Training episode", ylabel="Episode return")
    ax.grid(alpha=.25); ax.legend(ncol=2); save_figure(fig, fig_dir / "training_return_multiseed.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    for d in training_frames:
        ax.plot(d.episode, d.mae_mps.rolling(20, min_periods=1).mean(),
                alpha=.85, label=f"training seed {int(d.seed.iloc[0])}")
    ax.set(title="Training speed-tracking error (20-episode moving average)",
           xlabel="Training episode", ylabel="Mean absolute error (m/s)")
    ax.grid(alpha=.25); ax.legend(ncol=2); save_figure(fig, fig_dir / "training_mae_multiseed.png")

    controllers = ["Double DQN", "Tuned PD", "Quantized PD", "Bang-bang", "Coast"]
    labels = ["Double DQN", "Tuned PD", "Quantized PD", "Bang-bang", "Coast"]
    plots = [
        ("mae_mps", "MAE (m/s)", "Speed tracking error", "mae"),
        ("rmse_mps", "RMSE (m/s)", "Speed tracking RMSE", "rmse"),
        ("rms_jerk_mps3", "RMS jerk (m/s³)", "Longitudinal smoothness proxy", "jerk"),
        ("propulsion_energy_proxy_wh_per_km", "Positive propulsion proxy (Wh/km)",
         "Positive propulsion energy proxy (not fuel economy)", "energy_proxy"),
    ]
    for regime, frame in [("test", test_df), ("stress", stress_df)]:
        for metric, ylabel, title, filename in plots:
            groups = [frame.loc[frame.controller == c, metric].dropna().to_numpy() for c in controllers]
            fig, ax = plt.subplots(figsize=(8.7, 5))
            ax.boxplot(groups, labels=labels, showmeans=True, showfliers=False)
            ax.set(title=f"{title} ({regime} scenarios)", ylabel=ylabel)
            ax.grid(axis="y", alpha=.25); save_figure(fig, fig_dir / f"{regime}_{filename}_comparison.png")

    for controller in controllers:
        csv = out_dir / "tables" / f"trajectory_test_{controller.lower().replace(' ', '_')}.csv"
        if not csv.exists(): continue
        d = pd.read_csv(csv)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(d.time_s, d.target_speed_mps, label="Target speed", lw=2.2)
        ax.plot(d.time_s, d.speed_mps, label=controller, lw=1.6)
        ax.set(title=f"Held-out speed tracking: {controller}", xlabel="Time (s)", ylabel="Speed (m/s)")
        ax.grid(alpha=.25); ax.legend()
        save_figure(fig, fig_dir / f"trajectory_{controller.lower().replace(' ', '_')}.png")

    if loss_files:
        fig, ax = plt.subplots(figsize=(9, 5))
        for p in loss_files:
            values = np.load(p)
            if values.size:
                smooth = pd.Series(values).rolling(250, min_periods=1).mean().to_numpy()
                ax.plot(np.arange(1, len(values)+1), smooth, label=p.stem.replace("loss_", "seed "))
        ax.set(title="Double DQN Huber loss (250-update moving average)",
               xlabel="Gradient update", ylabel="Huber loss")
        ax.grid(alpha=.25); ax.legend(ncol=2)
        save_figure(fig, fig_dir / "training_loss_multiseed.png")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))
    for ax, metric in zip(axes, ["mae_mps", "rms_jerk_mps3", "overspeed_fraction"]):
        x = np.arange(len(controllers))
        for regime, frame, offset in [("test", test_df, -.16), ("stress", stress_df, .16)]:
            means = [frame.loc[frame.controller == c, metric].mean() for c in controllers]
            ax.bar(x + offset, means, width=.30, label=regime)
        ax.set_title(metric.replace("_", " ")); ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(); save_figure(fig, fig_dir / "nominal_vs_stress.png")


def write_gallery(out_dir: Path):
    figures = sorted((out_dir / "figures").glob("*.png"))
    cards = "\n".join(
        f'<article><h2>{p.stem.replace("_", " ").title()}</h2><img src="figures/{p.name}" alt="{p.stem}"></article>'
        for p in figures
    )
    html = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mobility Control Results</title><style>
body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17202a}article{margin:1.5rem 0;padding:1rem;border:1px solid #ddd;border-radius:12px}img{max-width:100%;height:auto}.note{background:#f3f5f7;padding:1rem;border-radius:8px}</style></head><body><h1>Double DQN for Intelligent Mobility Control</h1><p>Reproducible simulation results generated from this repository's CSV outputs.</p><p class="note">All results are from a simplified longitudinal simulation. They do not establish physical-vehicle performance, fuel economy, road safety or deployment readiness.</p>""" + cards + "</body></html>"
    (out_dir / "index.html").write_text(html, encoding="utf-8")
