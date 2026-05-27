import matplotlib.pyplot as plt
import scienceplots

from pathlib import Path

import numpy as np
import pandas as pd

plt.style.use('science')


BASE_DIR = Path(__file__).resolve().parents[1]
PLOTS_DIR = BASE_DIR / "plots"
OUTPUT_BASENAME = PLOTS_DIR / "baseline_vs_robust_training_curves"
TOTAL_TIMESTEPS = 100_000
TOTAL_TIMESTEPS_10M = 10_000_000
METRIC_LABELS = {
	"rollout/ep_rew_mean": "Episode Reward Mean",
	"train/critic_loss": "Critic Loss",
	"train/actor_loss": "Actor Loss",
}

FRAMESTACK_PREFIXES = {
	"FrameStack 1": "BreakoutNoFrameskip-v4__ppo_atari_with_eval__1__1framestack",
	"FrameStack 4": "BreakoutNoFrameskip-v4__ppo_atari_with_eval__1__1779602308",
	"FrameStack 8": "BreakoutNoFrameskip-v4__ppo_atari_with_eval__1__8framestack",
}

SIMCLR_EVAL_PREFIXES = {
	"Unfrozen": "BreakoutNoFrameskip-v4__ppo_atari_with_eval__1__unfrozen",
	"Frozen": "BreakoutNoFrameskip-v4__ppo_atari_with_eval__1__frozen",
	"Default": "BreakoutNoFrameskip-v4__ppo_atari_with_eval__1__1779602308",
}


def load_metric_frame(csv_name: str) -> tuple[pd.Series, pd.DataFrame]:
	frame = pd.read_csv(PLOTS_DIR / csv_name)
	timesteps = np.linspace(0, TOTAL_TIMESTEPS, num=len(frame))
	return pd.Series(timesteps, name="timesteps"), frame


def load_global_step_frame(csv_name: str) -> tuple[pd.Series, pd.DataFrame]:
	frame = pd.read_csv(PLOTS_DIR / csv_name)
	if "global_step" in frame.columns:
		x_values = pd.to_numeric(frame["global_step"], errors="coerce")
		return pd.Series(x_values, name="global_step"), frame
	if "Step" in frame.columns:
		x_values = pd.to_numeric(frame["Step"], errors="coerce")
		return pd.Series(x_values, name="Step"), frame
	raise KeyError(f"No usable x-axis column found in {csv_name}")


def load_10m_frame(csv_name: str) -> tuple[pd.Series, pd.DataFrame]:
	frame = pd.read_csv(PLOTS_DIR / csv_name)
	timesteps = np.linspace(0, TOTAL_TIMESTEPS_10M, num=len(frame))
	return pd.Series(timesteps, name="timesteps"), frame


def get_metric_series(frame: pd.DataFrame, prefix: str, metric_suffix: str) -> pd.Series:
	column_name = f"{prefix} - {metric_suffix}"
	return pd.to_numeric(frame[column_name], errors="coerce")


def plot_metric(ax: plt.Axes, csv_name: str, metric_key: str) -> None:
	timesteps, frame = load_metric_frame(csv_name)

	robust_mean = frame[f"Robust_Agent - {metric_key}"].astype(float)
	baseline_mean = frame[f"Baseline_Agent - {metric_key}"].astype(float)

	ax.plot(timesteps, robust_mean, label="Robust Agent", linewidth=2.0)
	ax.plot(timesteps, baseline_mean, label="Baseline Agent", linewidth=2.0)
	ax.set_ylabel(METRIC_LABELS[metric_key])
	ax.grid(True, alpha=0.25)


def plot_dr() -> None:
	fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)

	metric_specs = [
		("baseline_vs_robust_reward.csv", "rollout/ep_rew_mean"),
		("baseline_vs_robust_criticloss.csv", "train/critic_loss"),
		("baseline_vs_robust_actorloss.csv", "train/actor_loss"),
	]

	for ax, (csv_name, metric_key) in zip(axes, metric_specs):
		plot_metric(ax, csv_name, metric_key)

	# axes[0].set_title("Baseline Agent vs Robust Agent")
	axes[-1].set_xlabel("Timesteps Trained")
	axes[0].legend(loc="best")
	axes[-1].set_xlim(0, TOTAL_TIMESTEPS)

	fig.tight_layout()
	fig.savefig(f"{OUTPUT_BASENAME}.png", dpi=300, bbox_inches="tight")


def plot_framestack_comparison() -> None:
	fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

	global_step_eval, eval_frame = load_global_step_frame("framestack_evaluation_comparison.csv")
	timesteps_return, return_frame = load_10m_frame("framestack_return_comparison.csv")

	for label, prefix in FRAMESTACK_PREFIXES.items():
		eval_values = get_metric_series(eval_frame, prefix, "charts/evaluation_return")
		return_values = get_metric_series(return_frame, prefix, "charts/episodic_return")

		axes[0].plot(global_step_eval, eval_values, label=label, linewidth=2.0)
		axes[1].plot(timesteps_return, return_values, label=label, linewidth=2.0)

	axes[0].set_ylabel("Evaluation Return")
	axes[1].set_ylabel("Episodic Return")
	axes[1].set_xlabel("Timesteps Trained")
	axes[0].legend(loc="best")
	axes[0].grid(True, alpha=0.25)
	axes[1].grid(True, alpha=0.25)

	fig.tight_layout()
	fig.savefig(PLOTS_DIR / "framestack_comparison.png", dpi=300, bbox_inches="tight")


def plot_simclr_loss() -> None:
	frame = pd.read_csv(PLOTS_DIR / "simclr_loss.csv")
	x_values = pd.to_numeric(frame["Step"], errors="coerce")
	y_values = pd.to_numeric(frame["simclr-breakout-bs64-lr0.0003 - loss/step"], errors="coerce")

	fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
	ax.plot(x_values, y_values, linewidth=2.0)
	ax.set_xlabel("Step")
	ax.set_ylabel("Loss")
	ax.grid(True, alpha=0.25)

	fig.tight_layout()
	fig.savefig(PLOTS_DIR / "simclr_loss_curve.png", dpi=300, bbox_inches="tight")


def plot_simclr_evaluation_comparison() -> None:
	global_step, frame = load_global_step_frame("simclr_evaluation_comparison.csv")

	fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
	for label, prefix in SIMCLR_EVAL_PREFIXES.items():
		values = get_metric_series(frame, prefix, "charts/evaluation_return")
		ax.plot(global_step, values, label=label, linewidth=2.0)

	ax.set_xlabel("Timesteps Trained")
	ax.set_ylabel("Evaluation Return")
	ax.legend(loc="best")
	ax.grid(True, alpha=0.25)

	fig.tight_layout()
	fig.savefig(PLOTS_DIR / "simclr_evaluation_comparison.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
	plot_dr()
	plot_framestack_comparison()
	plot_simclr_loss()
	plot_simclr_evaluation_comparison()
