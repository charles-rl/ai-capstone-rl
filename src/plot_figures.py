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
METRIC_LABELS = {
	"rollout/ep_rew_mean": "Episode Reward Mean",
	"train/critic_loss": "Critic Loss",
	"train/actor_loss": "Actor Loss",
}


def load_metric_frame(csv_name: str) -> tuple[pd.Series, pd.DataFrame]:
	frame = pd.read_csv(PLOTS_DIR / csv_name)
	timesteps = np.linspace(0, TOTAL_TIMESTEPS, num=len(frame))
	return pd.Series(timesteps, name="timesteps"), frame


def plot_metric(ax: plt.Axes, csv_name: str, metric_key: str) -> None:
	timesteps, frame = load_metric_frame(csv_name)

	robust_mean = frame[f"Robust_Agent - {metric_key}"].astype(float)
	baseline_mean = frame[f"Baseline_Agent - {metric_key}"].astype(float)

	ax.plot(timesteps, robust_mean, label="Robust Agent", linewidth=2.0)
	ax.plot(timesteps, baseline_mean, label="Baseline Agent", linewidth=2.0)
	ax.set_ylabel(METRIC_LABELS[metric_key])
	ax.grid(True, alpha=0.25)


def main() -> None:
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


if __name__ == "__main__":
	main()
