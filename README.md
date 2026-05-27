
# Comparative Analysis of Temporal State Abstractions and Physical Domain Randomization in Deep Reinforcement Learning
### NYCU Undergraduate AI Capstone - Project #3 (Spring 2026)

## Summary
My engineering background is rooted in physical hardware and robotics, where software must ultimately conform to the constraints of the physical world. Prior work explored Bayesian System Identification for an inverted pendulum and SimCLR-based self-supervised learning on image frames. In this project I investigate the representational limits of self-supervised visual backbones and the effect of temporal state structuring and physical domain randomization on downstream reinforcement learning.

This repository contains two experimental tracks:
- A discrete, vision-based track using Atari Breakout (PPO / frame-stacking / SimCLR experiments).
- A continuous, MuJoCo-based Single Pendulum track using Soft Actor-Critic (SAC) with domain randomization.

## Research Motivation
Self-supervised backbones promise to learn useful representations without dense labels, but for control they must preserve sparse, high-frequency features (e.g., a ball in Breakout). Spatial augmentations in SimCLR can remove such features, causing representation collapse and downstream policy failure. This project evaluates:

Primary research questions
1. How does the scale of temporal frame stacking (transitioning from partially observable to fully Markovian representations) affect convergence, stability, and sample efficiency of model-free RL in discrete visual environments?
2. Can model-free continuous control policies trained with structured physical parameter randomization generalize and remain stable under extreme out-of-distribution system dynamics?

## Repo layout (high level)
- `src/` — Project code for the MuJoCo Single Pendulum experiments and plotting utilities. Key files:
  - [src/train.py](src/train.py)
  - [src/environment.py](src/environment.py)
  - [src/plot_figures.py](src/plot_figures.py)
- `cleanrl/` — CleanRL fork with additional Atari experiments and SimCLR-related scripts. Key experiment file:
  - [cleanrl/cleanrl/ppo_atari_with_eval.py](cleanrl/cleanrl/ppo_atari_with_eval.py)
- `datasets/` — Collected datasets (e.g., Breakout frames) used for SimCLR pretraining.
- `models/`, `runs/`, `figures/`, `wandb/` — Outputs, logs, and saved checkpoints from experiments.

## Requirements
- Python 3.10 (use a virtualenv)
- PyTorch (CUDA recommended for training)
- MuJoCo and `mujoco` Python bindings for the pendulum environment (for MuJoCo experiments)
- `wandb` (optional, used for logging)

Install Python dependencies (example):

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Note: MuJoCo requires additional system setup (license, mujoco installation). See MuJoCo docs for details.

## Quickstart — Run experiments

1) Train/evaluate the MuJoCo Single Pendulum (SAC):

```bash
# from the repository root
python src/train.py
```

2) Run the Atari / CleanRL PPO experiments (SimCLR & framestack evaluations):

```bash
cd cleanrl
python cleanrl/ppo_atari_with_eval.py
```

These entry points will log runs to `runs/` and (optionally) to Weights & Biases.

## Author
查逸哲 Charles A. Sosmeña — National Yang Ming Chiao Tung University (NYCU).
