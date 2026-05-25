import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
from tqdm import tqdm


ENV_NAME = "BreakoutNoFrameskip-v4"


def choose_action_from_ram(ram):
    # Breakout RAM addresses (heuristics from Atari docs/community mappings).
    ball_x = int(ram[49])
    paddle_x = int(ram[72])

    # BreakoutNoFrameskip-v4 action mapping:
    # 0: NOOP, 1: FIRE, 2: RIGHT, 3: LEFT
    if ball_x > paddle_x + 2:
        action = 2
    elif ball_x < paddle_x - 2:
        action = 3
    else:
        action = 1

    return action, ball_x, paddle_x


def collect_worker(worker_id, num_frames, output_dir, seed):
    env = gym.make(ENV_NAME, obs_type="rgb")
    obs, _ = env.reset(seed=seed)

    frames = []
    action_counts = np.zeros(4, dtype=np.int64)
    ball_paddle_coverage = np.zeros((256, 256), dtype=np.uint8)

    for _ in range(num_frames):
        ram = env.unwrapped.ale.getRAM()
        action, ball_x, paddle_x = choose_action_from_ram(ram)
        action_counts[action] += 1
        ball_paddle_coverage[ball_x, paddle_x] = 1

        next_obs, _, terminated, truncated, _ = env.step(action)
        frames.append(obs.astype(np.uint8))
        obs = next_obs

        if terminated or truncated:
            obs, _ = env.reset()

    env.close()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_path = output_dir / f"breakout_rgb_dataset_worker{worker_id}.npy"
    np.save(shard_path, np.asarray(frames, dtype=np.uint8))

    return {
        "worker_id": worker_id,
        "num_frames": int(num_frames),
        "shard_path": str(shard_path),
        "action_counts": action_counts.tolist(),
        "coverage": ball_paddle_coverage,
    }


def analyze_dataset_quality(dataset, action_counts, coverage):
    num_frames = int(dataset.shape[0])

    # Compute uniqueness over a sample to avoid excessive memory/time on huge sets.
    sample_size = min(num_frames, 50_000)
    print(f"Analyzing dataset quality on {sample_size} sampled frame(s)...")
    sample_idx = np.linspace(0, num_frames - 1, sample_size, dtype=np.int64)
    sampled_chunks = []
    gather_chunk = 2000
    for start in tqdm(range(0, sample_size, gather_chunk), desc="Analyze: sampling", leave=False):
        end = min(start + gather_chunk, sample_size)
        sampled_chunks.append(dataset[sample_idx[start:end]])
    sampled = np.concatenate(sampled_chunks, axis=0)
    sampled_flat = sampled.reshape(sample_size, -1)
    unique_hashes = set()
    unique_chunk = 1000
    for start in tqdm(range(0, sample_size, unique_chunk), desc="Analyze: unique", leave=False):
        end = min(start + unique_chunk, sample_size)
        chunk_hashes = np.fromiter(
            (hash(sampled_flat[i].tobytes()) for i in range(start, end)),
            dtype=np.int64,
            count=end - start,
        )
        unique_hashes.update(chunk_hashes.tolist())
    unique_sampled = len(unique_hashes)
    unique_frame_ratio = float(unique_sampled / sample_size)

    # Pixel entropy over grayscale intensities as a compact diversity proxy.
    hist = np.zeros(256, dtype=np.float64)
    entropy_chunk = 1000
    for start in tqdm(range(0, sample_size, entropy_chunk), desc="Analyze: entropy", leave=False):
        end = min(start + entropy_chunk, sample_size)
        gray_chunk = (
            0.299 * sampled[start:end, ..., 0].astype(np.float32)
            + 0.587 * sampled[start:end, ..., 1].astype(np.float32)
            + 0.114 * sampled[start:end, ..., 2].astype(np.float32)
        ).astype(np.uint8)
        hist += np.bincount(gray_chunk.ravel(), minlength=256).astype(np.float64)
    probs = hist / np.maximum(hist.sum(), 1.0)
    probs = probs[probs > 0]
    entropy_bits = float(-(probs * np.log2(probs)).sum())

    # Temporal change: higher means more dynamic transitions.
    if sample_size > 1:
        diff_sum = 0.0
        diff_count = 0
        diff_chunk = 1000
        for start in tqdm(range(0, sample_size - 1, diff_chunk), desc="Analyze: frame diff", leave=False):
            end = min(start + diff_chunk, sample_size - 1)
            frame_diffs = np.abs(
                sampled[start + 1 : end + 1].astype(np.int16) - sampled[start:end].astype(np.int16)
            )
            diff_sum += float(frame_diffs.sum())
            diff_count += int(frame_diffs.size)
        mean_abs_diff = float(diff_sum / max(diff_count, 1))
    else:
        mean_abs_diff = 0.0

    coverage_count = int(coverage.sum())
    coverage_ratio = float(coverage_count / coverage.size)
    total_actions = int(np.sum(action_counts))
    action_dist = (action_counts / max(total_actions, 1)).tolist()

    return {
        "num_frames": num_frames,
        "frame_shape": list(dataset.shape[1:]),
        "dtype": str(dataset.dtype),
        "sample_size_for_uniqueness": sample_size,
        "unique_frame_ratio": unique_frame_ratio,
        "grayscale_entropy_bits": entropy_bits,
        "mean_abs_pixel_diff_between_consecutive_frames": mean_abs_diff,
        "ball_paddle_state_coverage_count": coverage_count,
        "ball_paddle_state_coverage_ratio": coverage_ratio,
        "action_counts": action_counts.tolist(),
        "action_distribution": action_dist,
    }


def main():
    parser = argparse.ArgumentParser(description="Collect Breakout RGB data for SSL pretraining")
    parser.add_argument("--num-frames", type=int, default=50000, help="Total frames to collect")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of CPU worker processes (use -1 for all available cores)",
    )
    parser.add_argument("--seed", type=int, default=1, help="Base random seed")
    parser.add_argument("--output-dir", type=str, default="datasets", help="Output directory")
    args = parser.parse_args()

    if args.num_workers == -1:
        num_workers = mp.cpu_count()
    else:
        num_workers = max(1, args.num_workers)

    output_dir = Path(args.output_dir)
    shards_dir = output_dir / "shards"
    output_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    frames_per_worker = [args.num_frames // num_workers] * num_workers
    for i in range(args.num_frames % num_workers):
        frames_per_worker[i] += 1

    print(
        f"Collecting {args.num_frames} frames from {ENV_NAME} using {num_workers} worker(s)."
    )

    worker_results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = []
        for worker_id, worker_frames in enumerate(frames_per_worker):
            if worker_frames == 0:
                continue
            futures.append(
                executor.submit(
                    collect_worker,
                    worker_id,
                    worker_frames,
                    str(shards_dir),
                    args.seed + worker_id,
                )
            )

        for future in tqdm(futures, desc="Workers", total=len(futures)):
            worker_results.append(future.result())

    shard_arrays = []
    action_counts = np.zeros(4, dtype=np.int64)
    coverage = np.zeros((256, 256), dtype=np.uint8)

    for result in sorted(worker_results, key=lambda x: x["worker_id"]):
        shard_arrays.append(np.load(result["shard_path"]))
        action_counts += np.asarray(result["action_counts"], dtype=np.int64)
        coverage = np.maximum(coverage, result["coverage"])

    dataset = np.concatenate(shard_arrays, axis=0)
    save_path = output_dir / "breakout_rgb_dataset.npy"
    np.save(save_path, dataset)

    metrics = analyze_dataset_quality(dataset, action_counts, coverage)
    metrics_path = output_dir / "breakout_rgb_dataset_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved dataset: {save_path} | shape={dataset.shape}")
    print(f"Saved quality report: {metrics_path}")
    print("Key quality metrics:")
    print(f"  unique_frame_ratio(sampled)(higher is better): {metrics['unique_frame_ratio']:.4f}")
    print(f"  grayscale_entropy_bits(higher is better): {metrics['grayscale_entropy_bits']:.4f}")
    print(
        "  mean_abs_pixel_diff_between_consecutive_frames (higher is better): "
        f"{metrics['mean_abs_pixel_diff_between_consecutive_frames']:.4f}"
    )
    print(
        "  ball_paddle_state_coverage_ratio (higher is better): "
        f"{metrics['ball_paddle_state_coverage_ratio']:.6f}"
    )


if __name__ == "__main__":
    main()
