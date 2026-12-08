"""Zero-Shot 32-Stage Generalization Benchmark for Trained Mario Policies.

Evaluates a trained checkpoint across all 32 Super Mario Bros stages (World 1-1 to 8-4)
in both greedy (deterministic) and stochastic (sample) modes, grouped by biome.

Usage:
    .venv\\Scripts\\python scripts/benchmark_all_stages.py --ckpt checkpoints/connectome_ppo_v4.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from src.baseline_model import BaselineMarioPolicy
from src.connectome_model import ConnectomeMarioPolicy
from src.environment import Mario2DEnv

STAGE_BIOMES: Dict[str, str] = {
    "1-1": "Overworld", "1-2": "Underground", "1-3": "Athletics", "1-4": "Castle",
    "2-1": "Overworld", "2-2": "Underwater",  "2-3": "Athletics", "2-4": "Castle",
    "3-1": "Overworld", "3-2": "Overworld",   "3-3": "Athletics", "3-4": "Castle",
    "4-1": "Overworld", "4-2": "Underground", "4-3": "Athletics", "4-4": "Castle",
    "5-1": "Overworld", "5-2": "Overworld",   "5-3": "Athletics", "5-4": "Castle",
    "6-1": "Overworld", "6-2": "Overworld",   "6-3": "Athletics", "6-4": "Castle",
    "7-1": "Overworld", "7-2": "Underwater",  "7-3": "Athletics", "7-4": "Castle",
    "8-1": "Overworld", "8-2": "Overworld",   "8-3": "Overworld", "8-4": "Castle",
}


def load_policy(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {}) or {}
    model_type = cfg.get("model_type", "baseline" if "baseline" in ckpt_path.name.lower() else "connectome")
    in_channels = int(cfg.get("frame_stack", ckpt.get("frame_stack", 4)))
    if "model_state_dict" in ckpt and "encoder.conv1.weight" in ckpt["model_state_dict"]:
        in_channels = int(ckpt["model_state_dict"]["encoder.conv1.weight"].shape[1])

    if model_type == "baseline":
        model = BaselineMarioPolicy(in_channels=in_channels, cnn_dim=512, hidden_dim=1024)
    else:
        processed_dir = REPO_ROOT / "data" / "processed"
        model = ConnectomeMarioPolicy(
            subgraph_npz_path=processed_dir / "subgraph_graph.npz",
            node_mapping_csv_path=processed_dir / "subgraph_node_mapping.csv",
            node_metadata_csv_path=processed_dir / "node_metadata.csv",
            in_channels=in_channels,
            cnn_dim=512,
        )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, model_type, in_channels, cfg


@torch.no_grad()
def run_episode(
    model: torch.nn.Module,
    stage: str,
    device: torch.device,
    frame_stack: int,
    frame_skip: int,
    auto_unlatch: bool,
    mode: str,
    seed: int,
    max_frames: int = 4000,
    stall_frames: int = 400,
) -> Dict[str, Any]:
    env = Mario2DEnv(
        rom_id=f"SuperMarioBros-{stage}-v0",
        frame_stack=frame_stack,
        frame_skip=frame_skip,
        noop_max=0 if mode == "greedy" else 30,
        auto_unlatch=auto_unlatch,
        max_episode_frames=max_frames,
        stall_frames=stall_frames,
    )
    obs, info = env.reset(seed=seed)
    h = None
    total_r = 0.0
    max_x = int(info.get("x_pos", 40))
    steps = 0
    flag_get = False
    terminated = False
    truncated = False

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 17)

    while True:
        obs_t = obs.unsqueeze(0).float().to(device)
        logits, _, h = model(obs_t, h)
        if mode == "greedy":
            action = int(torch.argmax(logits, dim=-1).item())
        else:
            probs = F.softmax(logits, dim=-1)
            action = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

        obs, r, terminated, truncated, info = env.step(action)
        total_r += float(r)
        steps += 1
        x = int(info.get("x_pos", 0))
        if x > max_x:
            max_x = x
        if info.get("flag_get", False):
            flag_get = True
        if terminated or truncated:
            break

    env.close()
    return {
        "max_x": max_x,
        "return": round(total_r, 1),
        "steps": steps,
        "flag_get": flag_get,
        "terminated": terminated,
        "truncated": truncated,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark trained Mario policy across all 32 stages")
    parser.add_argument("--ckpt", type=str, default="checkpoints/connectome_ppo_v4.pt")
    parser.add_argument("--sample-episodes", type=int, default=3, help="Sample episodes per stage (default: 3)")
    parser.add_argument("--out", type=str, default="logs/benchmark_v4_all_32_stages.json")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    ckpt_path = REPO_ROOT / args.ckpt
    model, model_type, frame_stack, cfg = load_policy(ckpt_path, device)
    auto_unlatch = bool(cfg.get("auto_unlatch", False))
    frame_skip = int(cfg.get("frame_skip", 4))

    print(f"Benchmarking {ckpt_path.name} ({model_type}) on {device} | auto_unlatch={auto_unlatch} | skip={frame_skip}")
    print(f"{'Stage':<6} {'Biome':<12} | {'Greedy X':>8} {'GreedyR':>8} {'G-Win':>5} | {'Samp MeanX':>10} {'Samp PeakX':>10} {'S-Wins':>6} | {'Time':>5}")
    print("-" * 88)

    stages = [f"{w}-{s}" for w in range(1, 9) for s in range(1, 5)]
    results: List[Dict[str, Any]] = []
    t_all = time.time()

    for stage in stages:
        t0 = time.time()
        biome = STAGE_BIOMES[stage]
        g_res = run_episode(model, stage, device, frame_stack, frame_skip, auto_unlatch, "greedy", seed=1000)

        s_runs = [
            run_episode(model, stage, device, frame_stack, frame_skip, auto_unlatch, "sample", seed=1000 + i)
            for i in range(args.sample_episodes)
        ]
        s_mean_x = float(np.mean([r["max_x"] for r in s_runs]))
        s_peak_x = int(max(r["max_x"] for r in s_runs))
        s_wins = sum(1 for r in s_runs if r["flag_get"])
        dt = time.time() - t0

        rec = {
            "stage": stage,
            "biome": biome,
            "greedy": g_res,
            "sample_mean_x": round(s_mean_x, 1),
            "sample_peak_x": s_peak_x,
            "sample_wins": s_wins,
            "sample_episodes": args.sample_episodes,
            "sample_runs": s_runs,
        }
        results.append(rec)

        g_win_str = "WIN" if g_res["flag_get"] else "-"
        print(
            f"{stage:<6} {biome:<12} | {g_res['max_x']:>8d} {g_res['return']:>8.1f} {g_win_str:>5} | "
            f"{s_mean_x:>10.1f} {s_peak_x:>10d} {s_wins:>2d}/{args.sample_episodes:<3d} | {dt:>4.1f}s",
            flush=True,
        )

    # Biome summary
    print("\n=== SUMMARY BY BIOME ===")
    biomes = ["Overworld", "Underground", "Athletics", "Underwater", "Castle"]
    biome_summary = {}
    for b in biomes:
        b_recs = [r for r in results if r["biome"] == b]
        g_wins = sum(1 for r in b_recs if r["greedy"]["flag_get"])
        g_avg_x = float(np.mean([r["greedy"]["max_x"] for r in b_recs]))
        s_avg_x = float(np.mean([r["sample_mean_x"] for r in b_recs]))
        s_any_wins = sum(1 for r in b_recs if r["sample_wins"] > 0)
        biome_summary[b] = {
            "stages": len(b_recs),
            "greedy_wins": g_wins,
            "greedy_avg_x": round(g_avg_x, 1),
            "sample_avg_x": round(s_avg_x, 1),
            "sample_stages_cleared": s_any_wins,
        }
        print(
            f"{b:<12} ({len(b_recs):2d} stages) | Greedy Wins: {g_wins:2d}/{len(b_recs):2d} | "
            f"Greedy Avg X: {g_avg_x:6.1f} | Sample Avg X: {s_avg_x:6.1f} | Sample Cleared Stages: {s_any_wins:2d}/{len(b_recs):2d}"
        )

    total_g_wins = sum(1 for r in results if r["greedy"]["flag_get"])
    total_s_cleared = sum(1 for r in results if r["sample_wins"] > 0)
    overall_g_x = float(np.mean([r["greedy"]["max_x"] for r in results]))
    overall_s_x = float(np.mean([r["sample_mean_x"] for r in results]))
    print("-" * 88)
    print(
        f"OVERALL (32 stages) | Greedy Cleared: {total_g_wins}/32 | Sample Cleared: {total_s_cleared}/32 | "
        f"Greedy Avg X: {overall_g_x:.1f} | Sample Avg X: {overall_s_x:.1f} | Total time: {time.time()-t_all:.1f}s"
    )

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(args.ckpt),
                "model_type": model_type,
                "auto_unlatch": auto_unlatch,
                "overall": {
                    "total_stages": 32,
                    "greedy_cleared": total_g_wins,
                    "sample_cleared_stages": total_s_cleared,
                    "greedy_avg_x": round(overall_g_x, 1),
                    "sample_avg_x": round(overall_s_x, 1),
                },
                "biome_summary": biome_summary,
                "stages": results,
            },
            f,
            indent=2,
        )
    print(f"Saved full 32-stage benchmark to: {args.out}")


if __name__ == "__main__":
    main()
