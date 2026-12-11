#!/usr/bin/env python
"""Convert collected Isaac Sim retail-store `.npz` episodes into a LeRobot v3 dataset."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINT_NAMES = [
    "left_joint1_deg",
    "left_joint2_deg",
    "left_joint3_deg",
    "left_joint4_deg",
    "left_joint5_deg",
    "left_joint6_deg",
    "left_gripper_mm",
    "right_joint1_deg",
    "right_joint2_deg",
    "right_joint3_deg",
    "right_joint4_deg",
    "right_joint5_deg",
    "right_joint6_deg",
    "right_gripper_mm",
]


def main() -> None:
    p = argparse.ArgumentParser(description="Convert Isaac Sim retail-store .npz episodes to LeRobot v3.")
    p.add_argument("--in-dir", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--repo-id", type=str, default="local/piper_retail_sim")
    args = p.parse_args()

    ep_files = sorted(args.in_dir.glob("episode_*.npz"))
    if not ep_files:
        raise FileNotFoundError(f"No episode_*.npz files found in {args.in_dir}")

    sample = np.load(ep_files[0], allow_pickle=False)
    fps = int(sample["fps"])
    h, w, c = sample["cam_front"].shape[1:]
    print(f"Found {len(ep_files)} episodes | fps={fps} | image=({h}, {w}, {c})", flush=True)

    if args.out_root.exists():
        shutil.rmtree(args.out_root)

    features = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "action": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "observation.images.cam_front": {"dtype": "video", "shape": (h, w, c), "names": ["height", "width", "channel"]},
        "observation.images.cam_wrist_left": {"dtype": "video", "shape": (h, w, c), "names": ["height", "width", "channel"]},
        "observation.images.cam_wrist_right": {"dtype": "video", "shape": (h, w, c), "names": ["height", "width", "channel"]},
    }

    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=fps,
        root=args.out_root,
        robot_type="piper_bimanual",
        features=features,
        use_videos=True,
    )

    total_frames = 0
    for ep_path in ep_files:
        d = np.load(ep_path, allow_pickle=False)
        states = d["states"].astype(np.float32)
        actions = d["actions"].astype(np.float32)
        front = d["cam_front"]
        wl = d["cam_wrist_left"]
        wr = d["cam_wrist_right"]
        task = str(d["task"].item())
        n = len(states)
        for i in range(n):
            ds.add_frame(
                {
                    "observation.state": states[i],
                    "action": actions[i],
                    "observation.images.cam_front": front[i],
                    "observation.images.cam_wrist_left": wl[i],
                    "observation.images.cam_wrist_right": wr[i],
                    "task": task,
                }
            )
        ds.save_episode()
        total_frames += n
        print(f"Encoded {ep_path.name} ({n} frames, total={total_frames})", flush=True)

    ds.finalize()
    print(f"LeRobot v3 dataset finalized at {args.out_root} ({len(ep_files)} episodes, {total_frames} frames)", flush=True)


if __name__ == "__main__":
    main()
