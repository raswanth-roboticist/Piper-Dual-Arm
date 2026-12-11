#!/usr/bin/env python
"""Generate verified MuJoCo AgileX PiPER pick-and-place demonstrations in LeRobot v3 format.

Uses MuJoCo analytical Jacobian IK (`mujoco.mj_jacSite`) on the official bimanual AgileX PiPER
model (`bimanual_piper.xml`) to collect randomized top-down pick-and-place episodes:
  "put the block in the cardboard box"

Every episode is physically simulated and verified (block lifted and landed inside the cardboard
box) before being saved to the LeRobot v3 dataset.

Example (test 2 episodes locally without writing a dataset):
  python generate_mujoco_piper_dataset.py --dry-run-episodes 2 --save-preview preview_ik.jpg

Example (generate 40 verified episodes on GPU server):
  MUJOCO_GL=osmesa python generate_mujoco_piper_dataset.py \
      --num-episodes 40 \
      --output-dir /workspace/datasets/piper_mujoco_pick_place \
      --repo-id local/piper_mujoco_pick_place \
      --overwrite
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import cv2
import mujoco
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

JOINT_NAMES = [
    "left_joint_1",
    "left_joint_2",
    "left_joint_3",
    "left_joint_4",
    "left_joint_5",
    "left_joint_6",
    "left_gripper",
    "right_joint_1",
    "right_joint_2",
    "right_joint_3",
    "right_joint_4",
    "right_joint_5",
    "right_joint_6",
    "right_gripper",
]

# Right arm stays neatly parked out of the way
PARKED_RIGHT_DEG_MM = np.array([-10.0, 10.0, -15.0, 20.0, 0.0, 0.0, 0.0], dtype=np.float32)

# Clean neutral seed for left arm top-down IK (radians)
LEFT_IK_SEED_RAD = np.array([0.0, 1.55, -1.10, 0.0, 1.05, 0.0], dtype=np.float64)

BOX_CENTER_XY = (-0.05, 0.28)
TABLE_Z = 0.0
BLOCK_HALF_SIZE = 0.022
BLOCK_REST_Z = TABLE_Z + BLOCK_HALF_SIZE  # 0.022


def sim_arm_to_act_deg_mm(arm_rad: np.ndarray, finger_m: float) -> np.ndarray:
    deg = np.rad2deg(arm_rad[:6]).astype(np.float32)
    grip_mm = np.float32(np.clip(abs(finger_m) / 0.035, 0.0, 1.0) * 100.0)
    return np.concatenate([deg, np.array([grip_mm], dtype=np.float32)])


def act_deg_mm_to_sim_arm(act_7: np.ndarray) -> tuple[np.ndarray, float, float]:
    arm_rad = np.deg2rad(act_7[:6]).astype(np.float32)
    j7 = float(np.clip(act_7[6] / 100.0, 0.0, 1.0)) * 0.035
    return arm_rad, j7, -j7


def solve_ik_topdown(
    model: mujoco.MjModel,
    ik_data: mujoco.MjData,
    site_id: int,
    left_qpos_adrs: list[int],
    left_dof_adrs: list[int],
    q_low: np.ndarray,
    q_high: np.ndarray,
    target_pos: np.ndarray,
    q_init: np.ndarray,
    max_iters: int = 120,
) -> tuple[np.ndarray, float]:
    """Damped least-squares Jacobian IK keeping `left_tcp` +Z pointing straight down (-Z)."""
    q = np.clip(q_init.astype(np.float64).copy(), q_low, q_high)
    z_des = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    damping = 0.04

    pos_err = 1.0
    for _ in range(max_iters):
        for k, adr in enumerate(left_qpos_adrs):
            ik_data.qpos[adr] = q[k]
        mujoco.mj_fwdPosition(model, ik_data)

        cur_pos = ik_data.site_xpos[site_id]
        cur_R = ik_data.site_xmat[site_id].reshape(3, 3)
        cur_z = cur_R[:, 2]

        dp = target_pos - cur_pos
        pos_err = float(np.linalg.norm(dp))
        # Tilt error only (aligns cur_z -> [0, 0, -1], leaving yaw free around Z)
        tilt_err = np.cross(cur_z, z_des)
        # Keep wrist roll (joint4) and jaw twist (joint6) tidy
        yaw_align = -0.35 * q[3]

        if pos_err < 1.0e-3 and float(np.linalg.norm(tilt_err)) < 0.015:
            break

        mujoco.mj_jacSite(model, ik_data, jacp, jacr, site_id)
        Jp = jacp[:, left_dof_adrs]
        Jr = jacr[:, left_dof_adrs]
        # Stack 3D position + 2D horizontal tilt (position prioritized so joint5 limits never block reach)
        J = np.vstack([Jp, 0.16 * Jr[:2, :]])
        err = np.concatenate([dp, 0.16 * tilt_err[:2]])

        JJt = J @ J.T + (damping**2) * np.eye(5)
        dq = J.T @ np.linalg.solve(JJt, err)
        # Mild nullspace centering on joint4 & joint6 to avoid twisting
        dq[3] += 0.05 * yaw_align
        dq[5] -= 0.05 * q[5]
        q = np.clip(q + 0.65 * dq, q_low, q_high)

    return q, pos_err


def _interp_segment(q0: np.ndarray, q1: np.ndarray, grip0: float, grip1: float, n_steps: int) -> list[tuple[np.ndarray, float]]:
    out = []
    for i in range(1, n_steps + 1):
        alpha = 0.5 * (1.0 - np.cos(np.pi * i / n_steps))  # smooth cosine ease-in/out
        q = (1.0 - alpha) * q0 + alpha * q1
        g = (1.0 - alpha) * grip0 + alpha * grip1
        out.append((q, float(g)))
    return out


def rollout_ik_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ik_data: mujoco.MjData,
    renderer: mujoco.Renderer | None,
    rng: np.random.Generator,
    control_hz: int,
    task: str,
    save_preview_path: Path | None = None,
) -> tuple[bool, list[dict], dict]:
    """Run one randomized pick-and-place episode; return (success, frames, info)."""
    left_q = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left_joint{i}")]) for i in range(1, 9)]
    right_q = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"right_joint{i}")]) for i in range(1, 9)]
    left_dofs = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left_joint{i}")]) for i in range(1, 7)]
    left_a = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"left_act_joint{i}")) for i in range(1, 9)]
    right_a = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"right_act_joint{i}")) for i in range(1, 9)]
    site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_tcp"))
    block_jnt = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_block_free"))
    block_qadr = int(model.jnt_qposadr[block_jnt])
    block_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_block"))

    q_low = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left_joint{i}")][0] for i in range(1, 7)])
    q_high = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left_joint{i}")][1] for i in range(1, 7)])

    # Randomize yellow block on left side of workbench (well within left PiPER top-down reach)
    bx = float(rng.uniform(-0.34, -0.18))
    by = float(rng.uniform(0.24, 0.36))
    box_x, box_y = BOX_CENTER_XY

    # Solve IK waypoints in order so joint branch stays completely continuous
    hover_home = np.array([-0.26, 0.28, 0.105], dtype=np.float64)
    q_home, err_home = solve_ik_topdown(model, ik_data, site_id, left_q[:6], left_dofs, q_low, q_high, hover_home, LEFT_IK_SEED_RAD)
    q_above, err_above = solve_ik_topdown(model, ik_data, site_id, left_q[:6], left_dofs, q_low, q_high, np.array([bx, by, 0.105]), q_home)
    q_grasp, err_grasp = solve_ik_topdown(model, ik_data, site_id, left_q[:6], left_dofs, q_low, q_high, np.array([bx, by, BLOCK_REST_Z + 0.002]), q_above)
    q_lift, err_lift = solve_ik_topdown(model, ik_data, site_id, left_q[:6], left_dofs, q_low, q_high, np.array([bx, by, 0.115]), q_grasp)
    q_over_box, err_over = solve_ik_topdown(model, ik_data, site_id, left_q[:6], left_dofs, q_low, q_high, np.array([box_x, box_y, 0.115]), q_lift)
    q_drop, err_drop = solve_ik_topdown(model, ik_data, site_id, left_q[:6], left_dofs, q_low, q_high, np.array([box_x, box_y, 0.08]), q_over_box)

    max_ik_err = max(err_grasp, err_drop)
    if err_grasp > 0.008 or err_drop > 0.025:
        return False, [], {"reason": f"ik_err_grasp={err_grasp:.4f}_drop={err_drop:.4f}", "bx": bx, "by": by}

    # Build smooth 20 Hz joint+gripper trajectory (gripper in mm: 100=open 70mm, 0=closed)
    traj: list[tuple[np.ndarray, float]] = []
    traj.extend([(q_home, 100.0)] * 4)
    traj.extend(_interp_segment(q_home, q_above, 100.0, 100.0, 18))
    traj.extend(_interp_segment(q_above, q_grasp, 100.0, 100.0, 18))
    traj.extend([(q_grasp, 100.0)] * 4)
    traj.extend(_interp_segment(q_grasp, q_grasp, 100.0, 0.0, 10))
    traj.extend([(q_grasp, 0.0)] * 4)
    traj.extend(_interp_segment(q_grasp, q_lift, 0.0, 0.0, 18))
    traj.extend(_interp_segment(q_lift, q_over_box, 0.0, 0.0, 24))
    traj.extend(_interp_segment(q_over_box, q_drop, 0.0, 0.0, 12))
    traj.extend(_interp_segment(q_drop, q_drop, 0.0, 100.0, 8))
    traj.extend([(q_drop, 100.0)] * 8)

    # Reset simulation state
    mujoco.mj_resetData(model, data)
    data.qpos[block_qadr : block_qadr + 3] = [bx, by, BLOCK_REST_Z]
    data.qpos[block_qadr + 3 : block_qadr + 7] = [1.0, 0.0, 0.0, 0.0]

    def _set_arm(q_adrs, a_ids, deg_mm: np.ndarray, teleport: bool = False) -> None:
        rad, j7, j8 = act_deg_mm_to_sim_arm(deg_mm)
        vals = list(rad) + [j7, j8]
        for idx, val in enumerate(vals):
            if teleport:
                data.qpos[q_adrs[idx]] = val
            data.ctrl[a_ids[idx]] = val

    init_left_deg_mm = np.concatenate([np.rad2deg(q_home).astype(np.float32), np.array([100.0], dtype=np.float32)])
    _set_arm(left_q, left_a, init_left_deg_mm, teleport=True)
    _set_arm(right_q, right_a, PARKED_RIGHT_DEG_MM, teleport=True)
    mujoco.mj_forward(model, data)

    substeps = max(1, int(round((1.0 / control_hz) / model.opt.timestep)))
    frames: list[dict] = []
    max_block_z = BLOCK_REST_Z

    for step_i, (q_cmd_rad, grip_mm) in enumerate(traj):
        left_state = sim_arm_to_act_deg_mm(np.array([data.qpos[left_q[i]] for i in range(6)]), float(data.qpos[left_q[6]]))
        right_state = sim_arm_to_act_deg_mm(np.array([data.qpos[right_q[i]] for i in range(6)]), float(data.qpos[right_q[6]]))
        state_14 = np.concatenate([left_state, right_state]).astype(np.float32)

        left_cmd = np.concatenate([np.rad2deg(q_cmd_rad).astype(np.float32), np.array([grip_mm], dtype=np.float32)])
        action_14 = np.concatenate([left_cmd, PARKED_RIGHT_DEG_MM]).astype(np.float32)

        frame_dict: dict = {
            "observation.state": state_14,
            "action": action_14,
            "task": task,
        }
        if renderer is not None:
            renderer.update_scene(data, camera="cam_front")
            img_front = renderer.render().copy()
            renderer.update_scene(data, camera="left_cam_wrist")
            img_left = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam_wrist")
            img_right = renderer.render().copy()
            frame_dict["observation.images.cam_front"] = img_front
            frame_dict["observation.images.cam_wrist_left"] = img_left
            frame_dict["observation.images.cam_wrist_right"] = img_right

            # Save grasp-moment preview if requested
            if save_preview_path is not None and step_i == 38:
                mosaic = np.concatenate([img_front, img_left, img_right], axis=1)
                cv2.imwrite(str(save_preview_path), cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR))

        frames.append(frame_dict)

        _set_arm(left_q, left_a, left_cmd, teleport=False)
        _set_arm(right_q, right_a, PARKED_RIGHT_DEG_MM, teleport=False)
        for _ in range(substeps):
            mujoco.mj_step(model, data)
            bz = float(data.xpos[block_bid][2])
            if bz > max_block_z:
                max_block_z = bz

    final_pos = data.xpos[block_bid].copy()
    in_box = (
        abs(float(final_pos[0]) - box_x) < 0.075
        and abs(float(final_pos[1]) - box_y) < 0.065
        and float(final_pos[2]) < 0.06
        and max_block_z > 0.075
    )
    info = {
        "start_xy": (round(bx, 3), round(by, 3)),
        "max_z": round(max_block_z, 3),
        "final_xyz": [round(float(x), 3) for x in final_pos],
        "ik_err_mm": round(max_ik_err * 1000.0, 2),
        "frames": len(frames),
    }
    return in_box, frames, info


def main() -> None:
    local_xml = Path(__file__).resolve().parent / "piper_description" / "urdf" / "bimanual_piper.xml"
    default_xml = local_xml if local_xml.exists() else Path("/workspace/bimanual_piper.xml")

    parser = argparse.ArgumentParser(description="Generate MuJoCo AgileX PiPER pick-and-place LeRobot v3 dataset.")
    parser.add_argument("--xml-path", type=Path, default=default_xml)
    parser.add_argument("--num-episodes", type=int, default=40)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", type=str, default="put the block in the cardboard box")
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/datasets/piper_mujoco_pick_place"))
    parser.add_argument("--repo-id", type=str, default="local/piper_mujoco_pick_place")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run-episodes", type=int, default=0, help="Run N test episodes without writing LeRobotDataset.")
    parser.add_argument("--save-preview", type=Path, default=None, help="Save 3-camera grasp snapshot JPG on episode 0.")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml_path))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)
    rng = np.random.default_rng(args.seed)

    if args.dry_run_episodes > 0:
        successes = 0
        for ep in range(args.dry_run_episodes):
            preview = args.save_preview if ep == 0 else None
            ok, _frames, info = rollout_ik_episode(model, data, ik_data, renderer, rng, args.fps, args.task, preview)
            successes += int(ok)
            logger.info("Dry-run ep %d: success=%s | %s", ep, ok, info)
        renderer.close()
        logger.info("Dry-run finished: %d / %d succeeded", successes, args.dry_run_episodes)
        return

    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if args.output_dir.exists():
        if args.overwrite:
            shutil.rmtree(args.output_dir)
        else:
            raise FileExistsError(f"Output dir exists: {args.output_dir} (use --overwrite)")

    features = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "action": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "observation.images.cam_front": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]},
        "observation.images.cam_wrist_left": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]},
        "observation.images.cam_wrist_right": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]},
    }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=features,
        root=args.output_dir,
        robot_type="piper_bimanual",
        use_videos=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
        streaming_encoding=True,
        encoder_threads=4,
    )

    t0 = time.perf_counter()
    saved = 0
    attempts = 0
    while saved < args.num_episodes and attempts < args.num_episodes * 3:
        attempts += 1
        preview = args.save_preview if saved == 0 else None
        ok, frames, info = rollout_ik_episode(model, data, ik_data, renderer, rng, args.fps, args.task, preview)
        if not ok:
            logger.warning("Attempt %d failed physical verification (%s); retrying...", attempts, info)
            continue
        for fr in frames:
            dataset.add_frame(fr)
        dataset.save_episode()
        saved += 1
        logger.info(
            "Saved episode %02d / %02d (attempt %d, %.1fs elapsed) | %s",
            saved,
            args.num_episodes,
            attempts,
            time.perf_counter() - t0,
            info,
        )

    renderer.close()
    dataset.finalize()
    logger.info("Finalized %d verified episodes at %s in %.1fs!", saved, args.output_dir, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
