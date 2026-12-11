#!/usr/bin/env python
"""Closed-loop MuJoCo rollout for bimanual AgileX PiPER driven by GR00T N1.7.

Loads the official AgileX PiPER URDF + STL meshes twice (`left_` and `right_`) into a
MuJoCo 4.x physics scene with 3 cameras (`cam_front`, `cam_wrist_left`, `cam_wrist_right`),
connects to the live GR00T N1.7 HTTP policy server (`groot_policy_server.py`), and records
an H.264 MP4 rollout video.

Example:
  MUJOCO_GL=osmesa python mujoco_piper_rollout.py \
      --urdf-path /workspace/piper_ros/src/piper_description/urdf/piper_isaac.urdf \
      --policy-url http://127.0.0.1:8000 \
      --steps 200 \
      --output-video /workspace/outputs/mujoco_piper_groot_rollout.mp4
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

# Default to software OSMesa rendering only on headless Linux (not Windows/macOS)
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import cv2
import mujoco
import numpy as np

# Initial joint pose from episode_000006.mcap (act_deg_mm: 6 arm deg + 1 gripper mm per arm)
EP006_INIT_LEFT_DEG_MM = np.array([-3.359, 0.0, 0.0, 34.547, -1.011, 7.979, 0.1], dtype=np.float32)
EP006_INIT_RIGHT_DEG_MM = np.array([-3.057, 0.0, 0.0, 34.238, -4.702, -24.317, 0.0], dtype=np.float32)


def encode_rgb_to_b64_jpeg(rgb: np.ndarray, quality: int = 90) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode MuJoCo camera frame.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def sim_arm_to_act_deg_mm(
    arm_rad: np.ndarray,
    finger_m: float,
    gripper_max_mm: float = 100.0,
    gripper_max_finger_m: float = 0.035,
) -> np.ndarray:
    deg = np.rad2deg(arm_rad[:6]).astype(np.float32)
    grip_ratio = np.clip(abs(finger_m) / max(gripper_max_finger_m, 1e-6), 0.0, 1.0)
    grip_mm = np.float32(grip_ratio * gripper_max_mm)
    return np.concatenate([deg, np.array([grip_mm], dtype=np.float32)])


def act_deg_mm_to_sim_arm(
    act_7: np.ndarray,
    gripper_max_mm: float = 100.0,
    gripper_max_finger_m: float = 0.035,
    joint8_sign: float = -1.0,
) -> tuple[np.ndarray, float, float]:
    arm_rad = np.deg2rad(act_7[:6]).astype(np.float32)
    grip_ratio = float(np.clip(act_7[6] / max(gripper_max_mm, 1e-6), 0.0, 1.0))
    j7 = grip_ratio * gripper_max_finger_m
    j8 = joint8_sign * j7
    return arm_rad, j7, j8


def _camera_xyaxes_lookat(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> list[float]:
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    cam_up = cam_up / np.linalg.norm(cam_up)
    return [float(x) for x in np.concatenate([right, cam_up])]


def build_bimanual_piper_model(urdf_path: Path) -> mujoco.MjModel:
    """Assemble a bimanual AgileX PiPER MuJoCo scene from the official URDF + STL meshes."""
    world = mujoco.MjSpec()
    world.modelname = "bimanual_agilex_piper"
    world.option.timestep = 0.002
    world.option.gravity = [0.0, 0.0, -9.81]
    world.visual.global_.offwidth = 640
    world.visual.global_.offheight = 480
    world.visual.headlight.ambient = [0.45, 0.45, 0.45]
    world.visual.headlight.diffuse = [0.6, 0.6, 0.6]

    # Floor & studio lighting
    world.worldbody.add_light(pos=[0.0, 0.5, 1.8], dir=[0.0, -0.2, -1.0], diffuse=[0.85, 0.85, 0.85])
    world.worldbody.add_light(pos=[-0.8, -0.5, 1.4], dir=[0.4, 0.3, -1.0], diffuse=[0.45, 0.45, 0.5])
    world.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3.0, 3.0, 0.1],
        rgba=[0.90, 0.91, 0.93, 1.0],
    )

    # Workbench & shelf props in front of the arms
    world.worldbody.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.45, 0.06],
        size=[0.55, 0.25, 0.06],
        rgba=[0.45, 0.53, 0.47, 1.0],
    )
    # Cardboard box (open-top walls) on the right side of the table
    box_cx, box_cy, box_z = 0.16, 0.42, 0.12
    box_rgba = [0.76, 0.60, 0.42, 1.0]
    world.worldbody.add_geom(name="box_bottom", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[box_cx, box_cy, box_z + 0.005], size=[0.09, 0.08, 0.005], rgba=box_rgba)
    world.worldbody.add_geom(name="box_w1", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[box_cx, box_cy - 0.08, box_z + 0.04], size=[0.09, 0.005, 0.04], rgba=box_rgba)
    world.worldbody.add_geom(name="box_w2", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[box_cx, box_cy + 0.08, box_z + 0.04], size=[0.09, 0.005, 0.04], rgba=box_rgba)
    world.worldbody.add_geom(name="box_w3", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[box_cx - 0.09, box_cy, box_z + 0.04], size=[0.005, 0.08, 0.04], rgba=box_rgba)
    world.worldbody.add_geom(name="box_w4", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[box_cx + 0.09, box_cy, box_z + 0.04], size=[0.005, 0.08, 0.04], rgba=box_rgba)

    # Target block on the left side of the table (free body so arm can interact with it)
    block_body = world.worldbody.add_body(name="target_block", pos=[-0.18, 0.38, 0.15])
    block_body.add_freejoint(name="target_block_free")
    block_body.add_geom(
        name="target_block_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.025, 0.025, 0.025],
        rgba=[0.92, 0.72, 0.15, 1.0],
        mass=0.08,
    )

    # Mount overhead/front camera looking down at both PiPER arms & table
    front_eye = np.array([0.0, 0.92, 0.85])
    front_target = np.array([0.0, 0.22, 0.22])
    world.worldbody.add_camera(
        name="cam_front",
        pos=front_eye.tolist(),
        xyaxes=_camera_xyaxes_lookat(front_eye, front_target),
        fovy=58.0,
    )

    # Attach left & right PiPER arms from official URDF
    for prefix, x_pos in (("left_", -0.26), ("right_", 0.26)):
        arm_spec = mujoco.MjSpec.from_file(str(urdf_path))

        # Give PiPER meshes clean dark-charcoal/titanium contrast
        for geom in arm_spec.geoms:
            if geom.name and ("link7" in geom.name or "link8" in geom.name or "gripper" in geom.name):
                geom.rgba = [0.20, 0.22, 0.25, 1.0]
            else:
                geom.rgba = [0.30, 0.33, 0.38, 1.0]

        # Add wrist camera mounted on link6 looking forward along gripper
        link6 = next((b for b in arm_spec.bodies if b.name == "link6"), None)
        if link6 is not None:
            cam_name = "cam_wrist_left" if prefix == "left_" else "cam_wrist_right"
            # Strip prefix from camera name? attach() adds prefix to all elements, so we name it "cam_wrist"
            # -> becomes "left_cam_wrist" / "right_cam_wrist"
            link6.add_camera(
                name="cam_wrist",
                pos=[0.0, -0.055, 0.03],
                xyaxes=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                fovy=65.0,
            )

        # Add joint damping + position actuators for smooth PD tracking
        for j in arm_spec.joints:
            damp = 2.0 if j.name in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6") else 1.0
            try:
                j.damping = damp
            except TypeError:
                j.damping = [damp, 0.0, 0.0]
            act = arm_spec.add_actuator(name=f"act_{j.name}", target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            if j.name in ("joint7", "joint8"):
                act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                act.gainprm[0] = 80.0
                act.biasprm[1] = -80.0
                act.biasprm[2] = -8.0
                act.ctrlrange = [-0.04, 0.04]
            else:
                act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                act.gainprm[0] = 180.0
                act.biasprm[1] = -180.0
                act.biasprm[2] = -20.0
                act.ctrlrange = [-3.1416, 3.1416]

        mount = world.worldbody.add_frame(
            name=f"{prefix}mount",
            pos=[x_pos, 0.0, 0.0],
            quat=[0.70710678, 0.0, 0.0, 0.70710678],  # +90 deg Z so arms face +Y workbench
        )
        if hasattr(world, "attach"):
            world.attach(arm_spec, prefix=prefix, frame=mount)
        else:
            world.attach_body(arm_spec.worldbody, prefix, "", mount) if hasattr(world, "attach_body") else mount.attach_body(arm_spec.worldbody, prefix, "")

    return world.compile()


class RemoteGrootClient:
    def __init__(self, base_url: str, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def reset(self) -> None:
        req = urllib.request.Request(f"{self.base_url}/reset", data=b"{}", method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            resp.read()

    def act(self, state_14: np.ndarray, images_rgb: dict[str, np.ndarray], task: str) -> tuple[np.ndarray, float, bool]:
        payload = {
            "state": state_14.astype(float).tolist(),
            "task": task,
            "images": {k: encode_rgb_to_b64_jpeg(v) for k, v in images_rgb.items()},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}/act", data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        return (
            np.asarray(out["action"], dtype=np.float32),
            float(out.get("latency_ms", 0.0)),
            bool(out.get("replanned", False)),
        )


def _draw_hud(
    cam_front: np.ndarray,
    cam_left: np.ndarray,
    cam_right: np.ndarray,
    step: int,
    total_steps: int,
    cmd: np.ndarray,
    latency_ms: float,
) -> np.ndarray:
    """Create a 1920x480 labeled 3-camera mosaic frame (RGB uint8)."""
    panels = []
    for title, img in (
        ("cam_front (overhead)", cam_front),
        ("cam_wrist_left", cam_left),
        ("cam_wrist_right", cam_right),
    ):
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (0, 0), (640, 32), (20, 20, 25), -1)
        cv2.putText(bgr, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 245), 1, cv2.LINE_AA)
        panels.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    mosaic = np.concatenate(panels, axis=1)  # (480, 1920, 3)
    bgr_m = cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr_m, (0, 444), (1920, 480), (18, 20, 26), -1)
    hud_text = (
        f"MuJoCo AgileX PiPER + GR00T N1.7 | step {step:03d}/{total_steps} | "
        f"left_arm(deg)={np.round(cmd[:6], 1).tolist()} grip={cmd[6]:.1f}mm | "
        f"latency={latency_ms:.1f}ms"
    )
    cv2.putText(bgr_m, hud_text, (14, 468), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (110, 240, 160), 1, cv2.LINE_AA)
    return cv2.cvtColor(bgr_m, cv2.COLOR_BGR2RGB)


def main() -> None:
    local_xml = Path(__file__).resolve().parent / "piper_description" / "urdf" / "bimanual_piper.xml"
    local_urdf = Path(__file__).resolve().parent / "piper_description" / "urdf" / "piper_isaac.urdf"
    if local_xml.exists():
        default_model = local_xml
    elif local_urdf.exists():
        default_model = local_urdf
    else:
        default_model = Path("/workspace/piper_ros/src/piper_description/urdf/piper_isaac.urdf")

    parser = argparse.ArgumentParser(description="MuJoCo closed-loop AgileX PiPER rollout with GR00T N1.7.")
    parser.add_argument("--urdf-path", type=Path, default=default_model, help="Path to bimanual_piper.xml or piper_isaac.urdf.")
    parser.add_argument("--policy-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--task", type=str, default="put the block in the cardboard box")
    parser.add_argument("--steps", type=int, default=400, help="20 Hz rollout steps (400 = 20 seconds).")
    parser.add_argument("--control-hz", type=int, default=20)
    parser.add_argument("--max-joint-delta-deg", type=float, default=6.0)
    parser.add_argument("--viewer", action="store_true", help="Open live interactive 3D MuJoCo viewer window.")
    parser.add_argument("--output-video", type=Path, default=None, help="Optional MP4 path to record 3-camera rollout.")
    parser.add_argument("--save-preview", type=Path, default=None, help="Optional JPG preview path.")
    args = parser.parse_args()

    print(f"Loading bimanual AgileX PiPER MuJoCo model from {args.urdf_path}...")
    if args.urdf_path.suffix.lower() == ".xml":
        model = mujoco.MjModel.from_xml_path(str(args.urdf_path))
    else:
        model = build_bimanual_piper_model(args.urdf_path)
    data = mujoco.MjData(model)

    def _joint_qpos_adr(name: str) -> int:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint not found: {name}")
        return int(model.jnt_qposadr[jid])

    def _act_id(name: str) -> int:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid < 0:
            raise ValueError(f"Actuator not found: {name}")
        return int(aid)

    left_q = [_joint_qpos_adr(f"left_joint{i}") for i in range(1, 9)]
    right_q = [_joint_qpos_adr(f"right_joint{i}") for i in range(1, 9)]
    left_a = [_act_id(f"left_act_joint{i}") for i in range(1, 9)]
    right_a = [_act_id(f"right_act_joint{i}") for i in range(1, 9)]

    def _apply_arm(q_adrs, a_ids, target_7: np.ndarray, teleport: bool = False) -> None:
        rad, j7, j8 = act_deg_mm_to_sim_arm(target_7)
        vals = list(rad) + [j7, j8]
        for idx, val in enumerate(vals):
            if teleport:
                data.qpos[q_adrs[idx]] = val
            data.ctrl[a_ids[idx]] = val

    def _read_arm(q_adrs) -> np.ndarray:
        rad = np.array([data.qpos[q_adrs[i]] for i in range(6)], dtype=np.float32)
        j7 = float(data.qpos[q_adrs[6]])
        return sim_arm_to_act_deg_mm(rad, j7)

    # Initialize both arms to episode_000006 starting pose
    _apply_arm(left_q, left_a, EP006_INIT_LEFT_DEG_MM, teleport=True)
    _apply_arm(right_q, right_a, EP006_INIT_RIGHT_DEG_MM, teleport=True)
    mujoco.mj_forward(model, data)

    client = RemoteGrootClient(args.policy_url)
    print("Connected to GR00T policy server:", client.health())
    client.reset()

    renderer = mujoco.Renderer(model, height=480, width=640)
    substeps = max(1, int(round((1.0 / args.control_hz) / model.opt.timestep)))

    container = None
    stream = None
    if args.output_video is not None:
        import av

        args.output_video.parent.mkdir(parents=True, exist_ok=True)
        container = av.open(str(args.output_video), mode="w")
        stream = container.add_stream("libx264", rate=args.control_hz)
        stream.width = 1920
        stream.height = 480
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "fast"}

    viewer = None
    if args.viewer:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, data)
        viewer.cam.lookat[:] = [0.0, 0.22, 0.22]
        viewer.cam.distance = 1.25
        viewer.cam.azimuth = 90.0
        viewer.cam.elevation = -32.0
        print("Live 3D MuJoCo viewer opened! Orbit with mouse; close window to exit.")

    prev_cmd = np.concatenate([EP006_INIT_LEFT_DEG_MM, EP006_INIT_RIGHT_DEG_MM])
    t_start = time.perf_counter()
    step_dt = 1.0 / args.control_hz

    try:
        for step in range(args.steps):
            if viewer is not None and not viewer.is_running():
                break
            tick_t0 = time.perf_counter()

            renderer.update_scene(data, camera="cam_front")
            img_front = renderer.render().copy()
            renderer.update_scene(data, camera="left_cam_wrist")
            img_left = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam_wrist")
            img_right = renderer.render().copy()

            state_14 = np.concatenate([_read_arm(left_q), _read_arm(right_q)])
            raw_act, latency_ms, replanned = client.act(
                state_14,
                {
                    "cam_front": img_front,
                    "cam_wrist_left": img_left,
                    "cam_wrist_right": img_right,
                },
                args.task,
            )

            cmd = raw_act.copy()
            for off in (0, 7):
                delta = np.clip(
                    cmd[off : off + 6] - prev_cmd[off : off + 6],
                    -args.max_joint_delta_deg,
                    args.max_joint_delta_deg,
                )
                cmd[off : off + 6] = prev_cmd[off : off + 6] + delta
            prev_cmd = cmd

            _apply_arm(left_q, left_a, cmd[:7], teleport=False)
            _apply_arm(right_q, right_a, cmd[7:14], teleport=False)
            for _ in range(substeps):
                mujoco.mj_step(model, data)

            if viewer is not None:
                viewer.sync()
                rem = step_dt - (time.perf_counter() - tick_t0)
                if rem > 0:
                    time.sleep(rem)

            if container is not None and stream is not None:
                import av

                mosaic_rgb = _draw_hud(img_front, img_left, img_right, step + 1, args.steps, cmd, latency_ms)
                av_frame = av.VideoFrame.from_ndarray(mosaic_rgb, format="rgb24")
                for packet in stream.encode(av_frame):
                    container.mux(packet)
                if step == args.steps // 2 and args.save_preview is not None:
                    cv2.imwrite(str(args.save_preview), cv2.cvtColor(mosaic_rgb, cv2.COLOR_RGB2BGR))

            if step % 25 == 0 or step == args.steps - 1:
                print(
                    f"[step {step + 1:03d}/{args.steps}] replan={int(replanned)} lat={latency_ms:5.1f}ms | "
                    f"left_state={np.round(state_14[:7], 1).tolist()} -> left_cmd={np.round(cmd[:7], 1).tolist()}"
                )

        if container is not None and stream is not None:
            for packet in stream.encode():
                container.mux(packet)
    finally:
        if viewer is not None:
            viewer.close()
        if container is not None:
            container.close()
        renderer.close()

    elapsed = time.perf_counter() - t_start
    if args.output_video is not None and args.output_video.exists():
        size_mb = args.output_video.stat().st_size / (1024**2)
        print(f"DONE in {elapsed:.1f}s! Saved H.264 rollout video: {args.output_video} ({size_mb:.2f} MiB)")
    else:
        print(f"DONE in {elapsed:.1f}s!")


if __name__ == "__main__":
    main()
