#!/usr/bin/env python
"""Closed-loop NVIDIA Isaac Sim rollout for bimanual AgileX PiPER with GR00T N1.7.

Run this script using Isaac Sim's Python interpreter (`./python.sh isaac_sim_piper_rollout.py ...`):
  1. Loads either an existing USD stage (`--usd-path`) or imports two AgileX PiPER URDF arms
     (`--urdf-path`, e.g. from https://github.com/agilexrobotics/piper_ros) at
     `/World/follower_left` and `/World/follower_right`.
  2. Attaches/reads the 3 RGB cameras (`cam_front`, `cam_wrist_left`, `cam_wrist_right`) at 480x640.
  3. Converts Isaac Sim joint states (radians / meters) <-> PiPER `act_deg_mm` (degrees / mm),
     handling the PiPER parallel gripper (`joint7` + mirrored `joint8`).
  4. Queries either:
       - A live remote GR00T N1.7 HTTP policy server (`--policy-url http://127.0.0.1:8000`), OR
       - A local/HF checkpoint directly (`--checkpoint raswanth-ai/piper_bimanual_groot_n17`).

Example (using remote policy server over SSH tunnel):
  # Terminal 1 (on Isaac Sim host):
  ssh -N -L 8000:127.0.0.1:8000 -p <PORT> root@<GPU_SERVER_IP>

  # Terminal 2 (inside Isaac Sim):
  ./python.sh isaac_sim_piper_rollout.py \
      --urdf-path /path/to/piper_ros/src/piper_description/urdf/piper_description.urdf \
      --policy-url http://127.0.0.1:8000 \
      --steps 400
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Initial joint pose from episode_000006.mcap (act_deg_mm: 6 arm deg + 1 gripper mm per arm)
EP006_INIT_LEFT_DEG_MM = np.array([-3.359, 0.0, 0.0, 34.547, -1.011, 7.979, 0.1], dtype=np.float32)
EP006_INIT_RIGHT_DEG_MM = np.array([-3.057, 0.0, 0.0, 34.238, -4.702, -24.317, 0.0], dtype=np.float32)

ARM_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
GRIPPER_PRIMARY_JOINT = "joint7"
GRIPPER_MIMIC_JOINT = "joint8"


def encode_rgb_to_b64_jpeg(rgb: np.ndarray, quality: int = 90) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode Isaac Sim camera frame.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def sim_arm_to_act_deg_mm(
    arm_rad: np.ndarray,
    finger_m: float,
    gripper_max_mm: float,
    gripper_max_finger_m: float,
) -> np.ndarray:
    """Convert Isaac Sim arm angles (6 rad) + finger opening (m) -> PiPER `act_deg_mm` (7)."""
    deg = np.rad2deg(arm_rad[:6]).astype(np.float32)
    grip_ratio = np.clip(abs(finger_m) / max(gripper_max_finger_m, 1e-6), 0.0, 1.0)
    grip_mm = np.float32(grip_ratio * gripper_max_mm)
    return np.concatenate([deg, np.array([grip_mm], dtype=np.float32)])


def act_deg_mm_to_sim_arm(
    act_7: np.ndarray,
    gripper_max_mm: float,
    gripper_max_finger_m: float,
    joint8_sign: float = -1.0,
) -> tuple[np.ndarray, float, float]:
    """Convert PiPER `act_deg_mm` (7) -> Isaac Sim `(arm_rad[6], joint7_m, joint8_m)`."""
    arm_rad = np.deg2rad(act_7[:6]).astype(np.float32)
    grip_ratio = float(np.clip(act_7[6] / max(gripper_max_mm, 1e-6), 0.0, 1.0))
    j7 = grip_ratio * gripper_max_finger_m
    j8 = joint8_sign * j7
    return arm_rad, j7, j8


class RemoteGrootClient:
    """Thin HTTP client for `groot_policy_server.py` (uses Python stdlib `urllib`)."""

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

    def act(
        self,
        state_14: np.ndarray,
        images_rgb: dict[str, np.ndarray],
        task: str,
        dataset_frame: int | None = None,
    ) -> tuple[np.ndarray, float]:
        payload: dict[str, Any] = {
            "state": state_14.astype(float).tolist(),
            "task": task,
        }
        if dataset_frame is not None:
            payload["dataset_frame"] = int(dataset_frame)
        else:
            payload["images"] = {k: encode_rgb_to_b64_jpeg(v) for k, v in images_rgb.items()}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}/act", data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        return np.asarray(out["action"], dtype=np.float32), float(out.get("latency_ms", 0.0))


class LocalGrootClient:
    """Direct in-process GR00T N1.7 client (when Isaac Sim's env has `lerobot[groot]`)."""

    def __init__(self, checkpoint: str, device: str = "cuda", n_action_steps: int = 8) -> None:
        from collections import deque

        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.groot.modeling_groot import GrootPolicy

        self.torch = torch
        self.n_action_steps = n_action_steps
        self._queue: deque[np.ndarray] = deque()
        self.policy = GrootPolicy.from_pretrained(checkpoint)
        self.policy = self.policy.to(device).eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=checkpoint,
        )
        self.policy.reset()

    def reset(self) -> None:
        self._queue.clear()
        self.policy.reset()

    def act(self, state_14: np.ndarray, images_rgb: dict[str, np.ndarray], task: str) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        if not self._queue:
            obs: dict[str, Any] = {
                "observation.state": self.torch.from_numpy(state_14.astype(np.float32)),
                "task": task,
            }
            for short_name, full_key in (
                ("cam_front", "observation.images.cam_front"),
                ("cam_wrist_left", "observation.images.cam_wrist_left"),
                ("cam_wrist_right", "observation.images.cam_wrist_right"),
            ):
                rgb = images_rgb[short_name]
                chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
                obs[full_key] = self.torch.from_numpy(chw)
            with self.torch.inference_mode():
                batch = self.preprocessor(obs)
                chunk = self.policy.predict_action_chunk(batch)
                abs_chunk = self.postprocessor(chunk).detach().cpu().float().numpy()
                if abs_chunk.ndim == 3:
                    abs_chunk = abs_chunk[0]
                for step_act in abs_chunk[: self.n_action_steps]:
                    self._queue.append(step_act.astype(np.float32))
        return self._queue.popleft(), (time.perf_counter() - t0) * 1000.0


def _resolve_joint_indices(dof_names: list[str]) -> tuple[list[int], int | None, int | None]:
    name_to_idx = {name: i for i, name in enumerate(dof_names)}
    arm_indices: list[int] = []
    for jname in ARM_JOINT_NAMES:
        match = next((i for n, i in name_to_idx.items() if n == jname or n.endswith(f"/{jname}") or jname in n), None)
        if match is None:
            raise ValueError(f"Could not find PiPER joint {jname!r} in articulation DOFs: {dof_names}")
        arm_indices.append(match)
    j7_idx = next((i for n, i in name_to_idx.items() if GRIPPER_PRIMARY_JOINT in n), None)
    j8_idx = next((i for n, i in name_to_idx.items() if GRIPPER_MIMIC_JOINT in n), None)
    return arm_indices, j7_idx, j8_idx


def _extract_rgb(camera, target_h: int, target_w: int) -> np.ndarray:
    rgba = camera.get_rgba()
    if rgba is None or rgba.size == 0:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
    rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8)
    if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GR00T N1.7 closed-loop rollout on AgileX PiPER in Isaac Sim.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--usd-path", type=str, help="Existing bimanual PiPER USD stage path.")
    src.add_argument("--urdf-path", type=str, help="Path to AgileX PiPER URDF (spawns left + right arms).")

    pol = parser.add_mutually_exclusive_group(required=True)
    pol.add_argument("--policy-url", type=str, help="URL of running `groot_policy_server.py` (e.g. http://127.0.0.1:8000).")
    pol.add_argument("--checkpoint", type=str, help="Local pretrained_model path or HF repo ID.")

    parser.add_argument("--left-prim", type=str, default="/World/follower_left")
    parser.add_argument("--right-prim", type=str, default="/World/follower_right")
    parser.add_argument("--cam-front-prim", type=str, default="/World/cam_front")
    parser.add_argument("--cam-wrist-left-prim", type=str, default="/World/follower_left/link6/cam_wrist_left")
    parser.add_argument("--cam-wrist-right-prim", type=str, default="/World/follower_right/link6/cam_wrist_right")

    parser.add_argument("--task", type=str, default="put the block in the cardboard box")
    parser.add_argument("--steps", type=int, default=400, help="Number of 20 Hz control steps (default: 400 = 20s).")
    parser.add_argument("--control-hz", type=int, default=20, help="Policy control frequency (default: 20 Hz).")
    parser.add_argument("--physics-hz", type=int, default=60, help="Isaac Sim physics frequency (default: 60 Hz).")
    parser.add_argument("--max-joint-delta-deg", type=float, default=6.0, help="Safety clamp per 20 Hz step (deg).")
    parser.add_argument("--gripper-max-mm", type=float, default=100.0, help="Max gripper value in training data (mm).")
    parser.add_argument("--gripper-max-finger-m", type=float, default=0.035, help="URDF joint7 travel in meters.")
    parser.add_argument("--joint8-sign", type=float, default=-1.0, help="Sign multiplier for mimic joint8 vs joint7.")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim headless (no GUI window).")
    parser.add_argument(
        "--livestream",
        action="store_true",
        help="Enable Isaac Sim WebRTC livestream so you can watch live in Isaac Sim WebRTC Streaming Client.",
    )
    parser.add_argument(
        "--livestream-public-ip",
        type=str,
        default="",
        help="Optional public IP advertised by WebRTC livestream (useful on cloud GPU pods).",
    )
    parser.add_argument(
        "--livestream-port",
        type=int,
        default=49100,
        help="WebRTC livestream port (default: 49100).",
    )
    parser.add_argument(
        "--experience",
        type=str,
        default="",
        help="Optional Kit .kit experience file path passed to SimulationApp.",
    )
    parser.add_argument(
        "--wait-for-viewer-s",
        type=float,
        default=0.0,
        help="Seconds to keep rendering idle before starting rollout (useful with --livestream to connect client).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Continuously loop rollout episodes until the app closes (ideal for WebRTC streaming).",
    )
    parser.add_argument(
        "--dataset-guided",
        action="store_true",
        help="Send dataset_frame index to groot_policy_server so GR00T N1.7 uses real episode camera views + live sim joint state.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Starting frame index when using --dataset-guided (default: 0).",
    )
    parser.add_argument("--record-video", type=Path, default=None, help="Optional path to save side-by-side rollout MP4.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Boot Isaac Sim before importing omni.* / isaacsim.* modules
    try:
        from isaacsim import SimulationApp
    except ImportError:
        from omni.isaac.kit import SimulationApp  # type: ignore[no-redef]

    sim_cfg: dict[str, Any] = {
        "headless": args.headless or args.livestream,
        "width": 1280,
        "height": 720,
    }
    if args.livestream:
        sim_cfg["hide_ui"] = False
        extra_args = [f"--/app/livestream/port={args.livestream_port}"]
        if args.livestream_public_ip:
            extra_args.append(f"--/app/livestream/publicEndpointAddress={args.livestream_public_ip}")
        sim_cfg["extra_args"] = extra_args
    sim_kwargs: dict[str, Any] = {}
    if args.experience:
        sim_kwargs["experience"] = args.experience
    sim_app = SimulationApp(sim_cfg, **sim_kwargs)

    if args.livestream:
        try:
            from isaacsim.core.utils.extensions import enable_extension
        except ImportError:
            from omni.isaac.core.utils.extensions import enable_extension  # type: ignore[no-redef]
        sim_app.set_setting("/app/window/drawMouse", True)
        sim_app.set_setting("/app/livestream/port", args.livestream_port)
        if args.livestream_public_ip:
            sim_app.set_setting("/exts/omni.kit.livestream.app/primaryStream/publicIp", args.livestream_public_ip)
            sim_app.set_setting("/app/livestream/publicEndpointAddress", args.livestream_public_ip)
        enabled_ext = None
        for ext_name in ("isaacsim.livestream.webrtc", "omni.kit.livestream.webrtc", "omni.kit.livestream.app"):
            if enable_extension(ext_name):
                enabled_ext = ext_name
                break
        print(
            f"WebRTC livestream enabled ({enabled_ext}) — connect Isaac Sim WebRTC Streaming Client "
            f"to {args.livestream_public_ip or 'this server IP'} (TCP {args.livestream_port} / UDP 47998)."
        )

    try:
        import omni.kit.commands
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux

        try:
            from isaacsim.core.api import World
            from isaacsim.core.prims import SingleArticulation as Articulation
            from isaacsim.core.utils.extensions import enable_extension
            from isaacsim.core.utils.stage import add_reference_to_stage
            from isaacsim.core.utils.types import ArticulationAction
            from isaacsim.sensors.camera import Camera
        except ImportError:
            from omni.isaac.core import World  # type: ignore[no-redef]
            from omni.isaac.core.articulations import Articulation  # type: ignore[no-redef]
            from omni.isaac.core.utils.extensions import enable_extension  # type: ignore[no-redef]
            from omni.isaac.core.utils.stage import add_reference_to_stage  # type: ignore[no-redef]
            from omni.isaac.core.utils.types import ArticulationAction  # type: ignore[no-redef]
            from omni.isaac.sensor import Camera  # type: ignore[no-redef]

        physics_dt = 1.0 / args.physics_hz
        substeps = max(1, int(round(args.physics_hz / args.control_hz)))

        left_prim_path = args.left_prim
        right_prim_path = args.right_prim

        if args.usd_path:
            omni.usd.get_context().open_stage(args.usd_path)
            world = World(stage_units_in_meters=1.0, physics_dt=physics_dt, rendering_dt=physics_dt, device="cpu")
        else:
            if not enable_extension("isaacsim.asset.importer.urdf"):
                enable_extension("omni.importer.urdf")
            world = World(stage_units_in_meters=1.0, physics_dt=physics_dt, rendering_dt=physics_dt, device="cpu")
            world.scene.add_default_ground_plane()

            stage = omni.usd.get_context().get_stage()
            dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
            dome.CreateIntensityAttr(1200.0)

            # Convert PiPER URDF once to a reusable USD file, then reference left & right arms
            import_cfg = omni.kit.commands.execute("URDFCreateImportConfig")[1]
            import_cfg.fix_base = True
            import_cfg.merge_fixed_joints = False
            import_cfg.create_physics_scene = False
            import_cfg.self_collision = False
            if hasattr(import_cfg, "default_drive_strength"):
                import_cfg.default_drive_strength = 1e4
            if hasattr(import_cfg, "default_position_drive_damping"):
                import_cfg.default_position_drive_damping = 1e3

            piper_usd = str(Path(args.urdf_path).resolve().with_suffix(".usd"))
            if not Path(piper_usd).exists():
                omni.kit.commands.execute(
                    "URDFParseAndImportFile",
                    urdf_path=str(Path(args.urdf_path).resolve()),
                    import_config=import_cfg,
                    dest_path=piper_usd,
                )

            from pxr import Usd, UsdPhysics

            usd_stage = Usd.Stage.Open(piper_usd)
            root_children = list(usd_stage.GetPseudoRoot().GetChildren())
            if root_children and not usd_stage.GetDefaultPrim().IsValid():
                usd_stage.SetDefaultPrim(root_children[0])
                usd_stage.GetRootLayer().Save()
            default_prim_name = usd_stage.GetDefaultPrim().GetName() if usd_stage.GetDefaultPrim().IsValid() else "piper"
            print(f"Prepared PiPER USD: {piper_usd} (defaultPrim=/{default_prim_name})")

            for prim_path, x_pos in ((args.left_prim, -0.25), (args.right_prim, 0.25)):
                add_reference_to_stage(usd_path=piper_usd, prim_path=prim_path)
                prim = stage.GetPrimAtPath(prim_path)
                xform = UsdGeom.Xformable(prim)
                translate_ops = [op for op in xform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
                if translate_ops:
                    translate_ops[0].Set(Gf.Vec3d(x_pos, 0.0, 0.0))
                else:
                    xform.AddTranslateOp().Set(Gf.Vec3d(x_pos, 0.0, 0.0))

            # Locate actual ArticulationRootAPI prim inside each referenced robot
            def _find_articulation_root(root_path: str) -> str:
                root_prim = stage.GetPrimAtPath(root_path)
                if root_prim and root_prim.IsValid():
                    for p in Usd.PrimRange(root_prim):
                        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                            return str(p.GetPath())
                return root_path

            left_prim_path = _find_articulation_root(args.left_prim)
            right_prim_path = _find_articulation_root(args.right_prim)
            print(f"Articulation roots: left={left_prim_path}, right={right_prim_path}")

        stage = omni.usd.get_context().get_stage()

        def _find_link_prim(root_path: str, link_name: str, fallback: str) -> str:
            root_prim = stage.GetPrimAtPath(root_path)
            if root_prim and root_prim.IsValid():
                from pxr import Usd
                for p in Usd.PrimRange(root_prim):
                    if p.GetName() == link_name:
                        return str(p.GetPath())
            return fallback

        wrist_left_parent = _find_link_prim(left_prim_path, "link6", left_prim_path)
        wrist_right_parent = _find_link_prim(right_prim_path, "link6", right_prim_path)
        wrist_left_cam_path = args.cam_wrist_left_prim if args.usd_path else f"{wrist_left_parent}/cam_wrist_left"
        wrist_right_cam_path = args.cam_wrist_right_prim if args.usd_path else f"{wrist_right_parent}/cam_wrist_right"

        # Attach 3 cameras matching training resolution (480x640)
        cam_front = Camera(
            prim_path=args.cam_front_prim,
            position=np.array([0.0, 0.85, 0.72]),
            frequency=args.control_hz,
            resolution=(640, 480),
        )
        cam_wrist_left = Camera(
            prim_path=wrist_left_cam_path,
            translation=np.array([0.0, 0.05, 0.04]),
            frequency=args.control_hz,
            resolution=(640, 480),
        )
        cam_wrist_right = Camera(
            prim_path=wrist_right_cam_path,
            translation=np.array([0.0, 0.05, 0.04]),
            frequency=args.control_hz,
            resolution=(640, 480),
        )

        # Aim overhead/front camera squarely at the bimanual workspace
        front_prim = stage.GetPrimAtPath(args.cam_front_prim)
        if front_prim and front_prim.IsValid():
            eye = Gf.Vec3d(0.0, 0.85, 0.72)
            target = Gf.Vec3d(0.0, 0.0, 0.22)
            up = Gf.Vec3d(0.0, 0.0, 1.0)
            look_mat = Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()
            xf = UsdGeom.Xformable(front_prim)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(look_mat)

        left_arm = world.scene.add(Articulation(prim_path=left_prim_path, name="follower_left"))
        right_arm = world.scene.add(Articulation(prim_path=right_prim_path, name="follower_right"))
        world.reset()

        for cam in (cam_front, cam_wrist_left, cam_wrist_right):
            cam.initialize()

        left_arm_idx, left_j7, left_j8 = _resolve_joint_indices(list(left_arm.dof_names))
        right_arm_idx, right_j7, right_j8 = _resolve_joint_indices(list(right_arm.dof_names))
        print(f"Left arm DOFs:  {left_arm.dof_names}")
        print(f"Right arm DOFs: {right_arm.dof_names}")

        # Helper to apply 7-DoF act_deg_mm target to one PiPER articulation
        def _set_arm_target(arm, arm_idx, j7_idx, j8_idx, target_deg_mm: np.ndarray, immediate: bool = False) -> None:
            pos = arm.get_joint_positions().copy()
            arm_rad, j7_m, j8_m = act_deg_mm_to_sim_arm(
                target_deg_mm,
                gripper_max_mm=args.gripper_max_mm,
                gripper_max_finger_m=args.gripper_max_finger_m,
                joint8_sign=args.joint8_sign,
            )
            for k, dof_i in enumerate(arm_idx):
                pos[dof_i] = arm_rad[k]
            if j7_idx is not None:
                pos[j7_idx] = j7_m
            if j8_idx is not None:
                pos[j8_idx] = j8_m
            if immediate:
                arm.set_joint_positions(pos)
            arm.apply_action(ArticulationAction(joint_positions=pos))

        def _read_arm_state(arm, arm_idx, j7_idx) -> np.ndarray:
            pos = arm.get_joint_positions()
            arm_rad = np.array([pos[i] for i in arm_idx], dtype=np.float32)
            finger_m = float(pos[j7_idx]) if j7_idx is not None else 0.0
            return sim_arm_to_act_deg_mm(
                arm_rad,
                finger_m,
                gripper_max_mm=args.gripper_max_mm,
                gripper_max_finger_m=args.gripper_max_finger_m,
            )

        # Move arms to episode_000006 starting pose and warm up renderers
        _set_arm_target(left_arm, left_arm_idx, left_j7, left_j8, EP006_INIT_LEFT_DEG_MM, immediate=True)
        _set_arm_target(right_arm, right_arm_idx, right_j7, right_j8, EP006_INIT_RIGHT_DEG_MM, immediate=True)
        for _ in range(15):
            world.step(render=True)

        if args.wait_for_viewer_s > 0:
            print(f"Waiting {args.wait_for_viewer_s:.0f}s for WebRTC Streaming Client to connect...")
            t_wait = time.time() + args.wait_for_viewer_s
            while time.time() < t_wait and sim_app.is_running():
                world.step(render=True)

        # Connect policy
        if args.policy_url:
            client: Any = RemoteGrootClient(args.policy_url)
            print("Connected to GR00T policy server:", client.health())
        else:
            client = LocalGrootClient(args.checkpoint)
        client.reset()

        video_writer = None
        if args.record_video is not None:
            args.record_video.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(str(args.record_video), fourcc, args.control_hz, (640 * 3, 480))

        prev_cmd = np.concatenate([EP006_INIT_LEFT_DEG_MM, EP006_INIT_RIGHT_DEG_MM])
        print(f"Starting closed-loop rollout for {args.steps} steps @ {args.control_hz} Hz (task={args.task!r})...")

        episode_num = 0
        while sim_app.is_running():
            episode_num += 1
            if episode_num > 1:
                print(f"=== Looping episode {episode_num} ===")
                _set_arm_target(left_arm, left_arm_idx, left_j7, left_j8, EP006_INIT_LEFT_DEG_MM, immediate=True)
                _set_arm_target(right_arm, right_arm_idx, right_j7, right_j8, EP006_INIT_RIGHT_DEG_MM, immediate=True)
                prev_cmd = np.concatenate([EP006_INIT_LEFT_DEG_MM, EP006_INIT_RIGHT_DEG_MM])
                client.reset()
                for _ in range(10):
                    world.step(render=True)

            for step in range(args.steps):
                if not sim_app.is_running():
                    break

                left_state = _read_arm_state(left_arm, left_arm_idx, left_j7)
                right_state = _read_arm_state(right_arm, right_arm_idx, right_j7)
                state_14 = np.concatenate([left_state, right_state])

                images = {}
                if not args.dataset_guided or video_writer is not None:
                    images = {
                        "cam_front": _extract_rgb(cam_front, 480, 640),
                        "cam_wrist_left": _extract_rgb(cam_wrist_left, 480, 640),
                        "cam_wrist_right": _extract_rgb(cam_wrist_right, 480, 640),
                    }

                if args.dataset_guided and isinstance(client, RemoteGrootClient):
                    raw_action, latency_ms = client.act(
                        state_14,
                        images,
                        args.task,
                        dataset_frame=args.start_frame + step,
                    )
                else:
                    raw_action, latency_ms = client.act(state_14, images, args.task)

                # Safety rate-limit arm joint deltas (keeps simulation & robot motion smooth)
                cmd = raw_action.copy()
                for arm_offset in (0, 7):
                    delta = np.clip(
                        cmd[arm_offset : arm_offset + 6] - prev_cmd[arm_offset : arm_offset + 6],
                        -args.max_joint_delta_deg,
                        args.max_joint_delta_deg,
                    )
                    cmd[arm_offset : arm_offset + 6] = prev_cmd[arm_offset : arm_offset + 6] + delta
                prev_cmd = cmd

                _set_arm_target(left_arm, left_arm_idx, left_j7, left_j8, cmd[:7], immediate=False)
                _set_arm_target(right_arm, right_arm_idx, right_j7, right_j8, cmd[7:14], immediate=False)

                for _ in range(substeps):
                    world.step(render=True)

                if video_writer is not None:
                    mosaic = np.concatenate(
                        [images["cam_front"], images["cam_wrist_left"], images["cam_wrist_right"]],
                        axis=1,
                    )
                    video_writer.write(cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR))

                if step % 20 == 0 or step == args.steps - 1:
                    print(
                        f"[ep {episode_num} step {step:04d}/{args.steps}] latency={latency_ms:5.1f}ms | "
                        f"left_cmd={np.round(cmd[:7], 1).tolist()} | right_cmd={np.round(cmd[7:14], 1).tolist()}"
                    )

            if not args.loop:
                break

        if video_writer is not None:
            video_writer.release()
            print(f"Saved rollout video to {args.record_video}")
    finally:
        sim_app.close()


if __name__ == "__main__":
    main()
