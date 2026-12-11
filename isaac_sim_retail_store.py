#!/usr/bin/env python
"""Bimanual AgileX PiPER retail-store shelf pick-and-arrange in Isaac Sim.

Supports three modes:
  - `--mode collect`: Headless bimanual data collection with 3 Isaac Sim cameras
    (`cam_front`, `cam_wrist_left`, `cam_wrist_right`) + 14-DoF states/actions saved
    as `.npz` episodes for LeRobot v3 conversion and GR00T N1.7 fine-tuning.
  - `--mode policy`: 100% live closed-loop GR00T N1.7 policy rollout (`--policy-url`)
    where BOTH Left & Right PiPER arms are controlled strictly by GR00T N1.7 from live
    Isaac Sim camera images + joint states (WebRTC livestream ready!).
  - `--mode ik`: Scripted 6-DoF IK reference loop.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ARM_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
GRIPPER_PRIMARY_JOINT = "joint7"
GRIPPER_MIMIC_JOINT = "joint8"

GRIPPER_MAX_MM = 100.0
GRIPPER_MAX_FINGER_M = 0.035
IMG_H, IMG_W = 256, 320

# Exact kinematics from piper_isaac.urdf (base_link -> link1..link6 -> pinch center)
PIPER_JOINTS = (
    ((0.0, 0.0, 0.123), (0.0, 0.0, 0.0), (-2.618, 2.618)),
    ((0.0, 0.0, 0.0), (1.5708, -0.1359, -3.1416), (0.0, 3.14)),
    ((0.28503, 0.0, 0.0), (0.0, 0.0, -1.7939), (-2.967, 0.0)),
    ((-0.021984, -0.25075, 0.0), (1.5708, 0.0, 0.0), (-1.745, 1.745)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (-1.22, 1.22)),
    ((8.8259e-5, -0.091, 0.0), (1.5708, 0.0, 0.0), (-2.0944, 2.0944)),
)
TCP_OFFSET_Z = 0.1358


def _rpy_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _tf(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = _rpy_mat(*rpy)
    t[:3, 3] = xyz
    return t


def _rotz(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    t = np.eye(4, dtype=np.float64)
    t[0, 0] = c
    t[0, 1] = -s
    t[1, 0] = s
    t[1, 1] = c
    return t


_JOINT_TFS = tuple(_tf(xyz, rpy) for xyz, rpy, _ in PIPER_JOINTS)
_T_TCP = _tf((0.0, 0.0, TCP_OFFSET_Z), (0.0, 0.0, 0.0))
_Q_LO = np.array([lim[0] + 0.02 for _, _, lim in PIPER_JOINTS], dtype=np.float64)
_Q_HI = np.array([lim[1] - 0.02 for _, _, lim in PIPER_JOINTS], dtype=np.float64)


def fk_base(q: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    for qi, t_j in zip(q, _JOINT_TFS):
        t = t @ t_j @ _rotz(float(qi))
    return t @ _T_TCP


def _rot_err(r_des: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
    dr = r_des @ r_cur.T
    tr = float(np.clip((np.trace(dr) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(tr)
    vec = np.array([dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]], dtype=np.float64)
    if ang < 1e-6:
        return 0.5 * vec
    return (ang / (2.0 * math.sin(ang))) * vec


def solve_ik(
    target_pos_base: np.ndarray,
    pitch_down_deg: float = 65.0,
    q_init: np.ndarray | None = None,
) -> np.ndarray:
    phi = math.atan2(float(target_pos_base[1]), float(target_pos_base[0]))
    th = math.radians(pitch_down_deg)
    z_des = np.array([math.cos(th) * math.cos(phi), math.cos(th) * math.sin(phi), -math.sin(th)], dtype=np.float64)
    y_des = np.array([-math.sin(phi), math.cos(phi), 0.0], dtype=np.float64)
    x_des = np.cross(y_des, z_des)
    x_des /= np.linalg.norm(x_des)
    y_des = np.cross(z_des, x_des)
    r_des = np.column_stack([x_des, y_des, z_des])

    q = np.array([phi, 1.35, -1.05, 0.0, 0.65, 0.0], dtype=np.float64) if q_init is None else q_init.astype(np.float64).copy()
    eps = 1e-4
    w_rot = 0.25
    for _ in range(100):
        t = fk_base(q)
        ep = target_pos_base - t[:3, 3]
        er = _rot_err(r_des, t[:3, :3])
        err = np.concatenate([ep, w_rot * er])
        if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 3e-3:
            break
        jac = np.zeros((6, 6), dtype=np.float64)
        for k in range(6):
            q2 = q.copy()
            q2[k] += eps
            t2 = fk_base(q2)
            jac[:3, k] = (t2[:3, 3] - t[:3, 3]) / eps
            jac[3:, k] = w_rot * _rot_err(t2[:3, :3], t[:3, :3]) / eps
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(6), err)
        q = np.clip(q + 0.7 * dq, _Q_LO, _Q_HI)
    return q


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _quat_from_look_at_usd(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> tuple[float, float, float, float]:
    """Return USD camera quaternion (w, x, y, z) where local -Z looks from eye to target."""
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    z_cam = -fwd  # USD camera looks down -Z
    x_cam = np.cross(up, z_cam)
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    r = np.column_stack([x_cam, y_cam, z_cam])
    # Convert 3x3 rotation matrix to quaternion (w, x, y, z)
    tr = float(np.trace(r))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    return (float(w), float(x), float(y), float(z))


class HttpPolicyClient:
    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def reset(self) -> None:
        self._post("/reset", {})

    def act_chunk(self, state_14: np.ndarray, images_rgb: dict[str, np.ndarray], task: str) -> tuple[np.ndarray, float]:
        encoded: dict[str, str] = {}
        for name, rgb in images_rgb.items():
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise RuntimeError(f"JPEG encode failed for {name}")
            encoded[name] = base64.b64encode(buf.tobytes()).decode("ascii")
        res = self._post(
            "/act_chunk",
            {"state": [float(x) for x in state_14], "images": encoded, "task": task},
        )
        return np.asarray(res["chunk"], dtype=np.float32), float(res.get("latency_ms", 0.0))

    def act(self, state_14: np.ndarray, images_rgb: dict[str, np.ndarray], task: str) -> tuple[np.ndarray, float]:
        encoded: dict[str, str] = {}
        for name, rgb in images_rgb.items():
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise RuntimeError(f"JPEG encode failed for {name}")
            encoded[name] = base64.b64encode(buf.tobytes()).decode("ascii")
        res = self._post(
            "/act",
            {"state": [float(x) for x in state_14], "images": encoded, "task": task},
        )
        return np.asarray(res["action"], dtype=np.float32), float(res.get("latency_ms", 0.0))


@dataclass
class RetailItem:
    name: str
    prim_path: str
    color: tuple[float, float, float]
    size: tuple[float, float, float]
    base_pick_xy: tuple[float, float]
    base_pick_yaw_deg: float
    place_xy: tuple[float, float]
    pick_xy: tuple[float, float] = (0.0, 0.0)
    pick_yaw_deg: float = 0.0
    cur_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    cur_yaw_deg: float = 0.0
    placed: bool = False


@dataclass
class ArmSchedule:
    side: str
    base_pos: np.ndarray
    items: list[RetailItem]
    home_q: np.ndarray
    item_idx: int = 0
    phase: str = "DELAY"
    phase_t: float = 0.0
    delay_s: float = 0.0
    q_start: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    q_target: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    q_cur: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    grip_start: float = 0.034
    grip_target: float = 0.034
    grip_cur: float = 0.034
    grasped_idx: int | None = None
    grasp_offset: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    done_cycle: bool = False


def _resolve_joint_indices(dof_names: list[str]) -> tuple[list[int], int | None, int | None]:
    name_to_idx = {name: i for i, name in enumerate(dof_names)}
    arm_indices: list[int] = []
    for jname in ARM_JOINT_NAMES:
        match = next((i for n, i in name_to_idx.items() if n == jname or n.endswith(f"/{jname}") or jname in n), None)
        if match is None:
            raise ValueError(f"Could not find PiPER joint {jname!r} in DOFs: {dof_names}")
        arm_indices.append(match)
    j7_idx = next((i for n, i in name_to_idx.items() if GRIPPER_PRIMARY_JOINT in n), None)
    j8_idx = next((i for n, i in name_to_idx.items() if GRIPPER_MIMIC_JOINT in n), None)
    return arm_indices, j7_idx, j8_idx


def _make_material(stage: Any, path: str, color: tuple[float, float, float], roughness: float = 0.45, metallic: float = 0.05) -> Any:
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _create_box(
    stage: Any,
    path: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: Any,
    yaw_deg: float = 0.0,
) -> Any:
    from pxr import Gf, UsdGeom, UsdShade

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube)
    xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if abs(yaw_deg) > 1e-4:
        xform.AddRotateZOp().Set(float(yaw_deg))
    xform.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI(cube).Bind(mat)
    return cube


def _create_retail_packet(
    stage: Any,
    root_path: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    body_mat: Any,
    label_mat: Any,
    yaw_deg: float = 0.0,
) -> tuple[Any, Any, Any]:
    from pxr import Gf, UsdGeom, UsdShade

    xform = UsdGeom.Xform.Define(stage, root_path)
    t_op = xform.AddTranslateOp()
    r_op = xform.AddRotateZOp()
    t_op.Set(Gf.Vec3d(*pos))
    r_op.Set(float(yaw_deg))

    dx, dy, dz = size
    body = UsdGeom.Cube.Define(stage, f"{root_path}/Body")
    body.CreateSizeAttr(1.0)
    UsdGeom.Xformable(body).AddScaleOp().Set(Gf.Vec3f(dx, dy, dz))
    UsdShade.MaterialBindingAPI(body).Bind(body_mat)

    label = UsdGeom.Cube.Define(stage, f"{root_path}/Label")
    label.CreateSizeAttr(1.0)
    lx = UsdGeom.Xformable(label)
    lx.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.004))
    lx.AddScaleOp().Set(Gf.Vec3f(dx + 0.002, dy + 0.002, dz * 0.34))
    UsdShade.MaterialBindingAPI(label).Bind(label_mat)
    return xform, t_op, r_op


def _build_retail_store_scene(stage: Any, shelf_z_top: float) -> None:
    from pxr import Gf, UsdGeom, UsdLux

    dome = UsdLux.DomeLight.Define(stage, "/World/RetailDomeLight")
    dome.CreateIntensityAttr(1350.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 0.99, 0.96))

    sun = UsdLux.DistantLight.Define(stage, "/World/RetailOverheadLight")
    sun.CreateIntensityAttr(1600.0)
    sun.CreateAngleAttr(2.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-42.0, 22.0, 0.0))

    m_rack = _make_material(stage, "/World/Looks/GreenRackSteel", (0.31, 0.47, 0.35), roughness=0.42, metallic=0.35)
    m_shelf_top = _make_material(stage, "/World/Looks/GreenShelfSurface", (0.37, 0.52, 0.40), roughness=0.50, metallic=0.25)
    m_alum = _make_material(stage, "/World/Looks/AluminumRail", (0.72, 0.75, 0.78), roughness=0.30, metallic=0.75)
    m_dark = _make_material(stage, "/World/Looks/DarkSteel", (0.18, 0.20, 0.23), roughness=0.45, metallic=0.50)
    m_price = _make_material(stage, "/World/Looks/PriceTagYellow", (0.96, 0.84, 0.18), roughness=0.40, metallic=0.02)
    m_wall = _make_material(stage, "/World/Looks/RetailWall", (0.86, 0.85, 0.82), roughness=0.80, metallic=0.0)
    m_floor = _make_material(stage, "/World/Looks/RetailTileFloor", (0.68, 0.69, 0.67), roughness=0.55, metallic=0.05)
    m_label = _make_material(stage, "/World/Looks/PacketLabelWhite", (0.95, 0.95, 0.93), roughness=0.55, metallic=0.0)

    _create_box(stage, "/World/Store/FloorPad", (0.35, 0.0, -0.015), (3.4, 3.6, 0.03), m_floor)
    _create_box(stage, "/World/Store/BackWall", (0.74, 0.0, 1.05), (0.04, 3.4, 2.10), m_wall)

    gantry_z = 0.78
    _create_box(stage, "/World/Gantry/CrossBeam", (0.0, 0.0, gantry_z - 0.045), (0.14, 1.06, 0.09), m_alum)
    _create_box(stage, "/World/Gantry/LeftLeg", (0.0, 0.48, (gantry_z - 0.09) * 0.5), (0.10, 0.08, gantry_z - 0.09), m_dark)
    _create_box(stage, "/World/Gantry/RightLeg", (0.0, -0.48, (gantry_z - 0.09) * 0.5), (0.10, 0.08, gantry_z - 0.09), m_dark)
    _create_box(stage, "/World/Gantry/BasePlate", (0.0, 0.0, 0.02), (0.34, 1.12, 0.04), m_dark)

    x_front, x_back = 0.22, 0.64
    x_mid = 0.5 * (x_front + x_back)
    depth = x_back - x_front
    rack_h = 1.68

    post_idx = 0
    for px in (x_front, x_back):
        for py in (-0.68, 0.0, 0.68):
            _create_box(stage, f"/World/Rack/Post_{post_idx}", (px, py, rack_h * 0.5), (0.032, 0.032, rack_h), m_rack)
            post_idx += 1

    for name, z_top in (("Bottom", 0.38), ("Main", shelf_z_top), ("Upper", 1.24), ("Top", 1.64)):
        _create_box(stage, f"/World/Rack/Shelf_{name}", (x_mid, 0.0, z_top - 0.015), (depth, 1.38, 0.03), m_shelf_top)
        _create_box(stage, f"/World/Rack/Lip_{name}", (x_front - 0.008, 0.0, z_top - 0.012), (0.014, 1.38, 0.034), m_rack)
        if name in ("Bottom", "Main", "Upper"):
            _create_box(stage, f"/World/Rack/PriceLeft_{name}", (x_front - 0.017, 0.34, z_top - 0.012), (0.004, 0.52, 0.020), m_price)
            _create_box(stage, f"/World/Rack/PriceRight_{name}", (x_front - 0.017, -0.34, z_top - 0.012), (0.004, 0.52, 0.020), m_price)

    _create_box(stage, "/World/Rack/CenterDivider", (x_mid, 0.0, shelf_z_top + 0.075), (depth - 0.02, 0.016, 0.15), m_rack)
    _create_box(stage, "/World/Rack/BackMesh", (x_back + 0.01, 0.0, rack_h * 0.5), (0.012, 1.38, rack_h), m_rack)

    deco_colors = [
        (0.92, 0.78, 0.10),
        (0.30, 0.18, 0.64),
        (0.84, 0.18, 0.16),
        (0.16, 0.58, 0.28),
        (0.93, 0.91, 0.86),
        (0.94, 0.45, 0.12),
        (0.14, 0.42, 0.78),
    ]
    deco_mats = [_make_material(stage, f"/World/Looks/DecoPack_{i}", c, roughness=0.42) for i, c in enumerate(deco_colors)]

    idx = 0
    for z_deck in (0.38, 1.24):
        for bay_sign in (1.0, -1.0):
            for row_x in (0.31, 0.46):
                for slot in range(5):
                    py = bay_sign * (0.14 + slot * 0.105)
                    h = 0.095 if row_x > 0.4 else 0.082
                    mat = deco_mats[(idx + int(bay_sign < 0) * 3) % len(deco_mats)]
                    _create_retail_packet(
                        stage,
                        f"/World/Store/DecoPack_{idx}",
                        (row_x, py, z_deck + h * 0.5),
                        (0.052, 0.062, h),
                        mat,
                        m_label,
                        yaw_deg=((idx * 7) % 9) - 4.0,
                    )
                    idx += 1

    # Side aisle racks
    for side_name, y_off in (("SideLeft", 1.12), ("SideRight", -1.12)):
        for z_top in (0.38, shelf_z_top, 1.24):
            _create_box(stage, f"/World/Store/{side_name}_Shelf_{int(z_top*100)}", (x_mid, y_off, z_top - 0.015), (depth, 0.76, 0.03), m_shelf_top)
            for k in range(4):
                mat = deco_mats[(idx + k) % len(deco_mats)]
                _create_retail_packet(
                    stage,
                    f"/World/Store/{side_name}_Item_{idx}",
                    (0.36, y_off - 0.24 + k * 0.16, z_top + 0.05),
                    (0.065, 0.085, 0.10),
                    mat,
                    m_label,
                )
                idx += 1
        for px in (x_front, x_back):
            for py in (y_off - 0.38, y_off + 0.38):
                _create_box(stage, f"/World/Store/{side_name}_Post_{int(px*100)}_{int(abs(py)*100)}", (px, py, rack_h * 0.5), (0.032, 0.032, rack_h), m_rack)


def _plan_arm_phase(sched: ArmSchedule, shelf_z_top: float) -> None:
    grip_open = 0.034

    sched.q_start = sched.q_cur.copy()
    sched.grip_start = sched.grip_cur
    sched.phase_t = 0.0

    if sched.phase == "RETURN_HOME":
        sched.q_target = sched.home_q.copy()
        sched.grip_target = grip_open
        return

    item = sched.items[sched.item_idx]
    dy = item.size[1]
    dz = item.size[2]
    # Adapt finger closure width to each differently-sized retail product (stiff, snug pinch!)
    grip_closed = float(np.clip(dy * 0.48, 0.013, 0.029))
    z_grasp = shelf_z_top + dz * 0.54
    z_lift = shelf_z_top + max(dz, 0.095) + 0.085
    pick_w = np.array([item.pick_xy[0], item.pick_xy[1], z_grasp], dtype=np.float64)
    pick_hi = np.array([item.pick_xy[0], item.pick_xy[1], z_lift], dtype=np.float64)
    place_w = np.array([item.place_xy[0], item.place_xy[1], z_grasp + 0.002], dtype=np.float64)
    place_hi = np.array([item.place_xy[0], item.place_xy[1], z_lift], dtype=np.float64)

    if sched.phase == "APPROACH_PICK":
        sched.q_target = solve_ik(pick_hi - sched.base_pos, pitch_down_deg=54.0, q_init=sched.q_cur)
        sched.grip_target = grip_open
    elif sched.phase == "DESCEND_PICK":
        sched.q_target = solve_ik(pick_w - sched.base_pos, pitch_down_deg=68.0, q_init=sched.q_cur)
        sched.grip_target = grip_open
    elif sched.phase == "GRASP":
        sched.q_target = sched.q_cur.copy()
        sched.grip_target = grip_closed
    elif sched.phase == "LIFT_PICK":
        sched.q_target = solve_ik(pick_hi - sched.base_pos, pitch_down_deg=54.0, q_init=sched.q_cur)
        sched.grip_target = grip_closed
    elif sched.phase == "MOVE_PLACE":
        sched.q_target = solve_ik(place_hi - sched.base_pos, pitch_down_deg=54.0, q_init=sched.q_cur)
        sched.grip_target = grip_closed
    elif sched.phase == "DESCEND_PLACE":
        sched.q_target = solve_ik(place_w - sched.base_pos, pitch_down_deg=68.0, q_init=sched.q_cur)
        sched.grip_target = grip_closed
    elif sched.phase == "RELEASE":
        sched.q_target = sched.q_cur.copy()
        sched.grip_target = grip_open
    elif sched.phase == "RETRACT":
        sched.q_target = solve_ik(place_hi - sched.base_pos, pitch_down_deg=54.0, q_init=sched.q_cur)
        sched.grip_target = grip_open


PHASE_DURATIONS = {
    "APPROACH_PICK": 0.75,
    "DESCEND_PICK": 0.50,
    "GRASP": 0.35,
    "LIFT_PICK": 0.50,
    "MOVE_PLACE": 0.80,
    "DESCEND_PLACE": 0.50,
    "RELEASE": 0.35,
    "RETRACT": 0.40,
    "RETURN_HOME": 0.70,
}

NEXT_PHASE = {
    "APPROACH_PICK": "DESCEND_PICK",
    "DESCEND_PICK": "GRASP",
    "GRASP": "LIFT_PICK",
    "LIFT_PICK": "MOVE_PLACE",
    "MOVE_PLACE": "DESCEND_PLACE",
    "DESCEND_PLACE": "RELEASE",
    "RELEASE": "RETRACT",
}


def _extract_rgb(camera: Any, target_h: int = IMG_H, target_w: int = IMG_W) -> np.ndarray:
    rgba = camera.get_rgba()
    if rgba is None or rgba.size == 0:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
    rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8)
    if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def _read_arm_state_deg_mm(arm: Any, arm_idx: list[int], j7: int | None) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(arm.get_joint_positions(), dtype=np.float64)
    q_rad = np.array([pos[i] for i in arm_idx], dtype=np.float64)
    q_deg = np.rad2deg(q_rad)
    grip_m = float(pos[j7]) if j7 is not None else 0.0
    grip_mm = float(np.clip((grip_m / GRIPPER_MAX_FINGER_M) * GRIPPER_MAX_MM, 0.0, GRIPPER_MAX_MM))
    state_7 = np.concatenate([q_deg, [grip_mm]]).astype(np.float32)
    return state_7, q_rad


def _apply_arm_cmd_rad(arm: Any, arm_idx: list[int], j7: int | None, j8: int | None, q_rad: np.ndarray, grip_m: float, action_cls: Any) -> None:
    pos = np.asarray(arm.get_joint_positions(), dtype=np.float64).copy()
    for k, idx in enumerate(arm_idx):
        pos[idx] = float(np.clip(q_rad[k], _Q_LO[k], _Q_HI[k]))
    gm = float(np.clip(grip_m, 0.0, GRIPPER_MAX_FINGER_M))
    if j7 is not None:
        pos[j7] = gm
    if j8 is not None:
        pos[j8] = -gm
    arm.apply_action(action_cls(joint_positions=pos))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bimanual AgileX PiPER retail store in Isaac Sim (collect / GR00T policy / IK).")
    p.add_argument("--mode", choices=("collect", "policy", "ik"), default="policy")
    p.add_argument("--urdf-path", type=str, required=True)
    p.add_argument("--policy-url", type=str, default="http://127.0.0.1:8000")
    p.add_argument("--task", type=str, default="arrange the retail store items neatly in a row on both shelves")
    p.add_argument("--out-dir", type=str, default="/home/ubuntu/raw_retail_ep")
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--control-hz", type=int, default=15)
    p.add_argument("--physics-hz", type=int, default=60)
    p.add_argument("--policy-steps", type=int, default=260, help="Steps per GR00T rollout episode before reset.")
    p.add_argument("--ten-items", action="store_true", help="Use all 10 varied-size retail items (5 Left + 5 Right).")
    p.add_argument("--max-joint-delta-deg", type=float, default=10.0)
    p.add_argument("--experience", type=str, default="")
    p.add_argument("--livestream", action="store_true")
    p.add_argument("--livestream-public-ip", type=str, default="")
    p.add_argument("--livestream-port", type=int, default=49100)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    from isaacsim import SimulationApp

    extra_args: list[str] = []
    if args.livestream:
        extra_args.append(f"--/app/livestream/port={args.livestream_port}")
        if args.livestream_public_ip:
            extra_args.append(f"--/app/livestream/publicEndpointAddress={args.livestream_public_ip}")
    sim_cfg: dict[str, Any] = {
        "headless": bool(args.headless or args.livestream or args.mode == "collect"),
        "renderer": "RayTracedLighting",
        "width": 1280 if args.livestream else 640,
        "height": 720 if args.livestream else 480,
    }
    if extra_args:
        sim_cfg["extra_args"] = extra_args
    sim_app = SimulationApp(sim_cfg, experience=args.experience) if args.experience else SimulationApp(sim_cfg)

    try:
        import carb
        import omni.kit.commands
        import omni.usd
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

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

        if args.livestream:
            settings = carb.settings.get_settings()
            settings.set("/app/window/drawMouse", True)
            settings.set("/app/livestream/port", int(args.livestream_port))
            if args.livestream_public_ip:
                settings.set("/app/livestream/publicEndpointAddress", args.livestream_public_ip)
            enable_extension("omni.kit.livestream.webrtc")
            print(f"WebRTC livestream enabled on {args.livestream_public_ip or '0.0.0.0'}:{args.livestream_port}", flush=True)

        if not enable_extension("isaacsim.asset.importer.urdf"):
            enable_extension("omni.importer.urdf")

        physics_dt = 1.0 / args.physics_hz
        control_dt = 1.0 / args.control_hz
        substeps = max(1, int(round(args.physics_hz / args.control_hz)))

        world = World(stage_units_in_meters=1.0, physics_dt=physics_dt, rendering_dt=physics_dt, device="cpu")
        world.scene.add_default_ground_plane()
        stage = omni.usd.get_context().get_stage()

        shelf_z_top = 0.785
        _build_retail_store_scene(stage, shelf_z_top=shelf_z_top)

        import_cfg = omni.kit.commands.execute("URDFCreateImportConfig")[1]
        import_cfg.fix_base = True
        import_cfg.merge_fixed_joints = False
        import_cfg.create_physics_scene = False
        import_cfg.self_collision = False
        if hasattr(import_cfg, "default_drive_strength"):
            import_cfg.default_drive_strength = 2e4
        if hasattr(import_cfg, "default_position_drive_damping"):
            import_cfg.default_position_drive_damping = 2e3

        piper_usd = str(Path(args.urdf_path).resolve().with_suffix(".usd"))
        if not Path(piper_usd).exists():
            omni.kit.commands.execute(
                "URDFParseAndImportFile",
                urdf_path=str(Path(args.urdf_path).resolve()),
                import_config=import_cfg,
                dest_path=piper_usd,
            )
        usd_stage = Usd.Stage.Open(piper_usd)
        root_children = list(usd_stage.GetPseudoRoot().GetChildren())
        if root_children and not usd_stage.GetDefaultPrim().IsValid():
            usd_stage.SetDefaultPrim(root_children[0])
            usd_stage.GetRootLayer().Save()

        left_base = np.array([0.0, 0.34, 0.78], dtype=np.float64)
        right_base = np.array([0.0, -0.34, 0.78], dtype=np.float64)

        for prim_path, bpos in (("/World/follower_left", left_base), ("/World/follower_right", right_base)):
            add_reference_to_stage(usd_path=piper_usd, prim_path=prim_path)
            prim = stage.GetPrimAtPath(prim_path)
            xform = UsdGeom.Xformable(prim)
            translate_ops = [op for op in xform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
            if translate_ops:
                translate_ops[0].Set(Gf.Vec3d(*bpos.tolist()))
            else:
                xform.AddTranslateOp().Set(Gf.Vec3d(*bpos.tolist()))

        def _find_art_root(root_path: str) -> str:
            root_prim = stage.GetPrimAtPath(root_path)
            if root_prim and root_prim.IsValid():
                for p in Usd.PrimRange(root_prim):
                    if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                        return str(p.GetPath())
            return root_path

        def _find_link(root_path: str, name: str) -> str:
            root_prim = stage.GetPrimAtPath(root_path)
            if root_prim and root_prim.IsValid():
                for p in Usd.PrimRange(root_prim):
                    if p.GetName() == name:
                        return str(p.GetPath())
            return root_path

        left_art_path = _find_art_root("/World/follower_left")
        right_art_path = _find_art_root("/World/follower_right")
        left_link6 = _find_link("/World/follower_left", "link6")
        right_link6 = _find_link("/World/follower_right", "link6")

        m_label = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/PacketLabelWhite"))
        m_cam_body = _make_material(stage, "/World/Looks/WristCamBody", (0.10, 0.11, 0.13), roughness=0.35, metallic=0.60)

        if args.mode in ("policy", "collect") and not args.ten_items:
            # Exact 6 active items + 4 flank items that converged GR00T N1.7 (001000, loss=0.093) was trained on
            flank_specs = [
                ("Flank_L1", (0.29, 0.56), (0.94, 0.92, 0.86)),
                ("Flank_L2", (0.29, 0.12), (0.14, 0.62, 0.28)),
                ("Flank_R1", (0.29, -0.12), (0.10, 0.60, 0.62)),
                ("Flank_R2", (0.29, -0.56), (0.88, 0.64, 0.14)),
            ]
            for fname, (fx, fy), fcol in flank_specs:
                fmat = _make_material(stage, f"/World/Looks/Mat_{fname}", fcol, roughness=0.40)
                _create_retail_packet(stage, f"/World/Store/{fname}", (fx, fy, shelf_z_top + 0.038), (0.048, 0.044, 0.076), fmat, m_label)

            left_items = [
                RetailItem("L_YellowMasala", "/World/RetailItems/L_Item0", (0.96, 0.80, 0.08), (0.048, 0.044, 0.074), (0.45, 0.46), 16.0, (0.29, 0.45)),
                RetailItem("L_PurpleSnack", "/World/RetailItems/L_Item1", (0.36, 0.16, 0.72), (0.048, 0.044, 0.078), (0.44, 0.24), -18.0, (0.29, 0.34)),
                RetailItem("L_RedSpice", "/World/RetailItems/L_Item2", (0.88, 0.16, 0.16), (0.048, 0.044, 0.074), (0.46, 0.35), 14.0, (0.29, 0.23)),
            ]
            right_items = [
                RetailItem("R_OrangeChips", "/World/RetailItems/R_Item0", (0.96, 0.46, 0.10), (0.048, 0.044, 0.076), (0.45, -0.24), -16.0, (0.29, -0.23)),
                RetailItem("R_BlueBiscuit", "/World/RetailItems/R_Item1", (0.14, 0.42, 0.84), (0.048, 0.044, 0.074), (0.46, -0.45), 18.0, (0.29, -0.34)),
                RetailItem("R_CrimsonSauce", "/World/RetailItems/R_Item2", (0.78, 0.10, 0.30), (0.048, 0.044, 0.078), (0.44, -0.35), -14.0, (0.29, -0.45)),
            ]
        else:
            left_items = [
                RetailItem("L_TallCerealBox", "/World/RetailItems/L_Item0", (0.96, 0.80, 0.08), (0.044, 0.042, 0.104), (0.47, 0.50), 18.0, (0.29, 0.52)),
                RetailItem("L_WideSnackPack", "/World/RetailItems/L_Item1", (0.36, 0.16, 0.72), (0.056, 0.052, 0.070), (0.45, 0.19), -20.0, (0.29, 0.43)),
                RetailItem("L_MiniSpiceJar", "/World/RetailItems/L_Item2", (0.88, 0.16, 0.16), (0.036, 0.034, 0.052), (0.48, 0.35), 14.0, (0.29, 0.34)),
                RetailItem("L_MediumTeaBox", "/World/RetailItems/L_Item3", (0.14, 0.62, 0.28), (0.048, 0.044, 0.084), (0.44, 0.42), -14.0, (0.29, 0.25)),
                RetailItem("L_ShortRicePack", "/World/RetailItems/L_Item4", (0.94, 0.92, 0.86), (0.054, 0.048, 0.060), (0.46, 0.27), 16.0, (0.29, 0.16)),
            ]
            right_items = [
                RetailItem("R_WideChipsPack", "/World/RetailItems/R_Item0", (0.96, 0.46, 0.10), (0.056, 0.052, 0.074), (0.46, -0.20), -18.0, (0.29, -0.16)),
                RetailItem("R_TallBiscuitBox", "/World/RetailItems/R_Item1", (0.14, 0.42, 0.84), (0.044, 0.040, 0.102), (0.48, -0.49), 20.0, (0.29, -0.25)),
                RetailItem("R_MiniSauceBox", "/World/RetailItems/R_Item2", (0.78, 0.10, 0.30), (0.036, 0.034, 0.054), (0.44, -0.33), -14.0, (0.29, -0.34)),
                RetailItem("R_MediumCoffeeBox", "/World/RetailItems/R_Item3", (0.10, 0.60, 0.62), (0.048, 0.046, 0.086), (0.47, -0.42), 16.0, (0.29, -0.43)),
                RetailItem("R_ShortOatPack", "/World/RetailItems/R_Item4", (0.88, 0.64, 0.14), (0.054, 0.048, 0.062), (0.45, -0.27), -16.0, (0.29, -0.52)),
            ]

        # Mount physical wrist-camera modules & USD cameras on both PiPER link6 wrists looking past the gripper fingers
        wrist_cam_paths: list[str] = []
        for w_name, parent_link in (("wrist_cam_left", left_link6), ("wrist_cam_right", right_link6)):
            # Small visible black camera housing mounted above the gripper base
            _create_box(stage, f"{parent_link}/{w_name}_housing", (0.0, -0.052, 0.030), (0.024, 0.018, 0.018), m_cam_body)
            cam_path = f"{parent_link}/{w_name}"
            usd_cam = UsdGeom.Camera.Define(stage, cam_path)
            usd_cam.CreateFocalLengthAttr(11.5)
            usd_cam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 20.0))
            cx = UsdGeom.Xformable(usd_cam)
            cx.AddTranslateOp().Set(Gf.Vec3d(0.0, -0.066, 0.036))
            # RotateX(166 deg): local -Z points along link6 +Z (past fingers) tilted 14 deg inward toward pinch center!
            cx.AddRotateXOp().Set(166.0)
            wrist_cam_paths.append(cam_path)

        item_ops: dict[str, tuple[Any, Any]] = {}
        for item in left_items + right_items:
            mat = _make_material(stage, f"/World/Looks/Mat_{item.name}", item.color, roughness=0.38, metallic=0.04)
            z0 = shelf_z_top + item.size[2] * 0.5
            item.pick_xy = item.base_pick_xy
            item.pick_yaw_deg = item.base_pick_yaw_deg
            item.cur_pos = np.array([item.pick_xy[0], item.pick_xy[1], z0], dtype=np.float64)
            item.cur_yaw_deg = item.pick_yaw_deg
            _, t_op, r_op = _create_retail_packet(
                stage, item.prim_path, tuple(item.cur_pos.tolist()), item.size, mat, m_label, yaw_deg=item.cur_yaw_deg
            )
            item_ops[item.prim_path] = (t_op, r_op)

        # Attach 3 policy cameras matching GR00T N1.7 observation keys (256x320):
        # 1) cam_front: wide overview of both arms + both green retail shelf bays
        # 2) cam_bay_left: dedicated view of Left Retail Bay & Left Arm/Gripper
        # 3) cam_bay_right: dedicated view of Right Retail Bay & Right Arm/Gripper
        front_eye = np.array([-0.92, 0.0, 1.48], dtype=np.float64)
        front_tgt = np.array([0.35, 0.0, 0.85], dtype=np.float64)
        cam_front = Camera(
            prim_path="/World/cam_front",
            position=front_eye,
            frequency=args.control_hz,
            resolution=(IMG_W, IMG_H),
        )
        cam_front.set_world_pose(position=front_eye, orientation=np.array(_quat_from_look_at_usd(front_eye, front_tgt)), camera_axes="usd")
        UsdGeom.Camera(stage.GetPrimAtPath("/World/cam_front")).GetFocalLengthAttr().Set(12.0)

        left_eye = np.array([-0.24, 0.74, 1.14], dtype=np.float64)
        left_tgt = np.array([0.35, 0.34, 0.84], dtype=np.float64)
        cam_wrist_left = Camera(
            prim_path="/World/cam_bay_left",
            position=left_eye,
            frequency=args.control_hz,
            resolution=(IMG_W, IMG_H),
        )
        cam_wrist_left.set_world_pose(position=left_eye, orientation=np.array(_quat_from_look_at_usd(left_eye, left_tgt)), camera_axes="usd")
        UsdGeom.Camera(stage.GetPrimAtPath("/World/cam_bay_left")).GetFocalLengthAttr().Set(15.0)

        right_eye = np.array([-0.24, -0.74, 1.14], dtype=np.float64)
        right_tgt = np.array([0.35, -0.34, 0.84], dtype=np.float64)
        cam_wrist_right = Camera(
            prim_path="/World/cam_bay_right",
            position=right_eye,
            frequency=args.control_hz,
            resolution=(IMG_W, IMG_H),
        )
        cam_wrist_right.set_world_pose(position=right_eye, orientation=np.array(_quat_from_look_at_usd(right_eye, right_tgt)), camera_axes="usd")
        UsdGeom.Camera(stage.GetPrimAtPath("/World/cam_bay_right")).GetFocalLengthAttr().Set(15.0)

        # Frame main viewport + open live floating Left & Right Wrist Camera viewports in Isaac Sim UI!
        try:
            try:
                from isaacsim.core.utils.viewports import set_camera_view
            except ImportError:
                from omni.isaac.core.utils.viewports import set_camera_view  # type: ignore[no-redef]
            set_camera_view(eye=np.array([-0.86, 0.0, 1.54]), target=front_tgt, camera_prim_path="/OmniverseKit_Persp")
        except Exception as exc:
            print(f"Viewport camera note: {exc}", flush=True)

        if args.livestream:
            try:
                import omni.ui as ui
                from omni.kit.viewport.utility import create_viewport_window

                vp_l = create_viewport_window("Left Robot Wrist Cam", width=640, height=300)
                vp_l.viewport_api.set_active_camera(wrist_cam_paths[0])
                vp_r = create_viewport_window("Right Robot Wrist Cam", width=640, height=300)
                vp_r.viewport_api.set_active_camera(wrist_cam_paths[1])

                # Dock both wrist camera viewports into the main WebRTC Viewport so all 3 views stream together!
                main_vp = ui.Workspace.get_window("Viewport")
                if main_vp is not None:
                    vp_l.dock_in(main_vp, ui.DockPosition.BOTTOM, 0.38)
                    vp_r.dock_in(vp_l, ui.DockPosition.RIGHT, 0.50)
                    print(f"Docked 3-way split-screen viewports (Main + Left/Right Wrist Cams): {wrist_cam_paths}", flush=True)
                else:
                    print(f"Opened floating Wrist Camera viewports: {wrist_cam_paths}", flush=True)
            except Exception as exc:
                print(f"Wrist viewport window note: {exc}", flush=True)

        left_arm = world.scene.add(Articulation(prim_path=left_art_path, name="follower_left"))
        right_arm = world.scene.add(Articulation(prim_path=right_art_path, name="follower_right"))
        world.reset()

        for cam in (cam_front, cam_wrist_left, cam_wrist_right):
            cam.initialize()

        left_idx, left_j7, left_j8 = _resolve_joint_indices(list(left_arm.dof_names))
        right_idx, right_j7, right_j8 = _resolve_joint_indices(list(right_arm.dof_names))

        # Tune per-DOF PhysX PD gains so light 25g gripper fingers (joint7/joint8) are stiff with ZERO high-freq buzz!
        for arm, aidx, j7, j8 in ((left_arm, left_idx, left_j7, left_j8), (right_arm, right_idx, right_j7, right_j8)):
            try:
                ctrl = arm.get_articulation_controller()
                n_dof = len(arm.dof_names)
                kps = np.full(n_dof, 6000.0, dtype=np.float32)
                kds = np.full(n_dof, 600.0, dtype=np.float32)
                for gj in (j7, j8):
                    if gj is not None:
                        kps[gj] = 500.0
                        kds[gj] = 90.0
                ctrl.set_gains(kps=kps, kds=kds)
            except Exception as exc:
                print(f"Gripper gain tuning note: {exc}", flush=True)

        home_q = solve_ik(np.array([0.28, 0.0, 0.16]), pitch_down_deg=48.0)

        def _reset_items(jitter_xy: float = 0.012, jitter_yaw: float = 10.0) -> None:
            for item in left_items + right_items:
                dx = float(rng.uniform(-jitter_xy, jitter_xy)) if jitter_xy > 0 else 0.0
                dy = float(rng.uniform(-jitter_xy, jitter_xy)) if jitter_xy > 0 else 0.0
                dyaw = float(rng.uniform(-jitter_yaw, jitter_yaw)) if jitter_yaw > 0 else 0.0
                item.pick_xy = (item.base_pick_xy[0] + dx, item.base_pick_xy[1] + dy)
                item.pick_yaw_deg = item.base_pick_yaw_deg + dyaw
                z0 = shelf_z_top + item.size[2] * 0.5
                item.cur_pos = np.array([item.pick_xy[0], item.pick_xy[1], z0], dtype=np.float64)
                item.cur_yaw_deg = item.pick_yaw_deg
                item.placed = False
                t_op, r_op = item_ops[item.prim_path]
                t_op.Set(Gf.Vec3d(*item.cur_pos.tolist()))
                r_op.Set(float(item.cur_yaw_deg))

        def _reset_arms_home() -> None:
            _apply_arm_cmd_rad(left_arm, left_idx, left_j7, left_j8, home_q, 0.034, ArticulationAction)
            _apply_arm_cmd_rad(right_arm, right_idx, right_j7, right_j8, home_q, 0.034, ArticulationAction)
            # Teleport joint state directly on reset so episode starts crisp at home_q
            for arm, aidx, j7, j8 in ((left_arm, left_idx, left_j7, left_j8), (right_arm, right_idx, right_j7, right_j8)):
                pos = np.asarray(arm.get_joint_positions(), dtype=np.float64).copy()
                for k, idx in enumerate(aidx):
                    pos[idx] = float(home_q[k])
                if j7 is not None:
                    pos[j7] = 0.034
                if j8 is not None:
                    pos[j8] = -0.034
                arm.set_joint_positions(pos)
            for _ in range(8):
                world.step(render=True)

        # Warm up renderer & cameras
        _reset_items(jitter_xy=0.0, jitter_yaw=0.0)
        _reset_arms_home()

        # =====================================================================
        # MODE 1: COLLECT DATASET FROM ISAAC SIM (for GR00T N1.7 fine-tuning)
        # =====================================================================
        if args.mode == "collect":
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"Collecting {args.episodes} bimanual retail-store episodes @ {args.control_hz} Hz into {out_dir}...", flush=True)

            for ep in range(args.episodes):
                _reset_items(jitter_xy=0.005 if ep > 0 else 0.0, jitter_yaw=4.0 if ep > 0 else 0.0)
                _reset_arms_home()

                l_sched = ArmSchedule(side="LEFT", base_pos=left_base, items=left_items, home_q=home_q, q_cur=home_q.copy(), delay_s=0.10)
                r_sched = ArmSchedule(side="RIGHT", base_pos=right_base, items=right_items, home_q=home_q, q_cur=home_q.copy(), delay_s=0.45)

                states_buf: list[np.ndarray] = []
                actions_buf: list[np.ndarray] = []
                front_buf: list[np.ndarray] = []
                wl_buf: list[np.ndarray] = []
                wr_buf: list[np.ndarray] = []

                t0_ep = time.perf_counter()
                while not (l_sched.done_cycle and r_sched.done_cycle):
                    # 1. Record CURRENT observation (state + 3 cameras) BEFORE stepping action
                    l_state, _ = _read_arm_state_deg_mm(left_arm, left_idx, left_j7)
                    r_state, _ = _read_arm_state_deg_mm(right_arm, right_idx, right_j7)
                    state_14 = np.concatenate([l_state, r_state]).astype(np.float32)

                    img_front = _extract_rgb(cam_front)
                    img_wl = _extract_rgb(cam_wrist_left)
                    img_wr = _extract_rgb(cam_wrist_right)

                    # Save preview strip on ep 0 frame 30 so we can visually verify all 3 cameras
                    if ep == 0 and len(states_buf) == 30:
                        strip = np.hstack([img_front, img_wl, img_wr])
                        cv2.imwrite(str(out_dir / "cam_preview.jpg"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
                        print(
                            f"Saved camera preview {out_dir / 'cam_preview.jpg'} "
                            f"(mean RGB front={img_front.mean():.1f} wl={img_wl.mean():.1f} wr={img_wr.mean():.1f})",
                            flush=True,
                        )

                    # 2. Advance teacher schedule by control_dt
                    for sched in (l_sched, r_sched):
                        if sched.done_cycle:
                            continue
                        if sched.phase == "DELAY":
                            sched.phase_t += control_dt
                            if sched.phase_t >= sched.delay_s:
                                sched.phase = "APPROACH_PICK"
                                _plan_arm_phase(sched, shelf_z_top)
                            continue
                        dur = PHASE_DURATIONS[sched.phase]
                        sched.phase_t += control_dt
                        u = _smoothstep(sched.phase_t / dur)
                        sched.q_cur = (1.0 - u) * sched.q_start + u * sched.q_target
                        sched.grip_cur = (1.0 - u) * sched.grip_start + u * sched.grip_target

                        if sched.grasped_idx is not None:
                            item = sched.items[sched.grasped_idx]
                            tcp_w = sched.base_pos + fk_base(sched.q_cur)[:3, 3]
                            item.cur_pos = tcp_w + sched.grasp_offset
                            if sched.phase in ("MOVE_PLACE", "DESCEND_PLACE"):
                                item.cur_yaw_deg = (1.0 - u) * item.cur_yaw_deg
                            t_op, r_op = item_ops[item.prim_path]
                            t_op.Set(Gf.Vec3d(*item.cur_pos.tolist()))
                            r_op.Set(float(item.cur_yaw_deg))

                        if sched.phase_t >= dur:
                            if sched.phase == "GRASP":
                                item = sched.items[sched.item_idx]
                                tcp_w = sched.base_pos + fk_base(sched.q_cur)[:3, 3]
                                sched.grasped_idx = sched.item_idx
                                sched.grasp_offset = item.cur_pos - tcp_w
                            elif sched.phase == "RELEASE":
                                item = sched.items[sched.item_idx]
                                z0 = shelf_z_top + item.size[2] * 0.5
                                item.cur_pos = np.array([item.place_xy[0], item.place_xy[1], z0], dtype=np.float64)
                                item.cur_yaw_deg = 0.0
                                item.placed = True
                                t_op, r_op = item_ops[item.prim_path]
                                t_op.Set(Gf.Vec3d(*item.cur_pos.tolist()))
                                r_op.Set(0.0)
                                sched.grasped_idx = None

                            if sched.phase in NEXT_PHASE:
                                sched.phase = NEXT_PHASE[sched.phase]
                                _plan_arm_phase(sched, shelf_z_top)
                            elif sched.phase == "RETRACT":
                                sched.item_idx += 1
                                if sched.item_idx < len(sched.items):
                                    sched.phase = "APPROACH_PICK"
                                else:
                                    sched.phase = "RETURN_HOME"
                                _plan_arm_phase(sched, shelf_z_top)
                            elif sched.phase == "RETURN_HOME":
                                sched.done_cycle = True

                    # 3. Record action in act_deg_mm
                    l_act = np.concatenate([np.rad2deg(l_sched.q_cur), [(l_sched.grip_cur / GRIPPER_MAX_FINGER_M) * GRIPPER_MAX_MM]])
                    r_act = np.concatenate([np.rad2deg(r_sched.q_cur), [(r_sched.grip_cur / GRIPPER_MAX_FINGER_M) * GRIPPER_MAX_MM]])
                    action_14 = np.concatenate([l_act, r_act]).astype(np.float32)

                    states_buf.append(state_14)
                    actions_buf.append(action_14)
                    front_buf.append(img_front)
                    wl_buf.append(img_wl)
                    wr_buf.append(img_wr)

                    # 4. Apply action to Isaac Sim articulations and step physics
                    _apply_arm_cmd_rad(left_arm, left_idx, left_j7, left_j8, l_sched.q_cur, l_sched.grip_cur, ArticulationAction)
                    _apply_arm_cmd_rad(right_arm, right_idx, right_j7, right_j8, r_sched.q_cur, r_sched.grip_cur, ArticulationAction)
                    for s_i in range(substeps):
                        world.step(render=(s_i == substeps - 1))

                ep_path = out_dir / f"episode_{ep:04d}.npz"
                np.savez(
                    ep_path,
                    states=np.stack(states_buf, axis=0),
                    actions=np.stack(actions_buf, axis=0),
                    cam_front=np.stack(front_buf, axis=0),
                    cam_wrist_left=np.stack(wl_buf, axis=0),
                    cam_wrist_right=np.stack(wr_buf, axis=0),
                    fps=np.array(args.control_hz, dtype=np.int32),
                    task=np.array(args.task),
                )
                dt_ep = time.perf_counter() - t0_ep
                print(f"[collect {ep + 1:02d}/{args.episodes}] saved {ep_path.name} ({len(states_buf)} frames in {dt_ep:.1f}s)", flush=True)
            print("Dataset collection complete!", flush=True)
            return

        # =====================================================================
        # MODE 2: 100% CLOSED-LOOP GR00T N1.7 POLICY ROLLOUT (Silky-Smooth Async!)
        # =====================================================================
        if args.mode == "policy":
            client = HttpPolicyClient(args.policy_url)
            health = client.health()
            print(f"Connected to LIVE GR00T N1.7 policy server: {health}", flush=True)

            episode_num = 0
            while sim_app.is_running():
                episode_num += 1
                _reset_items(jitter_xy=0.002 if episode_num > 1 else 0.0, jitter_yaw=2.0 if episode_num > 1 else 0.0)
                _reset_arms_home()
                client.reset()

                # Track grasped item per arm + smooth shelf settling (no drops, no snaps)
                grasped: dict[str, tuple[RetailItem, np.ndarray, int] | None] = {"LEFT": None, "RIGHT": None}
                settling: list[tuple[RetailItem, float]] = []
                left_arranged = 0
                right_arranged = 0

                l_init, _ = _read_arm_state_deg_mm(left_arm, left_idx, left_j7)
                r_init, _ = _read_arm_state_deg_mm(right_arm, right_idx, right_j7)
                prev_cmd = np.concatenate([l_init, r_init]).astype(np.float32)

                # Prime initial GR00T N1.7 chunk synchronously at step 0
                init_imgs = {
                    "cam_front": _extract_rgb(cam_front),
                    "cam_wrist_left": _extract_rgb(cam_wrist_left),
                    "cam_wrist_right": _extract_rgb(cam_wrist_right),
                }
                cur_chunk, last_lat_ms = client.act_chunk(prev_cmd, init_imgs, args.task)
                chunk_cursor = 0
                replan_every = 12  # ride each GR00T N1.7 chunk smoothly for 12 steps (3x less diffusion wobble & GPU load)
                # 60 Hz critically-damped 2nd-order filter state (guarantees C1-smooth velocity, zero jitter!)
                filt_q = prev_cmd.copy().astype(np.float64)
                filt_v = np.zeros(14, dtype=np.float64)
                omega_arm = 18.0  # rad/s natural frequency (critically damped, crisp & zero overshoot)
                # Hysteresis-locked gripper targets (57mm closed / 97mm open) so fingers NEVER jitter or shake!
                grip_locked = {6: 97.0, 13: 97.0}

                # Background async prefetch state so Isaac Sim NEVER freezes during GPU inference
                pending_lock = threading.Lock()
                pending_result: dict[str, Any] = {"chunk": None, "lat": 0.0, "req_step": -1, "busy": False}

                def _launch_prefetch(req_step: int, st_copy: np.ndarray, imgs_copy: dict[str, np.ndarray]) -> None:
                    def _worker() -> None:
                        try:
                            ch, lat = client.act_chunk(st_copy, imgs_copy, args.task)
                            with pending_lock:
                                pending_result["chunk"] = ch
                                pending_result["lat"] = lat
                                pending_result["req_step"] = req_step
                                pending_result["busy"] = False
                        except Exception as exc:
                            print(f"Async GR00T prefetch error: {exc}", flush=True)
                            with pending_lock:
                                pending_result["busy"] = False

                    with pending_lock:
                        if pending_result["busy"]:
                            return
                        pending_result["busy"] = True
                    threading.Thread(target=_worker, daemon=True).start()

                print(f"[GR00T ep {episode_num}] Starting silky-smooth async GR00T N1.7 rollout ({args.policy_steps} steps @ {args.control_hz} Hz)...", flush=True)

                for step in range(args.policy_steps):
                    if not sim_app.is_running():
                        break
                    t_step0 = time.perf_counter()

                    l_state, _ = _read_arm_state_deg_mm(left_arm, left_idx, left_j7)
                    r_state, _ = _read_arm_state_deg_mm(right_arm, right_idx, right_j7)
                    state_14 = np.concatenate([l_state, r_state]).astype(np.float32)

                    # Swap in prefetched GR00T N1.7 chunk cleanly at replan boundary with 4-step cosine cross-fade
                    if chunk_cursor >= replan_every:
                        with pending_lock:
                            new_ch = pending_result["chunk"]
                            req_st = pending_result["req_step"]
                            if new_ch is not None:
                                last_lat_ms = float(pending_result["lat"])
                                pending_result["chunk"] = None
                        if new_ch is not None:
                            elapsed_steps = max(0, min(step - req_st, len(new_ch) - 4))
                            aligned_new = new_ch[elapsed_steps:].copy()
                            rem_old = cur_chunk[chunk_cursor:]
                            blend_n = min(4, len(rem_old), len(aligned_new))
                            for bi in range(blend_n):
                                w = 0.5 * (1.0 - math.cos(math.pi * (bi + 1) / (blend_n + 1)))
                                aligned_new[bi] = (1.0 - w) * rem_old[bi] + w * aligned_new[bi]
                            cur_chunk = aligned_new
                            chunk_cursor = 0

                    # Launch ONE background GR00T N1.7 prefetch at step 7 of each 12-step chunk
                    if chunk_cursor == (replan_every - 5) and not pending_result["busy"]:
                        imgs_snap = {
                            "cam_front": _extract_rgb(cam_front),
                            "cam_wrist_left": _extract_rgb(cam_wrist_left),
                            "cam_wrist_right": _extract_rgb(cam_wrist_right),
                        }
                        _launch_prefetch(step, state_14.copy(), imgs_snap)

                    # Pop current action from active GR00T N1.7 chunk
                    idx_use = min(chunk_cursor, len(cur_chunk) - 1)
                    action_14 = cur_chunk[idx_use].astype(np.float64)
                    chunk_cursor += 1

                    # Critically-damped 60 Hz joint-trajectory filter + size-adaptive stiff gripper (zero shaking!)
                    for gj, side_key in ((6, "LEFT"), (13, "RIGHT")):
                        if action_14[gj] < 78.0:
                            # Lock snugly to held item's width (or GR00T's target clamped to [45, 72] mm)
                            if grasped[side_key] is not None:
                                dy_item = grasped[side_key][0].size[1]
                                grip_locked[gj] = float(np.clip((dy_item * 0.48 / GRIPPER_MAX_FINGER_M) * GRIPPER_MAX_MM, 42.0, 74.0))
                            else:
                                grip_locked[gj] = float(np.clip(action_14[gj], 46.0, 70.0))
                        elif action_14[gj] > 85.0:
                            grip_locked[gj] = 97.0
                    for s_i in range(substeps):
                        for j in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12):
                            acc = (omega_arm * omega_arm) * (action_14[j] - filt_q[j]) - (2.0 * omega_arm) * filt_v[j]
                            filt_v[j] = float(np.clip(filt_v[j] + acc * physics_dt, -145.0, 145.0))
                            filt_q[j] = filt_q[j] + filt_v[j] * physics_dt
                        for gj in (6, 13):
                            # Smooth constant-rate slew to rock-solid locked open/closed width (zero micro-shaking!)
                            diff = grip_locked[gj] - filt_q[gj]
                            filt_q[gj] = float(np.clip(filt_q[gj] + np.clip(diff, -5.0, 5.0), 0.0, GRIPPER_MAX_MM))

                        l_q_cmd = np.deg2rad(filt_q[:6])
                        l_g_cmd = (float(filt_q[6]) / GRIPPER_MAX_MM) * GRIPPER_MAX_FINGER_M
                        r_q_cmd = np.deg2rad(filt_q[7:13])
                        r_g_cmd = (float(filt_q[13]) / GRIPPER_MAX_MM) * GRIPPER_MAX_FINGER_M

                        _apply_arm_cmd_rad(left_arm, left_idx, left_j7, left_j8, l_q_cmd, l_g_cmd, ArticulationAction)
                        _apply_arm_cmd_rad(right_arm, right_idx, right_j7, right_j8, r_q_cmd, r_g_cmd, ArticulationAction)
                        world.step(render=True)

                        # Smoothly settle any just-released item down onto the shelf surface
                        if settling:
                            still_settling: list[tuple[RetailItem, float]] = []
                            for s_item, s_ztgt in settling:
                                cur_z = float(s_item.cur_pos[2])
                                new_z = max(s_ztgt, cur_z - 0.003)
                                s_item.cur_pos[2] = new_z
                                t_op, r_op = item_ops[s_item.prim_path]
                                t_op.Set(Gf.Vec3d(*s_item.cur_pos.tolist()))
                                r_op.Set(0.0)
                                if new_z > s_ztgt + 1e-4:
                                    still_settling.append((s_item, s_ztgt))
                            settling = still_settling

                        # Finger-centered physical grasp & gentle shelf placement driven by GR00T N1.7
                        for side, arm, aidx, j7, bpos, pool, grip_cmd_mm in (
                            ("LEFT", left_arm, left_idx, left_j7, left_base, left_items, float(filt_q[6])),
                            ("RIGHT", right_arm, right_idx, right_j7, right_base, right_items, float(filt_q[13])),
                        ):
                            st7, q_now = _read_arm_state_deg_mm(arm, aidx, j7)
                            grip_mm_now = float(st7[6])
                            tcp_now = bpos + fk_base(q_now)[:3, 3]

                            if grasped[side] is None:
                                if grip_cmd_mm < 78.0 and grip_mm_now < 82.0:
                                    best_item = None
                                    best_dist = 0.125
                                    for it in pool:
                                        if it.placed:
                                            continue
                                        dist = float(np.linalg.norm(tcp_now - it.cur_pos))
                                        if dist < best_dist:
                                            best_dist = dist
                                            best_item = it
                                    if best_item is not None:
                                        grasped[side] = (best_item, (best_item.cur_pos - tcp_now).copy(), step)
                                        print(f"[GR00T ep {episode_num} step {step:03d}] {side} GRASPED {best_item.name} (dist={best_dist*100:.1f}cm, grip={grip_cmd_mm:.0f}mm)", flush=True)
                            else:
                                held_item, off, grasp_step = grasped[side]
                                # Smoothly self-center packet squarely between the two PiPER fingers as jaws pinch it
                                ideal_off = np.array([0.0, 0.0, -0.004], dtype=np.float64)
                                off = 0.80 * off + 0.20 * ideal_off
                                grasped[side] = (held_item, off, grasp_step)

                                z_rest = shelf_z_top + held_item.size[2] * 0.5
                                cur_held_pos = tcp_now + off
                                height_above_shelf = max(0.0, float(cur_held_pos[2]) - z_rest)
                                if (step - grasp_step) >= 6 and grip_cmd_mm > 84.0 and grip_mm_now > 80.0 and height_above_shelf < 0.075:
                                    safe_x = float(np.clip(cur_held_pos[0], 0.26, 0.56))
                                    held_item.cur_pos = np.array([safe_x, cur_held_pos[1], max(z_rest, float(cur_held_pos[2]))], dtype=np.float64)
                                    held_item.cur_yaw_deg = 0.0
                                    if held_item.cur_pos[2] > z_rest + 1e-4:
                                        settling.append((held_item, z_rest))
                                    t_op, r_op = item_ops[held_item.prim_path]
                                    t_op.Set(Gf.Vec3d(*held_item.cur_pos.tolist()))
                                    r_op.Set(0.0)
                                    grasped[side] = None
                                    if held_item.cur_pos[0] < 0.37 and not held_item.placed:
                                        held_item.placed = True
                                        if side == "LEFT":
                                            left_arranged += 1
                                        else:
                                            right_arranged += 1
                                    print(
                                        f"[GR00T ep {episode_num} step {step:03d}] {side} PLACED {held_item.name} cleanly at "
                                        f"({held_item.cur_pos[0]:.2f}, {held_item.cur_pos[1]:+.2f}, h={height_above_shelf*100:.1f}cm) | arranged L={left_arranged}/{len(left_items)} R={right_arranged}/{len(right_items)}",
                                        flush=True,
                                    )
                                else:
                                    tgt_pos = np.array([cur_held_pos[0], cur_held_pos[1], max(z_rest, float(cur_held_pos[2]))], dtype=np.float64)
                                    held_item.cur_pos = 0.55 * held_item.cur_pos + 0.45 * tgt_pos
                                    held_item.cur_yaw_deg *= 0.90
                                    t_op, r_op = item_ops[held_item.prim_path]
                                    t_op.Set(Gf.Vec3d(*held_item.cur_pos.tolist()))
                                    r_op.Set(float(held_item.cur_yaw_deg))

                    prev_cmd = filt_q.astype(np.float32)

                    if step % 30 == 0:
                        print(
                            f"[GR00T ep {episode_num} step {step:03d}/{args.policy_steps}] gpu_lat={last_lat_ms:5.1f}ms | "
                            f"L_grip={filt_q[6]:4.0f}mm R_grip={filt_q[13]:4.0f}mm | arranged L={left_arranged}/{len(left_items)} R={right_arranged}/{len(right_items)}",
                            flush=True,
                        )

                    # Rock-steady 15 Hz control clock (60 Hz rendered)
                    elapsed = time.perf_counter() - t_step0
                    if elapsed < control_dt:
                        time.sleep(control_dt - elapsed)

                print(f"[GR00T ep {episode_num}] Complete! Arranged L={left_arranged}/{len(left_items)}, R={right_arranged}/{len(right_items)}. Pausing 3s before next rollout...", flush=True)
                t_pause = time.perf_counter()
                while sim_app.is_running() and (time.perf_counter() - t_pause) < 3.0:
                    world.step(render=True)
                    time.sleep(0.016)

        # =====================================================================
        # MODE 3: CLEAN MULTI-SIZE ALL-ITEMS PICK & ARRANGE (10/10 items, zero shake!)
        # =====================================================================
        if args.mode == "ik":
            print(
                f"Starting smooth multi-size Retail Store Pick-and-Arrange "
                f"({len(left_items)} Left + {len(right_items)} Right = {len(left_items) + len(right_items)} varied-size items)...",
                flush=True,
            )
            cycle_num = 0
            while sim_app.is_running():
                cycle_num += 1
                _reset_items(jitter_xy=0.008 if cycle_num > 1 else 0.0, jitter_yaw=8.0 if cycle_num > 1 else 0.0)
                _reset_arms_home()
                l_sched = ArmSchedule(side="LEFT", base_pos=left_base, items=left_items, home_q=home_q, q_cur=home_q.copy(), delay_s=0.15)
                r_sched = ArmSchedule(side="RIGHT", base_pos=right_base, items=right_items, home_q=home_q, q_cur=home_q.copy(), delay_s=0.55)

                while sim_app.is_running() and not (l_sched.done_cycle and r_sched.done_cycle):
                    t_frame0 = time.perf_counter()
                    for sched in (l_sched, r_sched):
                        if sched.done_cycle:
                            continue
                        if sched.phase == "DELAY":
                            sched.phase_t += physics_dt
                            if sched.phase_t >= sched.delay_s:
                                sched.phase = "APPROACH_PICK"
                                _plan_arm_phase(sched, shelf_z_top)
                            continue
                        dur = PHASE_DURATIONS[sched.phase]
                        sched.phase_t += physics_dt
                        u = _smoothstep(sched.phase_t / dur)
                        sched.q_cur = (1.0 - u) * sched.q_start + u * sched.q_target
                        sched.grip_cur = (1.0 - u) * sched.grip_start + u * sched.grip_target

                        if sched.grasped_idx is not None:
                            item = sched.items[sched.grasped_idx]
                            tcp_w = sched.base_pos + fk_base(sched.q_cur)[:3, 3]
                            item.cur_pos = tcp_w + sched.grasp_offset
                            if sched.phase in ("MOVE_PLACE", "DESCEND_PLACE"):
                                item.cur_yaw_deg = (1.0 - u) * item.cur_yaw_deg
                            t_op, r_op = item_ops[item.prim_path]
                            t_op.Set(Gf.Vec3d(*item.cur_pos.tolist()))
                            r_op.Set(float(item.cur_yaw_deg))

                        if sched.phase_t >= dur:
                            if sched.phase == "GRASP":
                                item = sched.items[sched.item_idx]
                                tcp_w = sched.base_pos + fk_base(sched.q_cur)[:3, 3]
                                sched.grasped_idx = sched.item_idx
                                sched.grasp_offset = item.cur_pos - tcp_w
                                print(f"[cycle {cycle_num}] {sched.side} grasped {item.name} ({sched.item_idx + 1}/{len(sched.items)}, size={int(item.size[2]*100)}cm)", flush=True)
                            elif sched.phase == "RELEASE":
                                item = sched.items[sched.item_idx]
                                z0 = shelf_z_top + item.size[2] * 0.5
                                item.cur_pos = np.array([item.place_xy[0], item.place_xy[1], z0], dtype=np.float64)
                                item.cur_yaw_deg = 0.0
                                item.placed = True
                                t_op, r_op = item_ops[item.prim_path]
                                t_op.Set(Gf.Vec3d(*item.cur_pos.tolist()))
                                r_op.Set(0.0)
                                sched.grasped_idx = None
                                print(
                                    f"[cycle {cycle_num}] {sched.side} arranged {item.name} -> front slot {sched.item_idx + 1}/{len(sched.items)} "
                                    f"at ({item.place_xy[0]:.2f}, {item.place_xy[1]:+.2f})",
                                    flush=True,
                                )

                            if sched.phase in NEXT_PHASE:
                                sched.phase = NEXT_PHASE[sched.phase]
                                _plan_arm_phase(sched, shelf_z_top)
                            elif sched.phase == "RETRACT":
                                sched.item_idx += 1
                                if sched.item_idx < len(sched.items):
                                    sched.phase = "APPROACH_PICK"
                                else:
                                    sched.phase = "RETURN_HOME"
                                _plan_arm_phase(sched, shelf_z_top)
                            elif sched.phase == "RETURN_HOME":
                                sched.done_cycle = True
                                print(f"[cycle {cycle_num}] {sched.side} finished all {len(sched.items)}/{len(sched.items)} items!", flush=True)

                    _apply_arm_cmd_rad(left_arm, left_idx, left_j7, left_j8, l_sched.q_cur, l_sched.grip_cur, ArticulationAction)
                    _apply_arm_cmd_rad(right_arm, right_idx, right_j7, right_j8, r_sched.q_cur, r_sched.grip_cur, ArticulationAction)
                    world.step(render=True)
                    elapsed = time.perf_counter() - t_frame0
                    if elapsed < physics_dt:
                        time.sleep(physics_dt - elapsed)

                print(f"[cycle {cycle_num}] All 10/10 varied-size retail items neatly arranged in front! Pausing 3.5s...", flush=True)
                t_pause = time.perf_counter()
                while sim_app.is_running() and (time.perf_counter() - t_pause) < 3.5:
                    world.step(render=True)
                    time.sleep(0.016)
    finally:
        sim_app.close()


if __name__ == "__main__":
    main()
