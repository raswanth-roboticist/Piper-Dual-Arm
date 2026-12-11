#!/usr/bin/env python
"""Lightweight Starlette + Uvicorn HTTP inference server for a fine-tuned GR00T N1.7 policy.

Uses only packages already installed inside `lerobot[groot,training]` (`starlette`, `uvicorn`,
`torch`, `numpy`, `cv2`). Supports both Isaac Sim rollouts and real AgileX PiPER clients.

Endpoints:
  GET  /health  -> model metadata, device, expected image size, and task
  POST /reset   -> resets the internal GR00T action chunk queue (call at start of each episode)
  POST /act     -> takes 14-DoF state (`act_deg_mm`) + 3 base64 JPEGs + task -> returns 14-DoF action (`act_deg_mm`)

Example:
  python groot_policy_server.py \
      --checkpoint /workspace/outputs/groot_n17_piper_ep006/checkpoints/003000/pretrained_model \
      --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import logging
import time
from typing import Any

import cv2
import numpy as np
import torch
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.groot.modeling_groot import GrootPolicy

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CAMERA_KEYS = (
    "observation.images.cam_front",
    "observation.images.cam_wrist_left",
    "observation.images.cam_wrist_right",
)


def _decode_b64_rgb(b64_str: str, target_h: int, target_w: int) -> torch.Tensor:
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode base64 JPEG image.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    # (H, W, 3) uint8 -> (3, H, W) float32 in [0, 1]
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return torch.from_numpy(chw)


class GrootPolicyRunner:
    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda",
        default_task: str = "put the block in the cardboard box",
        image_height: int = 480,
        image_width: int = 640,
        n_action_steps: int | None = None,
        dataset_root: str | None = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.default_task = default_task
        self.image_height = image_height
        self.image_width = image_width
        self.dataset = None
        if dataset_root:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            logger.info("Loading reference LeRobotDataset for visual observations from %s...", dataset_root)
            self.dataset = LeRobotDataset("local/reference", root=dataset_root, video_backend="pyav")
            logger.info("Reference dataset ready: %d frames @ %d Hz", len(self.dataset), self.dataset.fps)

        logger.info("Loading GR00T N1.7 checkpoint from %s onto %s...", checkpoint, device)
        t0 = time.perf_counter()
        self.policy = GrootPolicy.from_pretrained(checkpoint)
        if n_action_steps is not None:
            self.policy.config.n_action_steps = n_action_steps
        self.policy = self.policy.to(device).eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=checkpoint,
        )
        self.n_action_steps = n_action_steps or self.policy.config.n_action_steps
        self._action_queue: deque[np.ndarray] = deque()
        self.policy.reset()
        logger.info(
            "Loaded GR00T N1.7 in %.1fs | chunk_size=%d | n_action_steps=%d | dtype=%s",
            time.perf_counter() - t0,
            self.policy.config.chunk_size,
            self.n_action_steps,
            self.policy.config.dtype,
        )

    def reset(self) -> None:
        self._action_queue.clear()
        self.policy.reset()

    @torch.inference_mode()
    def act_chunk(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run one full GR00T N1.7 inference pass and return the full absolute action chunk (chunk_size, 14)."""
        t0 = time.perf_counter()
        state = np.asarray(payload["state"], dtype=np.float32)
        if state.shape != (14,):
            raise ValueError(f"Expected 14-DoF state vector, got shape {state.shape}.")
        images = payload["images"]
        obs: dict[str, Any] = {
            "observation.state": torch.from_numpy(state),
            "task": str(payload.get("task") or self.default_task),
        }
        short_to_full = {
            "cam_front": "observation.images.cam_front",
            "cam_wrist_left": "observation.images.cam_wrist_left",
            "cam_wrist_right": "observation.images.cam_wrist_right",
        }
        for short_name, full_key in short_to_full.items():
            b64_val = images.get(full_key) or images.get(short_name)
            if b64_val is None:
                raise ValueError(f"Missing required camera image '{short_name}' (or '{full_key}').")
            obs[full_key] = _decode_b64_rgb(b64_val, self.image_height, self.image_width)

        batch = self.preprocessor(obs)
        action_chunk = self.policy.predict_action_chunk(batch)
        abs_chunk = self.postprocessor(action_chunk)
        abs_np = abs_chunk.detach().cpu().float().numpy()
        if abs_np.ndim == 3:
            abs_np = abs_np[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "chunk": abs_np.astype(np.float32).tolist(),
            "chunk_size": int(abs_np.shape[0]),
            "units": "act_deg_mm",
            "latency_ms": round(latency_ms, 2),
        }

    @torch.inference_mode()
    def act(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        replanned = False
        if not self._action_queue:
            replanned = True
            state = np.asarray(payload["state"], dtype=np.float32)
            if state.shape != (14,):
                raise ValueError(f"Expected 14-DoF state vector, got shape {state.shape}.")

            ds_frame_idx = payload.get("dataset_frame")
            if ds_frame_idx is not None and self.dataset is not None:
                idx = int(ds_frame_idx) % len(self.dataset)
                sample = self.dataset[idx]
                obs: dict[str, Any] = {
                    "observation.state": torch.from_numpy(state),
                    "task": str(payload.get("task") or sample.get("task") or self.default_task),
                }
                for full_key in CAMERA_KEYS:
                    obs[full_key] = sample[full_key]
            else:
                images = payload["images"]
                obs = {
                    "observation.state": torch.from_numpy(state),
                    "task": str(payload.get("task") or self.default_task),
                }
                short_to_full = {
                    "cam_front": "observation.images.cam_front",
                    "cam_wrist_left": "observation.images.cam_wrist_left",
                    "cam_wrist_right": "observation.images.cam_wrist_right",
                }
                for short_name, full_key in short_to_full.items():
                    b64_val = images.get(full_key) or images.get(short_name)
                    if b64_val is None:
                        raise ValueError(f"Missing required camera image '{short_name}' (or '{full_key}').")
                    obs[full_key] = _decode_b64_rgb(b64_val, self.image_height, self.image_width)

            batch = self.preprocessor(obs)
            action_chunk = self.policy.predict_action_chunk(batch)
            # Postprocess the full relative chunk against the planning-time state before queuing
            abs_chunk = self.postprocessor(action_chunk)
            abs_np = abs_chunk.detach().cpu().float().numpy()
            if abs_np.ndim == 3:
                abs_np = abs_np[0]  # (chunk_size, 14)
            for step_act in abs_np[: self.n_action_steps]:
                self._action_queue.append(step_act.astype(np.float32))

        action_np = self._action_queue.popleft()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "action": action_np.tolist(),
            "left_action": action_np[:7].tolist(),
            "right_action": action_np[7:14].tolist(),
            "units": "act_deg_mm",
            "replanned": replanned,
            "queue_remaining": len(self._action_queue),
            "latency_ms": round(latency_ms, 2),
        }


def build_app(runner: GrootPolicyRunner) -> Starlette:
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "checkpoint": runner.checkpoint,
                "device": runner.device,
                "default_task": runner.default_task,
                "image_size": [runner.image_height, runner.image_width],
                "chunk_size": runner.policy.config.chunk_size,
                "n_action_steps": runner.policy.config.n_action_steps,
                "units": "act_deg_mm",
            }
        )

    async def reset(_request: Request) -> JSONResponse:
        runner.reset()
        return JSONResponse({"status": "reset"})

    async def act(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = runner.act(payload)
            return JSONResponse(result)
        except Exception as exc:
            logger.exception("Inference error")
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def act_chunk(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = runner.act_chunk(payload)
            return JSONResponse(result)
        except Exception as exc:
            logger.exception("Chunk inference error")
            return JSONResponse({"error": str(exc)}, status_code=400)

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/reset", reset, methods=["POST"]),
            Route("/act", act, methods=["POST"]),
            Route("/act_chunk", act_chunk, methods=["POST"]),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="HTTP policy server for GR00T N1.7 AgileX PiPER.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Local pretrained_model dir or HF repo ID.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--default-task", type=str, default="put the block in the cardboard box")
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=8,
        help="Action steps executed per chunk before replanning (default: 8 for smoother closed-loop control).",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Optional local LeRobotDataset root to supply real episode camera frames when client passes dataset_frame.",
    )
    args = parser.parse_args()

    runner = GrootPolicyRunner(
        checkpoint=args.checkpoint,
        device=args.device,
        default_task=args.default_task,
        image_height=args.image_height,
        image_width=args.image_width,
        n_action_steps=args.n_action_steps,
        dataset_root=args.dataset_root,
    )
    app = build_app(runner)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
