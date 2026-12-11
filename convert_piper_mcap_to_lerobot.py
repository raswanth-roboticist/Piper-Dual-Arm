#!/usr/bin/env python
"""Convert AgileX PiPER bimanual MCAP recordings (`piper_mcap/2`) to LeRobot v3 format.

Designed for fine-tuning NVIDIA GR00T N1.7 (`--policy.type=groot`) in LeRobot:
- Synchronizes the 4 joint streams (`/follower_{left,right}/{state,action}`) and
  3 cameras (`/camera/{cam_front,cam_wrist_left,cam_wrist_right}/image`) onto a
  uniform FPS grid using causal (nearest-previous) timestamp alignment.
- Splits side-by-side stereo images (left eye by default) and resizes all camera
  views to a uniform `(H, W)` resolution so GR00T N1.7's multi-view stack succeeds.
- Streams MCAP chunks in two passes so peak memory stays low even on multi-GB files.
- Supports converting a single `.mcap` file or a directory of `*.mcap` episodes.

Example:
    python examples/piper_groot_jarvislabs/convert_piper_mcap_to_lerobot.py \
        --input C:/Users/OMEN/Downloads/episode_000006.mcap \
        --output-dir outputs/datasets/piper_bimanual_ep006 \
        --repo-id local/piper_bimanual_ep006 \
        --fps 20
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MCAP_MAGIC = b"\x89MCAP0\r\n"

STATE_LEFT_TOPIC = "/follower_left/state"
ACTION_LEFT_TOPIC = "/follower_left/action"
STATE_RIGHT_TOPIC = "/follower_right/state"
ACTION_RIGHT_TOPIC = "/follower_right/action"

CAMERA_TOPICS: dict[str, str] = {
    "/camera/cam_front/image": "observation.images.cam_front",
    "/camera/cam_wrist_left/image": "observation.images.cam_wrist_left",
    "/camera/cam_wrist_right/image": "observation.images.cam_wrist_right",
}

JOINT_TOPICS = (
    STATE_LEFT_TOPIC,
    ACTION_LEFT_TOPIC,
    STATE_RIGHT_TOPIC,
    ACTION_RIGHT_TOPIC,
)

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


def _read_str(buf: bytes, off: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<I", buf, off)
    off += 4
    return buf[off : off + n].decode("utf-8", errors="replace"), off + n


def _read_map(buf: bytes, off: int) -> tuple[dict[str, str], int]:
    (nbytes,) = struct.unpack_from("<I", buf, off)
    off += 4
    end = off + nbytes
    res: dict[str, str] = {}
    while off < end:
        k, off = _read_str(buf, off)
        v, off = _read_str(buf, off)
        res[k] = v
    return res, off


def _parse_foxglove_compressed_image(payload: bytes) -> bytes:
    """Extract raw image bytes (field 2) from a `foxglove.CompressedImage` protobuf message."""
    off = 0
    n = len(payload)
    while off < n:
        key = 0
        shift = 0
        while True:
            b = payload[off]
            off += 1
            key |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        field_num = key >> 3
        wire_type = key & 7
        if wire_type == 2:
            length = 0
            shift = 0
            while True:
                b = payload[off]
                off += 1
                length |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            if field_num == 2:
                return payload[off : off + length]
            off += length
        elif wire_type == 0:
            while payload[off] & 0x80:
                off += 1
            off += 1
        elif wire_type == 5:
            off += 4
        elif wire_type == 1:
            off += 8
        else:
            break
    return b""


def _decompress_chunk(comp_name: str, data: bytes, uncomp_size: int) -> bytes:
    if comp_name == "":
        return data
    if comp_name == "zstd":
        try:
            import zstandard
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Reading zstd-compressed MCAP chunks requires `zstandard`. "
                "Install it with: uv pip install zstandard"
            ) from exc
        return zstandard.ZstdDecompressor().decompress(data, max_output_size=uncomp_size)
    if comp_name == "lz4":
        try:
            import lz4.frame
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Reading lz4-compressed MCAP chunks requires `lz4`. Install it with: uv pip install lz4"
            ) from exc
        return lz4.frame.decompress(data)
    raise ValueError(f"Unsupported MCAP chunk compression: {comp_name!r}")


def _read_mcap_index(f) -> tuple[dict[int, str], list[tuple[int, int, int, int]], dict[str, Any]]:
    """Read MCAP summary to obtain channels, sorted chunk offsets, and episode metadata."""
    f.seek(0)
    if f.read(8) != MCAP_MAGIC:
        raise ValueError("Input file does not start with valid MCAP0 magic header.")

    f.seek(0, 2)
    file_size = f.tell()
    f.seek(file_size - 8)
    if f.read(8) != MCAP_MAGIC:
        raise ValueError("Input file does not end with valid MCAP0 magic trailer.")

    f.seek(file_size - 8 - 29)
    opcode, _rec_len, summary_start, summary_offset_start, _crc = struct.unpack("<BQQQI", f.read(29))
    if opcode != 0x02 or summary_start == 0:
        raise ValueError("MCAP file is missing a valid footer/summary section.")

    end_pos = summary_offset_start if summary_offset_start > summary_start else (file_size - 8 - 29)
    channels: dict[int, str] = {}
    chunks: list[tuple[int, int, int, int]] = []
    meta_offsets: list[tuple[str, int]] = []

    f.seek(summary_start)
    while f.tell() < end_pos:
        op, rlen = struct.unpack("<BQ", f.read(9))
        buf = f.read(rlen)
        if op == 0x04:  # Channel
            cid, _sid = struct.unpack_from("<HH", buf, 0)
            topic, _ = _read_str(buf, 4)
            channels[cid] = topic
        elif op == 0x08:  # ChunkIndex
            start_t, end_t, chunk_off, chunk_len = struct.unpack_from("<QQQQ", buf, 0)
            chunks.append((start_t, end_t, chunk_off, chunk_len))
        elif op == 0x0D:  # MetadataIndex
            off_val, _length = struct.unpack_from("<QQ", buf, 0)
            mname, _ = _read_str(buf, 16)
            meta_offsets.append((mname, off_val))

    chunks.sort(key=lambda item: item[0])

    episode_meta: dict[str, Any] = {}
    for mname, off_val in meta_offsets:
        if mname == "episode":
            f.seek(off_val)
            _op, rlen = struct.unpack("<BQ", f.read(9))
            buf = f.read(rlen)
            _name, pos = _read_str(buf, 0)
            raw_map, _ = _read_map(buf, pos)
            for k, v in raw_map.items():
                try:
                    episode_meta[k] = json.loads(v)
                except json.JSONDecodeError:
                    episode_meta[k] = v

    return channels, chunks, episode_meta


def _iter_chunk_messages(f, chunk_off: int, channels: dict[int, str]):
    """Yield `(topic, log_time_ns, payload)` for every Message record inside a chunk."""
    f.seek(chunk_off)
    op, rlen = struct.unpack("<BQ", f.read(9))
    if op != 0x06:
        return
    cbuf = f.read(rlen)
    _msg_st, _msg_et, uncomp_size, _uncomp_crc = struct.unpack_from("<QQQI", cbuf, 0)
    comp_name, pos = _read_str(cbuf, 28)
    (rec_bytes_len,) = struct.unpack_from("<Q", cbuf, pos)
    pos += 8
    raw = _decompress_chunk(comp_name, cbuf[pos : pos + rec_bytes_len], uncomp_size)

    off = 0
    raw_len = len(raw)
    while off + 9 <= raw_len:
        mop, mlen = struct.unpack_from("<BQ", raw, off)
        off += 9
        if mop == 0x05:  # Message
            cid, _seq, log_time, _pub_time = struct.unpack_from("<HIQQ", raw, off)
            topic = channels.get(cid)
            if topic is not None:
                yield topic, log_time, raw[off + 22 : off + mlen]
        off += mlen


def _decode_and_process_image(
    jpeg_bytes: bytes,
    stereo_mode: str,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    """Decode JPEG bytes, crop stereo eye if configured, convert BGR->RGB, and resize."""
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Failed to decode JPEG image from MCAP message.")

    h, w = img_bgr.shape[:2]
    if stereo_mode == "left":
        img_bgr = img_bgr[:, : w // 2]
    elif stereo_mode == "right":
        img_bgr = img_bgr[:, w // 2 :]
    elif stereo_mode != "full":
        raise ValueError(f"Unsupported stereo_mode: {stereo_mode!r}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if img_rgb.shape[0] != target_height or img_rgb.shape[1] != target_width:
        interp = (
            cv2.INTER_AREA
            if (img_rgb.shape[0] >= target_height and img_rgb.shape[1] >= target_width)
            else cv2.INTER_LINEAR
        )
        img_rgb = cv2.resize(img_rgb, (target_width, target_height), interpolation=interp)

    return np.ascontiguousarray(img_rgb, dtype=np.uint8)


def convert_episode(
    mcap_path: Path,
    dataset: LeRobotDataset,
    fps: int,
    stereo_mode: str,
    image_height: int,
    image_width: int,
    task_override: str | None,
    skip_warmup: bool,
    min_jpeg_bytes: int,
) -> dict[str, Any]:
    """Stream-convert one PiPER MCAP file into `dataset` and save the episode."""
    t0 = time.perf_counter()
    with mcap_path.open("rb") as f:
        channels, chunks, episode_meta = _read_mcap_index(f)

        task = task_override or str(episode_meta.get("task") or "bimanual manipulation")
        logger.info(
            "Converting %s | chunks=%d | task=%r | units=%s",
            mcap_path.name,
            len(chunks),
            task,
            episode_meta.get("units", "unknown"),
        )

        # Pass 1: collect lightweight joint arrays and camera timestamps
        joint_ts: dict[str, list[int]] = {t: [] for t in JOINT_TOPICS}
        joint_vals: dict[str, list[list[float]]] = {t: [] for t in JOINT_TOPICS}
        cam_ts: dict[str, list[int]] = {t: [] for t in CAMERA_TOPICS}
        cam_valid_start_ts: dict[str, int | None] = {t: None for t in CAMERA_TOPICS}

        for _st, _et, coff, _clen in chunks:
            for topic, log_time, payload in _iter_chunk_messages(f, coff, channels):
                if topic in joint_ts:
                    row = json.loads(payload)
                    joint_ts[topic].append(log_time)
                    joint_vals[topic].append(row["data"])
                elif topic in cam_ts:
                    cam_ts[topic].append(log_time)
                    if skip_warmup and cam_valid_start_ts[topic] is None:
                        img_bytes = _parse_foxglove_compressed_image(payload)
                        if len(img_bytes) >= min_jpeg_bytes:
                            cam_valid_start_ts[topic] = log_time

        for topic in JOINT_TOPICS:
            if not joint_ts[topic]:
                raise ValueError(f"Missing required joint topic {topic!r} in {mcap_path}")
        for topic in CAMERA_TOPICS:
            if not cam_ts[topic]:
                raise ValueError(f"Missing required camera topic {topic!r} in {mcap_path}")

        joint_ts_np = {}
        joint_vals_np = {}
        for t in JOINT_TOPICS:
            ts = np.asarray(joint_ts[t], dtype=np.int64)
            vals = np.asarray(joint_vals[t], dtype=np.float32)
            if len(ts) > 1 and np.any(np.diff(ts) < 0):
                order = np.argsort(ts, kind="stable")
                ts = ts[order]
                vals = vals[order]
            joint_ts_np[t] = ts
            joint_vals_np[t] = vals

        cam_ts_np = {}
        cam_sorted_to_orig: dict[str, np.ndarray | None] = {}
        for t in CAMERA_TOPICS:
            ts = np.asarray(cam_ts[t], dtype=np.int64)
            if len(ts) > 1 and np.any(np.diff(ts) < 0):
                order = np.argsort(ts, kind="stable")
                cam_ts_np[t] = ts[order]
                cam_sorted_to_orig[t] = order
            else:
                cam_ts_np[t] = ts
                cam_sorted_to_orig[t] = None

        # Align onto the overlapping valid time window across all 7 topics
        start_candidates = [int(ts[0]) for ts in joint_ts_np.values()]
        for topic, ts in cam_ts_np.items():
            valid_t = cam_valid_start_ts[topic]
            start_candidates.append(valid_t if valid_t is not None else int(ts[0]))
        t_start = max(start_candidates)
        t_end = min(
            min(int(ts[-1]) for ts in joint_ts_np.values()),
            min(int(ts[-1]) for ts in cam_ts_np.values()),
        )
        if t_end <= t_start:
            raise ValueError(f"No overlapping timestamp window in {mcap_path} ({t_start} >= {t_end}).")

        step_ns = int(round(1e9 / fps))
        grid_ts = np.arange(t_start, t_end + 1, step_ns, dtype=np.int64)
        num_frames = len(grid_ts)
        logger.info(
            "Pass 1 complete in %.1fs | window=%.2fs | resampled_frames=%d @ %d Hz",
            time.perf_counter() - t0,
            (t_end - t_start) / 1e9,
            num_frames,
            fps,
        )

        # Causal (nearest-previous) index alignment for every stream
        def _causal_indices(stream_ts: np.ndarray) -> np.ndarray:
            idx = np.searchsorted(stream_ts, grid_ts, side="right") - 1
            return np.clip(idx, 0, len(stream_ts) - 1)

        state_left_idx = _causal_indices(joint_ts_np[STATE_LEFT_TOPIC])
        state_right_idx = _causal_indices(joint_ts_np[STATE_RIGHT_TOPIC])
        action_left_idx = _causal_indices(joint_ts_np[ACTION_LEFT_TOPIC])
        action_right_idx = _causal_indices(joint_ts_np[ACTION_RIGHT_TOPIC])

        states_all = np.concatenate(
            [
                joint_vals_np[STATE_LEFT_TOPIC][state_left_idx],
                joint_vals_np[STATE_RIGHT_TOPIC][state_right_idx],
            ],
            axis=1,
        ).astype(np.float32)
        actions_all = np.concatenate(
            [
                joint_vals_np[ACTION_LEFT_TOPIC][action_left_idx],
                joint_vals_np[ACTION_RIGHT_TOPIC][action_right_idx],
            ],
            axis=1,
        ).astype(np.float32)

        cam_grid_idx = {}
        for topic, ts in cam_ts_np.items():
            sorted_idx = _causal_indices(ts)
            order = cam_sorted_to_orig[topic]
            cam_grid_idx[topic] = order[sorted_idx] if order is not None else sorted_idx
        needed_cam_msg_sets = {topic: set(idx.tolist()) for topic, idx in cam_grid_idx.items()}

        # Pass 2: stream chunks sequentially, decoding ONLY needed frames and emitting in order
        cam_msg_cursor = {topic: 0 for topic in CAMERA_TOPICS}
        decoded_cache: dict[str, dict[int, np.ndarray]] = {topic: {} for topic in CAMERA_TOPICS}
        last_needed_for_msg: dict[str, dict[int, int]] = {topic: {} for topic in CAMERA_TOPICS}
        for topic, idxs in cam_grid_idx.items():
            for grid_i, msg_i in enumerate(idxs.tolist()):
                last_needed_for_msg[topic][msg_i] = grid_i

        next_emit = 0
        decode_errors = 0

        def _flush_ready_frames() -> None:
            nonlocal next_emit
            while next_emit < num_frames:
                if not all(int(cam_grid_idx[t][next_emit]) in decoded_cache[t] for t in CAMERA_TOPICS):
                    break
                frame: dict[str, Any] = {
                    "observation.state": states_all[next_emit],
                    "action": actions_all[next_emit],
                    "task": task,
                }
                for topic, feature_key in CAMERA_TOPICS.items():
                    msg_i = int(cam_grid_idx[topic][next_emit])
                    frame[feature_key] = decoded_cache[topic][msg_i]
                    if last_needed_for_msg[topic][msg_i] == next_emit:
                        del decoded_cache[topic][msg_i]
                dataset.add_frame(frame)
                next_emit += 1
                if next_emit % 500 == 0 or next_emit == num_frames:
                    logger.info("Encoded %d / %d frames (%.1f%%)", next_emit, num_frames, 100.0 * next_emit / num_frames)

        last_good_img: dict[str, np.ndarray | None] = {topic: None for topic in CAMERA_TOPICS}

        for _st, _et, coff, _clen in chunks:
            if next_emit >= num_frames:
                break
            for topic, _log_time, payload in _iter_chunk_messages(f, coff, channels):
                if topic not in CAMERA_TOPICS:
                    continue
                msg_i = cam_msg_cursor[topic]
                cam_msg_cursor[topic] = msg_i + 1
                if msg_i not in needed_cam_msg_sets[topic]:
                    continue
                img_bytes = _parse_foxglove_compressed_image(payload)
                try:
                    img_rgb = _decode_and_process_image(
                        img_bytes,
                        stereo_mode=stereo_mode,
                        target_height=image_height,
                        target_width=image_width,
                    )
                    last_good_img[topic] = img_rgb
                except Exception as exc:
                    decode_errors += 1
                    logger.warning("Decode error on %s msg %d (%s); reusing previous frame", topic, msg_i, exc)
                    if last_good_img[topic] is not None:
                        img_rgb = last_good_img[topic]
                    else:
                        img_rgb = np.zeros((image_height, image_width, 3), dtype=np.uint8)
                decoded_cache[topic][msg_i] = img_rgb
            _flush_ready_frames()

        if next_emit != num_frames:
            raise RuntimeError(f"Expected to emit {num_frames} frames, but emitted {next_emit}.")

    logger.info("Saving episode to LeRobot dataset (flushing encoders and parquet)...")
    dataset.save_episode()
    elapsed = time.perf_counter() - t0
    logger.info("Episode %s done in %.1fs (%d frames, %d decode fallbacks)", mcap_path.name, elapsed, num_frames, decode_errors)

    return {
        "file": str(mcap_path),
        "task": task,
        "frames": num_frames,
        "duration_s": round(num_frames / fps, 3),
        "decode_errors": decode_errors,
    }


def collect_mcap_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(input_path.glob("*.mcap"))
        if not files:
            raise FileNotFoundError(f"No .mcap files found in directory: {input_path}")
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PiPER MCAP recordings to LeRobot v3 dataset format.")
    parser.add_argument("--input", type=Path, required=True, help="Path to a .mcap file or folder of .mcap files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local output directory for the LeRobot dataset.")
    parser.add_argument("--repo-id", type=str, default="local/piper_bimanual", help="LeRobot/HF dataset repo ID.")
    parser.add_argument("--fps", type=int, default=20, help="Uniform target FPS for resampling (default: 20).")
    parser.add_argument("--image-height", type=int, default=480, help="Uniform output image height (default: 480).")
    parser.add_argument("--image-width", type=int, default=640, help="Uniform output image width (default: 640).")
    parser.add_argument(
        "--stereo-mode",
        choices=("left", "right", "full"),
        default="left",
        help="How to handle side-by-side stereo images (default: left eye crop).",
    )
    parser.add_argument("--task", type=str, default=None, help="Optional override for the episode task prompt.")
    parser.add_argument("--vcodec", type=str, default="h264", help="Video codec for MP4 encoding (default: h264).")
    parser.add_argument(
        "--no-skip-warmup",
        action="store_true",
        help="Do not skip initial small/blank camera warmup frames.",
    )
    parser.add_argument(
        "--min-jpeg-bytes",
        type=int,
        default=40000,
        help="Minimum JPEG byte size to treat a camera frame as non-blank warmup (default: 40000).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Delete existing --output-dir before converting.")
    parser.add_argument("--push-to-hub", action="store_true", help="Push finalized dataset to Hugging Face Hub.")
    parser.add_argument("--private", action="store_true", help="Create a private HF repo when pushing.")
    args = parser.parse_args()

    mcap_files = collect_mcap_files(args.input)
    logger.info("Found %d MCAP file(s): %s", len(mcap_files), [p.name for p in mcap_files])

    if args.output_dir.exists():
        if args.overwrite:
            logger.warning("Removing existing output directory: %s", args.output_dir)
            shutil.rmtree(args.output_dir)
        else:
            raise FileExistsError(f"Output directory already exists: {args.output_dir} (pass --overwrite to replace)")

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(JOINT_NAMES),),
            "names": JOINT_NAMES,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(JOINT_NAMES),),
            "names": JOINT_NAMES,
        },
        "observation.images.cam_front": {
            "dtype": "video",
            "shape": (args.image_height, args.image_width, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.cam_wrist_left": {
            "dtype": "video",
            "shape": (args.image_height, args.image_width, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.cam_wrist_right": {
            "dtype": "video",
            "shape": (args.image_height, args.image_width, 3),
            "names": ["height", "width", "channels"],
        },
    }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=features,
        root=args.output_dir,
        robot_type="piper_bimanual",
        use_videos=True,
        rgb_encoder=RGBEncoderConfig(vcodec=args.vcodec),
        streaming_encoding=True,
        encoder_threads=4,
    )

    summaries = []
    for mcap_file in mcap_files:
        summary = convert_episode(
            mcap_path=mcap_file,
            dataset=dataset,
            fps=args.fps,
            stereo_mode=args.stereo_mode,
            image_height=args.image_height,
            image_width=args.image_width,
            task_override=args.task,
            skip_warmup=not args.no_skip_warmup,
            min_jpeg_bytes=args.min_jpeg_bytes,
        )
        summaries.append(summary)

    dataset.finalize()
    logger.info("Finalized LeRobot dataset at %s", args.output_dir)
    for item in summaries:
        logger.info("  Summary: %s", item)

    if args.push_to_hub:
        logger.info("Pushing dataset to Hugging Face Hub: %s (private=%s)", args.repo_id, args.private)
        dataset.push_to_hub(private=args.private)


if __name__ == "__main__":
    main()
