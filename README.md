# Piper-Dual-Arm (LeRobot + NVIDIA GR00T N1.7 + Isaac Sim)

Bimanual **AgileX PiPER** (14-DoF: 2× 6-DoF arms + grippers) pipeline using **LeRobot**, **NVIDIA GR00T N1.7**, **Isaac Sim (WebRTC)**, and **MuJoCo**.

## Key Files

- `convert_piper_mcap_to_lerobot.py` — Convert `piper_mcap/2` (`.mcap`) dual-arm recordings into LeRobot v3 datasets.
- `convert_retail_sim_to_lerobot.py` — Convert collected Isaac Sim `.npz` episodes into LeRobot v3 datasets.
- `jarvislabs_setup.sh` / `jarvislabs_train_groot_n17.sh` — Environment setup and `lerobot-train` launch for GR00T N1.7 (`bfloat16`, relative arm actions + absolute grippers).
- `groot_policy_server.py` — HTTP policy server (`/health`, `/reset`, `/act`, `/act_chunk`) serving GR00T N1.7 checkpoints.
- `isaac_sim_retail_store.py` — Bimanual retail-store shelf pick-and-arrange in Isaac Sim with 3-way split-screen wrist cameras, async GR00T N1.7 chunk control, data collection (`--mode collect`), and closed-loop rollout (`--mode policy`).
- `isaac_sim_piper_rollout.py` — General Isaac Sim WebRTC rollout runner for AgileX PiPER URDF/USD.
- `mujoco_piper_rollout.py` / `generate_mujoco_piper_dataset.py` — MuJoCo closed-loop rollout and dataset generator.
- `piper_description/` — AgileX PiPER URDF (`piper_isaac.urdf`), MuJoCo MJCF (`bimanual_piper.xml`), and STL meshes.

## Quick Usage

### 1. Convert MCAP to LeRobot v3
```bash
python convert_piper_mcap_to_lerobot.py \
  --input /path/to/episode_000006.mcap \
  --output-dir outputs/datasets/piper_bimanual \
  --repo-id local/piper_bimanual --fps 20 --overwrite
```

### 2. Fine-Tune GR00T N1.7 (LeRobot)
```bash
bash jarvislabs_setup.sh
BATCH_SIZE=8 STEPS=1000 bash jarvislabs_train_groot_n17.sh
```

### 3. Run Policy Server
```bash
python groot_policy_server.py \
  --checkpoint <path-or-hf-repo> \
  --host 127.0.0.1 --port 8000 --image-height 256 --image-width 320 --n-action-steps 12
```

### 4. Run Isaac Sim Retail Store (Closed-Loop GR00T N1.7 + WebRTC)
```bash
python isaac_sim_retail_store.py \
  --mode policy \
  --urdf-path piper_description/urdf/piper_isaac.urdf \
  --policy-url http://127.0.0.1:8000 \
  --livestream --livestream-public-ip <SERVER_IP> --livestream-port 49100
```

## Notes
- Requires **LeRobot** (`lerobot[groot]`), **NVIDIA GR00T N1.7** (`nvidia/GR00T-N1.7-3B`), and **Isaac Sim 5.x** (for WebRTC streaming).
- Connect via **Isaac Sim WebRTC Streaming Client** on TCP `49100` / UDP `47998`.
