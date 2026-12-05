"""Drive both SO-101 followers from ONE policy instance, to fit a 16 GB GPU.

Running `pixi run eval` twice puts two copies of the policy on the GPU — about 11 GB each
for MolmoAct2 in bfloat16 — which overflows 16 GB. This loads the weights once and serves
the two arms in turn, so GPU memory stays at one model's worth.

Each arm keeps its **own** observation, action chunk and queue; they only take turns on the
GPU. They are not synchronised and do not cooperate.

    pixi run -e molmoact2 dual-eval \
      --policy lerobot/MolmoAct2-SO100_101-LeRobot \
      --task-left  "pick up the red cube" \
      --task-right "pick up the blue cube" \
      --max-rel 5

A shared overhead camera is opened once **here** and handed to both arms, so no ZMQ camera
server is needed in this mode.

What this does NOT do: record a dataset. It is the "run it and watch" mode. Use
`pixi run eval --follower follower_left ...` one arm at a time when you want rollout
episodes saved to disk.

Why not `policy.select_action()`: that caches one action queue *inside the policy*, so two
arms sharing an instance would be handed each other's actions. This calls
`policy.predict_action_chunk()` and keeps one queue per arm instead.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import deque
from contextlib import nullcontext
from copy import copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Importing this patches PreTrainedPolicy to read weights on the CPU before casting, which is
# what keeps MolmoAct2's 21.8 GB of fp32 from overflowing the GPU during load. Import only —
# its main() runs under __main__ there, not here.
import rollout_cpu_load  # noqa: F401
from so101 import FOLLOWERS, SHARED_CAMERAS_KEY, _load  # noqa: E402

logger = logging.getLogger("dual_molmoact2")


def _camera_config(spec: dict):
    """Build a lerobot camera config from one saved registry entry."""
    from lerobot.cameras.opencv import OpenCVCameraConfig

    if spec["type"] != "opencv":
        raise SystemExit(
            f"this mode opens cameras directly, so only 'opencv' entries work (got '{spec['type']}'). "
            f"The ZMQ camera is only needed when running two separate processes."
        )
    kwargs = {
        "index_or_path": spec["index_or_path"],
        "fps": spec["fps"],
        "width": spec["width"],
        "height": spec["height"],
    }
    if spec.get("fourcc"):
        kwargs["fourcc"] = spec["fourcc"]
    return OpenCVCameraConfig(**kwargs)


def _align(names: list[str], ckpt, *, what: str) -> list[str]:
    """Order joint names the way the checkpoint emits and consumes them.

    The policy flattens these into a tensor, so the order is what gives each column a motor.
    The checkpoint's order wins when it covers exactly the robot's joints; a differing *set*
    means the two describe different things and the robot's own order is the only meaningful
    one. Same rule lerobot's rollout applies.
    """
    if not ckpt:
        return names
    if set(ckpt) != set(names):
        logger.warning(
            "checkpoint %s joints %s differ from the robot's %s; using the robot's order",
            what,
            list(ckpt),
            names,
        )
        return names
    if list(ckpt) != names:
        logger.warning("reordering %s to the checkpoint's joint order %s", what, list(ckpt))
    return list(ckpt)


def _action_order(robot, policy) -> list[str]:
    """Joint names in the order the policy emits actions."""
    names = [k for k in robot.action_features if k.endswith((".pos", ".vel"))]
    return _align(names, getattr(policy.config, "action_feature_names", None), what="action")


def _observation_features(robot, policy, shared_specs: dict) -> dict:
    """Dataset feature spec for one arm's observation, including the shared cameras.

    `get_observation()` hands back one float per motor plus one frame per camera, but the
    policy wants a packed `observation.state` vector and `observation.images.*` entries.
    This builds the spec `build_dataset_frame` needs to do that packing, with the motor
    entries already in the checkpoint's order so the state vector matches training.
    The shared cameras are added here because this process owns them, not the robot.
    """
    from lerobot.utils.feature_utils import hw_to_dataset_features

    hw = dict(robot.observation_features)
    motors = [k for k, v in hw.items() if not isinstance(v, tuple)]
    ordered = _align(motors, getattr(policy.config, "action_feature_names", None), what="state")
    hw = {**{k: hw[k] for k in ordered}, **{k: v for k, v in hw.items() if k not in ordered}}
    for name, spec in shared_specs.items():
        hw[name] = (spec["height"], spec["width"], 3)
    return hw_to_dataset_features(hw, "observation")


def _predict_chunk(policy, pre, post, obs: dict, obs_features: dict, device, task: str, robot_type: str):
    """One forward pass -> the whole action chunk, as a (steps, joints) tensor."""
    import torch
    from lerobot.policies import prepare_observation_for_inference
    from lerobot.processor import policy_output_to_transition, transition_to_policy_action
    from lerobot.utils.feature_utils import build_dataset_frame

    # Raw robot values -> `observation.state` + `observation.images.*`. Without this,
    # prepare_observation_for_inference() calls torch.from_numpy() on the bare motor floats.
    frame = build_dataset_frame(obs_features, obs, prefix="observation")
    amp = device.type == "cuda" and policy.config.use_amp
    with torch.inference_mode(), (torch.autocast(device_type=device.type) if amp else nullcontext()):
        batch = prepare_observation_for_inference(copy(frame), device, task, robot_type)
        batch = pre(batch)
        chunk = transition_to_policy_action(policy_output_to_transition(policy.predict_action_chunk(batch)))
        chunk = post(chunk)
    chunk = chunk.detach().to("cpu").float()
    if chunk.ndim == 3:  # (batch, steps, joints) -> this process only ever sends batch 1
        chunk = chunk[0]
    if chunk.ndim != 2:
        raise RuntimeError(f"expected a (steps, joints) action chunk, got shape {tuple(chunk.shape)}")
    return chunk


class Arm:
    """One follower plus the queue of actions still to play back."""

    def __init__(self, name: str, robot, task: str):
        self.name = name
        self.robot = robot
        self.task = task
        self.queue: deque[dict[str, float]] = deque()
        self.inferences = 0
        self.obs_features: dict = {}  # filled once the policy is loaded

    def step(self, policy, pre, post, device, order, shared_frames: dict, max_steps: int) -> None:
        if not self.queue:
            obs = self.robot.get_observation()
            obs.update(shared_frames)  # the overhead view this process owns
            t0 = time.perf_counter()
            chunk = _predict_chunk(
                policy, pre, post, obs, self.obs_features, device, self.task, self.robot.name
            )
            self.inferences += 1
            logger.info(
                "%s: inference %d took %.0f ms -> %d steps",
                self.name,
                self.inferences,
                (time.perf_counter() - t0) * 1e3,
                min(len(chunk), max_steps),
            )
            for row in chunk[:max_steps]:
                self.queue.append({k: float(v) for k, v in zip(order, row.tolist())})
        self.robot.send_action(self.queue.popleft())


def build_arms(cfg: dict, args) -> tuple[list, dict, dict]:
    """Create both followers (own cameras only) and open the shared cameras here."""
    from lerobot.cameras.opencv import OpenCVCamera
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    missing = [f for f in FOLLOWERS if f not in cfg]
    if missing:
        raise SystemExit(
            f"{', '.join(missing)} not registered. Run: pixi run set-port {missing[0]}"
        )

    shared_specs = cfg.get(SHARED_CAMERAS_KEY, {}) if args.shared_cameras else {}
    shared_cams = {}
    for name, spec in shared_specs.items():
        logger.info("opening shared camera '%s' (index %s)", name, spec["index_or_path"])
        shared_cams[name] = OpenCVCamera(_camera_config(spec))

    robots, tasks = [], {"follower_left": args.task_left, "follower_right": args.task_right}
    for key in FOLLOWERS:
        info = cfg[key]
        own = {n: _camera_config(s) for n, s in info.get("cameras", {}).items() if n not in shared_cams}
        logger.info(
            "%s: port=%s id=%s cameras=%s + shared %s",
            key,
            info["port"],
            info["id"],
            sorted(own) or "(none)",
            sorted(shared_cams) or "(none)",
        )
        robot = SO101Follower(
            SO101FollowerConfig(
                port=info["port"],
                id=info["id"],
                cameras=own,
                max_relative_target=args.max_rel,
            )
        )
        robots.append(Arm(key, robot, tasks[key]))
    return robots, shared_cams, shared_specs


def load_policy(args):
    """Load the checkpoint once and build its processors."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.utils.device_utils import get_safe_torch_device

    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.pretrained_path = args.policy
    cfg.device = args.device
    if args.dtype:
        cfg.dtype = getattr(torch, args.dtype)

    logger.info("loading %s on %s (%s)", args.policy, cfg.device, args.dtype or "checkpoint dtype")
    policy = get_policy_class(cfg.type).from_pretrained(args.policy, config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=args.policy,
        preprocessor_overrides={"device_processor": {"device": cfg.device}},
    )
    for p in (policy, pre, post):
        if hasattr(p, "reset"):
            p.reset()
    return policy, pre, post, get_safe_torch_device(cfg.device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", default="lerobot/MolmoAct2-SO100_101-LeRobot")
    parser.add_argument("--task-left", required=True, help="Instruction for the left arm (English).")
    parser.add_argument("--task-right", required=True, help="Instruction for the right arm (English).")
    parser.add_argument("--fps", type=float, default=30.0, help="Control-loop rate (default %(default)s).")
    parser.add_argument(
        "--max-rel",
        type=float,
        default=5.0,
        help="Max degrees a joint may move per step. Keep it low until the motion looks sane "
        "(default %(default)s). Pass 0 to disable, only after checking the behaviour.",
    )
    parser.add_argument("--duration", type=float, default=0.0, help="Stop after N seconds (0 = until Ctrl+C).")
    parser.add_argument("--device", default=None, help="cuda / cpu (auto-detected if omitted).")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument(
        "--no-shared-cameras",
        dest="shared_cameras",
        action="store_false",
        help="Use only each arm's own cameras (one overhead per arm) instead of the shared one.",
    )
    parser.add_argument("--connect-only", action="store_true", help="Connect and disconnect without moving.")
    args = parser.parse_args()

    if args.fps <= 0:
        raise SystemExit(f"--fps must be positive, got {args.fps}")
    if args.max_rel < 0:
        raise SystemExit(f"--max-rel must be >= 0, got {args.max_rel}")
    args.max_rel = args.max_rel or None  # lerobot reads None as "no cap"
    if args.max_rel is None:
        logger.warning("--max-rel 0: the safety cap is OFF; the arms may move at full speed")

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.device is None:
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cpu":
        logger.warning("running on the CPU: inference will take many seconds per chunk")

    cfg = _load()
    arms, shared_cams, shared_specs = build_arms(cfg, args)
    policy, pre, post, device = load_policy(args)
    order = _action_order(arms[0].robot, policy)
    for arm in arms:
        arm.obs_features = _observation_features(arm.robot, policy, shared_specs)
    max_steps = int(getattr(policy.config, "n_action_steps", 0)) or 1 << 30

    connected = []
    try:
        for name, cam in shared_cams.items():
            cam.connect()
            connected.append((f"camera {name}", cam))
        for arm in arms:
            logger.info("connecting %s ...", arm.name)
            arm.robot.connect(calibrate=False)
            connected.append((arm.name, arm.robot))
            if not arm.robot.is_calibrated:
                raise SystemExit(f"{arm.name} is not calibrated. Run: pixi run calibrate {arm.name}")

        logger.info("all connected. Action joints: %s", order)
        logger.info("observation features: %s", sorted(arms[0].obs_features))
        if args.connect_only:
            logger.info("--connect-only: nothing was moved.")
            return

        input(
            "\nClear the table, make sure one person is watching each arm, then press Enter to start "
            "(Ctrl+C stops; the arms may go limp when the motors release)..."
        )

        period, deadline = 1.0 / args.fps, time.perf_counter()
        stop_at = time.perf_counter() + args.duration if args.duration > 0 else None
        overruns = 0
        while stop_at is None or time.perf_counter() < stop_at:
            frames = {name: cam.read_latest() for name, cam in shared_cams.items()}
            for arm in arms:
                arm.step(policy, pre, post, device, order, frames, max_steps)
            deadline += period
            sleep = deadline - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                # An inference blocks the whole loop, so overruns are expected right after one.
                overruns += 1
                if overruns % 100 == 0:
                    logger.warning("control loop is behind by %.0f ms", -sleep * 1e3)
                deadline = time.perf_counter()

    except KeyboardInterrupt:
        logger.info("\nstopping ...")
    finally:
        # Release each device on its own, so one failure cannot block the rest.
        for name, dev in reversed(connected):
            try:
                dev.disconnect()
                logger.info("%s: disconnected", name)
            except Exception as exc:
                logger.warning("failed to disconnect %s: %s", name, exc)


if __name__ == "__main__":
    main()
