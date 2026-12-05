
import json
import time
import argparse
from pathlib import Path

from lerobot.teleoperators.so_leader import (
    SO101Leader,
    SO101LeaderConfig,
)

from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig,
)


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / ".so101_arms.json"

TARGET_HZ = 20
TIME_PER_FRAME = 1.0 / TARGET_HZ

# 1回の指令で移動できる最大相対角度・値
# 関節は度、gripperは0～100のスケール
MAX_RELATIVE_TARGET = 1.0


# ============================================================
# 1. Load arm configurations
# ============================================================

def load_arms():
    """Load four arm configurations from JSON."""

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(CONFIG_PATH)

    cfg = json.loads(CONFIG_PATH.read_text())

    required = [
        "leader_left",
        "leader_right",
        "follower_left",
        "follower_right",
    ]

    for role in required:
        if role not in cfg:
            raise ValueError(f"{role} is not registered")

    # 同一ポートの重複接続を防止
    ports = [cfg[role]["port"] for role in required]

    if len(set(ports)) != 4:
        raise ValueError(
            f"Duplicate serial ports detected: {ports}"
        )

    return cfg


# ============================================================
# 2. Create arm objects
# ============================================================

def create_arms(cfg):
    """Create two leaders and two followers."""

    leader_left = SO101Leader(
        SO101LeaderConfig(
            port=cfg["leader_left"]["port"],
            id=cfg["leader_left"]["id"],
        )
    )

    leader_right = SO101Leader(
        SO101LeaderConfig(
            port=cfg["leader_right"]["port"],
            id=cfg["leader_right"]["id"],
        )
    )

    follower_left = SO101Follower(
        SO101FollowerConfig(
            port=cfg["follower_left"]["port"],
            id=cfg["follower_left"]["id"],
            max_relative_target=MAX_RELATIVE_TARGET,
        )
    )

    follower_right = SO101Follower(
        SO101FollowerConfig(
            port=cfg["follower_right"]["port"],
            id=cfg["follower_right"]["id"],
            max_relative_target=MAX_RELATIVE_TARGET,
        )
    )

    return {
        "leader_left": leader_left,
        "leader_right": leader_right,
        "follower_left": follower_left,
        "follower_right": follower_right,
    }


# ============================================================
# 3. Connect arms
# ============================================================

def connect_arms(arms):
    """Connect all four arms."""

    connected = []

    # Followerを先に接続
    order = [
        "follower_left",
        "follower_right",
        "leader_left",
        "leader_right",
    ]

    try:
        for name in order:
            arm = arms[name]

            print(f"Connecting {name} ...")

            try:
                arm.connect(calibrate=False)
            except BaseException:
                if arm.is_connected:
                    connected.append((name, arm))
                raise

            connected.append((name, arm))

            if not arm.is_calibrated:
                raise RuntimeError(
                    f"{name} is not calibrated"
                )

            print(f"{name}: connected")

    except BaseException:
        disconnect_arms(connected)
        raise

    return connected


# ============================================================
# 4. Teleoperation loop
# ============================================================

def teleop_loop(arms):
    """Control two follower arms using two leader arms."""

    leader_left = arms["leader_left"]
    leader_right = arms["leader_right"]

    follower_left = arms["follower_left"]
    follower_right = arms["follower_right"]

    print("Dual SO101 teleoperation started.")
    print("Press Ctrl+C to stop.")

    while True:
        start = time.perf_counter()

        # 1. Read both leaders
        action_left = leader_left.get_action()
        action_right = leader_right.get_action()

        # 2. Send actions to corresponding followers
        follower_left.send_action(action_left)
        follower_right.send_action(action_right)

        # 3. Maintain target loop frequency
        elapsed = time.perf_counter() - start
        sleep_time = TIME_PER_FRAME - elapsed

        if sleep_time > 0:
            time.sleep(sleep_time)


# ============================================================
# 5. Disconnect arms
# ============================================================

def disconnect_arms(connected):
    """Disconnect all connected arms."""

    for name, arm in reversed(connected):
        try:
            arm.disconnect()
            print(f"{name}: disconnected")
        except Exception as e:
            print(f"Failed to disconnect {name}: {e}")


# ============================================================
# 6. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--connect-only",
        action="store_true",
        help="Connect and disconnect without moving the arms",
    )

    args = parser.parse_args()

    cfg = load_arms()

    arms = create_arms(cfg)

    connected = []

    try:
        connected = connect_arms(arms)

        print("\nAll four arms connected successfully.")

        if args.connect_only:
            print("Connection test completed.")
            return

        input(
            "\nCheck the arm positions and press Enter "
            "to start teleoperation..."
        )

        teleop_loop(arms)

    except KeyboardInterrupt:
        print("\nStopping teleoperation...")

    finally:
        disconnect_arms(connected)


if __name__ == "__main__":
    main()
