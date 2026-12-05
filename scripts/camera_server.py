"""Publish the shared follower cameras over ZMQ so several runs can read one device.

A USB camera can only be opened by one process, so two simultaneous single-arm rollouts
cannot both open the overhead camera. This opens it once and publishes frames on a
`zmq.PUB` socket; each run subscribes with lerobot's `zmq` camera type, which keeps only
the latest frame (`zmq.CONFLATE`). Run it in its own terminal and leave it up:

    pixi run camera-server                      # serves every shared camera on port 5555
    pixi run eval --follower follower_left  --shared-server ...   # in another terminal
    pixi run eval --follower follower_right --shared-server ...   # and another, at the same time

The cameras come from the shared entries of `.so101_arms.json`, i.e. whatever was
registered with `pixi run set-camera <name> --follower shared --index N`.

Note that the arms stay unsynchronised: each run reads the latest published frame
independently, so the two see the same camera but step on their own clocks.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Reuse the registry so the server and the rollouts can never disagree about the camera list.
from so101 import DEFAULT_SERVER_PORT, SHARED_CAMERAS_KEY, _load  # noqa: E402


def build_config(cams: dict) -> dict:
    """Turn the saved shared cameras into the dict ImageServer expects.

    ImageServer drives every camera at one rate, so the fastest registered fps wins; a
    slower camera is then simply published as often as it can deliver.
    """
    fps = max(c["fps"] for c in cams.values())
    cameras = {}
    for name, c in cams.items():
        if c["type"] != "opencv":
            raise SystemExit(
                f"shared camera '{name}' has type '{c['type']}'; the server can only open local "
                f"OpenCV devices. Re-register it with: "
                f"pixi run set-camera {name} --follower shared --index N"
            )
        entry = {"device_id": c["index_or_path"], "shape": [c["height"], c["width"]]}
        if c.get("fourcc"):
            entry["fourcc"] = c["fourcc"]
        cameras[name] = entry
    return {"fps": fps, "cameras": cameras}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--port", type=int, default=DEFAULT_SERVER_PORT, help="Port to publish on (default %(default)s)."
    )
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        raise SystemExit(f"--port must be between 1 and 65535, got {args.port}")

    cams = _load().get(SHARED_CAMERAS_KEY)
    if not cams:
        raise SystemExit(
            "No shared cameras registered. Add one with: "
            "pixi run set-camera <name> --follower shared --index N"
        )

    config = build_config(cams)

    # Imported here so --help and the config checks above work without the full stack.
    # Import before opening any camera, so a missing dependency is reported immediately.
    try:
        from lerobot.cameras.zmq.image_server import ImageServer
    except ImportError as exc:
        raise SystemExit(
            f"{exc}\n\n"
            "The ZMQ camera needs pyzmq, which lerobot only pulls in through robot extras this\n"
            "project does not use. It is declared in pixi.toml — install it with:\n"
            "    pixi install\n"
        ) from exc

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name, c in config["cameras"].items():
        logging.info("serving '%s': device %s at %sx%s", name, c["device_id"], c["shape"][1], c["shape"][0])
    logging.info("publishing on tcp://*:%d at %d fps — Ctrl+C to stop", args.port, config["fps"])

    ImageServer(config, port=args.port).run()


if __name__ == "__main__":
    main()
