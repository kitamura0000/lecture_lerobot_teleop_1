"""Run `lerobot-rollout`, but load the policy weights on the CPU first.

LeRobot 0.7.0 reads the whole `model.safetensors` straight onto the target device
before casting it to the policy's dtype. For MolmoAct2 that file is 21.8 GB of
float32, which does not fit on a 16 GB GPU even with `--policy.dtype=bfloat16`
(CUDA out of memory during load). Reading it on the CPU and letting
`from_pretrained` move the already-cast policy to the GPU afterwards keeps the
GPU at about 11 GB. For small policies the only cost is a slightly slower load.

Usage is identical to `lerobot-rollout`; all arguments are forwarded.
"""

from lerobot.policies.pretrained import PreTrainedPolicy

_orig_load = PreTrainedPolicy._load_as_safetensor.__func__


@classmethod
def _load_on_cpu(cls, model, model_file, map_location, strict):
    # from_pretrained() calls policy.to(device) right after this, so the GPU move still happens.
    return _orig_load(cls, model, model_file, "cpu", strict)


PreTrainedPolicy._load_as_safetensor = _load_on_cpu

if __name__ == "__main__":
    from lerobot.scripts.lerobot_rollout import main

    main()
