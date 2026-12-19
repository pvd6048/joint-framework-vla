"""Keep normalization requirements consistent between preparation and use."""
import hashlib


def fingerprints(root, requires_relative):
    meta = root / "meta"
    paths = [root / "READY", meta / "stats.json", meta / "episodes.jsonl",
             meta / "modality.json"]
    relative = meta / "relative_stats.json"
    if requires_relative or relative.exists():
        paths.append(relative)
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def dataset_fingerprints(root):
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.types import ActionRepresentation
    from vlu.config import EMBODIMENT

    actions = MODALITY_CONFIGS[EMBODIMENT]["action"].action_configs or ()
    required = any(a.rep == ActionRepresentation.RELATIVE for a in actions)
    return fingerprints(root, required)
