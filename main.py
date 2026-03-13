import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def init_plugin(config: dict):
    params = config.get("plugin_params", {})
    backend = (config.get("backend") or "").lower()
    use_cuda = bool(torch is not None and backend.startswith("pytorch") and torch.cuda.is_available())
    return {
        "device": "cuda" if use_cuda else "cpu",
        "use_torch": bool(torch is not None),
        "strength": float(params.get("strength", 0.5)),
    }


def process_frame(frame_hwc: np.ndarray, n: int, config: dict, state: dict) -> np.ndarray:
    _ = n
    _ = config
    strength = float(state.get("strength", 0.5))
    strength = max(0.0, min(1.0, strength))

    if state.get("use_torch") and torch is not None:
        tensor = torch.from_numpy(frame_hwc)
        tensor = torch.clamp(tensor + (0.08 * strength), 0.0, 1.0)
        return tensor.cpu().numpy().astype(np.float32, copy=False)

    return np.clip(frame_hwc + (0.08 * strength), 0.0, 1.0).astype(np.float32, copy=False)
