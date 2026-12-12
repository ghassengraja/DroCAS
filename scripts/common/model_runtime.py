"""Validated model loading and the shared training-time input normalization."""
import time
import numpy as np


def load_model(checkpoint_path):
    from pathlib import Path
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Trained checkpoint missing: {checkpoint_path}; use reference-only mode")
    import torch
    from network.SwinModel import SwinModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SwinModel(input_nc=3, output_nc=1, embed_dim=96)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    # DataParallel checkpoints are common; normalize only this known prefix.
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model, device


def tensor_from_pil(image, device):
    if image.mode != "RGB":
        image = image.convert("RGB")
    if image.size != (256, 256):
        image = image.resize((256, 256))
    return tensor_from_rgb(np.asarray(image), device)


def tensor_from_rgb(rgb, device):
    """Stage a local crop directly, preserving training-time [-1, 1] inputs."""
    import torch
    if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
        raise ValueError("Model input must be a 256x256 RGB uint8 array")
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    array = (array - .5) / .5
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def infer_pair(model, device, satellite, optical, *, timings=None):
    """Return actual preprocessing + inference + result transfer time and change %."""
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter_ns()
    with torch.inference_mode():
        sat_tensor = tensor_from_pil(satellite, device)
        uav_tensor = tensor_from_pil(optical, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        staged = time.perf_counter_ns()
        logits = model(sat_tensor, uav_tensor)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forwarded = time.perf_counter_ns()
        result = torch.sigmoid(logits)
        change = float((result > .5).float().mean().item() * 100)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    finished = time.perf_counter_ns()
    if timings is not None:
        timings.update(tensor_stage_ms=(staged - started) / 1e6,
                       model_forward_ms=(forwarded - staged) / 1e6,
                       mask_calc_ms=(finished - forwarded) / 1e6)
    return (finished - started) / 1e6, change
