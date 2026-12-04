#!/usr/bin/env python3
"""Extract OpenD4RT video representations for LeRobot latent segments.

The input layout and output naming follow ``extract_trace_from_ta.py``.  For
each ``latents/chunk-XXX/<view>/*.pth`` segment, the corresponding frames are
read from the episode video, encoded by D4RT, and saved to
``trace/chunk-XXX/<view>/*.pth``.

The saved tensor has shape ``[T', H' * W', D]``.  ``T'``, ``H'`` and ``W'``
are the D4RT patch-grid dimensions after patch embedding and token capping.
The singleton batch dimension and the optional aspect-ratio token are removed.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import traceback
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
import torch
from tqdm import tqdm


VIEWS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
VIEW_IMAGE_SIZES = {
    "observation.images.cam_high": (256, 320),
    "observation.images.cam_left_wrist": (128, 160),
    "observation.images.cam_right_wrist": (128, 160),
}
SCRIPT_DIR = Path(__file__).resolve().parent
D4RT_ROOT = SCRIPT_DIR / "Open-d4rt"


def add_d4rt_to_python_path(d4rt_root: Path) -> Path:
    """Make the OpenD4RT checkout importable and return its absolute path."""
    root = d4rt_root.expanduser().resolve()
    required = (root / "src" / "model" / "d4rt.py", root / "src" / "core")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Invalid OpenD4RT root {root}; missing: {', '.join(missing)}"
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def unwrap_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    """Accept raw state dicts and common wrapped checkpoint formats."""
    if isinstance(payload, dict):
        for key in ("state_dict", "model", "module", "network", "net"):
            value = payload.get(key)
            if isinstance(value, dict):
                return value
        if payload and all(torch.is_tensor(value) for value in payload.values()):
            return payload
    return {}


def build_d4rt_model(
    model_config: Path,
    checkpoint: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, tuple[int, int]]:
    """Build D4RT exactly as in ``eval_track3d_in_worldtrack.py``."""
    add_d4rt_to_python_path(D4RT_ROOT)
    from src.core import load_checkpoint, load_yaml_config
    from src.model import build_model

    config_path = model_config.expanduser().resolve()
    checkpoint_path = checkpoint.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    cfg = load_yaml_config(config_path)
    model = build_model(cfg["model"]).eval()
    payload = load_checkpoint(checkpoint_path, map_location="cpu")
    state_dict = unwrap_state_dict(payload)
    if not state_dict:
        raise RuntimeError(f"No model weights found in checkpoint: {checkpoint_path}")
    load_result = model.load_state_dict(state_dict, strict=False)
    print(
        f"[INFO] loaded {checkpoint_path}; missing keys="
        f"{len(load_result.missing_keys)}, unexpected keys={len(load_result.unexpected_keys)}"
    )
    model.to(device).eval()

    image_size = cfg.get_path("model.input.image_size", [256, 256])
    if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
        raise ValueError(f"model.input.image_size must be [H, W], got {image_size!r}")
    return model, (int(image_size[0]), int(image_size[1]))


def discover_task_roots(dataset_root: Path) -> list[Path]:
    """Support one task root or a parent containing multiple task roots."""
    root = dataset_root.expanduser().resolve()
    markers = ("latents", "videos", "meta")
    if all((root / marker).exists() for marker in markers):
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    tasks = [
        child
        for child in sorted(root.iterdir())
        if child.is_dir() and all((child / marker).exists() for marker in markers)
    ]
    if not tasks:
        raise FileNotFoundError(
            f"No task directories found under {root}; expected latents/videos/meta"
        )
    return tasks


def parse_devices(device: str, devices: str) -> list[str]:
    parsed = (
        [item.strip() for item in devices.split(",") if item.strip()]
        if devices.strip()
        else [device.strip() or "cuda:0"]
    )
    for item in parsed:
        dev = torch.device(item)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {item}")
    return parsed


def iter_episode_latent_files(view_path: Path) -> Iterable[Path]:
    return sorted(path for path in view_path.iterdir() if path.is_file() and path.suffix == ".pth")


def read_selected_video_frames(video_path: Path, frame_ids: Sequence[int]) -> np.ndarray:
    """Decode selected frames once, returning RGB uint8 ``[T,H,W,3]``."""
    requested = [int(frame_id) for frame_id in frame_ids]
    if not requested:
        raise ValueError(f"No frame ids requested for {video_path}")
    if any(frame_id < 0 for frame_id in requested):
        raise ValueError(f"Negative frame id requested for {video_path}: {requested}")
    if len(set(requested)) != len(requested):
        raise ValueError(f"Duplicate frame ids requested for {video_path}: {requested}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    wanted = set(requested)
    decoded: dict[int, np.ndarray] = {}
    max_frame = max(requested)
    frame_index = 0
    try:
        while frame_index <= max_frame:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_index in wanted:
                decoded[frame_index] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_index += 1
    finally:
        cap.release()

    missing = [frame_id for frame_id in requested if frame_id not in decoded]
    if missing:
        raise RuntimeError(f"Failed to decode frame(s) {missing} from {video_path}")
    return np.stack([decoded[frame_id] for frame_id in requested], axis=0)


def prepare_video(
    frames_rgb: np.ndarray,
    image_size: tuple[int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match OpenD4RT evaluation preprocessing."""
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(f"Expected RGB frames [T,H,W,3], got {frames_rgb.shape}")
    model_h, model_w = image_size
    original_h, original_w = int(frames_rgb.shape[1]), int(frames_rgb.shape[2])
    interpolation = cv2.INTER_AREA if original_h >= model_h else cv2.INTER_LINEAR
    resized = np.stack(
        [cv2.resize(frame, (model_w, model_h), interpolation=interpolation) for frame in frames_rgb],
        axis=0,
    )
    video = (
        torch.from_numpy(resized)
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
        .unsqueeze(0)
        / 255.0
    )
    aspect_ratio = torch.tensor(
        [[float(original_w) / float(max(original_h, 1))]],
        device=device,
        dtype=torch.float32,
    )
    return video, aspect_ratio


def _triple(value: Any, default: int) -> tuple[int, int, int]:
    if isinstance(value, (tuple, list)):
        if len(value) != 3:
            raise ValueError(f"Expected a length-3 value, got {value!r}")
        return int(value[0]), int(value[1]), int(value[2])
    if value is None:
        return default, default, default
    scalar = int(value)
    return scalar, scalar, scalar


def _conv_output_size(
    input_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
) -> int:
    return (
        input_size + 2 * padding - dilation * (kernel_size - 1) - 1
    ) // stride + 1


def get_video_token_grid(
    model: torch.nn.Module,
    video_shape: Sequence[int],
    apply_token_cap: bool = True,
) -> tuple[int, int, int]:
    """Reproduce D4RT encoder patch-grid and token-cap shape calculations."""
    cached_model = getattr(model, "module", model)
    encoder = getattr(cached_model, "encoder", None)
    patch_embed = getattr(encoder, "patch_embed", None)
    if patch_embed is None:
        raise AttributeError("Loaded D4RT model has no encoder.patch_embed")
    if len(video_shape) != 5:
        raise ValueError(f"Expected video shape [B,T,C,H,W], got {tuple(video_shape)}")

    kernel = _triple(getattr(patch_embed, "kernel_size", None), 1)
    stride = _triple(getattr(patch_embed, "stride", kernel), 1)
    padding = _triple(getattr(patch_embed, "padding", None), 0)
    dilation = _triple(getattr(patch_embed, "dilation", None), 1)
    input_t_h_w = (int(video_shape[1]), int(video_shape[3]), int(video_shape[4]))
    grid = tuple(
        _conv_output_size(size, k, s, p, d)
        for size, k, s, p, d in zip(input_t_h_w, kernel, stride, padding, dilation)
    )
    temporal_tokens, height_tokens, width_tokens = grid
    if min(grid) <= 0:
        raise ValueError(
            f"Video {input_t_h_w} is too small for D4RT patch kernel {kernel}"
        )

    # Keep this identical to VideoPatchTransformerEncoder._token_cap.
    max_tokens = int(getattr(encoder, "max_tokens", 0) or 0)
    token_count = temporal_tokens * height_tokens * width_tokens
    if apply_token_cap and max_tokens > 0 and token_count > max_tokens:
        scale = (max_tokens / float(token_count)) ** 0.5
        height_tokens = max(1, int(round(height_tokens * scale)))
        width_tokens = max(1, int(round(width_tokens * scale)))
    return temporal_tokens, height_tokens, width_tokens


@torch.inference_mode()
def encode_video(
    model: torch.nn.Module,
    frames_rgb: np.ndarray,
    image_size: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    video, aspect_ratio = prepare_video(frames_rgb, image_size, device)
    # Conv3d cannot encode a clip shorter than its temporal patch kernel.  Such
    # clips are valid at episode boundaries, so repeat the final frame just
    # enough to make them encodable.
    cached_model = getattr(model, "module", model)
    patch_embed = getattr(getattr(cached_model, "encoder", None), "patch_embed", None)
    kernel_size = getattr(patch_embed, "kernel_size", (1, 1, 1))
    temporal_kernel = int(kernel_size[0] if isinstance(kernel_size, tuple) else kernel_size)
    if video.shape[1] < temporal_kernel:
        padding = video[:, -1:].expand(-1, temporal_kernel - video.shape[1], -1, -1, -1)
        video = torch.cat([video, padding], dim=1)
    encode = getattr(cached_model, "encode_video", None)
    if not callable(encode):
        raise AttributeError("Loaded D4RT model does not provide encode_video")
    # Preserve the native patch grid for each camera. The released config caps
    # the whole clip at 6144 tokens, which would otherwise shrink a 48-frame
    # 256x320 high-camera clip from 16x20 to approximately 14x18.
    raw_grid = get_video_token_grid(cached_model, video.shape, apply_token_cap=False)
    raw_token_count = raw_grid[0] * raw_grid[1] * raw_grid[2]
    encoder = getattr(cached_model, "encoder", None)
    configured_max_tokens = int(getattr(encoder, "max_tokens", 0) or 0)
    if encoder is not None and configured_max_tokens < raw_token_count:
        encoder.max_tokens = raw_token_count
    temporal_tokens, height_tokens, width_tokens = get_video_token_grid(
        cached_model, video.shape, apply_token_cap=True
    )
    memory = encode(video=video, aspect_ratio=aspect_ratio)
    if memory.ndim != 3 or memory.shape[0] != 1:
        raise RuntimeError(f"D4RT encode_video returned unexpected shape: {tuple(memory.shape)}")
    video_token_count = temporal_tokens * height_tokens * width_tokens
    extra_token_count = int(memory.shape[1]) - video_token_count
    if extra_token_count not in (0, 1):
        raise RuntimeError(
            "D4RT token count does not match the reconstructed video grid: "
            f"memory={tuple(memory.shape)}, grid="
            f"({temporal_tokens}, {height_tokens}, {width_tokens}), "
            f"extra_tokens={extra_token_count}"
        )
    # encode_video appends the aspect-ratio token after all video tokens.
    video_tokens = memory[:, :video_token_count]
    representation = video_tokens.reshape(
        1,
        temporal_tokens,
        height_tokens * width_tokens,
        memory.shape[-1],
    )
    return representation[0].detach().to(device="cpu")


def process_task(
    task_root: Path,
    model: torch.nn.Module,
    image_size: tuple[int, int],
    device: torch.device,
    skip_existing: bool,
    fail_fast: bool,
) -> tuple[int, int]:
    video_root = task_root / "videos"
    latent_root = task_root / "latents"
    trace_root = task_root / "trace"
    completed = 0
    failed = 0

    for chunk_dir in tqdm(
        sorted(path for path in latent_root.iterdir() if path.is_dir()),
        desc=f"{task_root.name}: chunks",
        leave=False,
    ):
        chunk_name = chunk_dir.name
        for view in VIEWS:
            view_path = chunk_dir / view
            if not view_path.is_dir():
                continue
            output_dir = trace_root / chunk_name / view
            output_dir.mkdir(parents=True, exist_ok=True)
            video_dir = video_root / chunk_name / view
            view_image_size = VIEW_IMAGE_SIZES.get(view, image_size)

            for latent_path in tqdm(
                iter_episode_latent_files(view_path),
                desc=f"{task_root.name}/{chunk_name}/{view}",
                leave=False,
            ):
                output_path = output_dir / latent_path.name
                if skip_existing and output_path.exists():
                    continue
                video_name = f"{latent_path.name[:14]}.mp4"
                video_path = video_dir / video_name
                try:
                    latent = torch.load(latent_path, map_location="cpu", weights_only=False)
                    if not isinstance(latent, dict) or "frame_ids" not in latent:
                        raise KeyError(f"Missing frame_ids in {latent_path}")
                    frame_ids = [int(value) for value in latent["frame_ids"]]
                    frames_rgb = read_selected_video_frames(video_path, frame_ids)
                    representation = encode_video(
                        model, frames_rgb, view_image_size, device
                    )
                    torch.save(representation, output_path)
                    completed += 1
                except Exception as exc:
                    failed += 1
                    print(f"[WARN] failed on {latent_path}: {exc}")
                    if fail_fast:
                        raise

    print(f"[OK] finished task: {task_root} (saved={completed}, failed={failed})")
    return completed, failed


def run_worker(
    worker_id: int,
    task_roots: Sequence[str],
    model_config: str,
    checkpoint: str,
    device_name: str,
    skip_existing: bool,
    fail_fast: bool,
) -> None:
    try:
        print(f"[INFO] worker {worker_id} starting on {device_name}")
        device = torch.device(device_name)
        if device.type == "cuda" and device.index is not None:
            torch.cuda.set_device(device.index)
        model, image_size = build_d4rt_model(
            Path(model_config), Path(checkpoint), device
        )
        total_saved = 0
        total_failed = 0
        for task_root in task_roots:
            saved, failed = process_task(
                Path(task_root), model, image_size, device, skip_existing, fail_fast
            )
            total_saved += saved
            total_failed += failed
        print(
            f"[INFO] worker {worker_id} finished on {device_name} "
            f"(saved={total_saved}, failed={total_failed})"
        )
        if total_failed:
            raise RuntimeError(f"Worker {worker_id} had {total_failed} failed segment(s)")
    except Exception:
        print(f"[ERROR] worker {worker_id} failed on {device_name}")
        print(traceback.format_exc())
        raise


def launch_parallel(
    task_roots: Sequence[Path],
    model_config: Path,
    checkpoint: Path,
    devices: Sequence[str],
    skip_existing: bool,
    fail_fast: bool,
    max_concurrent_tasks: int,
) -> None:
    # Allow more workers than devices when explicitly requested. Devices are
    # assigned round-robin, so one GPU with max_concurrent_tasks=2 runs two
    # task processes on that GPU and loads one model copy per process.
    max_workers = min(len(task_roots), max(1, max_concurrent_tasks))
    if max_workers == 1:
        run_worker(
            0,
            [str(path) for path in task_roots],
            str(model_config),
            str(checkpoint),
            devices[0],
            skip_existing,
            fail_fast,
        )
        return

    ctx = mp.get_context("spawn")
    for wave_start in range(0, len(task_roots), max_workers):
        wave_tasks = task_roots[wave_start : wave_start + max_workers]
        processes: list[mp.Process] = []
        for worker_id, task_root in enumerate(wave_tasks):
            process = ctx.Process(
                target=run_worker,
                args=(
                    worker_id,
                    [str(task_root)],
                    str(model_config),
                    str(checkpoint),
                    devices[worker_id % len(devices)],
                    skip_existing,
                    fail_fast,
                ),
            )
            process.start()
            processes.append(process)
        for process in processes:
            process.join()
        failed_processes = [process for process in processes if process.exitcode != 0]
        if failed_processes:
            raise RuntimeError(
                f"{len(failed_processes)} D4RT extraction worker(s) failed in this wave"
            )


def parse_args() -> argparse.Namespace:
    default_experiment = D4RT_ROOT / "checkpoints" / "OpenD4RT_48CLIP_9Mix_NoCropAUG"
    parser = argparse.ArgumentParser(
        description="Extract OpenD4RT video representations into the LeRobot trace directory."
    )
    parser.add_argument("--dataset-root", required=True, help="Task root or parent of task roots")
    parser.add_argument(
        "--model-config", default=str(default_experiment / "model.yaml"), help="D4RT model YAML"
    )
    parser.add_argument(
        "--checkpoint", default=str(default_experiment / "opend4rt.ckpt"), help="D4RT checkpoint"
    )
    parser.add_argument("--device", default="cuda:0", help="Single device, e.g. cuda:0 or cpu")
    parser.add_argument("--devices", default="", help="Comma-separated devices for task parallelism")
    parser.add_argument("--task-names", nargs="*", default=None, help="Optional task-name subset")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing trace files")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on the first failed segment")
    parser.add_argument(
        "--max-concurrent-tasks",
        type=int,
        default=0,
        help=(
            "Maximum concurrent task processes; devices are assigned round-robin. "
            "0 starts one process per supplied device"
        ),
    )
    return parser.parse_args()


def main() -> None:
    '''
        python preprocess/extract_d4rt.py \
            --dataset-root /path/to/dataset \
            --device cuda:0
    '''
    args = parse_args()
    task_roots = discover_task_roots(Path(args.dataset_root))
    if args.task_names:
        selected = set(args.task_names)
        task_roots = [path for path in task_roots if path.name in selected]
        if not task_roots:
            raise ValueError(f"No tasks matched --task-names: {sorted(selected)}")
    devices = parse_devices(args.device, args.devices)
    max_concurrent_tasks = args.max_concurrent_tasks or len(devices)
    if max_concurrent_tasks < 1:
        raise ValueError("--max-concurrent-tasks must be >= 0")
    print(f"[INFO] found {len(task_roots)} task(s): {[path.name for path in task_roots]}")
    print(f"[INFO] using devices: {devices}")
    launch_parallel(
        task_roots=task_roots,
        model_config=Path(args.model_config).expanduser(),
        checkpoint=Path(args.checkpoint).expanduser(),
        devices=devices,
        skip_existing=not args.overwrite,
        fail_fast=args.fail_fast,
        max_concurrent_tasks=max_concurrent_tasks,
    )


if __name__ == "__main__":
    main()
