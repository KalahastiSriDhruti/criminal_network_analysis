from __future__ import annotations

from pathlib import Path

import numpy as np

from crimenet.vision.embeddings import EMBEDDING_DIM, l2_normalise

MODEL_ID = "openai/clip-vit-base-patch32"


def embed_clip(
    paths: list[Path], *, batch_size: int, device_name: str | None = None
) -> np.ndarray:
    """Embed image paths with the frozen CLIP visual projection."""

    try:
        import torch
        from PIL import Image
        from transformers import AutoProcessor, CLIPModel
    except ImportError as exc:
        raise RuntimeError(
            "CLIP dependencies are missing; install the project Colab extras and Pillow"
        ) from exc

    if not paths:
        raise ValueError("at least one image is required")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    print("CLIP_DEVICE", device, torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).eval().to(device)

    batches: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start : start + batch_size]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            vision_outputs = model.vision_model(pixel_values=pixels)
            projected = model.visual_projection(vision_outputs.pooler_output)
            batches.append(projected.float().cpu().numpy())
            completed = min(start + batch_size, len(paths))
            if start == 0 or completed == len(paths) or completed % (batch_size * 10) == 0:
                print("CLIP_PROGRESS", completed, "/", len(paths))
    embeddings = l2_normalise(np.concatenate(batches))
    if embeddings.shape != (len(paths), EMBEDDING_DIM):
        raise ValueError(f"unexpected embedding shape: {embeddings.shape}")
    return embeddings
