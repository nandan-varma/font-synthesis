"""Load a trained checkpoint and generate stroke sequences."""

import math
import os
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from .alphabet import MAX_CHAR_LEN, VOCAB_SIZE, encode
from .device import auto_device
from .model import HandwritingRNN


def load_model(
    checkpoint_path: str,
    device: Optional[torch.device] = None,
) -> HandwritingRNN:
    device = device or auto_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt.get('config', {})
    model = HandwritingRNN(
        lstm_size=cfg.get('lstm_size', 512),
        output_mixtures=cfg.get('output_mixtures', 30),
        attention_mixtures=cfg.get('attention_mixtures', 10),
        vocab_size=cfg.get('vocab_size', VOCAB_SIZE),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model


def _validate_inputs(
    lines: Sequence[str],
    biases: Optional[Sequence[float]],
    styles: Optional[Sequence[int]],
    style_dir: str,
) -> List[float]:
    if not lines:
        raise ValueError("At least one line of text is required")
    if biases is None:
        biases = [0.5] * len(lines)
    elif len(biases) != len(lines):
        raise ValueError(
            f"Got {len(biases)} biases for {len(lines)} lines"
        )
    if styles is not None and len(styles) != len(lines):
        raise ValueError(
            f"Got {len(styles)} styles for {len(lines)} lines"
        )

    for i, line in enumerate(lines):
        if not isinstance(line, str):
            raise TypeError(f"Line {i} must be a string, got {type(line).__name__}")
        if len(line) > MAX_CHAR_LEN:
            raise ValueError(
                f"Line {i} is {len(line)} characters; max is {MAX_CHAR_LEN}"
            )
        encode(line)
        if not math.isfinite(biases[i]):
            raise ValueError(f"Bias for line {i} must be finite, got {biases[i]}")
        if styles is not None:
            idx = styles[i]
            if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
                raise TypeError(f"Style for line {i} must be an integer, got {idx!r}")
            sp = os.path.join(style_dir, f"style-{idx}-strokes.npy")
            cp = os.path.join(style_dir, f"style-{idx}-chars.npy")
            if not (os.path.exists(sp) and os.path.exists(cp)):
                raise FileNotFoundError(
                    f"Style {idx} not found in {style_dir}/ "
                    f"(expected {os.path.basename(sp)} and {os.path.basename(cp)})"
                )
    return [float(b) for b in biases]


def generate(
    lines: List[str],
    checkpoint_path: Optional[str] = None,
    biases: Optional[List[float]] = None,
    styles: Optional[List[int]] = None,
    style_dir: str = "model/style",
    device: Optional[torch.device] = None,
) -> List[np.ndarray]:
    """Generate stroke arrays for each line of text."""
    lines = list(lines)
    biases = _validate_inputs(lines, biases, styles, style_dir)
    device = device or auto_device()
    if checkpoint_path is None:
        checkpoint_path = _find_checkpoint()

    model = load_model(checkpoint_path, device)

    results = []
    for i, (line, bias) in enumerate(zip(lines, biases)):
        encoded = encode(line)
        c = torch.from_numpy(encoded).long().unsqueeze(0)  # (1, T_c)
        c_len = len(encoded)
        style_strokes = None

        if styles is not None:
            idx = styles[i]
            sp = os.path.join(style_dir, f"style-{idx}-strokes.npy")
            cp = os.path.join(style_dir, f"style-{idx}-chars.npy")
            style_np = np.load(sp)
            style_chars = np.load(cp).tobytes().decode('utf-8')
            combined = encode(style_chars + " " + line)
            c = torch.from_numpy(combined).long().unsqueeze(0)
            c_len = len(combined)
            style_strokes = torch.from_numpy(style_np).float().unsqueeze(0)

        strokes = model.sample(
            c=c,
            c_len=c_len,
            bias=bias,
            max_steps=40 * max(len(line), 1),
            style_strokes=style_strokes,
            device=device,
        )
        results.append(strokes)

    return results


def _find_checkpoint(checkpoint_dir: str = "model/checkpoint") -> str:
    latest = os.path.join(checkpoint_dir, "latest.pt")
    if os.path.exists(latest):
        info = torch.load(latest, map_location='cpu', weights_only=True)
        if os.path.exists(info['path']):
            return info['path']
    pts = sorted(Path(checkpoint_dir).glob("model-*.pt"),
                 key=lambda p: int(p.stem.split('-')[1]))
    if pts:
        return str(pts[-1])
    raise FileNotFoundError(
        f"No checkpoint found in {checkpoint_dir}. Train first: bash overnight.sh"
    )
