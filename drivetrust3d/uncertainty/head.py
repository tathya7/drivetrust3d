"""A small head on frozen VGGT patch tokens that predicts each pixel's depth error quantiles.

The backbone never trains. Per image, the head maps the aggregator's last-layer patch tokens
(h x w x 2048, one per 14 x 14 patch) to a small embedding with a 3 x 3 context, reads it at each
pixel by bilinear interpolation between patch centres, and adds what the calibrator sees (log
confidence, log corrected depth, optionally the camera) plus the pixel's place in the image. It outputs the
|log(pred / gt)| quantiles at LEVELS, non-decreasing by construction, trained with the pinball
loss. With use_tokens=False it is the same network on the per-pixel inputs alone: the control
that says whether any gain comes from the tokens.

With n_cameras=0 the head has no camera input, so nothing in it belongs to one rig: the camera is
left to the per-rig calibrator that turns the head's score into intervals (TrustModule), and the
same head can be applied to another rig's cameras. The pixel's place is relative to the image's
content box, so padding (Waymo's side cameras) does not move it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from drivetrust3d.eval.uncertainty import LEVELS


def bilinear_corners(u: np.ndarray, v: np.ndarray, grid_hw: Tuple[int, int], patch: int):
    """For pixels (u, v) of the input image: the flat indices (y * w + x) of the four patches whose
    centres surround each pixel centre, and their bilinear weights, (N, 4) each. Patch (x, y) is
    centred at pixel coordinate (x + 0.5) * patch - 0.5; pixels beyond the outer centres take the
    edge patch."""
    h, w = grid_hw
    fx = np.clip((u + 0.5) / patch - 0.5, 0, w - 1)
    fy = np.clip((v + 0.5) / patch - 0.5, 0, h - 1)
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    ax, ay = (fx - x0).astype(np.float32), (fy - y0).astype(np.float32)
    corners = np.stack([y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1], axis=1)
    weights = np.stack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay], axis=1)
    return corners, weights


def pinball_loss(q: torch.Tensor, err: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Mean quantile loss of predicted quantiles q (N, L) at levels (L,) for targets err (N,)."""
    diff = err[:, None] - q
    return torch.maximum(levels * diff, (levels - 1) * diff).mean()


def inverse_softplus(y: np.ndarray) -> np.ndarray:
    return y + np.log(-np.expm1(-y))


class ErrorHead(nn.Module):
    N_PIXEL_INPUTS = 4  # standardised log confidence and log depth; u, v over the content box

    def __init__(self, n_cameras: int = 0, use_tokens: bool = True, token_dim: int = 2048,
                 hidden: int = 256, embed: int = 64, width: int = 128):
        super().__init__()
        self.config = dict(n_cameras=n_cameras, use_tokens=use_tokens, token_dim=token_dim, hidden=hidden,
                           embed=embed, width=width)
        self.use_tokens = use_tokens
        self.n_cameras = n_cameras
        if use_tokens:
            self.norm = nn.LayerNorm(token_dim)
            self.project = nn.Linear(token_dim, hidden)
            self.context = nn.Conv2d(hidden, embed, kernel_size=3, padding=1)
        n_in = (embed if use_tokens else 0) + self.N_PIXEL_INPUTS + n_cameras
        self.mlp = nn.Sequential(nn.Linear(n_in, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, len(LEVELS)))
        self.register_buffer("levels", torch.tensor(LEVELS, dtype=torch.float32))
        self.register_buffer("input_mean", torch.zeros(2))
        self.register_buffer("input_std", torch.ones(2))

    def start_from(self, err: np.ndarray, log_conf: np.ndarray, log_depth: np.ndarray) -> None:
        """Standardise the inputs on the training pixels and start every pixel at the training
        error quantiles, so training begins from the constant interval."""
        q = np.quantile(err, LEVELS)
        steps = np.maximum(np.diff(q, prepend=0.0), 1e-4)
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.01)
            self.mlp[-1].bias.copy_(torch.tensor(inverse_softplus(steps), dtype=torch.float32))
            self.input_mean.copy_(torch.tensor([log_conf.mean(), log_depth.mean()], dtype=torch.float32))
            self.input_std.copy_(torch.tensor([max(log_conf.std(), 1e-6), max(log_depth.std(), 1e-6)],
                                              dtype=torch.float32))

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, h, w, C) tokens -> (B, h, w, E) embedding."""
        x = F.gelu(self.project(self.norm(tokens)))
        x = F.gelu(self.context(x.permute(0, 3, 1, 2)))
        return x.permute(0, 2, 3, 1)

    def forward(self, tokens, image, corners, weights, log_conf, log_depth, uv, camera) -> torch.Tensor:
        """Quantiles (N, L) for N pixels.

        tokens (B, h, w, C) of the batch's images (ignored without tokens); image (N,) each pixel's
        image in the batch; corners, weights (N, 4) from bilinear_corners; log_conf, log_depth (N,);
        uv (N, 2) in [0, 1] over the image's content; camera (N,) integer codes (ignored without a
        camera input).
        """
        scalars = (torch.stack([log_conf, log_depth], 1) - self.input_mean) / self.input_std
        parts = [scalars, uv]
        if self.n_cameras:
            parts.append(F.one_hot(camera, self.n_cameras).float())
        if self.use_tokens:
            e = self.embed(tokens)
            B, h, w, E = e.shape
            rows = e.reshape(B * h * w, E)[image[:, None] * (h * w) + corners]  # (N, 4, E)
            parts.insert(0, (rows * weights[..., None]).sum(1))
        return torch.cumsum(F.softplus(self.mlp(torch.cat(parts, 1))), dim=1)


FORMAT = 1


def save_head(path: Union[str, Path], head: ErrorHead, meta: dict) -> None:
    """Weights, the constructor's arguments and a JSON-like meta record (camera names, data, ...)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    torch.save({"format": FORMAT, "config": head.config, "state_dict": state, "meta": meta}, path)


def load_head(path: Union[str, Path], device: str = "cpu"):
    """(ErrorHead in eval mode, meta) from save_head."""
    d = torch.load(path, map_location=device, weights_only=True)
    if d.get("format") != FORMAT:
        raise ValueError(f"{path} has format {d.get('format')}, this code reads {FORMAT}")
    head = ErrorHead(**d["config"])
    head.load_state_dict(d["state_dict"])
    return head.to(device).eval(), d["meta"]
