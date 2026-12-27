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

With output="evidential" the same network is the Trust3R baseline (arXiv 2605.19539): it outputs
a Normal-Inverse-Gamma prior (nu, alpha, beta) over the signed log-depth residual, trained with
the paper's NIG negative log-likelihood plus its evidence regulariser (weight 1e-3), and its
score is the paper's default readout, the epistemic variance beta / (nu (alpha - 1)). The
paper's mean (its gated residual head) corrects the geometry; the benchmark scores the backbone's
own depth, so the mean here is fixed at the backbone's prediction (a residual of 0), and the loss
then depends on |log(pred / gt)| alone. Its own intervals are the predictive Student-t's.
"""

from __future__ import annotations

import math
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


OUTPUTS = ("quantiles", "evidential")
EVIDENCE_WEIGHT = 1e-3  # Trust3R's lambda_evi
MIN_PARAM = 1e-4


def nig_loss(params: torch.Tensor, err: torch.Tensor, weight: float = EVIDENCE_WEIGHT) -> torch.Tensor:
    """Mean NIG negative log-likelihood of residuals with |residual| = err (N,) around a mean of 0,
    plus weight * |residual| (2 nu + alpha), as Trust3R's appendix (and Amini et al. 2020) give it.
    params (N, 3): nu, alpha, beta."""
    nu, alpha, beta = params.unbind(1)
    omega = 2 * beta * (1 + nu)
    nll = (0.5 * torch.log(math.pi / nu) - alpha * torch.log(omega)
           + (alpha + 0.5) * torch.log(nu * err ** 2 + omega) + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))
    return (nll + weight * err * (2 * nu + alpha)).mean()


def evidential_quantiles(params: np.ndarray, levels) -> np.ndarray:
    """Quantiles (N, L) of |residual| under the NIG's predictive Student-t: 2 alpha degrees of
    freedom, location 0, scale^2 = beta (1 + nu) / (nu alpha)."""
    from scipy.special import stdtrit

    nu, alpha, beta = (params[:, k].astype(np.float64) for k in range(3))
    scale = np.sqrt(beta * (1 + nu) / (nu * alpha))
    return np.stack([stdtrit(2 * alpha, 0.5 + p / 2) * scale for p in levels], 1).astype(np.float32)


class ErrorHead(nn.Module):
    N_PIXEL_INPUTS = 4  # standardised log confidence and log depth; u, v over the content box

    def __init__(self, n_cameras: int = 0, use_tokens: bool = True, token_dim: int = 2048,
                 hidden: int = 256, embed: int = 64, width: int = 128, output: str = "quantiles"):
        super().__init__()
        if output not in OUTPUTS:
            raise ValueError(f"output {output!r}; choose one of {OUTPUTS}")
        self.config = dict(n_cameras=n_cameras, use_tokens=use_tokens, token_dim=token_dim, hidden=hidden,
                           embed=embed, width=width, output=output)
        self.use_tokens = use_tokens
        self.n_cameras = n_cameras
        self.output = output
        if use_tokens:
            self.norm = nn.LayerNorm(token_dim)
            self.project = nn.Linear(token_dim, hidden)
            self.context = nn.Conv2d(hidden, embed, kernel_size=3, padding=1)
        n_in = (embed if use_tokens else 0) + self.N_PIXEL_INPUTS + n_cameras
        self.mlp = nn.Sequential(nn.Linear(n_in, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, len(LEVELS) if output == "quantiles" else 3))
        self.register_buffer("levels", torch.tensor(LEVELS, dtype=torch.float32))
        self.register_buffer("input_mean", torch.zeros(2))
        self.register_buffer("input_std", torch.ones(2))

    def start_from(self, err: np.ndarray, log_conf: np.ndarray, log_depth: np.ndarray) -> None:
        """Standardise the inputs on the training pixels and start every pixel at the training
        error quantiles, so training begins from the constant interval."""
        if self.output == "quantiles":
            q = np.quantile(err, LEVELS)
            bias = inverse_softplus(np.maximum(np.diff(q, prepend=0.0), 1e-4))
        else:  # nu = 1, alpha = 2, and the predictive scale at the training errors' root mean square
            nu, alpha = 1.0, 2.0
            beta = np.mean(err ** 2) * nu * alpha / (1 + nu)
            bias = inverse_softplus(np.array([nu, alpha - 1, beta]))
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.01)
            self.mlp[-1].bias.copy_(torch.tensor(bias, dtype=torch.float32))
            self.input_mean.copy_(torch.tensor([log_conf.mean(), log_depth.mean()], dtype=torch.float32))
            self.input_std.copy_(torch.tensor([max(log_conf.std(), 1e-6), max(log_depth.std(), 1e-6)],
                                              dtype=torch.float32))

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, h, w, C) tokens -> (B, h, w, E) embedding."""
        x = F.gelu(self.project(self.norm(tokens)))
        x = F.gelu(self.context(x.permute(0, 3, 1, 2)))
        return x.permute(0, 2, 3, 1)

    def forward(self, tokens, image, corners, weights, log_conf, log_depth, uv, camera) -> torch.Tensor:
        """Quantiles (N, L) for N pixels, or with output="evidential" (N, 3): nu, alpha, beta.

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
        out = F.softplus(self.mlp(torch.cat(parts, 1)))
        if self.output == "quantiles":
            return torch.cumsum(out, dim=1)
        return out + torch.tensor([0.0, 1.0, 0.0], device=out.device) + MIN_PARAM  # alpha > 1

    def loss(self, out: torch.Tensor, err: torch.Tensor) -> torch.Tensor:
        return pinball_loss(out, err, self.levels) if self.output == "quantiles" else nig_loss(out, err)

    def predictions(self, out: np.ndarray):
        """(quantiles (N, L) of |log(pred / gt)| at LEVELS, score (N,): higher = less trusted) from
        forward's output. The score is the 90% quantile, or the evidential head's epistemic variance."""
        levels = self.levels.cpu().numpy()
        if self.output == "quantiles":
            return out, out[:, int(np.flatnonzero(np.isclose(levels, 0.9))[0])]
        nu, alpha, beta = (out[:, k].astype(np.float64) for k in range(3))
        return evidential_quantiles(out, levels), (beta / (nu * (alpha - 1))).astype(np.float32)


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
