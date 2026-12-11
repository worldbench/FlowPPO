"""Clean-latent Gaussian surrogate and Tweedie Hutchinson scale calibration (Section 3.1)."""

from __future__ import annotations

from collections.abc import Callable
import statistics
import torch


# One-time Hutchinson medians reported in Appendix C.1 (M = 32 trajectories at theta_0).
DEFAULT_CALIBRATED_VARIANCE: dict[str, dict[int, float]] = {
    "sd35m": {35: 0.0303},
    "zimage": {
        1: 2.0617,
        2: 1.6615,
        3: 1.0195,
        4: 0.6429,
        5: 0.4213,
        6: 0.2661,
        7: 0.1316,
        8: 0.0422,
    },
    "toy": {3: 0.0350},
}


def clean_prediction(x_sigma: torch.Tensor, sigma: float | torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    """One-step clean-latent prediction mu_theta(x_sigma, sigma, c) = x_sigma - sigma * v_theta (Eq. 2)."""
    if isinstance(sigma, torch.Tensor):
        while sigma.ndim < x_sigma.ndim:
            sigma = sigma.unsqueeze(-1)
        return x_sigma - sigma.to(dtype=x_sigma.dtype, device=x_sigma.device) * velocity
    return x_sigma - float(sigma) * velocity


def euler_action_step(
    x_sigma: torch.Tensor,
    sigma: float,
    sigma_next: float,
    action: torch.Tensor,
) -> torch.Tensor:
    """Deterministic Euler step rewritten as an affine map of clean action a (Eq. 3)."""
    if sigma <= 0.0 or not (0.0 <= sigma_next < sigma):
        raise ValueError(f"Expected 0 <= sigma_next < sigma, got sigma={sigma}, sigma_next={sigma_next}")
    ratio = float(sigma_next) / float(sigma)
    return ratio * x_sigma + (1.0 - ratio) * action


def anchored_next_state(
    x_next_ref: torch.Tensor,
    sigma_k: float,
    sigma_next: float,
    action: torch.Tensor,
    mu_ref: torch.Tensor,
) -> torch.Tensor:
    """Affine continuation anchor x^a_{k+1} requiring zero extra DiT evaluations at step k (Eq. 4)."""
    if sigma_k <= 0.0 or not (0.0 <= sigma_next < sigma_k):
        raise ValueError(f"Expected 0 <= sigma_next < sigma_k, got sigma_k={sigma_k}, sigma_next={sigma_next}")
    weight = 1.0 - float(sigma_next) / float(sigma_k)
    return x_next_ref + weight * (action - mu_ref)


def hutchinson_trace_variance(
    clean_fn: Callable[[torch.Tensor], torch.Tensor],
    x_k: torch.Tensor,
    sigma_k: float,
    *,
    generator: torch.Generator | None = None,
    clamp_min: float = 1e-6,
) -> torch.Tensor:
    """Per-sample Hutchinson estimate of sigma_k^2 / ((1 - sigma_k) d) * tr(d mu / d x) (Eq. 6)."""
    if not (0.0 < float(sigma_k) < 1.0):
        raise ValueError(f"Tweedie calibration requires 0 < sigma_k < 1, got {sigma_k}")
    batch = x_k.shape[0]
    dim = x_k[0].numel()
    probe = torch.randn(x_k.shape, device=x_k.device, dtype=torch.float32, generator=generator)
    x_req = x_k.detach().float().requires_grad_(True)
    with torch.enable_grad():
        mu = clean_fn(x_req).float()
        vjp = torch.autograd.grad((mu * probe).sum(), x_req, create_graph=False)[0]
    quad = (vjp.flatten(1).double() * probe.flatten(1).double()).sum(dim=1)
    scale = (float(sigma_k) ** 2) / ((1.0 - float(sigma_k)) * float(dim))
    raw = scale * quad
    return raw.clamp_min(float(clamp_min)).float()


def calibrate_tweedie_scale(
    estimates: torch.Tensor | list[float],
    *,
    clamp_min: float = 1e-6,
) -> float:
    """Median across M Hutchinson draws with positive floor 1e-6 (Section 3.1, Eq. 6)."""
    if isinstance(estimates, torch.Tensor):
        values = [max(float(v), float(clamp_min)) for v in estimates.detach().cpu().flatten().tolist()]
    else:
        values = [max(float(v), float(clamp_min)) for v in estimates]
    if not values:
        raise ValueError("Expected at least one Hutchinson trace estimate")
    return float(statistics.median(values))
