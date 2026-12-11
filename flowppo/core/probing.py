"""Antithetic terminal-gradient continuation probing and RMS advantage normalization (Section 3.2)."""

from __future__ import annotations

import torch


def unit_terminal_direction(grad_z: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Normalize terminal reward gradient h_i = dR / dz_i into unit probe u_i (Eq. 7)."""
    flat = grad_z.detach().double().flatten(1)
    norms = flat.norm(p=2, dim=1, keepdim=True).clamp_min(float(eps))
    unit = (flat / norms).view_as(grad_z)
    return unit.to(dtype=grad_z.dtype)


def probe_radius(mu_ref: torch.Tensor, *, rho: float = 0.10) -> torch.Tensor:
    """Relative clean-action probe radius B_i = rho * ||mu_ref_i||_2 (Eq. 7, default rho = 0.10)."""
    if rho <= 0.0:
        raise ValueError(f"Probe radius ratio rho must be positive, got {rho}")
    norms = mu_ref.detach().double().flatten(1).norm(p=2, dim=1)
    shape = (mu_ref.shape[0],) + (1,) * (mu_ref.ndim - 1)
    return (float(rho) * norms).view(shape).to(dtype=mu_ref.dtype)


def antithetic_actions(
    mu_ref: torch.Tensor,
    unit_dir: torch.Tensor,
    radius: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct equiprobable symmetric clean-latent probes a_{i,+} and a_{i,-} around mu_ref."""
    offset = radius.to(dtype=mu_ref.dtype, device=mu_ref.device) * unit_dir.to(
        dtype=mu_ref.dtype, device=mu_ref.device
    )
    return (mu_ref.detach() + offset).detach(), (mu_ref.detach() - offset).detach()


def continuation_reward_gap(r_plus: torch.Tensor, r_minus: torch.Tensor) -> torch.Tensor:
    """Half-difference verified continuation return g_i = 0.5 * (R_{i,+} - R_{i,-}) (Eq. 8)."""
    plus = r_plus.detach().double().view(-1)
    minus = r_minus.detach().double().view(-1)
    if plus.shape != minus.shape:
        raise ValueError(f"Mismatched branch reward shapes: {plus.shape} vs {minus.shape}")
    return (0.5 * (plus - minus)).float()


def rms_advantages(
    gaps: torch.Tensor,
    *,
    eps_rms: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Critic-free group RMS advantage normalization A_{i,b} = b * g_i / G (Eq. 9)."""
    g = gaps.detach().double().view(-1)
    if g.numel() == 0 or not bool(torch.isfinite(g).all()):
        raise ValueError("Expected non-empty finite continuation reward gaps")
    rms = float(torch.sqrt(g.square().mean() + float(eps_rms)).item())
    adv_plus = (g / rms).float()
    adv_minus = (-g / rms).float()
    return adv_plus, adv_minus, rms
