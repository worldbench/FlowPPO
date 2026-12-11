"""Coordinatewise dual-clipped PPO surrogate and controlled local-objective baselines (Section 3.3 & App. E)."""

from __future__ import annotations

import torch


def coordinate_log_ratio(
    action: torch.Tensor,
    mu_ref: torch.Tensor,
    mu_theta: torch.Tensor,
    variance: float,
    *,
    log_ratio_clamp: float = 50.0,
) -> torch.Tensor:
    """Per-coordinate Gaussian surrogate log-ratio ell_{i,b,j}(theta) in FP64 (Eq. 10)."""
    if variance <= 0.0:
        raise ValueError(f"Surrogate variance s_k^2 must be strictly positive, got {variance}")
    act = action.double()
    ref = mu_ref.detach().double()
    cur = mu_theta.double()
    log_q = ((act - ref).square() - (act - cur).square()) / (2.0 * float(variance))
    return log_q.clamp(min=-float(log_ratio_clamp), max=float(log_ratio_clamp))


def dual_clipped_surrogate(
    ratio: torch.Tensor,
    advantage: torch.Tensor,
    *,
    clip_eps: float = 0.25,
    dual_clip: float = 3.0,
) -> torch.Tensor:
    """Coordinatewise PPO + dual-clip objective Psi(q, A) (Eqs. 11-12)."""
    if clip_eps <= 0.0 or dual_clip <= 1.0:
        raise ValueError(f"Expected clip_eps > 0 and dual_clip > 1, got {clip_eps}, {dual_clip}")
    adv = advantage.double()
    while adv.ndim < ratio.ndim:
        adv = adv.unsqueeze(-1)
    clipped = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps))
    ppo_term = torch.minimum(ratio * adv, clipped * adv)
    dual_term = torch.maximum(ppo_term, float(dual_clip) * adv)
    return torch.where(adv >= 0.0, ppo_term, dual_term)


def marginal_surrogate_kl(mu_theta: torch.Tensor, mu_ref: torch.Tensor, variance: float) -> torch.Tensor:
    """Dimension-normalized marginal surrogate KL D_KL(p_ref || p_theta) = mean(delta_j^2 / (2 s_k^2)) (Eq. 26)."""
    delta = mu_theta.detach().double() - mu_ref.detach().double()
    return (delta.square() / (2.0 * float(variance))).mean()


def coordinatewise_dual_clip_loss(
    mu_theta: torch.Tensor,
    mu_ref: torch.Tensor,
    action_plus: torch.Tensor,
    action_minus: torch.Tensor,
    adv_plus: torch.Tensor,
    adv_minus: torch.Tensor,
    variance: float,
    *,
    clip_eps: float = 0.25,
    dual_clip: float = 3.0,
    objective: str = "ppo",
    kl_weight: float = 1.0,
    awr_temp: float = 1.0,
    sym_cap: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute FlowPPO loss (Eq. 13) or controlled ablation surrogates (Appendix E) with KL/clip diagnostics."""
    if variance <= 0.0:
        raise ValueError(f"Surrogate variance s_k^2 must be positive, got {variance}")

    log_q_plus = coordinate_log_ratio(action_plus, mu_ref, mu_theta, variance)
    log_q_minus = coordinate_log_ratio(action_minus, mu_ref, mu_theta, variance)
    q_plus = torch.exp(log_q_plus)
    q_minus = torch.exp(log_q_minus)

    a_plus = adv_plus.detach().double().view(-1)
    a_minus = adv_minus.detach().double().view(-1)
    while a_plus.ndim < mu_theta.ndim:
        a_plus = a_plus.unsqueeze(-1)
        a_minus = a_minus.unsqueeze(-1)

    delta = mu_theta.double() - mu_ref.detach().double()
    eta = 0.5 * (action_plus.detach().double() - action_minus.detach().double())

    if objective == "ppo":
        psi_plus = dual_clipped_surrogate(q_plus, a_plus, clip_eps=clip_eps, dual_clip=dual_clip)
        psi_minus = dual_clipped_surrogate(q_minus, a_minus, clip_eps=clip_eps, dual_clip=dual_clip)
        loss = -0.5 * (psi_plus.mean() + psi_minus.mean())
    elif objective == "winner_mse":
        sign_a = torch.where(a_plus >= 0.0, 1.0, -1.0)
        loss = (a_plus.abs() * (delta - sign_a * eta).square() / (2.0 * float(variance))).mean()
    elif objective == "linear_kl":
        loss = (-(a_plus * eta * delta) / float(variance) + float(kl_weight) * delta.square() / (2.0 * float(variance))).mean()
    elif objective == "awr":
        weight = torch.sigmoid(2.0 * a_plus / float(awr_temp))
        loss = ((weight * (delta - eta).square() + (1.0 - weight) * (delta + eta).square()) / (2.0 * float(variance))).mean()
    elif objective == "symmetric_cap":
        c = float(sym_cap)
        loss = -0.5 * (a_plus * (torch.exp(log_q_plus.clamp(-c, c)) - torch.exp(log_q_minus.clamp(-c, c)))).mean()
    else:
        raise ValueError(f"Unsupported local surrogate objective: {objective!r}")

    with torch.no_grad():
        win_q = torch.where(a_plus >= 0.0, q_plus, q_minus)
        lose_q = torch.where(a_plus >= 0.0, q_minus, q_plus)
        pos_clip_frac = float((win_q > 1.0 + float(clip_eps)).double().mean().item())
        neg_clip_frac = float((lose_q < 1.0 - float(clip_eps)).double().mean().item())
        dual_clip_frac = float((lose_q > float(dual_clip)).double().mean().item())
        kl_val = float(marginal_surrogate_kl(mu_theta, mu_ref, variance).item())

    diagnostics = {
        "loss": float(loss.detach().item()),
        "marginal_kl": kl_val,
        "positive_clip_fraction": pos_clip_frac,
        "negative_clip_fraction": neg_clip_frac,
        "dual_clip_fraction": dual_clip_frac,
    }
    return loss.float(), diagnostics
