"""Unit tests verifying Proposition 1, Tweedie scale calibration, and coordinatewise dual clipping."""

from __future__ import annotations

import math
import torch

from flowppo.core.objective import coordinate_log_ratio, coordinatewise_dual_clip_loss
from flowppo.core.probing import antithetic_actions, continuation_reward_gap, probe_radius, rms_advantages, unit_terminal_direction
from flowppo.core.surrogate import anchored_next_state, calibrate_tweedie_scale, clean_prediction, euler_action_step, hutchinson_trace_variance


def test_affine_anchored_action_matches_euler_step_at_reference_and_perturbation():
    torch.manual_seed(0)
    x_k = torch.randn(4, 4, 8, 8)
    vel = torch.randn_like(x_k)
    sigma_k, sigma_next = 0.30, 0.25
    mu_ref = clean_prediction(x_k, sigma_k, vel)
    x_next_ref = euler_action_step(x_k, sigma_k, sigma_next, mu_ref)

    # At a = mu_ref, anchored_next_state reproduces x_next_ref identically
    assert torch.allclose(anchored_next_state(x_next_ref, sigma_k, sigma_next, mu_ref, mu_ref), x_next_ref, atol=1e-7)

    # At arbitrary clean action a, anchored_next_state matches direct euler_action_step
    candidate = mu_ref + 0.1 * torch.randn_like(mu_ref)
    assert torch.allclose(
        anchored_next_state(x_next_ref, sigma_k, sigma_next, candidate, mu_ref),
        euler_action_step(x_k, sigma_k, sigma_next, candidate),
        atol=1e-6,
    )


def test_tweedie_hutchinson_calibration_matches_known_linear_contraction():
    # For mu(x) = alpha * x, tr(d mu / dx) / d = alpha -> s_k^2 = sigma^2 / (1 - sigma) * alpha
    alpha = 0.236
    sigma = 0.30
    expected = (sigma ** 2 / (1.0 - sigma)) * alpha
    x_k = torch.randn(32, 4, 8, 8)
    gen = torch.Generator().manual_seed(260927)
    est = hutchinson_trace_variance(lambda x: alpha * x, x_k, sigma, generator=gen)
    med = calibrate_tweedie_scale(est)
    assert abs(med - expected) < 5e-3


def test_proposition1_initial_gradient_and_zero_reference_hessian():
    torch.manual_seed(7)
    n, d_side = 4, 4
    mu_ref = torch.randn(n, 2, d_side, d_side, dtype=torch.float64)
    grad_z = torch.randn_like(mu_ref)
    unit_u = unit_terminal_direction(grad_z)
    radius = probe_radius(mu_ref, rho=0.10)
    a_plus, a_minus = antithetic_actions(mu_ref, unit_u, radius)

    r_plus = torch.tensor([1.4, 0.2, 2.1, -0.5])
    r_minus = torch.tensor([0.6, 0.8, 0.5, 0.3])
    gaps = continuation_reward_gap(r_plus, r_minus)
    adv_plus, adv_minus, rms = rms_advantages(gaps)

    s2 = 0.0303
    mu_theta = mu_ref.clone().requires_grad_(True)
    loss, diag = coordinatewise_dual_clip_loss(
        mu_theta, mu_ref, a_plus, a_minus, adv_plus, adv_minus, variance=s2
    )
    assert math.isclose(diag["marginal_kl"], 0.0, abs_tol=1e-12)
    grad = torch.autograd.grad(loss, mu_theta, create_graph=True)[0]

    # Check Eq. (14): -dL / d mu_theta_i |_mu_ref = (g_i * B_i) / (N * G * d * s_k^2) * u_i
    d = mu_ref[0].numel()
    g_vec = gaps.double().view(n, 1, 1, 1)
    expected_ascent = (g_vec * radius.double()) / (n * rms * d * s2) * unit_u.double()
    assert torch.allclose(-grad.double(), expected_ascent, rtol=1e-5, atol=1e-7)

    # Check zero diagonal Hessian at mu_theta = mu_ref (Proposition 1)
    probe = torch.randn_like(mu_theta)
    hvp = torch.autograd.grad((grad * probe).sum(), mu_theta)[0]
    assert torch.allclose(hvp, torch.zeros_like(hvp), atol=1e-7)


def test_coordinatewise_dual_clipping_caps_positive_and_negative_outliers():
    mu_ref = torch.zeros(1, 1, 1, 4, dtype=torch.float64)
    # Outlier coordinate 0 has large probe step; coordinates 1..3 are tiny
    u = torch.tensor([[[[0.9985, 0.0316, 0.0316, 0.0316]]]], dtype=torch.float64)
    u = u / u.norm()
    radius = torch.tensor([[[[1.2]]]], dtype=torch.float64)
    a_plus, a_minus = antithetic_actions(mu_ref, u, radius)
    adv_plus = torch.tensor([1.0])
    adv_minus = torch.tensor([-1.0])
    s2 = 0.0303

    # Outward shift into saturation interval (delta_sat, delta_win+) zeroes coordinate 0 gradient
    mu_outward = mu_ref.clone()
    mu_outward[0, 0, 0, 0] = 0.50
    mu_outward.requires_grad_(True)
    loss_out, diag_out = coordinatewise_dual_clip_loss(
        mu_outward, mu_ref, a_plus, a_minus, adv_plus, adv_minus, variance=s2
    )
    grad_out = torch.autograd.grad(loss_out, mu_outward)[0]
    assert diag_out["positive_clip_fraction"] > 0.0
    assert abs(float(grad_out[0, 0, 0, 0])) < 1e-9

    # Reverse drift toward losing branch triggers dual-clip floor (d_dual = 3)
    mu_reverse = mu_ref.clone()
    mu_reverse[0, 0, 0, 0] = -0.60
    log_q_lose = coordinate_log_ratio(a_minus, mu_ref, mu_reverse, s2)
    assert float(torch.exp(log_q_lose[0, 0, 0, 0])) > 3.0
    _, diag_rev = coordinatewise_dual_clip_loss(
        mu_reverse, mu_ref, a_plus, a_minus, adv_plus, adv_minus, variance=s2
    )
    assert diag_rev["dual_clip_fraction"] > 0.0
