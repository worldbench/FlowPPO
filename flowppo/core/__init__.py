"""Core FlowPPO mathematical operators, configuration, checkpoint registry, and training schedule."""

from flowppo.core.checkpoints import DEFAULT_HF_REPO, DEFAULT_LOCAL_CKPT_DIR, RELEASED_CHECKPOINTS, resolve_lora_source
from flowppo.core.config import FlowPPOConfig, load_config
from flowppo.core.objective import coordinate_log_ratio, coordinatewise_dual_clip_loss, dual_clipped_surrogate, marginal_surrogate_kl
from flowppo.core.probing import antithetic_actions, continuation_reward_gap, probe_radius, rms_advantages, unit_terminal_direction
from flowppo.core.schedule import EMAWeights, FlowPPOTrainer, ema_decay_at_step
from flowppo.core.surrogate import DEFAULT_CALIBRATED_VARIANCE, anchored_next_state, calibrate_tweedie_scale, clean_prediction, euler_action_step, hutchinson_trace_variance

__all__ = [
    "DEFAULT_CALIBRATED_VARIANCE",
    "DEFAULT_HF_REPO",
    "DEFAULT_LOCAL_CKPT_DIR",
    "EMAWeights",
    "FlowPPOConfig",
    "FlowPPOTrainer",
    "RELEASED_CHECKPOINTS",
    "anchored_next_state",
    "antithetic_actions",
    "calibrate_tweedie_scale",
    "clean_prediction",
    "continuation_reward_gap",
    "coordinate_log_ratio",
    "coordinatewise_dual_clip_loss",
    "dual_clipped_surrogate",
    "ema_decay_at_step",
    "euler_action_step",
    "hutchinson_trace_variance",
    "load_config",
    "marginal_surrogate_kl",
    "probe_radius",
    "resolve_lora_source",
    "rms_advantages",
    "unit_terminal_direction",
]
