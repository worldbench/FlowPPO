<div align="center">

# ✨ FlowPPO: Proximal Policy Optimization for Deterministic Flow Models ✨

**Critic-free policy optimization of deterministic rectified-flow generators in clean-prediction space**

<p align="center">
  <a href="https://arxiv.org/abs/2612.19828">
    <img src="https://img.shields.io/badge/arXiv-2612.19828-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv">
  </a>
  <a href="https://worldbench.github.io/FlowPPO/">
    <img src="https://img.shields.io/badge/%F0%9F%8C%90%20Project%20Page-FlowPPO-2563EB?style=for-the-badge" alt="Project Page">
  </a>
  <a href="https://huggingface.co/WeiChow/FlowPPO">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-F59E0B?style=for-the-badge" alt="Hugging Face Checkpoints">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-16A34A?style=for-the-badge&logo=apache&logoColor=white" alt="Apache 2.0 License">
  </a>
</p>

<br>

<img src="assets/fig1_reward_gains.png" width="96%" alt="FlowPPO alignment efficiency, cross-backbone performance, and zero-shot transfer">

</div>

---

🔥 **News:** Released our [paper (`arXiv:2612.19828`)](https://arxiv.org/abs/2612.19828), the official **FlowPPO** training, inference, and evaluation package, and all **7** reward-specific rank-32 EMA PEFT LoRA checkpoints for `Tongyi-MAI/Z-Image-Turbo` ($1024^2$, 9-step deterministic ODE) at [`WeiChow/FlowPPO`](https://huggingface.co/WeiChow/FlowPPO).

## 📌 Abstract

Reinforcement learning for diffusion and flow models adapts pretrained generators to human preferences while preserving fast deterministic ODE sampling. Across sequential decision and alignment tasks, Proximal Policy Optimization works reliably because clipped probability ratios reuse rollouts across stable updates without trajectory backpropagation. However, likelihood-ratio policy gradients require stochastic transition densities, whereas deterministic ODE trajectories lack transition probabilities and observe rewards only at the final image. Existing methods bypass this conflict by injecting random rollout noise, backpropagating reward gradients across denoising steps, or fitting local targets directly. Yet these strategies introduce a training-inference mismatch, incur heavy memory cost, and ignore downstream trajectory changes, respectively.

To resolve these bottlenecks, we propose **FlowPPO**, a deterministic alignment framework that wraps each clean-latent prediction in a denoiser-calibrated Gaussian surrogate for noise-free probability ratios. Along the terminal reward gradient, FlowPPO evaluates symmetric forward continuations to verify downstream reward gains without backpropagating through the generator. During optimization, coordinatewise dual clipping bounds outlier latent updates, while online micro-group synchronization refreshes early denoising states across shared parameters. Across **15** single-reward and joint alignment tasks, FlowPPO consistently outperforms competitive baselines, improving PickScore by up to **7.6%**, lifting held-out HPSv3 by up to **10.2%**, and exceeding a **three-to-one** human win-to-loss ratio on PickScore specialists. Matched-budget efficiency comparisons further show that FlowPPO reaches baseline alignment **threefold faster** on SD3.5-M and reduces training compute by **68%** relative to full-batch regeneration. Overall, FlowPPO offers a practical framework for critic-free optimization of deterministic flows.

---

## 🌟 Highlights

- **Constant memory on native deterministic ODE paths.** Avoiding backpropagation through the denoising chain removes storing intermediate transformer activations across ODE steps, keeping memory constant in sampling depth while preserving native deterministic ODE generation.
- **Noise-free probability ratios via Tweedie scale calibration.** Wraps deterministic clean-latent predictions $\mu_\theta(x_k, \sigma_k, c)$ in an isotropic Gaussian surrogate $\mathcal{N}(\mu_\theta, s_k^2 I)$ initialized once via Hutchinson Jacobian-trace estimation ($M = 32$, $< 7\text{ s}$), requiring zero variance tuning across 40-step $512^2$ SD3.5-M ($s_{35}^2 \approx 0.0303$) and 9-step $1024^2$ Z-Image-Turbo ($s_8^2 \approx 0.0422$).
- **Verified symmetric forward continuations without DiT backprop.** Probes equiprobable antithetic clean actions $a_{i,\pm} = \bar\mu_i \pm B_i u_i$ along the unit terminal reward gradient $u_i = \nabla_z R / \|\nabla_z R\|_2$ ($\rho = 0.10$), verifying nonlinear DiT transport and VAE curvature with only 2 forward ODE continuations per trajectory.
- **Coordinatewise dual clipping in native VAE latent space.** Clips each of the $d$ latent coordinates independently ($\varepsilon_{\mathrm{clip}} = 0.25$, $d_{\mathrm{dual}} = 3$), eliminating the second-step orthogonal quadratic drag of MSE target regression ($\nabla^2_{\mu_{\theta,i}}\mathcal{L}\big|_{\bar\mu_i} = 0$) while selectively capping top $0.25\%$ high-contrast contour outliers.
- **Online micro-group synchronization.** Partitions 128 prompt–noise pairs per iteration into 4 sequential micro-groups of size $N = 32$ with 2 local updates per group, preventing shared-parameter *prefix drift*, lifting positive full-regeneration rates above **72%** ($r \ge 0.63$), and cutting training compute by **68%** over full-batch regeneration on **8 NVIDIA A100 80GB GPUs**.
- **Consistent SOTA across all 15 tasks & strong zero-shot transfer.** Achieves the top score on every metric across 14 single-reward specialists and 300-iteration joint alignment (`PickScore/26 + CLIPScore + HPSv2.1`), lifting zero-shot Z-Image-Turbo GenEval overall accuracy to **75.2%** (**+1.7 pp** over DiffusionOPSD v2, the only aligned model surpassing the 74.1% base; **+3.5 / +7.7 / +12.8 pp** on Two-Object / Colors / Color Attribution) and DrawBench text OCR accuracy by **+12.6 pp** on SD3.5-M and **+11.4 pp** on Z-Image-Turbo.

---

## 🧠 Method

<div align="center">
<img src="assets/fig2_method_overview.png" width="96%" alt="Overview of FlowPPO">
<p><sub><b>Overview of FlowPPO.</b> (a) Online micro-group loop partitioning prompt-noise batches into sequential groups $\mathcal{B}_r$ of size $N$, synchronizing reference weights $\bar\theta_r \leftarrow \theta$ after local LoRA updates while maintaining EMA weights $\theta_{\mathrm{ema}}$. (b) Tweedie-calibrated clean-latent Gaussian surrogate at anchor $\bar x_{k,i}$. (c) Symmetric reward-guided forward continuations yielding critic-free advantages without DiT backpropagation. (d) Coordinatewise PPO and dual clipping bounding outlier latent ratios in $\mathcal{L}(\theta)$.</sub></p>
</div>

Given a rectified flow interpolant $x_\sigma = (1 - \sigma)x_0 + \sigma\epsilon$ with velocity network $v_\theta$, FlowPPO reparameterizes each deterministic Euler step from $\sigma_k$ to $\sigma_{k+1} < \sigma_k$ via the clean-latent prediction $\mu_\theta(x_k, \sigma_k, c) = x_k - \sigma_k v_\theta(x_k, \sigma_k, c)$ and wraps $\mu_\theta$ in a Tweedie-calibrated Gaussian surrogate:

$$
p_\theta(a \mid x_k, c) = \mathcal{N}\big(\mu_\theta(x_k, \sigma_k, c),\, s_k^2 I\big), \qquad
\hat s_{i,k}^2 = \frac{\sigma_k^2}{(1 - \sigma_k)d}\,\xi_i^\top \nabla_x \mu_{\theta_0}(\bar x_{k,i}, \sigma_k, c_i)\xi_i,
$$

fixing $s_k^2 = \operatorname{median}_{1 \le i \le M} \max(\hat s_{i,k}^2, 10^{-6})$ with $M = 32$ once at initialization. Along the unit terminal reward gradient $u_i = \nabla_z R(\bar z_i, c_i) / \|\nabla_z R(\bar z_i, c_i)\|_2$ with radius $B_i = \rho \|\bar\mu_i\|_2$ ($\rho = 0.10$), FlowPPO evaluates symmetric forward continuations $a_{i,b} = \bar\mu_i + b B_i u_i$ ($b \in \{-1, +1\}$) from $x^a_{k+1} = \bar x_{k+1} + (1 - \sigma_{k+1}/\sigma_k)(a - \bar\mu)$ (requiring **zero extra DiT calls** at step $k$) to obtain critic-free advantages:

$$
g_i = \tfrac{1}{2}\big[R(F_{\bar\theta,i}(a_{i,+}), c_i) - R(F_{\bar\theta,i}(a_{i,-}), c_i)\big], \qquad
G = \sqrt{\frac{1}{N}\sum_{i=1}^N g_i^2 + \varepsilon_{\mathrm{rms}}}, \qquad
A_{i,b} = \frac{b\,g_i}{G}.
$$

Across two local optimizer steps per online micro-group ($N = 32$), FlowPPO minimizes the **coordinatewise dual-clipped loss** ($\varepsilon_{\mathrm{clip}} = 0.25$, $d_{\mathrm{dual}} = 3$) over per-coordinate probability ratios $q_{i,b,j}(\theta) = p_{\theta,j}/p_{\bar\theta_r,j} = e^{\ell_{i,b,j}(\theta)}$:

$$
\ell_{i,b,j}(\theta) = \frac{(a_{i,b,j} - \bar\mu_{i,j})^2 - (a_{i,b,j} - \mu_\theta(\bar x_{k,i}, \sigma_k, c_i)_j)^2}{2 s_k^2}, \qquad
\mathcal{L}(\theta) = -\frac{1}{2 N d}\sum_{i=1}^N \sum_{b \in \{-1,+1\}} \sum_{j=1}^d \Psi\big(q_{i,b,j}(\theta), A_{i,b}\big).
$$

Minimal training loop pseudocode:

```python
s_k_sq = calibrate_tweedie_scale(student_init, prompts[:32], anchor_k)  # one-time Hutchinson median

for iteration in range(num_iterations):
    for group_prompts in split_into_4_micro_groups(sample_128_prompts()):  # N = 32 per group
        cache = rollout_deterministic_ode(student, group_prompts, anchor_k)  # (x_k, mu_ref, x_{k+1}, z_end)
        _, grad_z = terminal_vae_reward_grad(cache.z_end, group_prompts)     # no DiT backprop

        u = unit_direction(grad_z)
        a_plus, a_minus = cache.mu_ref + 0.10 * norm(cache.mu_ref) * u, cache.mu_ref - 0.10 * norm(cache.mu_ref) * u
        r_plus  = forward_ode_continuation_reward(student, cache, a_plus)    # affine x^a_{k+1} -> suffix ODE
        r_minus = forward_ode_continuation_reward(student, cache, a_minus)
        adv_plus, adv_minus = rms_normalize(0.5 * (r_plus - r_minus))

        for _ in range(2):  # 2 local commits per group -> 8 commits / iteration
            mu_theta = student.clean_prediction(cache.x_k, cache.sigma_k, cache.cond)
            loss = coordinatewise_dual_clip_loss(mu_theta, cache.mu_ref, a_plus, a_minus, adv_plus, adv_minus, s_k_sq)
            loss.backward()
            optimizer.step()
            ema.update(student)
```

---

## 🤗 Released Checkpoints (Model Zoo)

Seven reward-specific EMA PEFT LoRA adapters ($r = 32, \alpha = 64$, 100 iterations / 800 optimizer commits, `seed = 260927`) for [`Tongyi-MAI/Z-Image-Turbo`](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) ($1024 \times 1024$, 9-step deterministic ODE, `guidance_scale = 0.0`) are hosted at [`WeiChow/FlowPPO`](https://huggingface.co/WeiChow/FlowPPO):

| Target Evaluator | HF Subfolder (`ckpt/`) | Backbone | Sampling | LoRA ($r / \alpha$) | DrawBench Target Score $\uparrow$ |
|---|---|---|---:|---:|---:|
| **PickScore** | [`checkpoints/pickscore`](https://huggingface.co/WeiChow/FlowPPO/tree/main/checkpoints/pickscore) | `Z-Image-Turbo` | 9-step ODE ($1024^2$) | 32 / 64 | **27.19** |
| **CLIPScore** | [`checkpoints/clipscore`](https://huggingface.co/WeiChow/FlowPPO/tree/main/checkpoints/clipscore) | `Z-Image-Turbo` | 9-step ODE ($1024^2$) | 32 / 64 | **0.334** |
| **HPSv2.1** | [`checkpoints/hpsv2`](https://huggingface.co/WeiChow/FlowPPO/tree/main/checkpoints/hpsv2) | `Z-Image-Turbo` | 9-step ODE ($1024^2$) | 32 / 64 | **0.411** |
| **Aesthetic** | [`checkpoints/aesthetic`](https://huggingface.co/WeiChow/FlowPPO/tree/main/checkpoints/aesthetic) | `Z-Image-Turbo` | 9-step ODE ($1024^2$) | 32 / 64 | **14.12** |
| **ImageReward** | [`checkpoints/imagereward`](https://huggingface.co/WeiChow/FlowPPO/tree/main/checkpoints/imagereward) | `Z-Image-Turbo` | 9-step ODE ($1024^2$) | 32 / 64 | **1.88** |
| **HPSv3** | [`checkpoints/hpsv3`](https://huggingface.co/WeiChow/FlowPPO/tree/main/checkpoints/hpsv3) | `Z-Image-Turbo` | 9-step ODE ($1024^2$) | 32 / 64 | **15.67** |
| **DeQA** | [`checkpoints/deqa`](https://huggingface.co/WeiChow/FlowPPO/tree/main/checkpoints/deqa) | `Z-Image-Turbo` | 9-step ODE ($1024^2$) | 32 / 64 | **4.86** |

> Each subfolder provides `adapter_model.safetensors` and `adapter_config.json` targeting `to_q`, `to_k`, `to_v`, `to_out.0`, `w1`, `w2`, and `w3`. Download all checkpoints into `./ckpt` with one command:
> ```bash
> bash scripts/download_ckpts.sh
> ```

### Quickstart Inference (`diffusers` + `peft`)

```python
import torch
from diffusers import ZImagePipeline
from peft import PeftModel

pipe = ZImagePipeline.from_pretrained(
    "Tongyi-MAI/Z-Image-Turbo",
    torch_dtype=torch.bfloat16,
)
pipe.transformer = PeftModel.from_pretrained(
    pipe.transformer,
    "WeiChow/FlowPPO",
    subfolder="checkpoints/pickscore",  # or clipscore / hpsv2 / aesthetic / imagereward / hpsv3 / deqa
)
pipe = pipe.to("cuda")

image = pipe(
    prompt="A triangular pink stop sign with white 'STOP' text.",
    height=1024,
    width=1024,
    num_inference_steps=9,
    guidance_scale=0.0,
    max_sequence_length=512,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("flowppo_zimage.png")
```

Or render single images and locked-seed Base-vs-FlowPPO comparison strips directly from the CLI:

```bash
# Single image from Hugging Face (or local ./ckpt mirror if downloaded)
python -m flowppo.cli.infer \
  --ckpt pickscore \
  --prompt "A storefront with 'Text to Image' written on it." \
  --out outputs/pickscore_sample.png

# Locked-seed side-by-side comparison strip (Base Z-Image-Turbo vs FlowPPO HPSv3)
python -m flowppo.cli.infer \
  --ckpt hpsv3 \
  --compare \
  --prompt "Cathedral stained-glass mosaic of a burger and fries." \
  --out outputs/hpsv3_compare.png
```

---

## 📊 Main Results

### 1. DrawBench 15-Task Alignment Benchmark (`1,000` Images = `200` Prompts × `5` Draws)

Rows marked $\times$ evaluate a single checkpoint across all seven metrics (pretrained baselines, single-task FlowGRPO checkpoints labeled by training reward, and multi-reward joint models trained on `PickScore/26 + CLIPScore + HPSv2.1`), whereas $\checkmark$ trains one dedicated specialist per metric column.

| Model / Method | Per-Metric | Iterations | PickScore $\uparrow$ | CLIPScore $\uparrow$ | HPSv2.1 $\uparrow$ | Aesthetic $\uparrow$ | ImageReward $\uparrow$ | HPSv3 $\uparrow$ | DeQA $\uparrow$ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Reference Pretrained Models** | | | | | | | | | |
| SDXL$^{\ddagger}$ | $\times$ | — | 22.42 | 0.287 | 0.280 | 5.60 | 0.76 | 1.93 | 4.17 |
| SD3.5-L$^{\ddagger}$ | $\times$ | — | 22.91 | 0.289 | 0.288 | 5.50 | 0.96 | 5.04 | 4.26 |
| FLUX.1-dev$^{\ddagger}$ | $\times$ | — | 22.84 | 0.295 | 0.274 | 5.71 | 0.96 | 6.71 | 4.41 |
| **40-Step SD3.5-M ($512^2$), Joint Multi-Reward & Single-Checkpoint Baselines** | | | | | | | | | |
| SD3.5-M w/o CFG$^{\ddagger}$ | $\times$ | — | 20.51 | 0.237 | 0.204 | 5.13 | -0.58 | -6.47 | 3.30 |
| + CFG$^{\ddagger}$ | $\times$ | — | 22.34 | 0.285 | 0.279 | 5.36 | 0.85 | 2.69 | 4.04 |
| + FlowGRPO–GenEval$^{\ddagger}$ | $\times$ | $>5\text{k}$ | 22.51 | 0.293 | 0.274 | 5.32 | 1.06 | 2.65 | 4.01 |
| + FlowGRPO–OCR$^{\ddagger}$ | $\times$ | $2\text{k}$ | 22.41 | 0.290 | 0.280 | 5.32 | 0.95 | 2.67 | 4.06 |
| + FlowGRPO–PickScore$^{\ddagger}$ | $\times$ | $4\text{k}$ | 23.50 | 0.280 | 0.316 | 5.90 | 1.29 | 7.08 | 4.15 |
| + DiffusionNFT$^{\ddagger}$ | $\times$ | $1.7\text{k}$ | 23.80 | 0.293 | 0.331 | 6.01 | 1.49 | 7.48 | 4.34 |
| + DiffusionNFT | $\times$ | 300 | 23.62 | 0.294 | 0.340 | 6.02 | 1.45 | 8.36 | 4.32 |
| + DiffusionOPSD | $\times$ | 300 | <u>25.51</u> | <u>0.333</u> | <u>0.389</u> | <u>6.03</u> | 1.51 | 9.41 | <u>4.40</u> |
| + DiffusionOPSD v2 | $\times$ | 300 | 25.42 | 0.332 | 0.386 | 6.02 | <u>1.55</u> | <u>13.04</u> | 4.38 |
| **+ FlowPPO (Ours)** | $\times$ | 300 | **25.87** | **0.342** | **0.401** | **6.18** | **1.58** | **13.46** | **4.52** |
| + DanceOPD$^{\dagger}$ | $\times$ | 300 | 23.06 | 0.272 | 0.322 | 5.98 | 1.23 | 7.24 | 4.34 |
| + DiffusionOPD$^{\dagger}$ | $\times$ | 300 | 23.05 | 0.269 | 0.322 | 6.04 | 1.23 | 7.39 | 4.34 |
| + FlowOPD$^{\dagger}$ | $\times$ | 300 | 22.62 | 0.263 | 0.300 | 5.98 | 0.92 | 5.00 | 4.20 |
| **40-Step SD3.5-M ($512^2$), Single-Reward Specialists** | | | | | | | | | |
| + ReFL | $\checkmark$ | 100 | 23.92 | 0.308 | 0.358 | <u>12.09</u> | 1.28 | 9.33 | 4.85 |
| + DiffusionNFT | $\checkmark$ | 100 | 23.43 | 0.298 | 0.336 | 9.11 | 1.46 | 9.14 | 4.76 |
| + DiffusionOPSD | $\checkmark$ | 100 | <u>24.94</u> | <u>0.340</u> | <u>0.390</u> | 12.08 | <u>1.76</u> | 13.34 | <u>4.94</u> |
| + DiffusionOPSD v2 | $\checkmark$ | 100 | <u>24.94</u> | 0.327 | <u>0.390</u> | <u>12.09</u> | 1.73 | <u>14.79</u> | 4.81 |
| **+ FlowPPO (Ours)** | $\checkmark$ | 100 | **25.64** | **0.354** | **0.398** | **14.10** | **1.78** | **15.16** | **5.00** |
| **9-Step Z-Image-Turbo ($1024^2$), Single-Reward Specialists** | | | | | | | | | |
| Z-Image-Turbo (Base) | $\times$ | — | 22.86 | 0.276 | 0.296 | 5.41 | 0.96 | 6.19 | 4.44 |
| + FlowGRPO | $\checkmark$ | 100 | 22.96 | 0.275 | 0.305 | 5.46 | 1.01 | 7.11 | 4.51 |
| + ReFL | $\checkmark$ | 100 | 24.54 | 0.313 | 0.380 | 9.79 | 1.37 | 13.77 | 4.60 |
| + DiffusionNFT | $\checkmark$ | 100 | 22.28 | 0.280 | 0.277 | 6.07 | 0.58 | 1.58 | 3.37 |
| + DiffusionOPSD | $\checkmark$ | 100 | 25.15 | <u>0.320</u> | <u>0.390</u> | 10.74 | <u>1.79</u> | 14.44 | <u>4.78</u> |
| + DiffusionOPSD v2 | $\checkmark$ | 100 | <u>25.28</u> | 0.313 | 0.386 | <u>10.80</u> | 1.76 | <u>15.51</u> | 4.77 |
| **+ FlowPPO (Ours)** | $\checkmark$ | 100 | **27.19** | **0.334** | **0.411** | **14.12** | **1.88** | **15.67** | **4.86** |

> <sub>$^{\ddagger}$ Reported following DiffusionOPSD; $^{\dagger}$ Two-stage distillation. **Bold** and <u>underlined</u> denote the best and second-best scores within each single-stage aligned block. The LAION Aesthetic predictor uses an unbounded linear head and routinely extrapolates above 10 under single-reward optimization, while DeQA is capped at 5.0; genuine visual alignment is verified via joint multi-reward, zero-shot, and human evaluations below.</sub>

### 2. Compute Efficiency, Zero-Shot Transfer & Double-Blind Human Evaluation

<table>
  <tr>
    <td width="50%" valign="top"><img src="assets/fig9_compute_accounting.png" width="100%" alt="Wall-clock efficiency and DiT/reward call accounting"></td>
    <td width="50%" valign="top"><img src="assets/fig4_generalization.png" width="100%" alt="Zero-shot transfer, GenEval/OCR, and double-blind human evaluation"></td>
  </tr>
  <tr>
    <td align="center"><b>Wall-clock efficiency & call accounting (8 NVIDIA A100 80GB GPUs).</b> On SD3.5-M (40-step), FlowPPO matches final DiffusionOPSD v2 PickScore in <b>5.95 GPU-h</b> (<b>threefold</b> speedup) and finishes 100 iterations in <b>11.45 GPU-h</b>; on $1024^2$ Z-Image-Turbo (9-step), 100 iterations finish in <b>54.20 GPU-h</b> (<b>49%–87%</b> less compute than baselines).</td>
    <td align="center"><b>Zero-shot generalization & human preference.</b> PickScore specialists improve held-out HPSv3 by <b>10.2% / 8.6%</b>, lift Z-Image-Turbo GenEval overall accuracy to <b>75.2%</b> (<b>+1.7 pp</b> over OPSD v2; <b>+3.5 / +7.7 / +12.8 pp</b> on Two-Object / Colors / Color Attr.), raise DrawBench OCR by <b>+12.6 / +11.4 pp</b>, and achieve <b>64.5% vs. 21.0%</b> and <b>66.0% vs. 20.0%</b> human overall win rates (Fleiss' $\kappa \ge 0.66$).</td>
  </tr>
</table>

---

## 🔬 Diagnostics & Ablations

<div align="center">
<table>
  <tr>
    <td width="50%" valign="top"><img src="assets/fig5_prefix_refresh.png" width="100%" alt="Prefix drift and online micro-group refresh efficiency"></td>
    <td width="50%" valign="top"><img src="assets/fig6_ablation_mechanism.png" width="100%" alt="Mechanism staircase and marginal KL Pareto frontier"></td>
  </tr>
  <tr>
    <td><b>Prefix drift & online refresh efficiency.</b> Frozen 8-step rounds suffer prefix drift ($r = 0.09$), whereas 4×2 online micro-groups lift positive full-ODE regeneration by <b>25.8 pp</b> ($r \ge 0.63$), improve PickScore by up to <b>2.8%</b> and CLIPScore by <b>10.4%</b>, and cut compute by <b>68%</b> over full-batch regeneration.</td>
    <td><b>Mechanism staircase & KL Pareto frontier.</b> Coordinatewise dual clipping eliminates second-step quadratic restoring drag and advances the target–held-out KL frontier ($\bar D_{\mathrm{KL}} = 0.0116$ nats) without reward hacking.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="assets/fig7_ablation_clipping.png" width="100%" alt="Clipping stability, latent basis locality, and matched-KL scaling"></td>
    <td width="50%" valign="top"><img src="assets/fig8_repeatability_regeneration.png" width="100%" alt="Multi-seed repeatability and full-regeneration diagnostics"></td>
  </tr>
  <tr>
    <td><b>Clipping stability & spatial locality.</b> Both upper PPO and negative dual-clip boundaries are essential; <b>81.4%</b> of clipped coordinates concentrate on top-15% high-contrast foreground contours, preventing the 40.5% HPSv3 drop of unclipped quadratic objectives under a 7-fold KL increase.</td>
    <td><b>Multi-seed repeatability & regeneration diagnostics.</b> Across 3 training seeds and 200-prompt cluster bootstrap intervals, FlowPPO preserves paired PickScore leads of <b>2.8%</b> on SD3.5-M and <b>7.6%</b> on Z-Image-Turbo while sustaining <b>72.5%–75.6%</b> positive full-ODE regeneration at default late anchors.</td>
  </tr>
</table>
<br>
<img src="assets/fig10_training_curves.png" width="92%" alt="Training reward trajectories across all 15 tasks">
<p><b>Training trajectories across all 15 tasks (8 NVIDIA A100 80GB GPUs).</b> Monitored reward progression against wall-clock compute across all SD3.5-M specialists, 300-iteration joint alignment, and Z-Image-Turbo specialists.</p>
</div>

---

## 🖼️ Qualitative Gallery

<div align="center">
  <img src="assets/fig3_qualitative_main.png" width="98%" alt="Qualitative comparisons on DrawBench across SD3.5-M and Z-Image-Turbo">
  <p><b>DrawBench comparisons on 40-step SD3.5-M (CLIPScore) and 9-step Z-Image-Turbo (HPSv3) with zoomed detail crops.</b></p>
  <br>
  <table>
    <tr>
      <td width="50%" valign="top"><img src="assets/fig11_qualitative_pickscore.png" width="100%" alt="Qualitative PickScore comparisons on SD3.5-M"></td>
      <td width="50%" valign="top"><img src="assets/fig12_qualitative_ablations.png" width="100%" alt="Qualitative PickScore ablations on SD3.5-M"></td>
    </tr>
    <tr>
      <td align="center"><b>Prior baselines vs. refresh/surrogate controls and FlowPPO on SD3.5-M PickScore.</b></td>
      <td align="center"><b>Visual ablations across prefix refresh schedules, surrogate objectives, continuation proxies, and Tweedie scales.</b></td>
    </tr>
  </table>
</div>

---

## ⚙️ Installation

Python 3.10+ with PyTorch 2.2+ is recommended.

```bash
# Core package + unit/smoke tests (CPU-ready)
pip install -e ".[dev]"

# Full model + reward evaluator stack for SD3.5-M & Z-Image-Turbo training/inference
pip install -e ".[all]"
pip install --no-deps "image-reward==1.5"
```

> **Notes:**
> - For [`stabilityai/stable-diffusion-3.5-medium`](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium), accept the upstream model license on Hugging Face and authenticate via `hf auth login` (or `huggingface-cli login`).
> - For [`Tongyi-MAI/Z-Image-Turbo`](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), ensure your `diffusers` installation provides `ZImagePipeline` (`diffusers>=0.36` or source install from `huggingface/diffusers`).
> - See [`data/README.md`](data/README.md) for prompt split setup and `REWARD_CKPT_PATH` (`./ckpt/reward_ckpts`) placement for `Aesthetic` and offline `HPSv2.1` heads.

---

## 🚀 Training, Inference & Evaluation

### 1. Dry-Run & End-to-End Toy Smoke Test (No External Weights Required)

Verify YAML config resolution, online micro-group schedules, Tweedie Hutchinson calibration, and Algorithm 1 updates on CPU in under 2 seconds:

```bash
# Validate all paper configs without loading GPU weights
python -m flowppo.cli.train --config configs/sd35_specialist.yaml --dry-run
python -m flowppo.cli.train --config configs/sd35_joint_open3.yaml --dry-run
python -m flowppo.cli.train --config configs/zimage_specialist.yaml --dry-run

# Run end-to-end ToyFlowBackend FlowPPO training + pytest suite
bash scripts/smoke_toy.sh
pytest tests -q
```

### 2. Paper-Aligned Configurations (All 15 Tasks)

| Task Block | Backbone | Config File | Anchor $k$ | Iterations / Commits | Trajectories |
|---|---|---|---:|---:|---:|
| Single-Reward Specialists ($\times 7$) | `SD3.5-M` ($512^2$, 40-step) | `configs/sd35_specialist.yaml` | $k = 35$ | 100 / 800 | 12,800 |
| Joint Multi-Reward (`open3`) | `SD3.5-M` ($512^2$, 40-step) | `configs/sd35_joint_open3.yaml` | $k = 35$ | 300 / 2,400 | 38,400 |
| Single-Reward Specialists ($\times 7$) | `Z-Image-Turbo` ($1024^2$, 9-step) | `configs/zimage_specialist.yaml` | $k = 8$ | 100 / 800 | 12,800 |

Supported `<reward>` names: `pickscore`, `clipscore`, `hpsv2`, `aesthetic`, `imagereward`, `hpsv3`, `deqa`, and `open3` (`PickScore/26 + CLIPScore + HPSv2.1`).

```bash
# Train SD3.5-M PickScore specialist
bash scripts/train_main.sh sd35m pickscore --set data.train_prompts=data/train_25415.txt

# Train 300-iteration SD3.5-M joint multi-reward policy (PickScore/26 + CLIPScore + HPSv2.1)
bash scripts/train_main.sh sd35m open3 --set data.train_prompts=data/train_25415.txt

# Train 9-step 1024^2 Z-Image-Turbo HPSv3 specialist
bash scripts/train_main.sh zimage hpsv3 --set data.train_prompts=data/train_25415.txt

# Run controlled local-surrogate ablation (winner_mse, linear_kl, awr, symmetric_cap)
bash scripts/train_main.sh sd35m pickscore --set surrogate.objective=winner_mse
```

### 3. Evaluate Released Checkpoints (`WeiChow/FlowPPO` or Local `./ckpt`)

```bash
# Optional: mirror all 7 released Z-Image-Turbo LoRA adapters locally into ./ckpt
bash scripts/download_ckpts.sh

# Evaluate PickScore or HPSv3 specialist on DrawBench prompts
bash scripts/eval_drawbench.sh zimage pickscore WeiChow/FlowPPO \
  --prompts data/drawbench_200.txt \
  --draws-per-prompt 5 \
  --metrics pickscore,clipscore,hpsv2,aesthetic,imagereward,hpsv3,deqa
```

---

## 🧩 Supported Backends

| Backend | Module | Base Checkpoint | Latent Grid ($d$) | Student Adapter |
|---|---|---|---:|---|
| Toy smoke | `flowppo.backends.toy` | Built-in rectified-flow module | $4 \times 8 \times 8$ ($256$) | Low-rank conv adapter |
| SD3.5-Medium | `flowppo.backends.sd35_diffusers` | `stabilityai/stable-diffusion-3.5-medium` | $16 \times 64 \times 64$ ($65{,}536$) | PEFT LoRA ($r = 32, \alpha = 64$) |
| Z-Image-Turbo | `flowppo.backends.zimage_diffusers` | `Tongyi-MAI/Z-Image-Turbo` | $16 \times 128 \times 128$ ($262{,}144$) | PEFT LoRA ($r = 32, \alpha = 64$) |

To integrate a new rectified-flow generator, subclass `FlowPPOBackend` in `flowppo/backends/base.py` and register it in `flowppo/backends/__init__.py`.

---

## 📁 Repository Structure

```text
.
├── assets/                          # Paper overview, method, efficiency, ablation, and qualitative figures
├── configs/
│   ├── sd35_specialist.yaml         # 40-step SD3.5-M 100-iteration single-reward specialist preset
│   ├── sd35_joint_open3.yaml        # 40-step SD3.5-M 300-iteration joint multi-reward (`open3`) preset
│   ├── zimage_specialist.yaml       # 9-step Z-Image-Turbo 100-iteration single-reward specialist preset
│   └── smoke/toy_flowppo.yaml       # Lightweight CPU/GPU toy smoke configuration
├── data/
│   ├── sample_prompts/              # Bundled training & DrawBench sample prompts
│   └── README.md                    # Full 25,415-prompt pool, DrawBench manifest & evaluator setup
├── flowppo/
│   ├── core/                        # Tweedie surrogate, antithetic probing, dual-clip PPO, micro-group sync & ckpt registry
│   ├── backends/                    # Extensible backend interface (`toy`, `sd35_diffusers`, `zimage_diffusers`)
│   ├── rewards/                     # Unified differentiable & forward-only evaluators (7 metrics + `open3`)
│   └── cli/                         # CLI entrypoints (`train`, `infer`, `evaluate`)
├── scripts/
│   ├── download_ckpts.sh            # Download `WeiChow/FlowPPO` adapters into `./ckpt`
│   ├── smoke_toy.sh                 # Config dry-runs + end-to-end ToyFlowBackend smoke test
│   ├── train_main.sh                # Unified launcher across all 15 paper tasks
│   └── eval_drawbench.sh            # DrawBench multi-metric evaluation launcher
├── tests/                           # Unit tests for Proposition 1, Tweedie scale, micro-group sync, and HF ckpt resolution
├── LICENSE                          # Apache License 2.0
└── pyproject.toml                   # Package metadata, CLI scripts, and optional dependency groups
```

---

## 🔁 Reproducibility Scope

- **Released Checkpoints:** [`WeiChow/FlowPPO`](https://huggingface.co/WeiChow/FlowPPO) provides the 7 official EMA PEFT LoRA specialists (`pickscore`, `clipscore`, `hpsv2`, `aesthetic`, `imagereward`, `hpsv3`, `deqa`) for `Tongyi-MAI/Z-Image-Turbo` corresponding to Table 1 and Figure 1(c). Base backbone weights are downloaded separately from their upstream repositories.
- **Training & Ablation Code:** `configs/` and `flowppo/` implement the complete FlowPPO algorithm (Algorithm 1), including one-time Hutchinson Tweedie calibration, affine anchored continuation probing, coordinatewise dual clipping, online micro-group synchronization, EMA warmup, and the controlled local-objective baselines (`winner_mse`, `linear_kl`, `awr`, `symmetric_cap`).

---

## 📝 Citation

If you find FlowPPO useful in your research, please cite:

```bibtex
@article{chow2026flowppo,
  title   = {FlowPPO: Proximal Policy Optimization for Deterministic Flow Models},
  author  = {Chow, Wei and Zhu, Xiongwei and Kong, Lingdong and Zhang, XiuYu and Duan, Jingxi and Sun, Xian and Wang, Yingshuo and Shen, Qinyi and Liang, Alan and Lu, Dongyue and Dong, Yifei and Fang, Guian and Wu, Shengqiong and Lyu, Jiayi and Qu, Leigang and Chua, Tat-Seng},
  journal = {arXiv preprint arXiv:2612.19828},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.19828}
}
```

## 🙏 Acknowledgements

This codebase builds upon [Diffusers](https://github.com/huggingface/diffusers), [PEFT](https://github.com/huggingface/peft), [Flow-GRPO](https://github.com/yifan123/flow_grpo), [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT), [ImageReward](https://github.com/zai-org/ImageReward), [HPSv2](https://github.com/tgxs002/HPSv2), [HPSv3](https://github.com/MizzenAI/HPSv3), [DeQA-Score](https://github.com/zhiyuanyou/DeQA-Score), and [DanceOPD](https://github.com/worldbench/DanceOPD). We thank the authors of Stable Diffusion 3.5, Z-Image-Turbo, and the open-source reward evaluators for making their models publicly available.

## 📄 License

This project is released under the [Apache License 2.0](LICENSE). Pretrained base models and reward evaluators remain subject to their respective upstream licenses.
