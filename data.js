// Verified quantitative & qualitative experimental datasets for FlowPPO
window.FLOWPPO_DATA = {
  // 1. Table 1: 15-Task Main Benchmark Results (1,000 DrawBench images)
  benchmarks: {
    zimage_spec: {
      title: "9-step Z-Image-Turbo Specialists (1024², 100 iterations)",
      metrics: ["PickScore", "CLIPScore", "HPSv2.1", "Aesthetic", "ImageReward", "HPSv3", "DeQA"],
      short: ["Pick", "CLIP", "HPSv2", "Aesth.", "ImgR", "HPSv3", "DeQA"],
      base: [22.86, 0.276, 0.296, 5.41, 0.96, 6.19, 4.44],
      rows: [
        { name: "Z-Image-Turbo (Base)", iters: "—", vals: [22.86, 0.276, 0.296, 5.41, 0.96, 6.19, 4.44] },
        { name: "+ FlowGRPO", iters: "100", vals: [22.96, 0.275, 0.305, 5.46, 1.01, 7.11, 4.51] },
        { name: "+ ReFL", iters: "100", vals: [24.54, 0.313, 0.380, 9.79, 1.37, 13.77, 4.60] },
        { name: "+ DiffusionNFT", iters: "100", vals: [22.28, 0.280, 0.277, 6.07, 0.58, 1.58, 3.37] },
        { name: "+ DiffusionOPSD", iters: "100", vals: [25.15, 0.320, 0.390, 10.74, 1.79, 14.44, 4.78] },
        { name: "+ DiffusionOPSD v2", iters: "100", vals: [25.28, 0.313, 0.386, 10.80, 1.76, 15.51, 4.77] },
        { name: "+ FlowPPO (Ours)", iters: "100", vals: [27.19, 0.334, 0.411, 14.12, 1.88, 15.67, 4.86], ours: true },
      ],
      deltas: ["+7.6%", "+4.4%", "+5.4%", "+30.7%", "+5.0%", "+1.0%", "+1.7%"],
    },
    sd35_spec: {
      title: "40-step SD3.5-M Specialists (512², 100 iterations)",
      metrics: ["PickScore", "CLIPScore", "HPSv2.1", "Aesthetic", "ImageReward", "HPSv3", "DeQA"],
      short: ["Pick", "CLIP", "HPSv2", "Aesth.", "ImgR", "HPSv3", "DeQA"],
      base: [22.34, 0.285, 0.279, 5.36, 0.85, 2.69, 4.04],
      rows: [
        { name: "SD3.5-M + CFG (Base)", iters: "—", vals: [22.34, 0.285, 0.279, 5.36, 0.85, 2.69, 4.04] },
        { name: "+ ReFL", iters: "100", vals: [23.92, 0.308, 0.358, 12.09, 1.28, 9.33, 4.85] },
        { name: "+ DiffusionNFT", iters: "100", vals: [23.43, 0.298, 0.336, 9.11, 1.46, 9.14, 4.76] },
        { name: "+ DiffusionOPSD", iters: "100", vals: [24.94, 0.340, 0.390, 12.08, 1.76, 13.34, 4.94] },
        { name: "+ DiffusionOPSD v2", iters: "100", vals: [24.94, 0.327, 0.390, 12.09, 1.73, 14.79, 4.81] },
        { name: "+ FlowPPO (Ours)", iters: "100", vals: [25.64, 0.354, 0.398, 14.10, 1.78, 15.16, 5.00], ours: true },
      ],
      deltas: ["+2.8%", "+4.1%", "+2.1%", "+16.6%", "+1.1%", "+2.5%", "+1.2%"],
    },
    sd35_joint: {
      title: "40-step SD3.5-M Joint Multi-Reward (512², 300 iterations)",
      metrics: ["PickScore", "CLIPScore", "HPSv2.1", "Aesthetic", "ImageReward", "HPSv3", "DeQA"],
      short: ["Pick", "CLIP", "HPSv2", "Aesth.", "ImgR", "HPSv3", "DeQA"],
      base: [22.34, 0.285, 0.279, 5.36, 0.85, 2.69, 4.04],
      rows: [
        { name: "SD3.5-M w/o CFG", iters: "—", vals: [20.51, 0.237, 0.204, 5.13, -0.58, -6.47, 3.30] },
        { name: "+ CFG (Base)", iters: "—", vals: [22.34, 0.285, 0.279, 5.36, 0.85, 2.69, 4.04] },
        { name: "+ FlowGRPO–PickScore", iters: "4k", vals: [23.50, 0.280, 0.316, 5.90, 1.29, 7.08, 4.15] },
        { name: "+ DiffusionNFT", iters: "300", vals: [23.62, 0.294, 0.340, 6.02, 1.45, 8.36, 4.32] },
        { name: "+ DanceOPD†", iters: "300", vals: [23.06, 0.272, 0.322, 5.98, 1.23, 7.24, 4.34] },
        { name: "+ DiffusionOPD†", iters: "300", vals: [23.05, 0.269, 0.322, 6.04, 1.23, 7.39, 4.34] },
        { name: "+ DiffusionOPSD", iters: "300", vals: [25.51, 0.333, 0.389, 6.03, 1.51, 9.41, 4.40] },
        { name: "+ DiffusionOPSD v2", iters: "300", vals: [25.42, 0.332, 0.386, 6.02, 1.55, 13.04, 4.38] },
        { name: "+ FlowPPO (Ours)", iters: "300", vals: [25.87, 0.342, 0.401, 6.18, 1.58, 13.46, 4.52], ours: true },
      ],
      deltas: ["+1.4%", "+2.7%", "+3.1%", "+2.5%", "+1.9%", "+3.2%", "+2.7%"],
    },
  },

  // 2. Wall-clock Pareto frontier (Fig. 9a & 9b exact data, 8× NVIDIA A100 80GB GPUs)
  frontier: {
    sd35: [
      { name: "FlowPPO (Ours)", gpuh: 11.45, score: 25.64, ours: true, dx: 12, dy: -6, anchor: "start", note: "Matches OPSDv2 at 5.95 GPU-h (3.0× faster); −68% vs Full-Batch Refresh" },
      { name: "OPSDv2 (Same Harness)", gpuh: 9.62, score: 25.10, color: "#0f766e", dx: 10, dy: -8, anchor: "start", note: "Identical 32-sample online harness: FlowPPO still leads +2.2% (1.46× faster peak)" },
      { name: "DiffusionOPSD v2", gpuh: 18.07, score: 24.94, color: "#0f766e", dx: 10, dy: 14, anchor: "start", note: "100 iterations, batch sync" },
      { name: "DiffusionOPSD", gpuh: 34.44, score: 24.94, color: "#64748b", dx: 10, dy: 4, anchor: "start", note: "100 iterations, 3.0× slower than FlowPPO" },
      { name: "Full-Batch Refresh", gpuh: 35.96, score: 25.62, color: "#b45309", dx: 10, dy: -6, anchor: "start", note: "Recomputes all 128 trajectories 4× per iter (same PickScore, 3.1× cost)" },
      { name: "DiffusionNFT", gpuh: 47.33, score: 23.43, color: "#c2410c", dx: -10, dy: 4, anchor: "end", note: "100 iterations, 4.1× slower" },
      { name: "ReFL", gpuh: 47.76, score: 23.92, color: "#9a3412", dx: -10, dy: 4, anchor: "end", note: "Generator backprop across denoising steps, 4.1× slower" },
    ],
    zimage: [
      { name: "FlowPPO (Ours)", gpuh: 54.20, score: 27.19, ours: true, dx: 12, dy: 4, anchor: "start", note: "+7.6% PickScore over OPSDv2 at 2.0× less compute; −87% vs DiffusionNFT" },
      { name: "ReFL", gpuh: 102.31, score: 24.54, color: "#9a3412", dx: 10, dy: 5, anchor: "start", note: "100 iterations on 1024² 6B DiT" },
      { name: "DiffusionOPSD v2", gpuh: 106.62, score: 25.28, color: "#0f766e", dx: 10, dy: -9, anchor: "start", note: "100 iterations, 2.0× slower than FlowPPO" },
      { name: "DiffusionOPSD", gpuh: 165.78, score: 25.15, color: "#64748b", dx: 10, dy: 14, anchor: "start", note: "100 iterations, 3.1× slower" },
      { name: "FlowGRPO", gpuh: 330.00, score: 22.96, color: "#94a3b8", dx: -10, dy: -7, anchor: "end", note: "Stochastic SDE rollouts, 6.1× slower" },
      { name: "DiffusionNFT", gpuh: 405.11, score: 22.28, color: "#c2410c", dx: -10, dy: 4, anchor: "end", note: "100 iterations, 7.5× slower" },
    ],
  },

  // 3. Real prefix_monitor.csv trajectories (SD3.5-M, steps 0..800)
  prefixMonitor: {
    steps: [0, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400, 440, 480, 520, 560, 600, 640, 680, 720, 760, 800],
    pickFrozen: [20.621, 23.133, 23.412, 23.430, 23.738, 23.656, 23.937, 23.957, 24.194, 24.222, 24.373, 24.346, 24.452, 24.561, 24.628, 24.744, 24.809, 24.896, 24.999, 25.043, 24.995],
    pickOurs:   [20.621, 23.182, 23.714, 23.898, 24.063, 24.324, 24.418, 24.586, 24.682, 24.696, 24.906, 25.000, 25.205, 25.276, 25.182, 25.332, 25.446, 25.386, 25.490, 25.574, 25.551],
    clipFrozen: [0.2382, 0.2818, 0.2835, 0.2873, 0.2788, 0.2808, 0.2835, 0.2848, 0.2876, 0.2835, 0.2861, 0.2847, 0.2891, 0.2881, 0.2845, 0.2841, 0.2870, 0.2860, 0.2928, 0.2919, 0.2937],
    clipOurs:   [0.2382, 0.2813, 0.2941, 0.2975, 0.3030, 0.3049, 0.3034, 0.3066, 0.3092, 0.3117, 0.3124, 0.3119, 0.3136, 0.3163, 0.3180, 0.3196, 0.3230, 0.3263, 0.3228, 0.3241, 0.3247],
    nfe: [
      { name: "FlowGRPO", rollout: 20.48, cont: 0, fit: 0, total: 20.48 },
      { name: "DanceOPD", rollout: 15.36, cont: 0, fit: 0, total: 15.36 },
      { name: "Full Refresh", rollout: 20.48, cont: 4.10, fit: 0.26, total: 24.84 },
      { name: "OPSD v2", rollout: 5.12, cont: 0, fit: 0.26, total: 5.38 },
      { name: "FlowPPO (52it)", rollout: 2.66, cont: 0.53, fit: 0.13, total: 3.33, ours: true },
      { name: "FlowPPO (100it)", rollout: 5.12, cont: 1.02, fit: 0.26, total: 6.40, ours: true },
    ],
  },

  // 4. Fig. 6(a) Unified Mechanism Checklist & EMA PickScore Staircase
  mechanismAblations: [
    { name: "Unit scale (s²=1)", checks: [1, 1, 1, 0, 1], val: 18.68, ci: 0.28, note: "Uncalibrated variance leaves clipping inactive (−27.1%)" },
    { name: "Random direction", checks: [1, 0, 1, 1, 1], val: 19.31, ci: 0.26, note: "O(1/√d) directional signal decay in R^65536 (−24.7%)" },
    { name: "0-step local proxy", checks: [0, 1, 1, 1, 1], val: 22.16, ci: 0.18, note: "Unverified proxy inverts sign on 23.4% of trajectories (−13.6%, below CFG base 22.34)" },
    { name: "Symmetric ratio cap", checks: [1, 1, 1, 1, 0], val: 23.91, ci: 0.12, note: "No asymmetric PPO/dual ratio clipping (−6.7%)" },
    { name: "Neighbor ODE", checks: [1, 2, 1, 1, 1], val: 23.95, ci: 0.13, note: "Initial-noise neighbor perturbation instead of ∇z R (−6.6%)" },
    { name: "Schedule s̃² only", checks: [1, 1, 1, 2, 1], val: 24.79, ci: 0.11, note: "Omits Hutchinson Jacobian contraction trace (−3.3%)" },
    { name: "Lin-KL surrogate", checks: [1, 1, 1, 1, 2], val: 25.08, ci: 0.10, note: "Quadratic KL drag slows 2nd local step (−2.2%)" },
    { name: "Winner-MSE", checks: [1, 1, 2, 1, 2], val: 25.31, ci: 0.08, note: "Positive-definite Hessian pulls back step-1 cross-sample updates (−1.3%)" },
    { name: "Clean μ̄ᵢ gradient", checks: [1, 2, 1, 1, 1], val: 25.42, ci: 0.07, note: "Differentiates decoded reward at μ̄ᵢ instead of endpoint z̄ᵢ (−0.9%)" },
    { name: "FlowPPO (Ours)", checks: [1, 1, 1, 1, 1], val: 25.64, ci: 0.00, ours: true, note: "Full system: +15.7% over 0-step proxy; matches grid-searched s² within 0.1%" },
  ],

  // 5. Fig. 7 Matched-KL Scaling (7x budget) & Clipping Stability
  klScaling: {
    stability: [
      { name: "FlowPPO (Both)", iters: 100, spike: "0.0%", ours: true, note: "Zero gradient spikes across all 100 iterations" },
      { name: "Neither Clip", iters: 50, spike: "5.8%", note: "Diverges mid-run from unclipped exponential tail (lasts longer than one-sided removal since symmetric branches partly cancel)" },
      { name: "No Dual Floor", iters: 16, spike: "0.8%", note: "One-sided clipping breaks antisymmetric sinh cancellation; losing branch collapses by iter 16" },
      { name: "No PPO Upper", iters: 6, spike: "18.8%", note: "One-sided clipping leaves winning exponential ratio unopposed; diverges by iter 6" },
    ],
    matchedKL: [
      { name: "FlowPPO", pickLo: 23.89, pickHi: 24.20, hpsLo: 11.99, hpsHi: 12.19, ours: true },
      { name: "Sym. Cap", pickLo: 22.51, pickHi: 23.80, hpsLo: 11.65, hpsHi: 12.01 },
      { name: "Linear-KL", pickLo: 22.95, pickHi: 22.80, hpsLo: 11.31, hpsHi: 7.69 },
      { name: "Winner-MSE", pickLo: 22.85, pickHi: 22.63, hpsLo: 11.27, hpsHi: 6.70 },
    ],
  },

  // 6. Fig. 4 Zero-shot Compositional/OCR & Double-Blind Human Preference
  transferHuman: {
    compositional: {
      sd35: {
        labels: ["SD3.5-M OCR", "Z-Image OCR"],
        base: [51.4, 58.0],
        opsdv2: [64.2, 70.1],
        ours: [76.8, 81.5],
        deltas: ["+12.6", "+11.4"],
      },
      zimage: {
        labels: ["GenEval", "Two Obj.", "Colors", "Color Attr."],
        base: [74.1, 90.4, 84.0, 56.8],
        opsdv2: [73.5, 93.2, 81.1, 57.0],
        ours: [75.2, 96.7, 88.8, 69.8],
        deltas: ["+1.7", "+3.5", "+7.7", "+12.8"],
      },
    },
    human: [
      { pair: "SD3.5 PickScore vs. OPSDv2", adh: [63.5, 16.0, 20.5], qual: [65.5, 14.0, 20.5], ovr: [64.5, 14.5, 21.0] },
      { pair: "Z-Image PickScore vs. OPSDv2", adh: [66.5, 14.0, 19.5], qual: [65.0, 14.5, 20.5], ovr: [66.0, 14.0, 20.0] },
      { pair: "SD3.5 Joint vs. OPSDv2", adh: [62.5, 15.5, 22.0], qual: [64.0, 15.0, 21.0], ovr: [63.5, 15.0, 21.5] },
      { pair: "SD3.5 Joint vs. Aesthetic Spec.", adh: [78.5, 10.5, 11.0], qual: [72.0, 12.5, 15.5], ovr: [75.5, 11.5, 13.0] },
    ],
  },

  // 7. Qualitative Cases (9 curated prompts)
  qualCases: [
    {
      id: "storefront", title: "Storefront OCR", backbone: "SD3.5-M (40-step) · CLIPScore",
      prompt: "A storefront with 'Text to Image' written on it.",
      diff: "OPSD v2 duplicates 'TEXT TO TO IMAGE'; FlowPPO renders clean, sharp awning lettering.",
      ours: "assets/compare/storefront_ours.jpg",
      baselines: [
        { key: "opsdv2", label: "OPSD v2", img: "assets/compare/storefront_opsdv2.jpg" },
        { key: "opsd", label: "OPSD", img: "assets/compare/storefront_opsd.jpg" },
        { key: "nft", label: "NFT", img: "assets/compare/storefront_nft.jpg" },
        { key: "refl", label: "ReFL", img: "assets/compare/storefront_refl.jpg" },
      ],
    },
    {
      id: "stop", title: "Pink Stop Sign", backbone: "Z-Image-Turbo (9-step) · HPSv3",
      prompt: "A triangular pink stop sign with white 'STOP' text.",
      diff: "OPSD v2 drops the 'STOP' text entirely; FlowPPO delivers crisp white lettering on an exact pink triangle.",
      ours: "assets/compare/stop_ours.jpg",
      baselines: [
        { key: "opsdv2", label: "OPSD v2", img: "assets/compare/stop_opsdv2.jpg" },
        { key: "opsd", label: "OPSD", img: "assets/compare/stop_opsd.jpg" },
        { key: "nft", label: "NFT", img: "assets/compare/stop_nft.jpg" },
        { key: "refl", label: "ReFL", img: "assets/compare/stop_refl.jpg" },
      ],
    },
    {
      id: "stained", title: "Stained Glass", backbone: "Z-Image-Turbo (9-step) · HPSv3",
      prompt: "Cathedral stained-glass mosaic of a burger and fries.",
      diff: "Baselines paste photographic food or garbled signs; FlowPPO integrates every ingredient into true leaded glass.",
      ours: "assets/compare/stained_ours.jpg",
      baselines: [
        { key: "opsdv2", label: "OPSD v2", img: "assets/compare/stained_opsdv2.jpg" },
        { key: "opsd", label: "OPSD", img: "assets/compare/stained_opsd.jpg" },
        { key: "nft", label: "NFT", img: "assets/compare/stained_nft.jpg" },
        { key: "refl", label: "ReFL", img: "assets/compare/stained_refl.jpg" },
      ],
    },
    {
      id: "cars", title: "Counting Cars", backbone: "SD3.5-M (40-step) · CLIPScore",
      prompt: "Three cars driving in clean lanes beside a green median.",
      diff: "OPSD v2 produces four smeared vehicles; FlowPPO preserves exact count (3) and crisp lane geometry.",
      ours: "assets/compare/cars_ours.jpg",
      baselines: [
        { key: "opsdv2", label: "OPSD v2", img: "assets/compare/cars_opsdv2.jpg" },
        { key: "opsd", label: "OPSD", img: "assets/compare/cars_opsd.jpg" },
        { key: "nft", label: "NFT", img: "assets/compare/cars_nft.jpg" },
        { key: "refl", label: "ReFL", img: "assets/compare/cars_refl.jpg" },
      ],
    },
    {
      id: "teddy", title: "Spatial Teddy", backbone: "SD3.5-M (40-step) · CLIPScore",
      prompt: "A laptop on top of a teddy bear.",
      diff: "OPSD v2 reverses the spatial relation (bear sitting on laptop); FlowPPO places the laptop cleanly on the bear.",
      ours: "assets/compare/teddy_ours.jpg",
      baselines: [
        { key: "opsdv2", label: "OPSD v2", img: "assets/compare/teddy_opsdv2.jpg" },
        { key: "opsd", label: "OPSD", img: "assets/compare/teddy_opsd.jpg" },
        { key: "nft", label: "NFT", img: "assets/compare/teddy_nft.jpg" },
        { key: "refl", label: "ReFL", img: "assets/compare/teddy_refl.jpg" },
      ],
    },
    {
      id: "lego", title: "Lego Station", backbone: "Z-Image-Turbo (9-step) · HPSv3",
      prompt: "Detailed Lego space station with astronauts on a rug.",
      diff: "OPSD v2 blurs into floating blobs; FlowPPO maintains crisp Lego studs, cockpit glass, and astronaut minifigures.",
      ours: "assets/compare/lego_ours.jpg",
      baselines: [
        { key: "opsdv2", label: "OPSD v2", img: "assets/compare/lego_opsdv2.jpg" },
        { key: "opsd", label: "OPSD", img: "assets/compare/lego_opsd.jpg" },
        { key: "nft", label: "NFT", img: "assets/compare/lego_nft.jpg" },
        { key: "refl", label: "ReFL", img: "assets/compare/lego_refl.jpg" },
      ],
    },
    {
      id: "dog", title: "Meadow Dog", backbone: "SD3.5-M (40-step) · PickScore",
      prompt: "A reddish-brown dog sitting in a meadow.",
      diff: "Richer fur detail, coherent meadow depth, and natural lighting without oversaturated reward artifacts.",
      ours: "assets/compare/dog_ours.jpg",
      baselines: [
        { key: "opsdv2", label: "OPSD v2", img: "assets/compare/dog_opsdv2.jpg" },
        { key: "opsd", label: "OPSD", img: "assets/compare/dog_opsd.jpg" },
        { key: "nft", label: "NFT", img: "assets/compare/dog_nft.jpg" },
        { key: "refl", label: "ReFL", img: "assets/compare/dog_refl.jpg" },
      ],
    },
    {
      id: "airship", title: "1920s Airship", backbone: "SD3.5-M (40-step) · Mechanism Ablation",
      prompt: "An old photograph of a 1920s airship floating over a wheat field.",
      diff: "FlowPPO preserves period texture and composition where Frozen Prefix, Linear-KL, and 0-step local proxy degrade.",
      ours: "assets/compare/airship_ours.jpg",
      baselines: [
        { key: "frozen", label: "Frozen Prefix", img: "assets/compare/airship_frozen.jpg" },
        { key: "linear", label: "Linear-KL", img: "assets/compare/airship_linear.jpg" },
        { key: "proxy", label: "0-step local proxy", img: "assets/compare/airship_proxy.jpg" },
      ],
    },
    {
      id: "vader", title: "Mars Raccoon", backbone: "SD3.5-M (40-step) · Mechanism Ablation",
      prompt: "Darth Vader playing with a raccoon on Mars during sunset.",
      diff: "Clean dual-subject interaction and sunset lighting vs. unverified or unclipped surrogate ablations.",
      ours: "assets/compare/vader_ours.jpg",
      baselines: [
        { key: "frozen", label: "Frozen Prefix", img: "assets/compare/vader_frozen.jpg" },
        { key: "linear", label: "Linear-KL", img: "assets/compare/vader_linear.jpg" },
        { key: "proxy", label: "0-step local proxy", img: "assets/compare/vader_proxy.jpg" },
      ],
    },
  ],

  modelZoo: [
    { key: "pickscore", name: "PickScore", score: "27.19", prompt: "A reddish-brown dog sitting in a sunlit meadow, 35mm photography." },
    { key: "clipscore", name: "CLIPScore", score: "0.334", prompt: "A storefront with 'Text to Image' written clearly on the awning." },
    { key: "hpsv2", name: "HPSv2.1", score: "0.411", prompt: "A cozy alpine wooden cabin overlooking a misty emerald lake at dawn." },
    { key: "aesthetic", name: "Aesthetic", score: "14.12", prompt: "Cinematic editorial portrait in golden-hour light, ultra-fine detail." },
    { key: "imagereward", name: "ImageReward", score: "1.88", prompt: "Three colorful cars driving cleanly beside a green park median." },
    { key: "hpsv3", name: "HPSv3", score: "15.67", prompt: "A triangular pink stop sign with white 'STOP' text." },
    { key: "deqa", name: "DeQA", score: "4.86", prompt: "Detailed Lego space station with astronauts on a woven living-room rug." },
  ],
};
