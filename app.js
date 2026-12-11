// FlowPPO Interactive Research Monograph Engine
(() => {
  const D = window.FLOWPPO_DATA;

  // ── Floating Tooltip & Toast Helpers ──
  const tipEl = document.getElementById("tip");
  const toastEl = document.getElementById("toast");
  let toastTimer = null;

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 1800);
  }

  function showTip(ev, text) {
    tipEl.textContent = text;
    tipEl.hidden = false;
    moveTip(ev);
  }
  function moveTip(ev) {
    if (tipEl.hidden) return;
    const pad = 14;
    let x = ev.clientX + pad;
    let y = ev.clientY + pad;
    const r = tipEl.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 10) x = ev.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 10) y = ev.clientY - r.height - pad;
    tipEl.style.left = `${Math.max(8, x)}px`;
    tipEl.style.top = `${Math.max(8, y)}px`;
  }
  function hideTip() { tipEl.hidden = true; }

  function bindTips(container) {
    container.querySelectorAll("[data-tip]").forEach((el) => {
      el.addEventListener("mouseenter", (e) => showTip(e, el.getAttribute("data-tip")));
      el.addEventListener("mousemove", moveTip);
      el.addEventListener("mouseleave", hideTip);
    });
  }

  // ── Reading Progress & TOC Scrollspy ──
  const progressBar = document.getElementById("readProgress");
  const tocLinks = Array.from(document.querySelectorAll(".contents a"));
  const navLinks = Array.from(document.querySelectorAll(".site-nav a"));
  const sections = tocLinks.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);

  function onScroll() {
    const h = document.documentElement.scrollHeight - window.innerHeight;
    progressBar.style.width = `${h > 0 ? Math.min(100, (window.scrollY / h) * 100) : 0}%`;
    let current = sections[0]?.id || "studio";
    for (const sec of sections) {
      if (sec.getBoundingClientRect().top <= 135) current = sec.id;
    }
    tocLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${current}`));
    navLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${current}`));
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // ── More Research Dropdown ──
  const moreBtn = document.getElementById("moreResearchBtn");
  const moreMenu = document.getElementById("moreResearchMenu");
  moreBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = moreMenu.hidden;
    moreMenu.hidden = !open;
    moreBtn.setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("click", () => {
    moreMenu.hidden = true;
    moreBtn.setAttribute("aria-expanded", "false");
  });

  // ── Bilingual EN / 中文 Toggle ──
  let curLang = "en";
  const i18nNodes = Array.from(document.querySelectorAll("[data-zh]"));
  i18nNodes.forEach((el) => el.setAttribute("data-en", el.innerHTML));
  document.querySelectorAll(".language-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      curLang = btn.dataset.lang;
      document.querySelectorAll(".language-toggle button").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      document.documentElement.lang = curLang === "zh" ? "zh-CN" : "en";
      i18nNodes.forEach((el) => {
        el.innerHTML = curLang === "zh" ? el.getAttribute("data-zh") : el.getAttribute("data-en");
      });
      updatePhaseText();
    });
  });

  // =========================================================================
  // CROWN JEWEL: 60fps Interactive Canvas FlowPPO ODE Studio
  // =========================================================================
  const canvas = document.getElementById("odeCanvas");
  const canvasWrap = document.getElementById("studioCanvasWrap");
  const ctx = canvas.getContext("2d");

  const RHO_SPECS = [
    { rho: 0.01, agree: "99.2%", spread: 0.13 },
    { rho: 0.05, agree: "96.9%", spread: 0.21 },
    { rho: 0.10, agree: "93.8%", spread: 0.30 },
    { rho: 0.20, agree: "86.7%", spread: 0.40 },
  ];

  const PHASES = [
    {
      hudEn: "Phase 1 · Deterministic ODE Prefix",
      hudZh: "阶段 1 · 确定性 ODE 前缀轨迹",
      color: "#38bdf8",
      descEn: "Noise-free Euler trajectories transport ε ~ N(0, I) straight to anchor x̄<sub>k</sub> — zero stochastic rollout noise and zero train–test mismatch.",
      descZh: "无随机噪声的确定性 Euler 轨迹将 ε ~ N(0, I) 笔直传输至锚点 x̄<sub>k</sub>，彻底避免训练与推理分布失配。",
      formula: "x<sub>k+1</sub> = x<sub>k</sub> + Δσ<sub>k</sub> v<sub>θ</sub>(x<sub>k</sub>, σ<sub>k</sub>, c)",
    },
    {
      hudEn: "Phase 2 · Tweedie Clean-Latent Surrogate",
      hudZh: "阶段 2 · Tweedie 干净潜空间高斯代理",
      color: "#60a5fa",
      descEn: "At anchor x̄<sub>k</sub>, a one-time Hutchinson trace calibration (&lt;7 s) sets Gaussian surrogate variance s<sub>k</sub>² with zero manual tuning.",
      descZh: "在锚点 x̄<sub>k</sub> 处通过一次性 Hutchinson 迹估计（&lt;7 秒）自动校准高斯代理方差 s<sub>k</sub>²，无需人工搜索超参。",
      formula: "p<sub>θ</sub>(a | x̄<sub>k</sub>) = N(μ<sub>θ</sub>(x̄<sub>k</sub>), s<sub>k</sub>² I)",
    },
    {
      hudEn: "Phase 3 · Antithetic Forward Continuations",
      hudZh: "阶段 3 · 对称前向延续验证",
      color: "#2dd4bf",
      descEn: "Twin equiprobable probes a<sub>±</sub> = μ̄ ± B u<sub>i</sub> run forward-only suffix ODE rollouts to verify nonlinear DiT &amp; VAE curvature with zero backprop.",
      descZh: "沿终端奖励梯度构造等密度正负探针 a<sub>±</sub> = μ̄ ± B u<sub>i</sub>，纯前向延续验证下游真实曲率，零生成器反传。",
      formula: "g<sub>i</sub> = ½[R(F(a<sub>+</sub>)) − R(F(a<sub>−</sub>))],  A<sub>±</sub> = ±g<sub>i</sub> / G",
    },
    {
      hudEn: "Phase 4 · Dual-Clip & Online Micro-Groups",
      hudZh: "阶段 4 · 逐坐标双裁剪与在线微组同步",
      color: "#a78bfa",
      descEn: "Coordinatewise dual clipping (ε=0.25, d=3) yields zero reference Hessian while 4×32 online micro-groups refresh prefixes at 68% lower compute.",
      descZh: "逐坐标双裁剪（ε=0.25, d=3）保证参考点二阶 Hessian 为零；4×32 在线微组刷新消除前缀漂移并节省 68% 算力。",
      formula: "∇²L|<sub>μ̄</sub> = 0 · 4 × (N=32 rollouts → 2 LoRA commits)",
    },
  ];

  const studio = {
    playing: true,
    mode: "online", // online | frozen | sde
    backbone: "sd35", // sd35 | zimage
    rhoIdx: 2,
    lockedPhase: null, // null = auto cycle 0..3, or 0..3
    cycleTime: 0, // 0..1 across full 4-phase loop
    hover: null, // {x, y} normalized 0..1
    customSeeds: [], // user-dropped seeds: [{yNorm, birth}]
    ambient: Array.from({ length: 30 }, (_, i) => ({
      t: (i / 30) + Math.random() * 0.03,
      y0: 0.14 + Math.random() * 0.72,
      speed: 0.055 + Math.random() * 0.045,
      size: 1.2 + Math.random() * 1.3,
    })),
    sdeJitter: Array.from({ length: 18 }, (_, i) => Math.sin(i * 2.7 + 0.5) * 0.65 + Math.cos(i * 4.3) * 0.45),
  };

  let cw = 820, ch = 410, dpr = 1;
  function resizeCanvas() {
    const r = canvasWrap.getBoundingClientRect();
    cw = Math.max(320, r.width);
    ch = Math.max(280, r.height);
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cw * dpr);
    canvas.height = Math.round(ch * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resizeCanvas();
  window.addEventListener("resize", resizeCanvas);

  function getActivePhase() {
    if (studio.lockedPhase !== null) return studio.lockedPhase;
    return Math.min(3, Math.floor(studio.cycleTime * 4));
  }

  function updatePhaseText() {
    const pIdx = getActivePhase();
    const p = PHASES[pIdx];
    const modeTag =
      studio.mode === "frozen"
        ? (curLang === "zh" ? " · ⚠ 冻结前缀漂移" : " · ⚠ Frozen Prefix Drift")
        : studio.mode === "sde"
        ? (curLang === "zh" ? " · 随机 SDE 对比" : " · Stochastic SDE Comparison")
        : "";
    document.getElementById("hudPhaseText").textContent = (curLang === "zh" ? p.hudZh : p.hudEn) + modeTag;
    const dot = document.getElementById("hudDot");
    dot.style.background = studio.mode === "frozen" ? "#fb923c" : studio.mode === "sde" ? "#fbbf24" : p.color;
    dot.style.boxShadow = `0 0 10px ${dot.style.background}`;

    document.querySelectorAll("#phaseStepper .phase-btn").forEach((b, idx) => {
      b.classList.toggle("is-active", idx === pIdx);
    });
    document.getElementById("phaseDescText").innerHTML = curLang === "zh" ? p.descZh : p.descEn;
    document.getElementById("phaseFormulaText").innerHTML = p.formula;
  }

  function updateTelemetry() {
    const isSD = studio.backbone === "sd35";
    const rSpec = RHO_SPECS[studio.rhoIdx];
    document.getElementById("simRhoVal").textContent = rSpec.rho.toFixed(2);
    document.getElementById("telScale").innerHTML = `s<sub>k</sub>² = <b>${isSD ? "0.0303" : "0.0422"}</b>`;
    document.getElementById("telAgree").innerHTML = `Sign agree <b>${rSpec.agree}</b>`;

    const regEl = document.getElementById("telRegen");
    const costEl = document.getElementById("telCost");
    if (studio.mode === "online") {
      regEl.className = "tel-good";
      regEl.innerHTML = `Regen r <b>${isSD ? "0.69" : "0.72"}</b>`;
      costEl.innerHTML = `Compute <b>${isSD ? "11.5h (−68%)" : "54.2h (−49%)"}</b>`;
    } else if (studio.mode === "frozen") {
      regEl.className = "tel-warn";
      regEl.innerHTML = `Regen r <b>0.09 (drift)</b>`;
      costEl.innerHTML = `PickScore <b>−2.7%</b>`;
    } else {
      regEl.className = "tel-warn";
      regEl.innerHTML = `Rollout <b>Noisy SDE</b>`;
      costEl.innerHTML = `NFE <b>20.5×10⁵ (3.2×)</b>`;
    }
  }

  // Evaluate smooth 2D synthetic reward field for visual contour & reticle
  function evalReward(nx, ny) {
    const dx1 = (nx - 0.84) / 0.14, dy1 = (ny - 0.27) / 0.22;
    const peak = Math.exp(-0.5 * (dx1 * dx1 + dy1 * dy1));
    const dx2 = (nx - 0.84) / 0.15, dy2 = (ny - 0.77) / 0.21;
    const valley = Math.exp(-0.5 * (dx2 * dx2 + dy2 * dy2));
    return 0.52 + 0.45 * peak - 0.36 * valley;
  }

  // Smooth cubic bezier point helper
  function bezierPt(t, p0, p1, p2, p3) {
    const u = 1 - t;
    const tt = t * t, uu = u * u;
    const uuu = uu * u, ttt = tt * t;
    return {
      x: uuu * p0.x + 3 * uu * t * p1.x + 3 * u * tt * p2.x + ttt * p3.x,
      y: uuu * p0.y + 3 * uu * t * p1.y + 3 * u * tt * p2.y + ttt * p3.y,
    };
  }

  function drawPartialBezier(p0, p1, p2, p3, frac, strokeStyle, width, glowColor, dash) {
    if (frac <= 0.005) return null;
    const steps = 42;
    const maxI = Math.max(1, Math.floor(steps * Math.min(1, frac)));
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i <= maxI; i++) {
      const pt = bezierPt(i / steps, p0, p1, p2, p3);
      if (i === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    }
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    if (dash) ctx.setLineDash(dash);
    if (glowColor) {
      ctx.shadowColor = glowColor;
      ctx.shadowBlur = 14;
    }
    ctx.stroke();
    ctx.restore();
    return bezierPt(Math.min(1, frac), p0, p1, p2, p3);
  }

  let lastFrame = performance.now();
  let lastHudPhase = -1;

  function drawStudio(now) {
    const dt = Math.min(0.05, (now - lastFrame) / 1000);
    lastFrame = now;

    if (studio.playing && studio.lockedPhase === null) {
      studio.cycleTime = (studio.cycleTime + dt / 9.2) % 1;
    }
    const pulse = now * 0.0024;
    const pIdx = getActivePhase();
    if (pIdx !== lastHudPhase) {
      lastHudPhase = pIdx;
      updatePhaseText();
    }

    // Local phase progress [0..1]
    const phaseProg = studio.lockedPhase !== null
      ? (0.5 + 0.5 * Math.sin(now * 0.0022 - Math.PI / 2)) // smooth oscillating reveal when locked
      : (studio.cycleTime * 4) - pIdx;
    const globalStage = studio.lockedPhase !== null ? studio.lockedPhase + 0.88 : studio.cycleTime * 4;

    // Clear dark stage
    ctx.clearRect(0, 0, cw, ch);

    // Helper: crisp dark frosted pill behind canvas annotations so lines never slice text
    function drawBadge(text, cx, cy, color, align = "center") {
      ctx.save();
      ctx.font = "600 10.5px 'JetBrains Mono', monospace";
      const tw = ctx.measureText(text).width;
      const px = 7, bh = 19;
      let bx = cx - tw / 2 - px;
      if (align === "left") bx = cx - px;
      if (align === "right") bx = cx - tw - px;
      const by = cy - bh / 2;
      ctx.fillStyle = "rgba(8, 13, 26, 0.84)";
      ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, tw + px * 2, bh, 5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(text, bx + px, cy + 0.5);
      ctx.restore();
    }

    // 1. Subtle coordinate grid & vertical phase bands
    const xStart = cw * 0.09;
    const xAnchor = cw * 0.46;
    const xEnd = cw * 0.85;
    const yMid = ch * 0.50;
    const yPeak = ch * 0.25;
    const yValley = ch * 0.72;

    // Subtle vertical guides
    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.09)";
    ctx.lineWidth = 1;
    for (let gx = 1; gx < 9; gx++) {
      const x = (cw / 9) * gx;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, ch); ctx.stroke();
    }
    for (let gy = 1; gy < 5; gy++) {
      const y = (ch / 5) * gy;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cw, y); ctx.stroke();
    }
    // Anchor dashed vertical axis
    ctx.strokeStyle = "rgba(96, 165, 250, 0.26)";
    ctx.setLineDash([4, 5]);
    ctx.beginPath(); ctx.moveTo(xAnchor, 26); ctx.lineTo(xAnchor, ch - 26); ctx.stroke();
    ctx.restore();

    // 2. Glowing Reward Landscape Topographic Contours (Right Zone)
    // High-reward peak glow
    const gradPeak = ctx.createRadialGradient(xEnd, yPeak, 6, xEnd, yPeak, cw * 0.19);
    gradPeak.addColorStop(0, "rgba(45, 212, 191, 0.34)");
    gradPeak.addColorStop(0.45, "rgba(20, 184, 166, 0.12)");
    gradPeak.addColorStop(1, "rgba(20, 184, 166, 0)");
    ctx.fillStyle = gradPeak;
    ctx.beginPath(); ctx.arc(xEnd, yPeak, cw * 0.19, 0, Math.PI * 2); ctx.fill();

    // Concentric emerald reward isolines
    [22, 42, 66, 94].forEach((rad, i) => {
      ctx.save();
      ctx.strokeStyle = `rgba(45, 212, 191, ${0.32 - i * 0.065})`;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.ellipse(xEnd, yPeak, rad * 1.15, rad * 0.85, -0.18, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    });

    // Low-reward valley glow + isolines
    const gradVal = ctx.createRadialGradient(xEnd, yValley, 4, xEnd, yValley, cw * 0.15);
    gradVal.addColorStop(0, "rgba(220, 76, 36, 0.25)");
    gradVal.addColorStop(0.55, "rgba(220, 76, 36, 0.07)");
    gradVal.addColorStop(1, "rgba(220, 76, 36, 0)");
    ctx.fillStyle = gradVal;
    ctx.beginPath(); ctx.arc(xEnd, yValley, cw * 0.15, 0, Math.PI * 2); ctx.fill();

    [18, 36, 58].forEach((rad, i) => {
      ctx.save();
      ctx.strokeStyle = `rgba(248, 113, 113, ${0.26 - i * 0.07})`;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.ellipse(xEnd, yValley, rad * 1.12, rad * 0.82, 0.14, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    });

    // 3. Ambient Background Flow Field Streamlines
    studio.ambient.forEach((p) => {
      p.t = (p.t + dt * p.speed) % 1;
      const ax = xStart + p.t * (xEnd - xStart);
      const drift = studio.mode === "sde"
        ? Math.sin(p.t * 24 + p.y0 * 15) * 14
        : (p.y0 - 0.5) * (1 - p.t * 0.45) * ch + (studio.mode === "online" ? -p.t * p.t * 36 : p.t * p.t * 18);
      const ay = studio.mode === "sde" ? p.y0 * ch + drift : ch * 0.5 + drift;
      const alpha = Math.sin(p.t * Math.PI) * 0.38;
      ctx.fillStyle = studio.mode === "sde"
        ? `rgba(251, 191, 36, ${alpha})`
        : `rgba(125, 211, 252, ${alpha})`;
      ctx.beginPath();
      ctx.arc(ax, ay, p.size, 0, Math.PI * 2);
      ctx.fill();
    });

    // 4. Noise Cloud Zone (Left)
    const gradNoise = ctx.createRadialGradient(xStart, yMid, 4, xStart, yMid, 52);
    gradNoise.addColorStop(0, "rgba(96, 165, 250, 0.25)");
    gradNoise.addColorStop(1, "rgba(96, 165, 250, 0)");
    ctx.fillStyle = gradNoise;
    ctx.beginPath(); ctx.arc(xStart, yMid, 52, 0, Math.PI * 2); ctx.fill();

    // Subtle labels on stage
    ctx.save();
    ctx.font = "600 10.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(148, 163, 184, 0.78)";
    ctx.textAlign = "center";
    ctx.fillText("ε ~ N(0, I)", xStart, ch - 22);
    ctx.fillText("σ = 1.0", xStart, ch - 9);
    // Clean Anchor label with explicit subscript
    const kSub = studio.backbone === "sd35" ? "35" : "8";
    const sLbl = studio.backbone === "sd35" ? " (σ=0.30)" : " (σ=0.27)";
    ctx.fillStyle = "rgba(147, 197, 253, 0.92)";
    ctx.textAlign = "left";
    const baseText = "Anchor x̄";
    const totalW = ctx.measureText(baseText).width + 13 + ctx.measureText(sLbl).width;
    const ax0 = xAnchor - totalW / 2;
    ctx.fillText(baseText, ax0, ch - 11);
    const w1 = ctx.measureText(baseText).width;
    ctx.font = "600 8.5px 'JetBrains Mono', monospace";
    ctx.fillText(kSub, ax0 + w1, ch - 8);
    ctx.font = "600 10.5px 'JetBrains Mono', monospace";
    ctx.fillText(sLbl, ax0 + w1 + (kSub.length > 1 ? 11 : 6), ch - 11);

    ctx.textAlign = "center";
    ctx.fillStyle = "rgba(45, 212, 191, 0.92)";
    ctx.fillText("High Reward Peak R+", xEnd, yPeak - 48);
    ctx.fillStyle = "rgba(251, 146, 60, 0.85)";
    ctx.fillText("Low Reward R−", xEnd, yValley + 44);
    ctx.restore();

    // Helper to render one trajectory (hero or custom user seed)
    const rSpec = RHO_SPECS[studio.rhoIdx];
    const isSD = studio.backbone === "sd35";
    const suffixHops = isSD ? 4 : 1;

    function drawTrajectory(y0Norm, stageVal, isHero) {
      const sy = y0Norm * ch;
      const ay = yMid + (y0Norm - 0.52) * ch * 0.42;
      const spreadPx = ch * rSpec.spread;
      const alphaScale = isHero ? 1 : 0.72;

      // -- PHASE 1: Prefix (0 -> k) --
      const f1 = Math.min(1, stageVal);
      if (studio.mode === "sde") {
        // Jagged noisy stochastic SDE path
        const segs = 16;
        const maxSeg = Math.max(1, Math.floor(segs * f1));
        ctx.save();
        ctx.beginPath();
        for (let i = 0; i <= maxSeg; i++) {
          const t = i / segs;
          const x = xStart + t * (xEnd - xStart) * 0.95;
          const jit = studio.sdeJitter[i % studio.sdeJitter.length] * 24 * Math.sin(t * Math.PI + pulse * 0.8);
          const y = sy + (yMid - sy) * t + jit;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = `rgba(251, 191, 36, ${0.82 * alphaScale})`;
        ctx.lineWidth = isHero ? 2.4 : 1.5;
        ctx.shadowColor = "rgba(251, 191, 36, 0.55)";
        ctx.shadowBlur = 10;
        ctx.stroke();
        ctx.restore();
        if (isHero) {
          // Draw extra noisy ensemble trajectories
          [-1, 1].forEach((sgn, ei) => {
            ctx.save();
            ctx.beginPath();
            for (let i = 0; i <= maxSeg; i++) {
              const t = i / segs;
              const x = xStart + t * (xEnd - xStart) * 0.95;
              const jit = Math.sin(i * 3.1 + ei * 2 + pulse) * 28 * Math.sin(t * Math.PI);
              const y = sy + (yMid + sgn * 72 - sy) * t + jit;
              if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            }
            ctx.strokeStyle = "rgba(251, 191, 36, 0.32)";
            ctx.lineWidth = 1.4;
            ctx.stroke();
            ctx.restore();
          });
        }
        return;
      }

      // Deterministic straight ODE prefix ray
      const p0 = { x: xStart, y: sy };
      const p1 = { x: xStart + (xAnchor - xStart) * 0.35, y: sy + (ay - sy) * 0.35 };
      const p2 = { x: xStart + (xAnchor - xStart) * 0.72, y: sy + (ay - sy) * 0.72 };
      const p3 = { x: xAnchor, y: ay };

      const prefixCol = studio.mode === "frozen" && stageVal >= 3
        ? `rgba(251, 146, 60, ${0.85 * alphaScale})`
        : `rgba(56, 189, 248, ${0.95 * alphaScale})`;
      const tip1 = drawPartialBezier(p0, p1, p2, p3, f1, prefixCol, isHero ? 2.8 : 1.7, "rgba(56, 189, 248, 0.65)");

      // Discrete Euler step beads along prefix
      const nBeads = isSD ? 7 : 4;
      for (let b = 1; b < nBeads; b++) {
        const bt = b / nBeads;
        if (bt > f1) break;
        const bp = bezierPt(bt, p0, p1, p2, p3);
        ctx.fillStyle = "#080d1a";
        ctx.strokeStyle = prefixCol;
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.arc(bp.x, bp.y, isHero ? 3.2 : 2.1, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }

      // Start seed glow
      ctx.fillStyle = "#93c5fd";
      ctx.beginPath(); ctx.arc(xStart, sy, isHero ? 4.8 : 3.2, 0, Math.PI * 2); ctx.fill();

      // Glowing comet head during phase 1
      if (tip1 && f1 < 1) {
        ctx.save();
        ctx.fillStyle = "#ffffff";
        ctx.shadowColor = "#38bdf8";
        ctx.shadowBlur = 16;
        ctx.beginPath(); ctx.arc(tip1.x, tip1.y, isHero ? 5.5 : 3.5, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      }

      if (stageVal < 1) return;

      // -- PHASE 2: Tweedie Gaussian Surrogate Halo --
      const f2 = Math.min(1, stageVal - 1);
      const baseRad = (isSD ? 30 : 35) * (0.65 + 0.35 * f2) * (isHero ? 1 : 0.7);
      ctx.save();
      const aura = ctx.createRadialGradient(xAnchor, ay, 2, xAnchor, ay, baseRad * 1.45);
      aura.addColorStop(0, `rgba(96, 165, 250, ${0.42 * f2 * alphaScale})`);
      aura.addColorStop(0.6, `rgba(59, 130, 246, ${0.14 * f2 * alphaScale})`);
      aura.addColorStop(1, "rgba(59, 130, 246, 0)");
      ctx.fillStyle = aura;
      ctx.beginPath(); ctx.arc(xAnchor, ay, baseRad * 1.45, 0, Math.PI * 2); ctx.fill();

      [0.55, 0.95, 1.32].forEach((m, ri) => {
        ctx.strokeStyle = `rgba(147, 197, 253, ${(0.52 - ri * 0.14) * f2 * alphaScale})`;
        ctx.lineWidth = 1.2;
        if (ri === 2) ctx.setLineDash([3, 4]);
        else ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(xAnchor, ay, baseRad * m + Math.sin(pulse + ri) * 1.4, 0, Math.PI * 2);
        ctx.stroke();
      });

      // Anchor dot
      ctx.fillStyle = "#ffffff";
      ctx.shadowColor = "#60a5fa";
      ctx.shadowBlur = 14;
      ctx.beginPath(); ctx.arc(xAnchor, ay, isHero ? 5.8 : 3.8, 0, Math.PI * 2); ctx.fill();
      ctx.restore();

      if (stageVal < 2) return;

      // -- PHASE 3: Antithetic Forward Continuations (a+ / a-) --
      const f3 = Math.min(1, stageVal - 2);
      const plusEnd = { x: xEnd, y: Math.max(46, Math.min(ch - 52, yPeak + (ay - yMid) * 0.25 - (spreadPx - 115) * 0.16)) };
      const minusEnd = { x: xEnd, y: Math.max(52, Math.min(ch - 44, yValley + (ay - yMid) * 0.25 + (spreadPx - 115) * 0.16)) };

      const cPlus1 = { x: xAnchor + (xEnd - xAnchor) * 0.34, y: ay - spreadPx * 0.85 };
      const cPlus2 = { x: xAnchor + (xEnd - xAnchor) * 0.68, y: plusEnd.y + 8 };
      const cMinus1 = { x: xAnchor + (xEnd - xAnchor) * 0.34, y: ay + spreadPx * 0.85 };
      const cMinus2 = { x: xAnchor + (xEnd - xAnchor) * 0.68, y: minusEnd.y - 8 };

      const tipPlus = drawPartialBezier(
        { x: xAnchor, y: ay }, cPlus1, cPlus2, plusEnd, f3,
        `rgba(45, 212, 191, ${0.95 * alphaScale})`, isHero ? 2.8 : 1.7, "rgba(45, 212, 191, 0.7)",
        studio.mode === "frozen" && stageVal >= 3 ? [5, 5] : null
      );
      const tipMinus = drawPartialBezier(
        { x: xAnchor, y: ay }, cMinus1, cMinus2, minusEnd, f3,
        `rgba(248, 113, 113, ${0.88 * alphaScale})`, isHero ? 2.4 : 1.5, "rgba(248, 113, 113, 0.55)", [5, 4]
      );

      // Suffix Euler hop nodes along a+ and a-
      for (let h = 1; h <= suffixHops; h++) {
        const ht = h / suffixHops;
        if (ht > f3) break;
        const hp = bezierPt(ht, { x: xAnchor, y: ay }, cPlus1, cPlus2, plusEnd);
        const hm = bezierPt(ht, { x: xAnchor, y: ay }, cMinus1, cMinus2, minusEnd);
        ctx.fillStyle = "#2dd4bf";
        ctx.beginPath(); ctx.arc(hp.x, hp.y, isHero ? 3.8 : 2.3, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#f87171";
        ctx.beginPath(); ctx.arc(hm.x, hm.y, isHero ? 3.3 : 2.0, 0, Math.PI * 2); ctx.fill();
      }

      if (isHero && f3 > 0.35) {
        drawBadge("a+ = μ̄ + B u", xAnchor + 104, Math.max(40, yPeak - 2), "#5eead4", "center");
        drawBadge("a− = μ̄ − B u", xAnchor + 104, Math.min(ch - 48, yValley + 18), "#fca5a5", "center");
      }

      // Impact shockwave when continuations land at reward peak / valley
      if (isHero && f3 > 0.88) {
        const wProg = (now * 0.0014) % 1;
        ctx.save();
        ctx.strokeStyle = `rgba(45, 212, 191, ${(1 - wProg) * 0.7})`;
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(plusEnd.x, plusEnd.y, 8 + wProg * 28, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }

      if (stageVal < 3) return;

      // -- PHASE 4: Dual-Clip Policy Update & Online Micro-Groups vs Frozen Drift --
      const f4 = Math.min(1, stageVal - 3);
      if (studio.mode === "online") {
        // Refreshed full-ODE trajectory curves smoothly into the high-reward peak!
        const gGrad = ctx.createLinearGradient(xStart, sy, xEnd, yPeak);
        gGrad.addColorStop(0, "#60a5fa");
        gGrad.addColorStop(0.5, "#38bdf8");
        gGrad.addColorStop(1, "#2dd4bf");
        const upTip = drawPartialBezier(
          { x: xStart, y: sy },
          { x: xStart + (xAnchor - xStart) * 0.65, y: sy - 24 },
          { x: xAnchor + (xEnd - xAnchor) * 0.38, y: yPeak + 24 },
          plusEnd,
          f4, gGrad, isHero ? 3.8 : 2.2, "rgba(45, 212, 191, 0.85)"
        );
        if (upTip) {
          ctx.save();
          ctx.fillStyle = "#ffffff";
          ctx.shadowColor = "#2dd4bf";
          ctx.shadowBlur = 18;
          ctx.beginPath(); ctx.arc(upTip.x, upTip.y, isHero ? 5.6 : 3.4, 0, Math.PI * 2); ctx.fill();
          ctx.restore();
        }
        // Dual-Clip shield arc near anchor
        if (isHero) {
          ctx.save();
          ctx.strokeStyle = `rgba(167, 139, 250, ${0.85 * f4})`;
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.arc(xAnchor, ay, 24, -Math.PI * 0.72, -Math.PI * 0.25);
          ctx.stroke();
          ctx.restore();
          drawBadge("Dual-Clip ε=0.25, d=3", xAnchor, ay - 62, "#c4b5fd", "center");
          drawBadge("✓ Online micro-groups converged", (xAnchor + xEnd) / 2 + 12, Math.max(28, yPeak - 28), "#2dd4bf", "center");
        }
      } else if (studio.mode === "frozen") {
        // Frozen Prefix DRIFT: actual full-ODE regeneration snaps away into the low-reward valley!
        const driftEnd = { x: xEnd, y: yValley - 10 };
        const dTip = drawPartialBezier(
          { x: xStart, y: sy },
          { x: xStart + (xAnchor - xStart) * 0.55, y: sy + 36 },
          { x: xAnchor + (xEnd - xAnchor) * 0.4, y: yValley + 28 },
          driftEnd,
          f4, "#fb923c", isHero ? 3.4 : 2.0, "rgba(249, 115, 22, 0.8)"
        );
        if (dTip) {
          ctx.save();
          ctx.fillStyle = "#fed7aa";
          ctx.shadowColor = "#f97316";
          ctx.shadowBlur = 16;
          ctx.beginPath(); ctx.arc(dTip.x, dTip.y, isHero ? 5.4 : 3.2, 0, Math.PI * 2); ctx.fill();
          ctx.restore();
        }
        if (isHero) {
          drawBadge("⚠ Full-ODE regen drifts off-manifold (r = 0.09)", (xAnchor + xEnd) / 2, yValley - 36, "#fb923c", "center");
        }
      }
    }

    // Draw 2 subtle companion micro-group ensemble trajectories + primary hero trajectory
    drawTrajectory(0.32, globalStage, false);
    drawTrajectory(0.70, globalStage, false);
    drawTrajectory(0.52, globalStage, true);

    // Draw any user-clicked custom noise seeds!
    studio.customSeeds = studio.customSeeds.filter((s) => (now - s.birth) < 12000);
    studio.customSeeds.forEach((s) => {
      const age = (now - s.birth) / 1000;
      const stg = Math.min(3.95, age * 1.15);
      drawTrajectory(s.yNorm, stg, false);
    });

    // Hover live reticle + estimated R(x) readout
    if (studio.hover) {
      const hx = studio.hover.x * cw, hy = studio.hover.y * ch;
      const rVal = evalReward(studio.hover.x, studio.hover.y);
      ctx.save();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(hx, 0); ctx.lineTo(hx, ch); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, hy); ctx.lineTo(cw, hy); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
      ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
      const bx = hx + 12 + 106 > cw ? hx - 118 : hx + 12;
      const by = hy - 28 < 8 ? hy + 12 : hy - 28;
      ctx.beginPath();
      ctx.roundRect(bx, by, 104, 22, 6);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "500 10.5px 'JetBrains Mono', monospace";
      ctx.fillText(`R(x) ≈ ${rVal.toFixed(2)}`, bx + 10, by + 14.5);
      ctx.restore();
    }

    requestAnimationFrame(drawStudio);
  }

  // Wire Studio Controls
  const playBtn = document.getElementById("studioPlayBtn");
  playBtn.addEventListener("click", () => {
    studio.playing = !studio.playing;
    if (studio.playing) studio.lockedPhase = null;
    playBtn.textContent = studio.playing ? "⏸ Pause" : "▶ Play";
    playBtn.classList.toggle("is-paused", !studio.playing);
  });

  document.querySelectorAll("#studioModeSeg button").forEach((b) => {
    b.addEventListener("click", () => {
      studio.mode = b.dataset.mode;
      document.querySelectorAll("#studioModeSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      updateTelemetry();
      updatePhaseText();
    });
  });

  document.querySelectorAll("#studioBackboneSeg button").forEach((b) => {
    b.addEventListener("click", () => {
      studio.backbone = b.dataset.val;
      document.querySelectorAll("#studioBackboneSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      updateTelemetry();
    });
  });

  document.getElementById("simRho").addEventListener("input", (e) => {
    studio.rhoIdx = parseInt(e.target.value, 10);
    updateTelemetry();
  });

  document.querySelectorAll("#phaseStepper .phase-btn").forEach((b) => {
    b.addEventListener("click", () => {
      const idx = parseInt(b.dataset.phase, 10);
      if (studio.lockedPhase === idx) {
        studio.lockedPhase = null;
        studio.playing = true;
        playBtn.textContent = "⏸ Pause";
        playBtn.classList.remove("is-paused");
      } else {
        studio.lockedPhase = idx;
        studio.cycleTime = idx / 4 + 0.02;
      }
      updatePhaseText();
    });
  });

  canvasWrap.addEventListener("mousemove", (e) => {
    const r = canvasWrap.getBoundingClientRect();
    studio.hover = { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
  });
  canvasWrap.addEventListener("mouseleave", () => { studio.hover = null; });
  canvasWrap.addEventListener("click", (e) => {
    const r = canvasWrap.getBoundingClientRect();
    const yNorm = Math.max(0.14, Math.min(0.86, (e.clientY - r.top) / r.height));
    studio.customSeeds.push({ yNorm, birth: performance.now() });
    if (studio.customSeeds.length > 5) studio.customSeeds.shift();
  });

  updateTelemetry();
  updatePhaseText();
  requestAnimationFrame(drawStudio);

  // =========================================================================
  // Paper Figure 1 / Figure 2 Clean Switcher
  // =========================================================================
  const FIG_META = {
    fig1: {
      src: "assets/figures/fig1_reward_gains.png",
      cap: "<strong>Figure 1.</strong> Efficiency, cross-backbone gains, and transfer. (a) Multi-task gain versus compute in Appendix F. (b,c) Specialist gains normalized from base to FlowPPO. (d) Human preference and transfer. Click image to zoom.",
      caption: "Figure 1. Efficiency, cross-backbone gains, and transfer across SD3.5-M (40-step, 512²) and Z-Image-Turbo (9-step, 1024²).",
    },
    fig2: {
      src: "assets/figures/fig2_method_overview.png",
      cap: "<strong>Figure 2.</strong> Overview of FlowPPO. (a) Online micro-group loop partitioning prompt-noise batches into sequential groups B<sub>r</sub> of size N, synchronizing reference weights θ̄<sub>r</sub> ← θ after local LoRA updates while maintaining EMA weights θ<sub>ema</sub>. (b) Tweedie-calibrated clean-latent Gaussian surrogate at anchor x̄<sub>k,i</sub>. (c) Symmetric reward-guided forward continuations yielding critic-free advantages without DiT backpropagation. (d) Coordinatewise PPO and dual clipping bounding outlier latent ratios in L(θ). Click image to zoom.",
      caption: "Figure 2. Overview of FlowPPO: (a) online micro-group loop, (b) Tweedie-calibrated clean-latent Gaussian surrogate, (c) symmetric reward-guided forward continuations, and (d) coordinatewise PPO and dual clipping.",
    },
  };
  document.querySelectorAll("#paperFigSeg button").forEach((b) => {
    b.addEventListener("click", () => {
      const m = FIG_META[b.dataset.fig];
      document.querySelectorAll("#paperFigSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      const img = document.getElementById("paperFigImg");
      img.src = m.src;
      img.dataset.caption = m.caption;
      document.getElementById("paperFigCap").innerHTML = m.cap;
    });
  });

  // =========================================================================
  // INSTRUMENT 2: 15-Task Benchmark Arena (Bars / 7-Axis Radar / Pareto + Pinned Table)
  // =========================================================================
  let benchMode = "bars";
  let benchSuite = "zimage_spec";
  let pinnedRowName = null; // user can click any baseline row in Table 1

  function renderBenchmarks() {
    const suite = D.benchmarks[benchSuite];
    const svgBox = document.getElementById("benchSvgBox");
    const legBox = document.getElementById("benchLegend");
    const ours = suite.rows.find((r) => r.ours);
    const pinned = pinnedRowName ? suite.rows.find((r) => r.name === pinnedRowName && !r.ours) : null;

    if (benchMode === "bars") {
      const W = 800, H = 266;
      const pad = { l: 64, r: 18, t: 24, b: 42 };
      const cw2 = W - pad.l - pad.r, ch2 = H - pad.t - pad.b;

      const opsdv2 = suite.rows.find((r) => r.name.includes("DiffusionOPSD v2"));
      const opsd = suite.rows.find((r) => r.name === "+ DiffusionOPSD");
      const alt = pinned || suite.rows.find((r) => r.name.includes("ReFL")) || suite.rows.find((r) => r.name.includes("DiffusionNFT"));
      const series = [
        { label: alt.name.replace("+ ", ""), row: alt, color: pinned ? "#d97706" : "#cbd5e1" },
        { label: "DiffusionOPSD", row: opsd, color: "#94a3b8" },
        { label: "DiffusionOPSD v2", row: opsdv2, color: "#0d9488" },
        { label: "FlowPPO (Ours)", row: ours, color: "#1d4ed8" },
      ];
      // Deduplicate if pinned === opsd or opsdv2
      const uniqueSeries = [];
      const seen = new Set();
      series.forEach((s) => {
        if (s.row && !seen.has(s.row.name)) {
          seen.add(s.row.name);
          uniqueSeries.push(s);
        }
      });

      const sy = (v) => pad.t + ch2 - Math.max(0, Math.min(1.12, v)) / 1.12 * ch2;
      let grid = "";
      [0, 0.25, 0.5, 0.75, 1.0].forEach((t) => {
        const y = sy(t);
        grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="${t === 1 ? "#bfdbfe" : "#eaedf2"}" stroke-dasharray="${t === 1 ? "4 3" : ""}" />
                 <text x="${pad.l - 8}" y="${y + 3.5}" text-anchor="end" font-size="10.5" fill="#6b7280">${Math.round(t * 100)}%</text>`;
      });

      const grpW = cw2 / 7;
      const bw = 16;
      let bars = "";
      suite.metrics.forEach((m, mi) => {
        const cx = pad.l + (mi + 0.5) * grpW;
        const baseV = suite.base[mi];
        const span = Math.max(1e-6, ours.vals[mi] - baseV);
        const nS = uniqueSeries.length;
        uniqueSeries.forEach((s, si) => {
          const norm = Math.max(0.02, (s.row.vals[mi] - baseV) / span);
          const x = cx + (si - (nS - 1) / 2) * (bw + 3) - bw / 2;
          const y = sy(norm);
          const bh = Math.max(2, sy(0) - y);
          const fmt = mi === 1 || mi === 2 ? s.row.vals[mi].toFixed(3) : s.row.vals[mi].toFixed(2);
          const tip = `${m} · ${s.label}\nScore: ${fmt} (Base: ${suite.base[mi]})\nShare of FlowPPO gain: ${Math.round(norm * 100)}%`;
          bars += `<rect class="mark" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="3" fill="${s.color}" data-tip="${tip}" />`;
        });
        const topDelta = pinned
          ? `${((ours.vals[mi] - pinned.vals[mi]) / Math.max(1e-6, Math.abs(pinned.vals[mi])) * 100) >= 0 ? "+" : ""}${(((ours.vals[mi] - pinned.vals[mi]) / Math.max(1e-6, Math.abs(pinned.vals[mi]))) * 100).toFixed(1)}%`
          : suite.deltas[mi];
        bars += `<text x="${cx}" y="${sy(1.0) - 7}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${pinned ? "#d97706" : "#1d4ed8"}" font-family="JetBrains Mono, monospace">${topDelta}</text>`;
        bars += `<text x="${cx}" y="${H - 16}" text-anchor="middle" font-size="11" font-weight="600" fill="#374151">${suite.short[mi]}</text>`;
      });

      svgBox.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
        ${grid}${bars}
        <text x="15" y="${pad.t + ch2 / 2}" transform="rotate(-90 15 ${pad.t + ch2 / 2})" text-anchor="middle" font-size="10.5" fill="#6b7280">Gain over Base (FlowPPO = 100%)</text>
      </svg>`;
      legBox.innerHTML = uniqueSeries.map((s) => `<span class="legend-item"><span class="swatch" style="background:${s.color}"></span>${s.label}</span>`).join("") +
        (pinned ? `<span class="legend-item" style="margin-left:auto;color:#d97706;font-weight:600;">Pinned vs. ${pinned.name.replace("+ ", "")} (click row again to reset)</span>` : "");
    } else if (benchMode === "radar") {
      // 7-Axis Interactive Heptagonal Radar Profile
      const W = 800, H = 310;
      const cx = 300, cy = 160, R = 114;
      const opsdv2 = suite.rows.find((r) => r.name.includes("DiffusionOPSD v2"));
      const compRow = pinned || suite.rows.find((r) => r.name === "+ DiffusionOPSD");
      const n = 7;

      const pt = (axis, frac) => {
        const ang = -Math.PI / 2 + (axis * 2 * Math.PI) / n;
        return { x: cx + Math.cos(ang) * R * frac, y: cy + Math.sin(ang) * R * frac };
      };

      let web = "";
      [0.25, 0.5, 0.75, 1.0].forEach((lv) => {
        const pts = Array.from({ length: n }, (_, i) => {
          const p = pt(i, lv); return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
        }).join(" ");
        web += `<polygon points="${pts}" fill="none" stroke="${lv === 1 ? "#cbd5e1" : "#eaedf2"}" stroke-width="${lv === 1 ? 1.3 : 1}" />`;
      });
      for (let i = 0; i < n; i++) {
        const ang = -Math.PI / 2 + (i * 2 * Math.PI) / n;
        const p = pt(i, 1);
        const lp = pt(i, 1.13);
        const anchor = Math.cos(ang) > 0.25 ? "start" : Math.cos(ang) < -0.25 ? "end" : "middle";
        const dy = Math.sin(ang) < -0.7 ? -2 : Math.sin(ang) > 0.7 ? 10 : 4;
        web += `<line x1="${cx}" y1="${cy}" x2="${p.x.toFixed(1)}" y2="${p.y.toFixed(1)}" stroke="#eaedf2" />`;
        web += `<text x="${lp.x.toFixed(1)}" y="${(lp.y + dy).toFixed(1)}" text-anchor="${anchor}" font-size="11.5" font-weight="600" fill="#111418">${suite.metrics[i]}</text>`;
      }

      const radarSeries = [
        { label: compRow.name.replace("+ ", ""), row: compRow, stroke: pinned ? "#d97706" : "#94a3b8", fill: pinned ? "rgba(217,119,6,0.12)" : "rgba(148,163,184,0.12)" },
        { label: "DiffusionOPSD v2", row: opsdv2, stroke: "#0d9488", fill: "rgba(13,148,136,0.13)" },
        { label: "FlowPPO (Ours)", row: ours, stroke: "#1d4ed8", fill: "rgba(29,78,216,0.16)" },
      ];

      let polys = "", dots = "";
      radarSeries.forEach((s) => {
        const coords = suite.metrics.map((m, mi) => {
          const baseV = suite.base[mi];
          const span = Math.max(1e-6, ours.vals[mi] - baseV);
          const norm = Math.max(0.08, Math.min(1.0, (s.row.vals[mi] - baseV) / span));
          return { p: pt(mi, norm), norm, val: s.row.vals[mi], m, mi };
        });
        polys += `<polygon points="${coords.map((c) => `${c.p.x.toFixed(1)},${c.p.y.toFixed(1)}`).join(" ")}" fill="${s.fill}" stroke="${s.stroke}" stroke-width="2.2" />`;
        coords.forEach((c) => {
          const fmt = c.mi === 1 || c.mi === 2 ? c.val.toFixed(3) : c.val.toFixed(2);
          dots += `<circle class="mark" cx="${c.p.x.toFixed(1)}" cy="${c.p.y.toFixed(1)}" r="4.3" fill="${s.stroke}" stroke="#ffffff" stroke-width="1.5" data-tip="${c.m} · ${s.label}\nScore: ${fmt} (${Math.round(c.norm * 100)}% of FlowPPO gain)" />`;
        });
      });

      // Right-side summary column inside radar SVG
      const rx = 505;
      let side = `<text x="${rx}" y="44" font-size="12.5" font-weight="700" fill="#111418">FlowPPO Lead over Strongest Baseline</text>`;
      suite.metrics.forEach((m, mi) => {
        const y = 76 + mi * 31;
        const fmtOurs = mi === 1 || mi === 2 ? ours.vals[mi].toFixed(3) : ours.vals[mi].toFixed(2);
        side += `<text x="${rx}" y="${y}" font-size="11.5" fill="#374151">${m}</text>
                 <text x="${rx + 122}" y="${y}" text-anchor="end" font-size="11.5" font-weight="600" fill="#111418" font-family="JetBrains Mono, monospace">${fmtOurs}</text>
                 <rect x="${rx + 136}" y="${y - 12}" width="64" height="17" rx="4" fill="#eff4ff" />
                 <text x="${rx + 168}" y="${y}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1d4ed8" font-family="JetBrains Mono, monospace">${suite.deltas[mi]}</text>`;
      });

      svgBox.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${web}${polys}${dots}${side}</svg>`;
      legBox.innerHTML = radarSeries.map((s) => `<span class="legend-item"><span class="swatch" style="background:${s.stroke}"></span>${s.label}</span>`).join("");
    } else {
      // Wall-Clock Pareto Frontier (PickScore vs GPU-hours)
      const isZ = benchSuite === "zimage_spec";
      const pts = isZ ? D.frontier.zimage : D.frontier.sd35;
      const W = 800, H = 266;
      const pad = { l: 56, r: 28, t: 22, b: 42 };
      const cw2 = W - pad.l - pad.r, ch2 = H - pad.t - pad.b;
      const maxX = isZ ? 430 : 52;
      const minY = isZ ? 21.8 : 23.0, maxY = isZ ? 27.8 : 26.1;
      const sx = (x) => pad.l + (x / maxX) * cw2;
      const sy = (y) => pad.t + ch2 - ((y - minY) / (maxY - minY)) * ch2;

      let grid = "";
      const yTicks = isZ ? [22, 23, 24, 25, 26, 27] : [23.5, 24.0, 24.5, 25.0, 25.5, 26.0];
      yTicks.forEach((t) => {
        grid += `<line x1="${pad.l}" y1="${sy(t)}" x2="${W - pad.r}" y2="${sy(t)}" stroke="#eaedf2" />
                 <text x="${pad.l - 8}" y="${sy(t) + 3.5}" text-anchor="end" font-size="10.5" fill="#6b7280">${t.toFixed(1)}</text>`;
      });
      const xTicks = isZ ? [0, 60, 120, 180, 240, 300, 360, 420] : [0, 10, 20, 30, 40, 50];
      xTicks.forEach((t) => {
        grid += `<line x1="${sx(t)}" y1="${pad.t}" x2="${sx(t)}" y2="${H - pad.b}" stroke="#f1f5f9" />
                 <text x="${sx(t)}" y="${H - 18}" text-anchor="middle" font-size="10.5" fill="#6b7280">${t}h</text>`;
      });

      const o = pts[0];
      const v2 = pts.find((p) => p.name.includes("DiffusionOPSD v2"));
      let guides = `<rect x="${pad.l}" y="${pad.t}" width="${(sx(o.gpuh) - pad.l).toFixed(1)}" height="${(sy(o.score) - pad.t).toFixed(1)}" fill="rgba(29,78,216,0.04)" />
                    <line x1="${sx(o.gpuh)}" y1="${sy(o.score)}" x2="${sx(v2.gpuh)}" y2="${sy(o.score)}" stroke="#1d4ed8" stroke-dasharray="4 3" opacity="0.45" />
                    <line x1="${sx(v2.gpuh)}" y1="${sy(v2.score)}" x2="${sx(v2.gpuh)}" y2="${sy(o.score)}" stroke="#1d4ed8" stroke-dasharray="4 3" opacity="0.45" />`;

      let dots = "";
      pts.forEach((p) => {
        const px = sx(p.gpuh), py = sy(p.score);
        const col = p.ours ? "#1d4ed8" : p.color;
        const r = p.ours ? 8 : 6;
        const dx = p.dx ?? 10, dy = p.dy ?? 4, anchor = p.anchor ?? "start";
        const tip = `${p.name}\nPickScore: ${p.score.toFixed(2)}\nCompute: ${p.gpuh.toFixed(1)} GPU-hours\n${p.note}`;
        dots += `<circle class="mark" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${r}" fill="${col}" stroke="#ffffff" stroke-width="2" data-tip="${tip}" />
                 <text x="${(px + dx).toFixed(1)}" y="${(py + dy).toFixed(1)}" text-anchor="${anchor}" font-size="${p.ours ? 11.5 : 10.5}" font-weight="${p.ours ? 700 : 500}" fill="${col}">${p.name} (${p.gpuh.toFixed(1)}h)</text>`;
      });

      svgBox.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
        ${grid}${guides}${dots}
        <text x="${W / 2}" y="${H - 2}" text-anchor="middle" font-size="11" fill="#6b7280">Training Compute (8× A100 80GB GPU-hours) · Better = Upper Left ↖</text>
        <text x="15" y="${pad.t + ch2 / 2}" transform="rotate(-90 15 ${pad.t + ch2 / 2})" text-anchor="middle" font-size="11" fill="#6b7280">DrawBench PickScore ↑</text>
      </svg>`;
      legBox.innerHTML = `<span class="legend-item"><span class="swatch" style="background:#1d4ed8"></span>FlowPPO sits strictly on the upper-left Pareto frontier (${isZ ? "Z-Image-Turbo 9-step 1024²" : "SD3.5-M 40-step 512²"})</span>`;
    }
    bindTips(svgBox);

    // Interactive Clickable Table 1
    const colTop = suite.metrics.map((_, ci) => {
      const sorted = [...new Set(suite.rows.map((r) => r.vals[ci]))].sort((a, b) => b - a);
      return { first: sorted[0], second: sorted[1] };
    });
    const table = document.getElementById("benchTable");
    table.innerHTML =
      `<thead><tr><th>Method</th><th>Iters</th>${suite.metrics.map((m) => `<th>${m}</th>`).join("")}</tr></thead>` +
      `<tbody>${suite.rows
        .map((r) => {
          const cells = r.vals
            .map((v, ci) => {
              const fmt = ci === 1 || ci === 2 ? v.toFixed(3) : v.toFixed(2);
              const cls = v === colTop[ci].first ? "best" : v === colTop[ci].second ? "second" : "";
              return `<td class="${cls}">${fmt}</td>`;
            })
            .join("");
          const rowCls = r.ours ? "highlight" : r.name === pinnedRowName ? "is-pinned" : "";
          return `<tr class="${rowCls}" data-row-name="${r.name}"><td>${r.name}</td><td>${r.iters}</td>${cells}</tr>`;
        })
        .join("")}</tbody>`;

    table.querySelectorAll("tbody tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        const nm = tr.getAttribute("data-row-name");
        if (nm.includes("FlowPPO")) {
          pinnedRowName = null;
        } else {
          pinnedRowName = pinnedRowName === nm ? null : nm;
        }
        renderBenchmarks();
      });
    });
  }

  document.querySelectorAll("#benchModeSeg button").forEach((b) => {
    b.addEventListener("click", () => {
      benchMode = b.dataset.mode;
      document.querySelectorAll("#benchModeSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderBenchmarks();
    });
  });
  document.querySelectorAll("#benchSuiteSeg button").forEach((b) => {
    b.addEventListener("click", () => {
      benchSuite = b.dataset.suite;
      pinnedRowName = null;
      document.querySelectorAll("#benchSuiteSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderBenchmarks();
    });
  });
  renderBenchmarks();

  // =========================================================================
  // INSTRUMENT 3: Interactive Prefix Drift Time-Scrubber & DiT NFE Breakdown
  // =========================================================================
  let prefixMode = "pick";
  let prefixIdx = 20;
  let prefixTimer = null;

  function renderPrefix() {
    const svgBox = document.getElementById("prefixSvgBox");
    const legBox = document.getElementById("prefixLegend");
    const scrubBar = document.getElementById("prefixScrubBar");
    const W = 800, H = 250;
    const pad = { l: 56, r: 24, t: 20, b: 40 };
    const cw2 = W - pad.l - pad.r, ch2 = H - pad.t - pad.b;

    if (prefixMode === "nfe") {
      scrubBar.hidden = true;
      stopPrefixPlay();
      const rows = D.prefixMonitor.nfe;
      const maxV = 26;
      const sy = (v) => pad.t + ch2 - (v / maxV) * ch2;
      let grid = "";
      [0, 5, 10, 15, 20, 25].forEach((t) => {
        grid += `<line x1="${pad.l}" y1="${sy(t)}" x2="${W - pad.r}" y2="${sy(t)}" stroke="#eaedf2" />
                 <text x="${pad.l - 8}" y="${sy(t) + 3.5}" text-anchor="end" font-size="10.5" fill="#6b7280">${t}</text>`;
      });
      const stepW = cw2 / rows.length;
      const bw = 46;
      let bars = "";
      rows.forEach((r, i) => {
        const x = pad.l + (i + 0.5) * stepW - bw / 2;
        let acc = 0;
        const segs = [
          { v: r.rollout, col: "#bfdbfe", nm: "ODE Rollout" },
          { v: r.cont, col: "#0d9488", nm: "Antithetic Continuation" },
          { v: r.fit, col: "#1d4ed8", nm: "LoRA Fitting" },
        ];
        segs.forEach((s) => {
          if (s.v <= 0) return;
          const y1 = sy(acc + s.v), y0 = sy(acc);
          const tip = `${r.name} · ${s.nm}\n${s.v.toFixed(2)}×10⁵ DiT NFE (Total: ${r.total.toFixed(2)}×10⁵)`;
          bars += `<rect class="mark" x="${x.toFixed(1)}" y="${y1.toFixed(1)}" width="${bw}" height="${Math.max(2, y0 - y1).toFixed(1)}" fill="${s.col}" stroke="#ffffff" stroke-width="0.8" data-tip="${tip}" />`;
          acc += s.v;
        });
        bars += `<text x="${x + bw / 2}" y="${sy(acc) - 7}" text-anchor="middle" font-size="11" font-weight="${r.ours ? 700 : 500}" fill="${r.ours ? "#1d4ed8" : "#374151"}" font-family="JetBrains Mono, monospace">${r.total.toFixed(2)}</text>`;
        bars += `<text x="${x + bw / 2}" y="${H - 16}" text-anchor="middle" font-size="11" font-weight="${r.ours ? 700 : 500}" fill="${r.ours ? "#1d4ed8" : "#374151"}">${r.name}</text>`;
      });
      svgBox.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${grid}${bars}<text x="15" y="${pad.t + ch2 / 2}" transform="rotate(-90 15 ${pad.t + ch2 / 2})" text-anchor="middle" font-size="10.5" fill="#6b7280">Total DiT NFE (×10⁵)</text></svg>`;
      legBox.innerHTML = `<span class="legend-item"><span class="swatch" style="background:#bfdbfe"></span>ODE Rollout</span><span class="legend-item"><span class="swatch" style="background:#0d9488"></span>Antithetic Continuation</span><span class="legend-item"><span class="swatch" style="background:#1d4ed8"></span>LoRA Fitting</span>`;
    } else {
      scrubBar.hidden = false;
      const isPick = prefixMode === "pick";
      const steps = D.prefixMonitor.steps;
      const yF = isPick ? D.prefixMonitor.pickFrozen : D.prefixMonitor.clipFrozen;
      const yO = isPick ? D.prefixMonitor.pickOurs : D.prefixMonitor.clipOurs;
      const minY = isPick ? 20.4 : 0.235, maxY = isPick ? 25.9 : 0.332;
      const sx = (s) => pad.l + (s / 800) * cw2;
      const sy = (y) => pad.t + ch2 - ((y - minY) / (maxY - minY)) * ch2;

      let grid = "";
      const yTicks = isPick ? [21, 22, 23, 24, 25] : [0.24, 0.26, 0.28, 0.30, 0.32];
      yTicks.forEach((t) => {
        grid += `<line x1="${pad.l}" y1="${sy(t)}" x2="${W - pad.r}" y2="${sy(t)}" stroke="#eaedf2" />
                 <text x="${pad.l - 8}" y="${sy(t) + 3.5}" text-anchor="end" font-size="10.5" fill="#6b7280">${isPick ? t.toFixed(0) : t.toFixed(2)}</text>`;
      });
      [0, 200, 400, 600, 800].forEach((s) => {
        grid += `<line x1="${sx(s)}" y1="${pad.t}" x2="${sx(s)}" y2="${H - pad.b}" stroke="#f1f5f9" />
                 <text x="${sx(s)}" y="${H - 16}" text-anchor="middle" font-size="10.5" fill="#6b7280">${s}</text>`;
      });

      const subSteps = steps.slice(0, prefixIdx + 1);
      const pFAll = steps.map((s, i) => `${i === 0 ? "M" : "L"}${sx(s).toFixed(1)},${sy(yF[i]).toFixed(1)}`).join(" ");
      const pOAll = steps.map((s, i) => `${i === 0 ? "M" : "L"}${sx(s).toFixed(1)},${sy(yO[i]).toFixed(1)}`).join(" ");
      const pFSub = subSteps.map((s, i) => `${i === 0 ? "M" : "L"}${sx(s).toFixed(1)},${sy(yF[i]).toFixed(1)}`).join(" ");
      const pOSub = subSteps.map((s, i) => `${i === 0 ? "M" : "L"}${sx(s).toFixed(1)},${sy(yO[i]).toFixed(1)}`).join(" ");
      const areaSub = pOSub + " " + [...subSteps].reverse().map((s, ri) => {
        const i = subSteps.length - 1 - ri;
        return `L${sx(s).toFixed(1)},${sy(yF[i]).toFixed(1)}`;
      }).join(" ") + " Z";

      const curStep = steps[prefixIdx];
      const curX = sx(curStep);
      const fmt = (v) => (isPick ? v.toFixed(2) : v.toFixed(4));
      const gapPct = ((yO[prefixIdx] - yF[prefixIdx]) / Math.max(1e-6, Math.abs(yF[prefixIdx]))) * 100;

      document.getElementById("prefixStepVal").textContent = String(curStep);
      document.getElementById("prefixStepSlider").value = String(prefixIdx);
      document.getElementById("prefixOursVal").innerHTML = `Online Sync: <b>${fmt(yO[prefixIdx])}</b>`;
      document.getElementById("prefixFrozenVal").innerHTML = `Frozen: <b>${fmt(yF[prefixIdx])}</b>`;
      document.getElementById("prefixGapVal").innerHTML = `Gain: <b>${gapPct >= 0 ? "+" : ""}${gapPct.toFixed(1)}%</b>`;

      let pts = "";
      steps.forEach((s, i) => {
        const gPct = ((yO[i] - yF[i]) / Math.max(1e-6, Math.abs(yF[i]))) * 100;
        const tip = `Step ${s}\nFlowPPO Online Sync: ${fmt(yO[i])}\nFrozen prefix: ${fmt(yF[i])}\nRelative gain: ${gPct >= 0 ? "+" : ""}${gPct.toFixed(1)}%`;
        const active = i === prefixIdx;
        pts += `<circle class="mark" data-step-idx="${i}" cx="${sx(s).toFixed(1)}" cy="${sy(yO[i]).toFixed(1)}" r="${active ? 6.2 : 3.6}" fill="#1d4ed8" stroke="#ffffff" stroke-width="${active ? 2 : 1.2}" opacity="${i <= prefixIdx ? 1 : 0.3}" data-tip="${tip}" />`;
        pts += `<circle class="mark" data-step-idx="${i}" cx="${sx(s).toFixed(1)}" cy="${sy(yF[i]).toFixed(1)}" r="${active ? 5.2 : 3.0}" fill="#dc4c24" stroke="#ffffff" stroke-width="${active ? 1.8 : 1.1}" opacity="${i <= prefixIdx ? 1 : 0.3}" data-tip="${tip}" />`;
      });

      svgBox.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
        ${grid}
        <path d="${pFAll}" fill="none" stroke="#dc4c24" stroke-width="1.5" stroke-dasharray="4 4" opacity="0.22" />
        <path d="${pOAll}" fill="none" stroke="#1d4ed8" stroke-width="1.8" opacity="0.22" />
        <path d="${areaSub}" fill="#1d4ed8" fill-opacity="0.09" />
        <path d="${pFSub}" fill="none" stroke="#dc4c24" stroke-width="2" stroke-dasharray="5 4" />
        <path d="${pOSub}" fill="none" stroke="#1d4ed8" stroke-width="2.7" />
        <line x1="${curX.toFixed(1)}" y1="${pad.t}" x2="${curX.toFixed(1)}" y2="${H - pad.b}" stroke="#1d4ed8" stroke-width="1.3" stroke-dasharray="3 3" opacity="0.7" />
        ${pts}
        <text x="${W / 2}" y="${H - 1}" text-anchor="middle" font-size="10.5" fill="#6b7280">Optimizer Commits (click any dot or scrub timeline below)</text>
        <text x="15" y="${pad.t + ch2 / 2}" transform="rotate(-90 15 ${pad.t + ch2 / 2})" text-anchor="middle" font-size="10.5" fill="#6b7280">${isPick ? "Monitored DrawBench PickScore" : "Monitored DrawBench CLIPScore"}</text>
      </svg>`;
      legBox.innerHTML = `<span class="legend-item"><span class="swatch" style="background:#1d4ed8"></span>FlowPPO Online Micro-Groups (4×2)</span><span class="legend-item"><span class="swatch" style="background:#dc4c24"></span>Frozen 8-Step Prefix</span>`;

      svgBox.querySelectorAll("[data-step-idx]").forEach((c) => {
        c.addEventListener("click", () => {
          stopPrefixPlay();
          prefixIdx = parseInt(c.getAttribute("data-step-idx"), 10);
          renderPrefix();
        });
      });
    }
    bindTips(svgBox);
  }

  const prefixPlayBtn = document.getElementById("prefixPlayBtn");
  function stopPrefixPlay() {
    if (prefixTimer) {
      clearInterval(prefixTimer);
      prefixTimer = null;
      prefixPlayBtn.textContent = "▶ Play";
    }
  }
  prefixPlayBtn.addEventListener("click", () => {
    if (prefixTimer) {
      stopPrefixPlay();
      return;
    }
    if (prefixIdx >= 20) prefixIdx = 0;
    prefixPlayBtn.textContent = "⏸ Pause";
    renderPrefix();
    prefixTimer = setInterval(() => {
      prefixIdx += 1;
      if (prefixIdx >= 20) {
        prefixIdx = 20;
        renderPrefix();
        stopPrefixPlay();
      } else {
        renderPrefix();
      }
    }, 150);
  });

  document.getElementById("prefixStepSlider").addEventListener("input", (e) => {
    stopPrefixPlay();
    prefixIdx = parseInt(e.target.value, 10);
    renderPrefix();
  });

  document.querySelectorAll("#prefixModeSeg button").forEach((b) => {
    b.addEventListener("click", () => {
      prefixMode = b.dataset.mode;
      document.querySelectorAll("#prefixModeSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderPrefix();
    });
  });
  renderPrefix();

  // =========================================================================
  // INSTRUMENT 4: Clickable Ablations, Live Crosshair Prop. 1 & 7x KL Scaling
  // =========================================================================
  let selectedAblIdx = D.mechanismAblations.length - 1;

  function renderStaircase() {
    const rows = D.mechanismAblations;
    const W = 800, rowH = 29, topY = 32;
    const H = topY + rows.length * rowH + 26;
    const cols = ["Cont.", "Grad u", "±Pair", "Tweedie", "Dual"];
    const colXs = [196, 240, 284, 332, 378];
    const barX0 = 414, barW = 318;
    const xMin = 17.8, xMax = 26.3;
    const sx = (v) => barX0 + ((v - xMin) / (xMax - xMin)) * barW;

    let hdr = cols.map((c, i) => `<text x="${colXs[i]}" y="19" text-anchor="middle" font-size="10" font-weight="700" fill="#6b7280" font-family="JetBrains Mono, monospace">${c}</text>`).join("");
    let body = "";
    rows.forEach((r, idx) => {
      const y = topY + idx * rowH;
      const cy = y + rowH / 2;
      const isSel = idx === selectedAblIdx;
      const bg = isSel ? "#eff4ff" : idx % 2 === 1 ? "#f8f9fb" : "#ffffff";
      body += `<g class="mark" data-abl-idx="${idx}" data-tip="${r.name}\nEMA PickScore: ${r.val.toFixed(2)}${r.ci ? " ± " + r.ci.toFixed(2) : ""}\n${r.note}">
        <rect x="4" y="${y}" width="${W - 8}" height="${rowH}" rx="5" fill="${bg}" stroke="${isSel ? "#93c5fd" : "none"}" />
        <text x="14" y="${cy + 4}" font-size="11.5" font-weight="${r.ours || isSel ? 700 : 500}" fill="${r.ours ? "#1d4ed8" : idx <= 1 ? "#dc4c24" : "#111418"}">${r.name}</text>`;
      r.checks.forEach((f, ci) => {
        const ch = f === 1 ? "✓" : f === 2 ? "○" : "·";
        const col = f === 1 ? (r.ours ? "#1d4ed8" : idx <= 1 ? "#dc4c24" : "#0d9488") : f === 2 ? "#d97706" : "#cbd5e1";
        body += `<text x="${colXs[ci]}" y="${cy + 4.5}" text-anchor="middle" font-size="${f === 0 ? 15 : 12.5}" font-weight="700" fill="${col}">${ch}</text>`;
      });
      const bw = Math.max(4, sx(r.val) - barX0);
      const fill = r.ours ? "#1d4ed8" : idx <= 1 ? "#dc4c24" : idx <= 3 ? "#94a3b8" : "#60a5fa";
      body += `<rect x="${barX0}" y="${cy - 8}" width="${bw.toFixed(1)}" height="16" rx="3" fill="${fill}" opacity="${r.ours || isSel ? 1 : 0.82}" />
        <text x="${(barX0 + bw + 8).toFixed(1)}" y="${cy + 4}" font-size="11" font-weight="${r.ours || isSel ? 700 : 500}" fill="${r.ours ? "#1d4ed8" : "#374151"}" font-family="JetBrains Mono, monospace">${r.val.toFixed(2)}</text>
      </g>`;
    });

    const box = document.getElementById("staircaseSvgBox");
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      ${hdr}${body}
      <line x1="${sx(25.64).toFixed(1)}" y1="${topY}" x2="${sx(25.64).toFixed(1)}" y2="${topY + rows.length * rowH}" stroke="#1d4ed8" stroke-dasharray="3 3" opacity="0.5" />
      <text x="${barX0 + barW / 2}" y="${H - 5}" text-anchor="middle" font-size="10.5" fill="#6b7280">EMA DrawBench PickScore (SD3.5-M, 100 iterations · ✓ active, ○ modified, · removed)</text>
    </svg>`;
    bindTips(box);

    const sel = rows[selectedAblIdx];
    const diffPct = ((sel.val - 25.64) / 25.64) * 100;
    document.getElementById("staircaseDiag").innerHTML = `
      <span><strong>${sel.name}:</strong> ${sel.note}</span>
      <span class="metric-pill ${sel.ours ? "cobalt" : diffPct < -7 ? "warn" : ""}">${sel.ours ? "Best · 25.64" : `${sel.val.toFixed(2)} (${diffPct.toFixed(1)}% vs. FlowPPO)`}</span>`;

    box.querySelectorAll("[data-abl-idx]").forEach((g) => {
      g.addEventListener("click", () => {
        selectedAblIdx = parseInt(g.getAttribute("data-abl-idx"), 10);
        renderStaircase();
      });
    });
  }

  // Proposition 1 with live hover crosshair probe!
  let prop1ProbeZ = null;
  function renderProp1() {
    const p = parseFloat(document.getElementById("slProbe").value);
    const eps = parseFloat(document.getElementById("slEps").value);
    const dDual = parseFloat(document.getElementById("slDual").value);
    document.getElementById("valProbe").textContent = p.toFixed(2);
    document.getElementById("valEps").textContent = eps.toFixed(2);
    document.getElementById("valDual").textContent = dDual.toFixed(1);

    const evalCurves = (z) => {
      const qp = Math.exp(Math.min(p * z - 0.5 * z * z, 12));
      const qm = Math.exp(Math.min(-p * z - 0.5 * z * z, 12));
      const dPos = qp < 1 + eps ? qp * (p - z) : 0;
      const dNeg = qm > 1 - eps && qm < dDual ? -qm * (-p - z) : 0;
      return {
        gf: 0.5 * (dPos + dNeg),
        gu: 0.5 * (qp * (p - z) - qm * (-p - z)),
        gm: p - z,
      };
    };

    const W = 800, H = 258;
    const pad = { l: 52, r: 22, t: 18, b: 44 };
    const xMin = -2.8, xMax = 2.8, yMax = Math.max(3.6, p * 2.4), yMin = -yMax * 0.55;
    const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
    const sy = (y) => pad.t + ((yMax - Math.max(yMin, Math.min(yMax, y))) / (yMax - yMin)) * (H - pad.t - pad.b);

    let pFlow = "", pUnc = "", pMse = "";
    for (let i = 0; i <= 260; i++) {
      const z = xMin + (i / 260) * (xMax - xMin);
      const { gf, gu, gm } = evalCurves(z);
      const cmd = i === 0 ? "M" : "L";
      pFlow += `${cmd}${sx(z).toFixed(1)},${sy(gf).toFixed(1)} `;
      pUnc += `${cmd}${sx(z).toFixed(1)},${sy(gu).toFixed(1)} `;
      pMse += `${cmd}${sx(z).toFixed(1)},${sy(gm).toFixed(1)} `;
    }

    const sat = p * p > 2 * Math.log(1 + eps);
    const dual = p * p > 2 * Math.log(dDual);
    let rects = "";
    if (sat) {
      const z0 = Math.max(p - Math.sqrt(p * p - 2 * Math.log(1 + eps)), Math.sqrt(p * p + 2 * Math.abs(Math.log(1 - eps))) - p);
      const z1 = Math.min(xMax, p + Math.sqrt(p * p - 2 * Math.log(1 + eps)));
      if (z0 < z1) {
        rects += `<rect x="${sx(z0).toFixed(1)}" y="${pad.t}" width="${(sx(z1) - sx(z0)).toFixed(1)}" height="${H - pad.t - pad.b}" fill="#1d4ed8" fill-opacity="0.08" />
                  <text x="${((sx(z0) + sx(z1)) / 2).toFixed(1)}" y="${pad.t + 14}" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" fill="#1d4ed8">Clipped = 0</text>`;
      }
    }
    if (dual) {
      const d0 = Math.max(xMin, -(p + Math.sqrt(p * p - 2 * Math.log(dDual))));
      const d1 = -(p - Math.sqrt(p * p - 2 * Math.log(dDual)));
      if (d0 < d1) {
        rects += `<rect x="${sx(d0).toFixed(1)}" y="${pad.t}" width="${(sx(d1) - sx(d0)).toFixed(1)}" height="${H - pad.t - pad.b}" fill="#d97706" fill-opacity="0.10" />
                  <text x="${((sx(d0) + sx(d1)) / 2).toFixed(1)}" y="${pad.t + 14}" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" fill="#d97706">Dual-Floor</text>`;
      }
    }

    const grid = [-2, -1, 0, 1, 2].map((t) =>
      `<line x1="${sx(t)}" y1="${pad.t}" x2="${sx(t)}" y2="${H - pad.b}" stroke="${t === 0 ? "#cbd5e1" : "#f1f5f9"}" />
       <text x="${sx(t)}" y="${H - 27}" text-anchor="middle" font-size="10.5" fill="#6b7280">${t}</text>`
    ).join("");

    let probeSvg = "";
    const roEl = document.getElementById("roProbeCursor");
    if (prop1ProbeZ !== null) {
      const z = prop1ProbeZ;
      const { gf, gu, gm } = evalCurves(z);
      const px = sx(z);
      probeSvg = `
        <line x1="${px.toFixed(1)}" y1="${pad.t}" x2="${px.toFixed(1)}" y2="${H - pad.b}" stroke="#111418" stroke-width="1" stroke-dasharray="3 3" opacity="0.6" />
        <circle cx="${px.toFixed(1)}" cy="${sy(gu).toFixed(1)}" r="4" fill="#dc4c24" stroke="#fff" stroke-width="1.4" />
        <circle cx="${px.toFixed(1)}" cy="${sy(gm).toFixed(1)}" r="4" fill="#0d9488" stroke="#fff" stroke-width="1.4" />
        <circle cx="${px.toFixed(1)}" cy="${sy(gf).toFixed(1)}" r="5" fill="#1d4ed8" stroke="#fff" stroke-width="1.6" />`;
      roEl.innerHTML = `δ/s<sub>k</sub>=${z >= 0 ? "+" : ""}${z.toFixed(2)} · <b>FlowPPO ${gf.toFixed(2)}</b> | MSE ${gm.toFixed(2)}`;
    } else {
      roEl.innerHTML = `Hover curve to probe δ/s<sub>k</sub>`;
    }

    const box = document.getElementById("prop1SvgBox");
    box.innerHTML = `<svg id="prop1Svg" viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;cursor:crosshair;">
      ${rects}${grid}
      <line x1="${pad.l}" y1="${sy(0)}" x2="${W - pad.r}" y2="${sy(0)}" stroke="#cbd5e1" stroke-width="1.3" />
      <path d="${pUnc}" fill="none" stroke="#dc4c24" stroke-width="1.8" stroke-dasharray="5 4" opacity="0.72" />
      <path d="${pMse}" fill="none" stroke="#0d9488" stroke-width="2" />
      <path d="${pFlow}" fill="none" stroke="#1d4ed8" stroke-width="3" />
      <circle cx="${sx(0)}" cy="${sy(p)}" r="4.5" fill="#1d4ed8" stroke="#ffffff" stroke-width="1.6" />
      <text x="${sx(0) + 9}" y="${sy(p) - 7}" font-size="10.5" font-weight="700" fill="#1d4ed8" font-family="JetBrains Mono, monospace">δ=0: exact ascent, ∇²L = 0</text>
      ${probeSvg}
      <text x="${W / 2}" y="${H - 7}" text-anchor="middle" font-size="10.5" fill="#6b7280">Normalized Coordinate Shift δ / s<tspan baseline-shift="sub" font-size="8">k</tspan> (Blue: FlowPPO · Teal: Winner-MSE · Dashed Red: Unclipped)</text>
    </svg>`;

    const svgEl = document.getElementById("prop1Svg");
    svgEl.addEventListener("mousemove", (e) => {
      const r = svgEl.getBoundingClientRect();
      const vx = ((e.clientX - r.left) / r.width) * W;
      const frac = Math.max(0, Math.min(1, (vx - pad.l) / (W - pad.l - pad.r)));
      prop1ProbeZ = xMin + frac * (xMax - xMin);
      renderProp1();
    });
    svgEl.addEventListener("mouseleave", () => {
      prop1ProbeZ = null;
      renderProp1();
    });
  }

  document.querySelectorAll(".prop-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("slProbe").value = btn.dataset.p;
      document.getElementById("slEps").value = btn.dataset.e;
      document.getElementById("slDual").value = btn.dataset.d;
      renderProp1();
    });
  });

  function renderKl7x() {
    const W = 800, H = 250;
    const { stability, matchedKL } = D.klScaling;
    let svg = `<text x="195" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="#111418">(a) Clipping Stability (Completed Iters &amp; Spike %)</text>
               <text x="600" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="#111418">(b) 7× Matched-KL Held-out HPSv3 Preservation</text>`;

    const aX0 = 46, aW = 310, aY0 = 32, aH = 172;
    const syA = (v) => aY0 + aH - (v / 115) * aH;
    [0, 50, 100].forEach((t) => {
      svg += `<line x1="${aX0}" y1="${syA(t)}" x2="${aX0 + aW}" y2="${syA(t)}" stroke="#eaedf2" />
              <text x="${aX0 - 7}" y="${syA(t) + 3.5}" text-anchor="end" font-size="10" fill="#6b7280">${t}</text>`;
    });
    stability.forEach((s, i) => {
      const cx = aX0 + (i + 0.5) * (aW / 4);
      const bw = 42;
      const y = syA(s.iters);
      const col = s.ours ? "#1d4ed8" : i === 1 ? "#94a3b8" : i === 2 ? "#d97706" : "#dc4c24";
      const tip = `${s.name}\nCompleted: ${s.iters}/100 iterations\nGradient-spike rate: ${s.spike}\n${s.note}`;
      svg += `<rect class="mark" x="${(cx - bw / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${(syA(0) - y).toFixed(1)}" rx="3" fill="${col}" data-tip="${tip}" />
              <text x="${cx}" y="${y - 6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${col}" font-family="JetBrains Mono, monospace">${s.iters} (${s.spike})</text>
              <text x="${cx}" y="${aY0 + aH + 18}" text-anchor="middle" font-size="10.5" font-weight="${s.ours ? 700 : 500}" fill="${s.ours ? "#1d4ed8" : "#374151"}">${s.name.split(" ")[0]} ${s.name.split(" ")[1] || ""}</text>`;
    });

    const bX0 = 442, bW = 330, bY0 = 32, bH = 172;
    const syB = (v) => bY0 + bH - ((v - 5.5) / 8.0) * bH;
    [6, 8, 10, 12].forEach((t) => {
      svg += `<line x1="${bX0}" y1="${syB(t)}" x2="${bX0 + bW}" y2="${syB(t)}" stroke="#eaedf2" />
              <text x="${bX0 - 7}" y="${syB(t) + 3.5}" text-anchor="end" font-size="10" fill="#6b7280">${t}</text>`;
    });
    matchedKL.forEach((m, i) => {
      const cx = bX0 + (i + 0.5) * (bW / 4);
      const bw = 24;
      const y1 = syB(m.hpsLo), y2 = syB(m.hpsHi);
      const delta = m.hpsHi - m.hpsLo;
      const colHi = m.ours ? "#1d4ed8" : delta > 0 ? "#0d9488" : "#dc4c24";
      const tip = `${m.name}\nSmall KL (1.5e-3): HPSv3 = ${m.hpsLo.toFixed(2)}, Pick = ${m.pickLo.toFixed(2)}\n7× KL (1.1e-2): HPSv3 = ${m.hpsHi.toFixed(2)}, Pick = ${m.pickHi.toFixed(2)}\nChange: ${delta >= 0 ? "+" : ""}${delta.toFixed(2)}`;
      svg += `<rect class="mark" x="${(cx - bw - 2).toFixed(1)}" y="${y1.toFixed(1)}" width="${bw}" height="${(syB(5.5) - y1).toFixed(1)}" rx="3" fill="#dbeafe" stroke="#94a3b8" stroke-width="0.8" data-tip="${tip}" />
              <rect class="mark" x="${(cx + 2).toFixed(1)}" y="${y2.toFixed(1)}" width="${bw}" height="${(syB(5.5) - y2).toFixed(1)}" rx="3" fill="${colHi}" data-tip="${tip}" />
              <text x="${cx}" y="${Math.min(y1, y2) - 6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${colHi}" font-family="JetBrains Mono, monospace">${delta >= 0 ? "+" : ""}${delta.toFixed(2)}</text>
              <text x="${cx}" y="${bY0 + bH + 18}" text-anchor="middle" font-size="10.5" font-weight="${m.ours ? 700 : 500}" fill="${m.ours ? "#1d4ed8" : "#374151"}">${m.name}</text>`;
    });
    svg += `<text x="${bX0 + bW / 2}" y="${H - 6}" text-anchor="middle" font-size="10" fill="#6b7280">Pale = Small KL (1.5×10⁻³) · Solid = 7× KL (1.1×10⁻²)</text>`;

    const box = document.getElementById("kl7xSvgBox");
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${svg}</svg>`;
    bindTips(box);
  }

  ["slProbe", "slEps", "slDual"].forEach((id) => document.getElementById(id).addEventListener("input", renderProp1));
  document.querySelectorAll("#mechTabSeg button").forEach((b) => {
    b.addEventListener("click", () => {
      const tab = b.dataset.tab;
      document.querySelectorAll("#mechTabSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      document.getElementById("mechStaircasePane").hidden = tab !== "staircase";
      document.getElementById("mechProp1Pane").hidden = tab !== "prop1";
      document.getElementById("mechKlPane").hidden = tab !== "kl7x";
      if (tab === "prop1") renderProp1();
      if (tab === "kl7x") renderKl7x();
    });
  });
  renderStaircase();

  // =========================================================================
  // INSTRUMENT 5: Human Preference & Zero-Shot Compositional/OCR
  // =========================================================================
  let transferTab = "human";

  function renderTransfer() {
    const svgBox = document.getElementById("transferSvgBox");
    const legBox = document.getElementById("transferLegend");
    const W = 800;

    if (transferTab === "human") {
      const groups = D.transferHuman.human;
      const barH = 18, innerGap = 4, grpGap = 16;
      const x0 = 264, barW = 496;
      let y = 16, svg = "";

      groups.forEach((g) => {
        const gTop = y;
        const axes = [
          { k: "Adherence", v: g.adh },
          { k: "Quality", v: g.qual },
          { k: "Overall", v: g.ovr, bold: true },
        ];
        axes.forEach((ax) => {
          const [w, t, l] = ax.v;
          const wPx = (w / 100) * barW, tPx = (t / 100) * barW, lPx = (l / 100) * barW;
          const tip = `${g.pair} · ${ax.k}\nFlowPPO Win: ${w.toFixed(1)}%\nTie: ${t.toFixed(1)}%\nBaseline Win: ${l.toFixed(1)}% (Ratio ${(w / l).toFixed(2)}×)`;
          svg += `<text x="${x0 - 10}" y="${y + 13}" text-anchor="end" font-size="11" font-weight="${ax.bold ? 700 : 400}" fill="${ax.bold ? "#111418" : "#6b7280"}">${ax.k}</text>
                  <rect class="mark" x="${x0}" y="${y}" width="${wPx.toFixed(1)}" height="${barH}" fill="#1d4ed8" rx="2" data-tip="${tip}" />
                  <rect class="mark" x="${(x0 + wPx).toFixed(1)}" y="${y}" width="${tPx.toFixed(1)}" height="${barH}" fill="#e5e7eb" data-tip="${tip}" />
                  <rect class="mark" x="${(x0 + wPx + tPx).toFixed(1)}" y="${y}" width="${lPx.toFixed(1)}" height="${barH}" fill="#dc4c24" rx="2" data-tip="${tip}" />
                  <text x="${(x0 + wPx / 2).toFixed(1)}" y="${y + 13}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff" font-family="JetBrains Mono, monospace">${w.toFixed(1)}%</text>
                  <text x="${(x0 + wPx + tPx + lPx / 2).toFixed(1)}" y="${y + 13}" text-anchor="middle" font-size="10" font-weight="600" fill="#ffffff" font-family="JetBrains Mono, monospace">${l.toFixed(1)}%</text>`;
          y += barH + innerGap;
        });
        const gMid = (gTop + y - innerGap) / 2;
        svg += `<text x="194" y="${gMid + 4}" text-anchor="end" font-size="11.5" font-weight="700" fill="#111418">${g.pair}</text>`;
        y += grpGap;
      });
      const H = y + 12;
      svg += `<line x1="${x0 + barW / 2}" y1="8" x2="${x0 + barW / 2}" y2="${H - 18}" stroke="#111418" stroke-dasharray="3 3" opacity="0.4" />`;
      svgBox.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${svg}</svg>`;
      legBox.innerHTML = `<span class="legend-item"><span class="swatch" style="background:#1d4ed8"></span>FlowPPO Win</span><span class="legend-item"><span class="swatch" style="background:#e5e7eb"></span>Tie</span><span class="legend-item"><span class="swatch" style="background:#dc4c24"></span>Baseline Win</span><span class="legend-item" style="margin-left:auto;">200 DrawBench prompts · 3 raters/pair · Fleiss' κ ∈ [0.66, 0.71]</span>`;
    } else {
      const comp = transferTab === "sd35_comp" ? D.transferHuman.compositional.sd35 : D.transferHuman.compositional.zimage;
      const H = 250, pad = { l: 50, r: 24, t: 26, b: 38 };
      const cw2 = W - pad.l - pad.r, ch2 = H - pad.t - pad.b;
      const minY = 45, maxY = 104;
      const sy = (v) => pad.t + ch2 - ((v - minY) / (maxY - minY)) * ch2;
      let grid = "";
      [50, 60, 70, 80, 90, 100].forEach((t) => {
        grid += `<line x1="${pad.l}" y1="${sy(t)}" x2="${W - pad.r}" y2="${sy(t)}" stroke="#eaedf2" />
                 <text x="${pad.l - 8}" y="${sy(t) + 3.5}" text-anchor="end" font-size="10.5" fill="#6b7280">${t}%</text>`;
      });
      const grpW = cw2 / comp.labels.length, bw = comp.labels.length <= 2 ? 44 : 34;
      let bars = "";
      comp.labels.forEach((lbl, i) => {
        const cx = pad.l + (i + 0.5) * grpW;
        const vals = [
          { nm: "Base Backbone", v: comp.base[i], col: "#cbd5e1" },
          { nm: "DiffusionOPSD v2", v: comp.opsdv2[i], col: "#0d9488" },
          { nm: "FlowPPO (Ours)", v: comp.ours[i], col: "#1d4ed8" },
        ];
        vals.forEach((item, vi) => {
          const x = cx + (vi - 1) * (bw + 6) - bw / 2;
          const y = sy(item.v);
          const tip = `${lbl} · ${item.nm}\nAccuracy: ${item.v.toFixed(1)}%`;
          bars += `<rect class="mark" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${(sy(minY) - y).toFixed(1)}" rx="3" fill="${item.col}" data-tip="${tip}" />
                   <text x="${(x + bw / 2).toFixed(1)}" y="${y - 6}" text-anchor="middle" font-size="10.5" font-weight="${vi === 2 ? 700 : 500}" fill="${vi === 2 ? "#1d4ed8" : "#6b7280"}" font-family="JetBrains Mono, monospace">${item.v.toFixed(1)}%</text>`;
        });
        bars += `<text x="${cx}" y="${H - 14}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#111418">${lbl} (${comp.deltas[i]} pp)</text>`;
      });
      svgBox.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${grid}${bars}</svg>`;
      legBox.innerHTML = `<span class="legend-item"><span class="swatch" style="background:#cbd5e1"></span>Base Backbone</span><span class="legend-item"><span class="swatch" style="background:#0d9488"></span>DiffusionOPSD v2</span><span class="legend-item"><span class="swatch" style="background:#1d4ed8"></span>FlowPPO (Ours)</span>`;
    }
    bindTips(svgBox);
  }

  document.querySelectorAll("#transferTabSeg button").forEach((b) => {
    b.addEventListener("click", () => {
      transferTab = b.dataset.tab;
      document.querySelectorAll("#transferTabSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderTransfer();
    });
  });
  renderTransfer();

  // =========================================================================
  // INSTRUMENT 6: Qualitative Studio + 2.2x Dual-Split Magnifier Loupe
  // =========================================================================
  let qualIdx = 0;
  let qualBaseKey = D.qualCases[0].baselines[0].key;
  let qualView = "curtain";
  let sliderPct = 50;
  let loupeEnabled = false;

  const stripPills = document.getElementById("qualPromptStrip");
  const compareStage = document.getElementById("compareStage");
  const afterWrap = document.getElementById("afterWrap");
  const compareDivider = document.getElementById("compareDivider");
  const loupeEl = document.getElementById("loupe");
  const loupeBefore = document.getElementById("loupeBefore");
  const loupeAfter = document.getElementById("loupeAfter");
  const loupeDivider = document.getElementById("loupeDivider");
  const loupeBtn = document.getElementById("loupeToggleBtn");

  function setSlider(pct) {
    sliderPct = Math.max(2, Math.min(98, pct));
    afterWrap.style.clipPath = `inset(0 0 0 ${sliderPct}%)`;
    compareDivider.style.left = `${sliderPct}%`;
  }

  function updateLoupe(ev) {
    if (!loupeEnabled) return;
    const r = compareStage.getBoundingClientRect();
    const x = ev.clientX - r.left;
    const y = ev.clientY - r.top;
    if (x < 0 || y < 0 || x > r.width || y > r.height) {
      loupeEl.hidden = true;
      return;
    }
    const zoom = 2.2;
    const lw = 146, lh = 146;
    const bgW = r.width * zoom, bgH = r.height * zoom;
    const bgX = lw / 2 - x * zoom;
    const bgY = lh / 2 - y * zoom;

    loupeEl.hidden = false;
    loupeEl.style.left = `${x}px`;
    loupeEl.style.top = `${y}px`;
    [loupeBefore, loupeAfter].forEach((layer) => {
      layer.style.backgroundSize = `${bgW}px ${bgH}px`;
      layer.style.backgroundPosition = `${bgX}px ${bgY}px`;
    });

    // Align the split curtain inside the magnified loupe!
    const divStageX = (sliderPct / 100) * r.width;
    const divInLoupe = lw / 2 + (divStageX - x) * zoom;
    const clamped = Math.max(0, Math.min(lw, divInLoupe));
    loupeAfter.style.clipPath = `inset(0 0 0 ${clamped}px)`;
    loupeDivider.style.left = `${clamped}px`;
    loupeDivider.style.display = divInLoupe >= 0 && divInLoupe <= lw ? "block" : "none";
  }

  function renderQual() {
    const item = D.qualCases[qualIdx];
    if (!item.baselines.some((b) => b.key === qualBaseKey)) qualBaseKey = item.baselines[0].key;
    const base = item.baselines.find((b) => b.key === qualBaseKey);

    stripPills.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", String(i === qualIdx)));
    document.getElementById("qualCurtainPane").hidden = qualView !== "curtain";
    document.getElementById("qualStripPane").hidden = qualView !== "strip";

    document.getElementById("imgBefore").src = base.img;
    document.getElementById("imgAfter").src = item.ours;
    loupeBefore.style.backgroundImage = `url('${base.img}')`;
    loupeAfter.style.backgroundImage = `url('${item.ours}')`;

    document.getElementById("badgeBefore").textContent = base.label;
    document.getElementById("qiBackbone").textContent = item.backbone;
    document.getElementById("qiPrompt").textContent = `“${item.prompt}”`;
    document.getElementById("qiDiff").textContent = item.diff;

    const baseSeg = document.getElementById("qualBaseSeg");
    baseSeg.innerHTML = item.baselines
      .map((b) => `<button type="button" data-key="${b.key}" aria-pressed="${b.key === qualBaseKey}">${b.label}</button>`)
      .join("");
    baseSeg.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        qualBaseKey = btn.dataset.key;
        renderQual();
      });
    });

    const grid = document.getElementById("qualStripGrid");
    const tiles = [...item.baselines.slice().reverse(), { key: "ours", label: "FlowPPO (Ours)", img: item.ours, ours: true }];
    grid.style.gridTemplateColumns = `repeat(${tiles.length}, minmax(0, 1fr))`;
    grid.innerHTML = tiles
      .map(
        (t) => `<div class="strip-tile ${t.ours ? "is-ours" : ""}">
          <img src="${t.img}" alt="${t.label}" class="zoomable" data-caption="${t.label} — “${item.prompt}”" />
          <div class="st-lbl">${t.label}</div>
        </div>`
      )
      .join("");
    document.getElementById("qualStripCaption").innerHTML = `<strong>${item.title} (${item.backbone}):</strong> “${item.prompt}” — ${item.diff}`;
  }

  D.qualCases.forEach((c, i) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "qual-pill";
    btn.textContent = c.title;
    btn.addEventListener("click", () => {
      qualIdx = i;
      setSlider(50);
      renderQual();
    });
    stripPills.appendChild(btn);
  });

  document.querySelectorAll("#qualViewSeg button").forEach((b) => {
    b.addEventListener("click", () => {
      qualView = b.dataset.mode;
      document.querySelectorAll("#qualViewSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderQual();
    });
  });

  loupeBtn.addEventListener("click", () => {
    loupeEnabled = !loupeEnabled;
    loupeBtn.setAttribute("aria-pressed", String(loupeEnabled));
    loupeBtn.classList.toggle("secondary", !loupeEnabled);
    loupeBtn.textContent = loupeEnabled ? "🔍 2.2× Loupe: On" : "🔍 2.2× Loupe: Off";
    if (!loupeEnabled) loupeEl.hidden = true;
  });

  document.getElementById("prevCaseBtn").addEventListener("click", () => {
    qualIdx = (qualIdx - 1 + D.qualCases.length) % D.qualCases.length;
    setSlider(50);
    renderQual();
  });
  document.getElementById("nextCaseBtn").addEventListener("click", () => {
    qualIdx = (qualIdx + 1) % D.qualCases.length;
    setSlider(50);
    renderQual();
  });

  let drag = false;
  const ptrPct = (e) => {
    const r = compareStage.getBoundingClientRect();
    return ((e.clientX - r.left) / r.width) * 100;
  };
  compareStage.addEventListener("pointerdown", (e) => {
    drag = true;
    compareStage.setPointerCapture(e.pointerId);
    setSlider(ptrPct(e));
    updateLoupe(e);
  });
  compareStage.addEventListener("pointermove", (e) => {
    if (drag) setSlider(ptrPct(e));
    updateLoupe(e);
  });
  compareStage.addEventListener("pointerup", () => { drag = false; });
  compareStage.addEventListener("mouseleave", () => { loupeEl.hidden = true; });
  compareStage.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") setSlider(sliderPct - 4);
    if (e.key === "ArrowRight") setSlider(sliderPct + 4);
  });
  renderQual();

  // =========================================================================
  // Copy BibTeX Toast & Lightbox
  // =========================================================================
  function wireCopy(btnId, getText, toastMsg) {
    const btn = document.getElementById(btnId);
    if (!btn) return;
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(getText());
        showToast(toastMsg);
      } catch {
        showToast("Clipboard unavailable on file://");
      }
    });
  }
  wireCopy("copyBibBtn", () => document.getElementById("bibCode").textContent, "Copied BibTeX ✓");

  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCap = document.getElementById("lightboxCap");
  document.addEventListener("click", (e) => {
    const im = e.target.closest("img.zoomable");
    if (!im) return;
    lightboxImg.src = im.src;
    lightboxCap.textContent = im.dataset.caption || im.alt || "";
    lightbox.classList.add("open");
  });
  const closeLb = () => lightbox.classList.remove("open");
  document.getElementById("lightboxClose").addEventListener("click", closeLb);
  lightbox.addEventListener("click", (e) => { if (e.target === lightbox) closeLb(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLb(); });
})();
