import base64
import json
import os

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e8d582e1-8bdf-4139-a338-ab0e67559a7e"
SCRATCH_DIR = os.path.join(ART_DIR, "scratch")

with open(os.path.join(SCRATCH_DIR, "scenes_meta.json"), "r", encoding="utf-8") as f:
    scenes_meta = json.load(f)

for sc in scenes_meta:
    with open(sc["mp3_path"], "rb") as af:
        b64 = base64.b64encode(af.read()).decode("ascii")
        sc["audio_uri"] = f"data:audio/mpeg;base64,{b64}"

scenes_json_str = json.dumps(scenes_meta, ensure_ascii=False)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="bn">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>পেপার ০১: EC-PINN-UQ ৩ডি মোশন গ্রাফিক্স ও অডিও স্টোরি প্লেয়ার</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 0;
      font-family: "Noto Sans Bengali", "Lohit Bengali", system-ui, -apple-system, sans-serif;
    }
    .pulse-ring {
      animation: pulseRing 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
    }
    @keyframes pulseRing {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.65; transform: scale(1.04); }
    }
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-3 sm:p-5">

  <div class="max-w-6xl mx-auto space-y-4">
    <!-- Top Header Card -->
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 shadow-sm flex flex-wrap items-center justify-between gap-3">
      <div class="space-y-1 min-w-0">
        <div class="flex items-center gap-2 flex-wrap">
          <span class="px-2.5 py-0.5 text-xs font-semibold rounded-full bg-[var(--primary)] text-[var(--primary-foreground)]">
            PAPER 01 • 3D MOTION EXPLAINER
          </span>
          <span class="text-xs font-mono text-[var(--muted-foreground)]">
            EC-PINN-UQ vs. Wang et al. (Nature Comm. 2024)
          </span>
        </div>
        <h1 class="text-base sm:text-xl font-bold tracking-tight truncate">
          ছোটদের গল্পে রিসার্চ পেপার ০১: ব্যাটারির স্বাস্থ্য (SOH), হাঁটু-ভাঙা পতন (Knee-Point) ও আমাদের ৩টি উদ্ভাবন
        </h1>
      </div>

      <!-- Gemini API Key Optional Voice Modal Trigger & Quick Status -->
      <div class="flex items-center gap-2">
        <button id="btnGeminiConfig" class="px-3 py-1.5 text-xs font-medium rounded-lg border border-[var(--border)] bg-[var(--content)] hover:opacity-90 flex items-center gap-1.5">
          <svg class="w-4 h-4 text-[var(--primary)]" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M12 2L15.09 8.26L22 9.27L17 14.14L18.18 21.02L12 17.77L5.82 21.02L7 14.14L2 9.27L8.91 8.26L12 2Z"/>
          </svg>
          <span>অডিও ইঞ্জিন: বাংলা নিউরাল ভয়েস (সক্রিয়)</span>
        </button>
      </div>
    </div>

    <!-- Optional Gemini Live TTS Drawer -->
    <div id="geminiDrawer" class="hidden bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 text-xs space-y-2">
      <div class="flex items-center justify-between">
        <span class="font-semibold">Gemini 2.5 Flash Live Audio / Neural Bengali TTS সেটিংস</span>
        <button id="closeGeminiDrawer" class="text-[var(--muted-foreground)] hover:text-[var(--foreground)]">✕ বন্ধ করুন</button>
      </div>
      <p class="text-[var(--muted-foreground)]">
        এই ভিডিওটিতে ইতিমধ্যে ৭টি দৃশ্যের জন্য সম্পূর্ণ প্রাকৃতিক বাংলা নিউরাল ভয়েসওভার (২৯৪ সেকেন্ড) অফলাইনে যুক্ত করা আছে—আপনি সরাসরি প্লে বাটনে ক্লিক করলেই বাংলা অডিও শুনতে পাবেন! আপনি চাইলে এখানে আপনার নিজস্ব Gemini API Key (`AIza...`) দিয়ে লাইভ জেমিনি অডিওও পরীক্ষা করতে পারেন:
      </p>
      <div class="flex flex-wrap gap-2">
        <input id="geminiApiKeyInput" type="password" placeholder="AIzaSy... (ঐচ্ছিক Gemini API Key)" class="px-3 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--background)] flex-1 min-w-[220px]" />
        <button id="saveGeminiKeyBtn" class="px-3 py-1.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] font-medium">সেভ করুন</button>
      </div>
    </div>

    <!-- Main 16:9 Motion Graphics Stage + Controls -->
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl overflow-hidden shadow-md">
      <!-- 16:9 Responsive Canvas Wrapper -->
      <div class="relative w-full aspect-video bg-slate-950 overflow-hidden">
        <canvas id="motionCanvas" width="1280" height="720" class="w-full h-full block"></canvas>

        <!-- Big Play Overlay before first click -->
        <div id="startOverlay" class="absolute inset-0 bg-slate-950/70 backdrop-blur-sm flex flex-col items-center justify-center gap-4 cursor-pointer transition-opacity">
          <div class="w-20 h-20 rounded-full bg-emerald-500 text-slate-950 flex items-center justify-center shadow-xl pulse-ring">
            <svg class="w-10 h-10 ml-1" viewBox="0 0 24 24" fill="currentColor">
              <path d="M8 5v14l11-7z"/>
            </svg>
          </div>
          <div class="text-center px-4 space-y-1">
            <div class="text-white text-lg sm:text-2xl font-bold">▶ বাংলা ভয়েসওভারসহ ৩ডি মোশন ভিডিও চালু করুন</div>
            <div class="text-emerald-300 text-xs sm:text-sm">৭টি দৃশ্য • ৩ডি লিথিয়াম-আয়ন ব্যাটারি অ্যানিমেশন • রেফারেন্স পেপার বনাম আমাদের EC-PINN-UQ</div>
          </div>
        </div>
      </div>

      <!-- Control Bar -->
      <div class="p-3 sm:p-4 border-t border-[var(--border)] bg-[var(--content)] space-y-3">
        <!-- Scene Stepper Pills -->
        <div id="sceneTabs" class="flex items-center gap-1.5 overflow-x-auto pb-1"></div>

        <!-- Transport Controls & Progress -->
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div class="flex items-center gap-2">
            <button id="btnPrev" class="px-2.5 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--card)] text-xs font-medium hover:opacity-80">⏮ আগের দৃশ্য</button>
            <button id="btnPlayPause" class="px-4 py-1.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] text-xs font-semibold flex items-center gap-1.5">
              <span>▶ প্লে (Play)</span>
            </button>
            <button id="btnNext" class="px-2.5 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--card)] text-xs font-medium hover:opacity-80">পরের দৃশ্য ⏭</button>
            <button id="btnMute" class="px-2.5 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--card)] text-xs font-medium hover:opacity-80">🔊 অডিও চালু</button>
          </div>

          <div class="flex-1 min-w-[180px] flex items-center gap-2">
            <input id="seekSlider" type="range" min="0" max="1000" value="0" class="w-full accent-[var(--primary)] cursor-pointer" />
            <span id="timeLabel" class="text-xs font-mono tabular-nums text-[var(--muted-foreground)] whitespace-nowrap">00:00 / 00:44</span>
          </div>
        </div>

        <!-- Live Bengali Subtitle & Explanation Box -->
        <div class="p-3 rounded-lg bg-[var(--card)] border border-[var(--border)] space-y-1">
          <div class="flex items-center justify-between text-xs">
            <span id="sceneTitleBadge" class="font-bold text-[var(--primary)]">দৃশ্য ১</span>
            <span id="sceneSubBadge" class="text-[var(--muted-foreground)]">গল্পের মাধ্যমে সহজ ব্যাখ্যা</span>
          </div>
          <p id="narrationText" class="text-xs sm:text-sm leading-relaxed font-medium"></p>
        </div>
      </div>
    </div>

    <!-- Bottom Quick Summary Cards for Kid-Friendly Review -->
    <div class="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
      <div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-1.5">
        <div class="font-bold text-amber-500 flex items-center gap-1.5">
          <span>🔍</span> রেফারেন্স পেপারের ৩টি ইস্যু (Wang 2024)
        </div>
        <ul class="list-disc list-inside space-y-1 text-[var(--muted-foreground)]">
          <li><b>Knee-Point মিস করা:</b> ৮৮% স্বাস্থ্যের নিচে হঠাৎ পতন ধরতে পারে না (৭০.৯ সাইকেল ভুল)।</li>
          <li><b>রসায়নের নিয়ম ভাঙা:</b> নয়েজে $dQ/dV$ কমলেও স্বাস্থ্য উল্টো বেড়ে যায়।</li>
          <li><b>গ্যারান্টিহীন ব্যান্ড:</b> কোনো সেফটি বাউন্ডারি নেই (GPR-এ মাত্র ৮২.১% কভারেজ)।</li>
        </ul>
      </div>

      <div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-1.5">
        <div class="font-bold text-emerald-500 flex items-center gap-1.5">
          <span>🚀</span> আমাদের ৩টি বৈজ্ঞানিক উন্নতি (EC-PINN-UQ)
        </div>
        <ul class="list-disc list-inside space-y-1 text-[var(--muted-foreground)]">
          <li><b>Two-Regime ODE:</b> ধীর SEI ক্ষয় + সিগময়েড সুইচসহ হাঁটু ভাঙার সমীকরণ।</li>
          <li><b>Auto-Diff পাহারাদার:</b> $\partial \mathrm{SOH}/\partial P_{\mathrm{IC}} \ge 0.18 > 0$ কঠোরভাবে প্রয়োগ।</li>
          <li><b>স্মার্ট রাবার-ব্যান্ড UQ:</b> ঢাল অনুযায়ী স্বয়ংক্রিয় চওড়া হওয়া ৯৬.৮% গ্যারান্টিযুক্ত ব্যান্ড।</li>
        </ul>
      </div>

      <div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-1.5">
        <div class="font-bold text-sky-500 flex items-center gap-1.5">
          <span>⚙️</span> পুরো পেপারের ইম্প্রোভাইজেশন ও ফলাফল
        </div>
        <ul class="list-disc list-inside space-y-1 text-[var(--muted-foreground)]">
          <li><b>Closed-Form Ridge Warm-Start:</b> মাত্র ১.৫৫ সেকেন্ডে ট্রেনিং ও জিরো ড্রিফট।</li>
          <li><b>২৭টি আসল ব্যাটারি:</b> ৯,৩৯৭ সাইকেলে ২৫.৮% কম ত্রুটি (RMSE 1.30%, 2C-তে 0.72%)।</li>
          <li><b>Knee-Zone চ্যাম্পিয়ন:</b> সব মডেলের মধ্যে সর্বনিম্ন ১.৭০% Knee RMSE!</li>
        </ul>
      </div>
    </div>
  </div>

  <audio id="voicePlayer" preload="auto"></audio>

  <script>
    const SCENES = __SCENES_JSON__;

    const canvas = document.getElementById('motionCanvas');
    const ctx = canvas.getContext('2d');
    const audio = document.getElementById('voicePlayer');
    const startOverlay = document.getElementById('startOverlay');
    const btnPlayPause = document.getElementById('btnPlayPause');
    const btnPrev = document.getElementById('btnPrev');
    const btnNext = document.getElementById('btnNext');
    const btnMute = document.getElementById('btnMute');
    const seekSlider = document.getElementById('seekSlider');
    const timeLabel = document.getElementById('timeLabel');
    const sceneTitleBadge = document.getElementById('sceneTitleBadge');
    const sceneSubBadge = document.getElementById('sceneSubBadge');
    const narrationText = document.getElementById('narrationText');
    const sceneTabs = document.getElementById('sceneTabs');

    let currentSceneIdx = 0;
    let isPlaying = false;
    let manualTime = 0;
    let lastFrameTs = performance.now();
    window.__headlessMode = false;

    // Build Scene Tabs
    function renderTabs() {
      sceneTabs.innerHTML = '';
      SCENES.forEach((sc, idx) => {
        const btn = document.createElement('button');
        const active = idx === currentSceneIdx;
        btn.className = `px-3 py-1 rounded-lg text-xs font-semibold whitespace-nowrap transition-all ${
          active
            ? 'bg-[var(--primary)] text-[var(--primary-foreground)] shadow-sm'
            : 'bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--border)] hover:text-[var(--foreground)]'
        }`;
        btn.textContent = `দৃশ্য ${sc.id}`;
        btn.onclick = () => loadScene(idx, true);
        sceneTabs.appendChild(btn);
      });
    }

    function formatTime(sec) {
      const s = Math.max(0, Math.floor(sec));
      const m = Math.floor(s / 60);
      const r = s % 60;
      return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
    }

    function loadScene(idx, autoPlay = false) {
      currentSceneIdx = (idx + SCENES.length) % SCENES.length;
      const sc = SCENES[currentSceneIdx];
      manualTime = 0;
      if (sc.audio_uri) {
        audio.src = sc.audio_uri;
        audio.currentTime = 0;
      }
      sceneTitleBadge.textContent = sc.title;
      sceneSubBadge.textContent = sc.subtitle;
      narrationText.textContent = sc.narration;
      renderTabs();
      if (autoPlay) {
        startOverlay.classList.add('hidden');
        audio.play().then(() => {
          isPlaying = true;
          updatePlayBtn();
        }).catch(() => {
          isPlaying = true;
          updatePlayBtn();
        });
      } else {
        updatePlayBtn();
      }
    }

    function updatePlayBtn() {
      btnPlayPause.innerHTML = isPlaying ? '<span>⏸ বিরতি (Pause)</span>' : '<span>▶ প্লে (Play)</span>';
    }

    startOverlay.onclick = () => {
      startOverlay.classList.add('hidden');
      loadScene(currentSceneIdx, true);
    };

    btnPlayPause.onclick = () => {
      startOverlay.classList.add('hidden');
      if (isPlaying) {
        isPlaying = false;
        audio.pause();
      } else {
        isPlaying = true;
        audio.play().catch(() => {});
      }
      updatePlayBtn();
    };

    btnPrev.onclick = () => loadScene(currentSceneIdx - 1, isPlaying);
    btnNext.onclick = () => loadScene(currentSceneIdx + 1, isPlaying);

    btnMute.onclick = () => {
      audio.muted = !audio.muted;
      btnMute.textContent = audio.muted ? '🔇 মিউট' : '🔊 অডিও চালু';
    };

    seekSlider.oninput = (e) => {
      const sc = SCENES[currentSceneIdx];
      const target = (parseFloat(e.target.value) / 1000) * sc.duration_s;
      manualTime = target;
      if (!isNaN(audio.duration)) {
        audio.currentTime = target;
      }
    };

    audio.onended = () => {
      if (currentSceneIdx < SCENES.length - 1) {
        loadScene(currentSceneIdx + 1, true);
      } else {
        isPlaying = false;
        updatePlayBtn();
      }
    };

    // Gemini Drawer Toggle
    document.getElementById('btnGeminiConfig').onclick = () => {
      document.getElementById('geminiDrawer').classList.toggle('hidden');
    };
    document.getElementById('closeGeminiDrawer').onclick = () => {
      document.getElementById('geminiDrawer').classList.add('hidden');
    };
    document.getElementById('saveGeminiKeyBtn').onclick = () => {
      const k = document.getElementById('geminiApiKeyInput').value.trim();
      if (k) {
        localStorage.setItem('USER_GEMINI_API_KEY', k);
        alert('আপনার Gemini API Key ব্রাউজারে সংরক্ষিত হয়েছে!');
      }
    };

    // =========================================================================
    // 3D & Vector Motion Graphics Drawing Engine (1280 x 720 HD)
    // =========================================================================

    function drawRoundedRect(ctx, x, y, w, h, r, fill, stroke, lineW = 2) {
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, r);
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lineW;
        ctx.stroke();
      }
    }

    // 3D Isometric / Perspective Cylinder Renderer for 18650 Li-ion Battery Cell
    function draw3DBatteryCell(ctx, cx, cy, radius, height, sohPct, timeSec, showPlating = false) {
      ctx.save();
      const tilt = 0.32;
      const topY = cy - height / 2;
      const botY = cy + height / 2;

      // Outer metallic casing shadow & glow
      const glowColor = sohPct > 88 ? 'rgba(16, 185, 129, 0.35)' : (sohPct > 82 ? 'rgba(245, 158, 11, 0.4)' : 'rgba(239, 68, 68, 0.45)');
      ctx.shadowColor = glowColor;
      ctx.shadowBlur = 28;

      // Cylinder body gradient
      const bodyGrad = ctx.createLinearGradient(cx - radius, cy, cx + radius, cy);
      bodyGrad.addColorStop(0, '#0f172a');
      bodyGrad.addColorStop(0.25, '#1e293b');
      bodyGrad.addColorStop(0.5, '#334155');
      bodyGrad.addColorStop(0.85, '#0f172a');
      bodyGrad.addColorStop(1, '#020617');

      ctx.beginPath();
      ctx.ellipse(cx, botY, radius, radius * tilt, 0, 0, Math.PI);
      ctx.lineTo(cx - radius, topY);
      ctx.ellipse(cx, topY, radius, radius * tilt, 0, Math.PI, 0, true);
      ctx.lineTo(cx + radius, botY);
      ctx.closePath();
      ctx.fillStyle = bodyGrad;
      ctx.fill();
      ctx.shadowBlur = 0;
      ctx.strokeStyle = '#64748b';
      ctx.lineWidth = 2.5;
      ctx.stroke();

      // Liquid Energy Charge Fill inside 3D Cutaway Window
      const fillRatio = Math.max(0.15, Math.min(1.0, (sohPct - 65) / 35));
      const fillTopY = botY - height * fillRatio;
      const fillColor1 = sohPct > 88 ? '#10b981' : (sohPct > 83 ? '#f59e0b' : '#ef4444');
      const fillColor2 = sohPct > 88 ? '#059669' : (sohPct > 83 ? '#d97706' : '#b91c1c');

      const fillGrad = ctx.createLinearGradient(cx - radius * 0.85, fillTopY, cx + radius * 0.85, botY);
      fillGrad.addColorStop(0, fillColor1);
      fillGrad.addColorStop(1, fillColor2);

      ctx.beginPath();
      ctx.ellipse(cx, botY - 4, radius * 0.86, radius * 0.86 * tilt, 0, 0, Math.PI);
      ctx.lineTo(cx - radius * 0.86, fillTopY);
      ctx.ellipse(cx, fillTopY, radius * 0.86, radius * 0.86 * tilt, 0, Math.PI, 0, true);
      ctx.lineTo(cx + radius * 0.86, botY - 4);
      ctx.closePath();
      ctx.fillStyle = fillGrad;
      ctx.globalAlpha = 0.82;
      ctx.fill();

      // Top liquid surface ellipse
      ctx.beginPath();
      ctx.ellipse(cx, fillTopY, radius * 0.86, radius * 0.86 * tilt, 0, 0, Math.PI * 2);
      ctx.fillStyle = fillColor1;
      ctx.globalAlpha = 0.95;
      ctx.fill();
      ctx.globalAlpha = 1.0;

      // 3D Internal Li+ Ions swirling in helical orbits
      const numIons = 14;
      for (let i = 0; i < numIons; i++) {
        const angle = timeSec * 2.2 + i * (Math.PI * 2 / numIons);
        const ix = cx + Math.cos(angle) * (radius * 0.58);
        const iy = topY + 28 + ((i * 23 + timeSec * 40) % (height - 45));
        const depth = Math.sin(angle);
        const rIon = 5.5 + depth * 1.8;

        ctx.beginPath();
        ctx.arc(ix, iy, Math.max(3, rIon), 0, Math.PI * 2);
        ctx.fillStyle = depth >= 0 ? '#38bdf8' : '#0284c7';
        ctx.fill();
        ctx.strokeStyle = '#e0f2fe';
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // If SEI / Lithium Plating is active, draw jagged crystal dendrites near anode wall
      const seiThickness = Math.max(2, (100 - sohPct) * 0.9);
      ctx.fillStyle = 'rgba(251, 191, 36, 0.75)';
      ctx.fillRect(cx - radius * 0.86, topY + 12, seiThickness, height - 24);
      ctx.fillRect(cx + radius * 0.86 - seiThickness, topY + 12, seiThickness, height - 24);

      if (showPlating) {
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 2.5;
        for (let k = 0; k < 7; k++) {
          const py = topY + 35 + k * ((height - 65) / 7);
          const spikeLen = 14 + 8 * Math.sin(timeSec * 5 + k);
          ctx.beginPath();
          ctx.moveTo(cx - radius * 0.85 + seiThickness, py);
          ctx.lineTo(cx - radius * 0.85 + seiThickness + spikeLen, py - 5);
          ctx.lineTo(cx - radius * 0.85 + seiThickness + spikeLen * 0.6, py + 5);
          ctx.stroke();
        }
      }

      // Top Metallic Cap & Positive Terminal Button
      ctx.beginPath();
      ctx.ellipse(cx, topY, radius, radius * tilt, 0, 0, Math.PI * 2);
      ctx.fillStyle = '#475569';
      ctx.fill();
      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Positive terminal button
      ctx.beginPath();
      ctx.ellipse(cx, topY - 7, radius * 0.36, radius * 0.36 * tilt, 0, 0, Math.PI * 2);
      ctx.fillStyle = '#e2e8f0';
      ctx.fill();
      ctx.strokeStyle = '#64748b';
      ctx.stroke();

      // SOH Readout Badge on Cell
      drawRoundedRect(ctx, cx - 58, cy - 22, 116, 44, 10, 'rgba(2, 6, 23, 0.88)', fillColor1, 2);
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 20px "Noto Sans Bengali", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`SOH ${sohPct.toFixed(1)}%`, cx, cy + 7);

      ctx.restore();
    }

    // Toy EV Car Vector Animation with Rotating Wheels
    function drawToyEVCar(ctx, x, y, scale, wheelAngle, sohPct) {
      ctx.save();
      ctx.translate(x, y);
      ctx.scale(scale, scale);

      // Car Shadow
      ctx.beginPath();
      ctx.ellipse(0, 48, 115, 12, 0, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(0,0,0,0.45)';
      ctx.fill();

      // Car Body
      ctx.beginPath();
      ctx.moveTo(-105, 25);
      ctx.lineTo(-105, -5);
      ctx.quadraticCurveTo(-95, -20, -65, -22);
      ctx.lineTo(-35, -52);
      ctx.quadraticCurveTo(-20, -64, 25, -64);
      ctx.lineTo(62, -22);
      ctx.quadraticCurveTo(100, -18, 108, 5);
      ctx.lineTo(108, 25);
      ctx.closePath();

      const carGrad = ctx.createLinearGradient(-100, -60, 100, 30);
      carGrad.addColorStop(0, '#0ea5e9');
      carGrad.addColorStop(1, '#2563eb');
      ctx.fillStyle = carGrad;
      ctx.fill();
      ctx.strokeStyle = '#bae6fd';
      ctx.lineWidth = 3;
      ctx.stroke();

      // Windows
      ctx.beginPath();
      ctx.moveTo(-55, -22);
      ctx.lineTo(-30, -48);
      ctx.lineTo(22, -48);
      ctx.lineTo(50, -22);
      ctx.closePath();
      ctx.fillStyle = '#0f172a';
      ctx.fill();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Glowing Battery Pack inside floor of EV
      const bColor = sohPct > 88 ? '#10b981' : (sohPct > 83 ? '#f59e0b' : '#ef4444');
      drawRoundedRect(ctx, -55, 4, 110, 16, 5, '#020617', bColor, 2);
      drawRoundedRect(ctx, -52, 7, 104 * (sohPct / 100), 10, 3, bColor, null);

      // Headlight beam
      ctx.beginPath();
      ctx.moveTo(108, 0);
      ctx.lineTo(165, -18);
      ctx.lineTo(165, 22);
      ctx.closePath();
      const beamGrad = ctx.createLinearGradient(108, 0, 165, 0);
      beamGrad.addColorStop(0, 'rgba(253, 224, 71, 0.55)');
      beamGrad.addColorStop(1, 'rgba(253, 224, 71, 0)');
      ctx.fillStyle = beamGrad;
      ctx.fill();

      // Wheels
      [-62, 65].forEach(wx => {
        ctx.save();
        ctx.translate(wx, 28);
        ctx.rotate(wheelAngle);
        ctx.beginPath();
        ctx.arc(0, 0, 22, 0, Math.PI * 2);
        ctx.fillStyle = '#1e293b';
        ctx.fill();
        ctx.lineWidth = 5;
        ctx.strokeStyle = '#0f172a';
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(0, 0, 10, 0, Math.PI * 2);
        ctx.fillStyle = '#38bdf8';
        ctx.fill();
        for (let s = 0; s < 4; s++) {
          ctx.beginPath();
          ctx.moveTo(-16, 0);
          ctx.lineTo(16, 0);
          ctx.strokeStyle = '#94a3b8';
          ctx.lineWidth = 2.5;
          ctx.stroke();
          ctx.rotate(Math.PI / 4);
        }
        ctx.restore();
      });

      ctx.restore();
    }

    function drawBackgroundGrid(ctx, W, H, t) {
      const bgGrad = ctx.createLinearGradient(0, 0, 0, H);
      bgGrad.addColorStop(0, '#020617');
      bgGrad.addColorStop(0.55, '#0f172a');
      bgGrad.addColorStop(1, '#020617');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, W, H);

      // Subtle 3D perspective cyber grid
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.08)';
      ctx.lineWidth = 1;
      const step = 48;
      const offset = (t * 20) % step;
      for (let x = offset; x < W; x += step) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
      }
      for (let y = 0; y < H; y += step) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(W, y);
        ctx.stroke();
      }
    }

    function drawTopBanner(ctx, W, sceneObj, progress) {
      drawRoundedRect(ctx, 28, 20, W - 56, 74, 14, 'rgba(15, 23, 42, 0.88)', 'rgba(56, 189, 248, 0.35)', 2);

      // Scene Pill
      drawRoundedRect(ctx, 44, 34, 128, 44, 10, '#0284c7', null);
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 20px "Noto Sans Bengali", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`দৃশ্য ${sceneObj.id} / ৭`, 108, 63);

      // Title & Subtitle
      ctx.textAlign = 'left';
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 23px "Noto Sans Bengali", sans-serif';
      ctx.fillText(sceneObj.title, 190, 52);

      ctx.fillStyle = '#38bdf8';
      ctx.font = '16px "Noto Sans Bengali", sans-serif';
      ctx.fillText(sceneObj.subtitle, 190, 78);

      // Top Progress Bar
      drawRoundedRect(ctx, 32, 90, (W - 64) * Math.min(1, Math.max(0, progress)), 4, 2, '#10b981', null);
    }

    function drawBottomCaptionBar(ctx, W, H, sceneObj, progress) {
      drawRoundedRect(ctx, 28, H - 108, W - 56, 88, 14, 'rgba(2, 6, 23, 0.90)', 'rgba(16, 185, 129, 0.4)', 2);
      // Split narration into 2 readable chunks based on progress
      const words = sceneObj.narration.split(' ');
      const mid = Math.floor(words.length / 2);
      const part1 = words.slice(0, mid).join(' ');
      const part2 = words.slice(mid).join(' ');
      const activeText = progress < 0.52 ? part1 : part2;

      // Wrap activeText into max 2 lines
      const aWords = activeText.split(' ');
      const l1 = aWords.slice(0, Math.ceil(aWords.length / 2)).join(' ');
      const l2 = aWords.slice(Math.ceil(aWords.length / 2)).join(' ');

      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 14px "Noto Sans Bengali", sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(progress < 0.52 ? '🎙️ বাংলা ভয়েসওভার (অংশ ১/২):' : '🎙️ বাংলা ভয়েসওভার (অংশ ২/২):', 48, H - 84);

      ctx.fillStyle = '#f1f5f9';
      ctx.font = '19px "Noto Sans Bengali", sans-serif';
      ctx.fillText(l1, 48, H - 56);
      ctx.fillText(l2, 48, H - 30);
    }

    // =========================================================================
    // SCENE-SPECIFIC 3D & GRAPHICS RENDERERS
    // =========================================================================

    function renderScene1(ctx, W, H, t, p) {
      // Simulated aging cycle from 1 to 350 as scene progresses
      const cyc = Math.floor(p * 350);
      const soh = 100 - 18 * Math.pow(p, 1.35);

      // Left Panel: Toy EV Driving & Range Bar
      drawRoundedRect(ctx, 36, 114, 710, 476, 16, 'rgba(15, 23, 42, 0.78)', '#1e293b', 2);

      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 21px "Noto Sans Bengali", sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText('🚗 ১. খেলনা ইলেকট্রিক গাড়ির ব্যাটারির স্বাস্থ্য (SOH) কী?', 58, 152);

      // Road & moving dashes
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(58, 305, 666, 56);
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 4;
      ctx.setLineDash([28, 22]);
      ctx.lineDashOffset = -t * 140;
      ctx.beginPath();
      ctx.moveTo(58, 333);
      ctx.lineTo(724, 333);
      ctx.stroke();
      ctx.setLineDash([]);

      const carX = 210 + Math.sin(t * 1.5) * 45;
      drawToyEVCar(ctx, carX, 265, 1.05, t * 8, soh);

      // Comparison Meters: New vs Aged vs Partial Charging Window
      drawRoundedRect(ctx, 58, 382, 320, 185, 12, 'rgba(2, 6, 23, 0.85)', '#10b981', 2);
      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 18px "Noto Sans Bengali", sans-serif';
      ctx.fillText('🔋 নতুন বনাম পুরনো ব্যাটারি', 76, 412);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '16px "Noto Sans Bengali", sans-serif';
      ctx.fillText(`• নতুন অবস্থায় (Cycle 1): ১০০ কিমি (100%)`, 76, 444);
      ctx.fillText(`• বর্তমান সাইকেল (${cyc}): ${soh.toFixed(1)} কিমি (${soh.toFixed(1)}%)`, 76, 476);
      ctx.fillStyle = '#fbbf24';
      ctx.fillText(`• ৮০%–৮৫% নিচে নামলে: End-of-Life (EOL)`, 76, 508);
      ctx.fillStyle = '#38bdf8';
      ctx.fillText(`• বাকি আয়ু = RUL (Remaining Useful Life)`, 76, 540);

      // Partial Charging Box (3.80V - 4.15V)
      drawRoundedRect(ctx, 398, 382, 326, 185, 12, 'rgba(2, 6, 23, 0.85)', '#38bdf8', 2);
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 18px "Noto Sans Bengali", sans-serif';
      ctx.fillText('⚡ বাস্তব সমস্যা: আংশিক চার্জিং!', 416, 412);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('কেউই গাড়ি ১০০% থেকে ০% খালি করে না!', 416, 442);
      ctx.fillText('তাই মাত্র 3.80V – 4.15V আংশিক চার্জিং দেখেই', 416, 468);
      ctx.fillText('অনবোর্ড BMS-কে আসল স্বাস্থ্য ধরতে হয়:', 416, 494);

      // Voltage wave animation inside box
      ctx.beginPath();
      for (let i = 0; i <= 280; i += 5) {
        const vx = 418 + i;
        const vy = 545 - 28 * (1 / (1 + Math.exp(-(i - 140) / 35))) + Math.sin(t * 4 + i * 0.1) * 1.5;
        if (i === 0) ctx.moveTo(vx, vy);
        else ctx.lineTo(vx, vy);
      }
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 14px monospace';
      ctx.fillText('CC Window: 3.80V ➔ 4.15V', 485, 555);

      // Right Panel: 3D 18650 Battery Cutaway
      drawRoundedRect(ctx, 766, 114, 478, 476, 16, 'rgba(15, 23, 42, 0.78)', '#1e293b', 2);
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 20px "Noto Sans Bengali", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('৩ডি ১৮৬৫০ লিথিয়াম-আয়ন সেল (ভেতরের দৃশ্য)', 1005, 152);

      draw3DBatteryCell(ctx, 1005, 345, 105, 250, soh, t, soh < 86);

      ctx.fillStyle = '#94a3b8';
      ctx.font = '15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('নীল কণা = সচল লিথিয়াম আয়ন (Li+) • হলুদ স্তর = SEI মরিচা', 1005, 558);
    }

    function renderScene2(ctx, W, H, t, p) {
      // Scene 2: Reference Papers Analysis (Wang et al. Nature Comm 2024 & Tian et al. Applied Energy 2023)
      drawRoundedRect(ctx, 36, 114, 580, 476, 16, 'rgba(15, 23, 42, 0.82)', '#38bdf8', 2);
      drawRoundedRect(ctx, 644, 114, 600, 476, 16, 'rgba(15, 23, 42, 0.82)', '#f59e0b', 2);

      // Left Card: Reference Paper 2 (Tian et al., Applied Energy 2023 / Weng et al.)
      ctx.textAlign = 'left';
      drawRoundedRect(ctx, 56, 134, 245, 32, 8, '#0284c7', null);
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 15px sans-serif';
      ctx.fillText('রেফারেন্স পেপার #২ • Applied Energy 2023', 68, 155);

      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 21px "Noto Sans Bengali", sans-serif';
      ctx.fillText('Tian et al. (2023): আংশিক চার্জিং ও dQ/dV পাহাড়', 56, 196);

      ctx.fillStyle = '#cbd5e1';
      ctx.font = '16px "Noto Sans Bengali", sans-serif';
      ctx.fillText('তাঁরা দেখিয়েছিলেন 3.8V–4.15V চার্জিংয়ে প্রতি ভোল্টে কী পরিমাণ', 56, 228);
      ctx.fillText('চার্জ ঢুকছে তার গ্রাফ (dQ/dV বা IC Curve) আঁকলে একটি পাহাড়ের', 56, 252);
      ctx.fillText('চূড়া (Peak P_IC) পাওয়া যায়। ব্যাটারি পুরনো হলে চূড়াটি নিচে নামে:', 56, 276);

      // Animated dQ/dV Peak attenuation graph (Real NASA B0005 physics)
      drawRoundedRect(ctx, 56, 296, 540, 270, 12, '#020617', '#334155', 1.5);
      const peaks = [
        { cyc: 'Cycle 5 (99% SOH)', h: 155, shift: 0, col: '#10b981' },
        { cyc: 'Cycle 70 (91% SOH)', h: 118, shift: 18, col: '#38bdf8' },
        { cyc: 'Cycle 135 (83% SOH)', h: 82, shift: 38, col: '#f59e0b' },
        { cyc: 'Cycle 165 (79% SOH)', h: 58, shift: 55, col: '#ef4444' }
      ];
      peaks.forEach((pk, idx) => {
        ctx.beginPath();
        for (let x = 0; x <= 460; x += 4) {
          const gx = 90 + x;
          const center = 210 + pk.shift;
          const val = pk.h * Math.exp(-Math.pow((x - center) / 68, 2));
          const gy = 520 - val;
          if (x === 0) ctx.moveTo(gx, gy);
          else ctx.lineTo(gx, gy);
        }
        ctx.strokeStyle = pk.col;
        ctx.lineWidth = 3;
        ctx.stroke();

        ctx.fillStyle = pk.col;
        ctx.font = 'bold 13px monospace';
        ctx.fillText(pk.cyc, 380, 330 + idx * 24);
      });

      // Animated arrow showing peak dropping
      const arrowY = 365 + Math.sin(t * 3) * 10;
      ctx.fillStyle = '#fbbf24';
      ctx.font = 'bold 15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('⬇ বয়স বাড়লে dQ/dV চূড়া নিচে নামে ও ডানে সরে', 95, arrowY);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '13px monospace';
      ctx.fillText('Voltage V ∈ [3.80 V, 4.15 V]  ───►', 210, 552);

      // Right Card: Primary Baseline Paper 1 (Wang et al., Nature Communications 2024)
      drawRoundedRect(ctx, 664, 134, 310, 32, 8, '#d97706', null);
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 15px sans-serif';
      ctx.fillText('প্রধান বেসলাইন #১ • Nature Communications 2024', 676, 155);

      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 21px "Noto Sans Bengali", sans-serif';
      ctx.fillText('Wang et al. (2024): Single-Regime PINN', 664, 196);

      ctx.fillStyle = '#cbd5e1';
      ctx.font = '16px "Noto Sans Bengali", sans-serif';
      ctx.fillText('তাঁরা XJTU ফাস্ট-চার্জিং ডেটাসেট ও PINN মডেল তৈরি করেছিলেন।', 664, 228);
      ctx.fillText('কিন্তু আসল ইলেকট্রোকেমিক্যাল সমীকরণ না দিয়ে তাঁরা ক্ষয়ের সূত্রটিকে', 664, 252);
      ctx.fillText('একটি অজানা ব্ল্যাক-বক্স নিউরাল নেটওয়ার্ক F_θ দিয়ে লিখেছিলেন:', 664, 276);

      // Black-box Architecture Diagram of Wang 2024
      drawRoundedRect(ctx, 664, 296, 560, 270, 12, '#020617', '#475569', 1.5);

      // Input Box
      drawRoundedRect(ctx, 686, 365, 130, 86, 10, '#1e293b', '#38bdf8', 2);
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 15px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Charging Features', 751, 398);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '13px monospace';
      ctx.fillText('(x, cycle n)', 751, 424);

      // Solution Net u_theta
      drawRoundedRect(ctx, 855, 325, 155, 70, 10, '#1e293b', '#10b981', 2);
      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 15px sans-serif';
      ctx.fillText('Solution Net u_θ', 932, 355);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '13px monospace';
      ctx.fillText('Sine Activation', 932, 378);

      // Black-Box F_theta
      drawRoundedRect(ctx, 855, 425, 155, 85, 10, '#3f1d2e', '#f43f5e', 2.5);
      ctx.fillStyle = '#fda4af';
      ctx.font = 'bold 15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('❓ অন্ধ ব্ল্যাক-বক্স F_θ', 932, 452);
      ctx.fillStyle = '#fecdd3';
      ctx.font = '13px monospace';
      ctx.fillText('du/dn = F_θ(x, u, ∇u)', 932, 476);
      ctx.fillText('(কোনো রসায়ন নেই!)', 932, 496);

      // Warning Badge on Right
      drawRoundedRect(ctx, 1035, 345, 170, 145, 10, 'rgba(239, 68, 68, 0.16)', '#ef4444', 2);
      ctx.fillStyle = '#fca5a5';
      ctx.font = 'bold 16px "Noto Sans Bengali", sans-serif';
      ctx.fillText('⚠️ কেন এটি দুর্বল?', 1120, 378);
      ctx.fillStyle = '#f8fafc';
      ctx.font = '14px "Noto Sans Bengali", sans-serif';
      ctx.fillText('F_θ জানেই না কখন', 1120, 408);
      ctx.fillText('SEI মরিচা শেষ হয়ে', 1120, 430);
      ctx.fillText('লিথিয়াম প্লেটিং বা', 1120, 452);
      ctx.fillText('Knee-Point শুরু হয়!', 1120, 474);
    }

    function renderScene3(ctx, W, H, t, p) {
      // Scene 3: Issue #1 - The Aging Knee-Point Collapse (Real XJTU 3C Trajectory)
      drawRoundedRect(ctx, 36, 114, 1208, 476, 16, 'rgba(15, 23, 42, 0.84)', '#ef4444', 2);

      ctx.textAlign = 'left';
      ctx.fillStyle = '#fca5a5';
      ctx.font = 'bold 22px "Noto Sans Bengali", sans-serif';
      ctx.fillText('⚠️ রেফারেন্স পেপারের ১ম বড় সমস্যা: ৮৮% স্বাস্থ্যের নিচে "হাঁটু ভাঙা" পতন (Knee-Point) ধরতে ব্যর্থতা!', 58, 154);

      // Main Animated Plot Area
      const px = 70, py = 180, pw = 740, ph = 380;
      drawRoundedRect(ctx, px, py, pw, ph, 12, '#020617', '#334155', 2);

      // Knee Threshold Zone Shading (SOH <= 88%)
      const kneeY = py + ph * (1 - (88 - 78) / 22);
      ctx.fillStyle = 'rgba(239, 68, 68, 0.12)';
      ctx.fillRect(px + 2, kneeY, pw - 4, py + ph - kneeY - 2);

      ctx.strokeStyle = '#ef4444';
      ctx.setLineDash([8, 6]);
      ctx.beginPath();
      ctx.moveTo(px, kneeY);
      ctx.lineTo(px + pw, kneeY);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#fca5a5';
      ctx.font = 'bold 14px "Noto Sans Bengali", sans-serif';
      ctx.fillText('⚡ Knee-Point সীমা (SOH = 88%): এর নিচে হঠাৎ লিথিয়াম প্লেটিংয়ে দ্রুত পতন ঘটে', px + 18, kneeY - 8);

      // Draw True Battery Curve, Wang 2024 Single-Regime PINN curve, and Our EC-PINN-UQ curve
      const maxDraw = Math.min(1, p * 1.15);
      const Npts = Math.floor(120 * maxDraw);

      function getCurves(u) {
        // u in [0, 1] -> cycle 0 to 420
        const sei = 9.5 * Math.pow(u, 0.65);
        const knee = u > 0.52 ? 14.5 * Math.pow((u - 0.52) / 0.48, 2.35) : 0;
        const trueSoh = 100 - sei - knee;
        // Wang 2024 Single-Regime PINN misses knee acceleration
        const wangSoh = 100 - 11.2 * Math.pow(u, 0.78) - (u > 0.60 ? 3.5 * (u - 0.60) : 0);
        // Our EC-PINN-UQ tracks knee accurately
        const ourSoh = trueSoh + 0.22 * Math.sin(u * 18);
        return { trueSoh, wangSoh, ourSoh };
      }

      const toXY = (u, soh) => [
        px + 40 + u * (pw - 70),
        py + 25 + ((100 - soh) / 22) * (ph - 55)
      ];

      // 1. Ground Truth (White/Cyan dots)
      ctx.beginPath();
      for (let i = 0; i <= Npts; i++) {
        const u = i / 120;
        const { trueSoh } = getCurves(u);
        const [x, y] = toXY(u, trueSoh);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 4;
      ctx.stroke();

      // 2. Wang et al. (2024) Single-Regime PINN (Red dashed - overshoots knee!)
      ctx.beginPath();
      for (let i = 0; i <= Npts; i++) {
        const u = i / 120;
        const { wangSoh } = getCurves(u);
        const [x, y] = toXY(u, wangSoh);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 3.5;
      ctx.setLineDash([10, 6]);
      ctx.stroke();
      ctx.setLineDash([]);

      // 3. Our EC-PINN-UQ (Emerald solid)
      ctx.beginPath();
      for (let i = 0; i <= Npts; i++) {
        const u = i / 120;
        const { ourSoh } = getCurves(u);
        const [x, y] = toXY(u, ourSoh);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 3.5;
      ctx.stroke();

      // Legend & RUL Error Callout inside plot
      drawRoundedRect(ctx, px + 24, py + 24, 340, 102, 10, 'rgba(15, 23, 42, 0.92)', '#475569', 1.5);
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('─── আসল ব্যাটারি (XJTU 3C Fast-Charge)', px + 40, py + 50);
      ctx.fillStyle = '#ef4444';
      ctx.fillText('- - - Wang et al. (2024) Single-Regime PINN', px + 40, py + 76);
      ctx.fillStyle = '#10b981';
      ctx.fillText('─── আমাদের EC-PINN-UQ (Two-Regime ODE)', px + 40, py + 102);

      // Right Panel: Two-Stage Physical Explanation Cards
      drawRoundedRect(ctx, 835, 180, 385, 178, 12, 'rgba(16, 185, 129, 0.12)', '#10b981', 2);
      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 19px "Noto Sans Bengali", sans-serif';
      ctx.fillText('১ম ধাপ: ধীর SEI মরিচা (100% ➔ 88%)', 855, 214);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('• অ্যানোডের ওপর পাতলা SEI আবরণ জমে।', 855, 246);
      ctx.fillText('• ক্ষয়ের হার সময়ের বর্গমূলের সমানুপাতিক (∝ n^β)।', 855, 274);
      ctx.fillText('• এই ধাপে রেফারেন্স পেপার মোটামুটি কাজ করে।', 855, 302);

      drawRoundedRect(ctx, 835, 378, 385, 182, 12, 'rgba(239, 68, 68, 0.15)', '#ef4444', 2);
      ctx.fillStyle = '#fca5a5';
      ctx.font = 'bold 19px "Noto Sans Bengali", sans-serif';
      ctx.fillText('২য় ধাপ: হাঁটু ভাঙা পতন (SOH ≤ 88%)', 855, 412);
      ctx.fillStyle = '#f8fafc';
      ctx.font = '15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('• ছিদ্র বন্ধ হয়ে অ্যানোডে ধাতব লিথিয়াম প্লেটিং হয়!', 855, 444);
      ctx.fillText('• Wang (2024)-এর মডেল সোজা ওপরে চলে যায়!', 855, 472);
      ctx.fillStyle = '#fbbf24';
      ctx.font = 'bold 16px "Noto Sans Bengali", sans-serif';
      ctx.fillText('• XJTU 3C-তে Wang-এর ভুল = ৭০.৯ সাইকেল!', 855, 504);
      ctx.fillStyle = '#10b981';
      ctx.fillText('• আমাদের EC-PINN-UQ ভুল = মাত্র ১৯.১ সাইকেল!', 855, 534);
    }

    function renderScene4(ctx, W, H, t, p) {
      // Scene 4: Issue #2 (Thermodynamic Violation) & Issue #3 (Miscalibrated Uncertainty)
      drawRoundedRect(ctx, 36, 114, 590, 476, 16, 'rgba(15, 23, 42, 0.84)', '#f43f5e', 2);
      drawRoundedRect(ctx, 654, 114, 590, 476, 16, 'rgba(15, 23, 42, 0.84)', '#f59e0b', 2);

      // Left Panel: Issue #2 Unphysical Capacity Rebound
      ctx.textAlign = 'left';
      ctx.fillStyle = '#fda4af';
      ctx.font = 'bold 21px "Noto Sans Bengali", sans-serif';
      ctx.fillText('❌ সমস্যা ২: রসায়নের নিয়ম ভেঙে স্বাস্থ্যের উল্টো লাফ!', 58, 154);

      ctx.fillStyle = '#cbd5e1';
      ctx.font = '15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('তাপগতিবিদ্যা অনুযায়ী: dQ/dV চূড়া (P_IC) কমলে SOH অবশ্যই কমবে।', 58, 186);
      ctx.fillText('কিন্তু নয়েজ থাকলে সাধারণ PINN-এ ∂SOH/∂P_IC উল্টে ঋণাত্মক হয়ে যায়!', 58, 210);

      drawRoundedRect(ctx, 58, 230, 546, 332, 12, '#020617', '#334155', 1.5);

      // Plot P_IC vs SOH: Physical monotonic curve vs Unconstrained Neural Net oscillation
      ctx.beginPath();
      for (let i = 0; i <= 100; i++) {
        const u = i / 100;
        const x = 95 + u * 470;
        // True monotonic positive relation
        const yTrue = 510 - u * 220;
        if (i === 0) ctx.moveTo(x, yTrue);
        else ctx.lineTo(x, yTrue);
      }
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 4;
      ctx.stroke();

      // Unconstrained NN wiggle (violating monotonicity)
      ctx.beginPath();
      for (let i = 0; i <= 100; i++) {
        const u = i / 100;
        const x = 95 + u * 470;
        const wiggle = 38 * Math.sin(u * 19 + t * 3) * Math.exp(-Math.pow((u - 0.55) / 0.25, 2));
        const yBad = 510 - u * 220 + wiggle;
        if (i === 0) ctx.moveTo(x, yBad);
        else ctx.lineTo(x, yBad);
      }
      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 3;
      ctx.stroke();

      ctx.fillStyle = '#f43f5e';
      ctx.font = 'bold 15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('⚠️ রেফারেন্স মডেলে অবাস্তব ঢেউ (∂SOH/∂P_IC < 0)', 125, 275);
      ctx.fillStyle = '#10b981';
      ctx.fillText('✅ আসল তাপগতিবিদ্যার নিয়ম: ∂SOH/∂P_IC > 0 (একমুখী)', 125, 305);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '14px monospace';
      ctx.fillText('Normalized IC Peak Accessibility (P_IC) ───►', 175, 545);

      // Right Panel: Issue #3 Miscalibrated Uncertainty (GPR 82.1% vs Homoscedastic vs Point-only)
      ctx.fillStyle = '#fcd34d';
      ctx.font = 'bold 21px "Noto Sans Bengali", sans-serif';
      ctx.fillText('❌ সমস্যা ৩: অন্ধ ও ভুল সেফটি বাউন্ডারি (Uncertainty)', 676, 154);

      ctx.fillStyle = '#cbd5e1';
      ctx.font = '15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('নিরাপদ BMS-এর জন্য ৯৫% গ্যারান্টিযুক্ত সেফটি ব্যান্ড দরকার। কিন্তু:', 676, 186);

      // Bar Comparison of 95% Coverage Probability (PICP_95)
      drawRoundedRect(ctx, 676, 212, 546, 350, 12, '#020617', '#334155', 1.5);

      const uqModels = [
        { name: 'Wang et al. (2024) मूल পেপার', cov: '0% (কোনো ব্যান্ডই দেয় না!)', w: 20, col: '#64748b' },
        { name: 'GPR (Gaussian Process 95% CI)', cov: '82.1% (৯৫% লক্ষ্যমাত্রায় ব্যর্থ!)', w: 360, col: '#ef4444' },
        { name: 'সাধারণ Homoscedastic Conformal', cov: '98.3% (কিন্তু ৯.৬০% স্থির মোটা ব্যান্ড)', w: 465, col: '#f59e0b' },
        { name: 'আমাদের EC-PINN-UQ (স্মার্ট ব্যান্ড)', cov: '96.8% গ্যারান্টি (৭.৩৯% শার্প ব্যান্ড!)', w: 455, col: '#10b981' }
      ];

      uqModels.forEach((m, idx) => {
        const by = 242 + idx * 78;
        ctx.fillStyle = '#f8fafc';
        ctx.font = 'bold 16px "Noto Sans Bengali", sans-serif';
        ctx.fillText(m.name, 700, by);

        drawRoundedRect(ctx, 700, by + 10, 490, 28, 6, '#1e293b', null);
        drawRoundedRect(ctx, 700, by + 10, m.w * Math.min(1, p * 1.3), 28, 6, m.col, null);

        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 14px "Noto Sans Bengali", sans-serif';
        ctx.fillText(m.cov, 712, by + 29);
      });
    }

    function renderScene5(ctx, W, H, t, p) {
      // Scene 5: Our Innovations #1 & #2 (Two-Regime SEI+Knee ODE & Auto-Diff Collocation Guard)
      drawRoundedRect(ctx, 36, 114, 1208, 476, 16, 'rgba(15, 23, 42, 0.85)', '#10b981', 2);

      ctx.textAlign = 'left';
      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 22px "Noto Sans Bengali", sans-serif';
      ctx.fillText('🚀 আমাদের ১ম ও ২য় যুগান্তকারী উদ্ভাবন: Two-Regime ODE এবং Auto-Diff ক্যালকুলাস পাহারাদার', 58, 154);

      // Left Half: Innovation 1 - Two-Regime SEI + Knee ODE Engine
      drawRoundedRect(ctx, 58, 178, 570, 388, 14, '#020617', '#10b981', 2);
      ctx.fillStyle = '#34d399';
      ctx.font = 'bold 19px "Noto Sans Bengali", sans-serif';
      ctx.fillText('উদ্ভাবন ১: দুই-ইঞ্জিনের রসায়ন সূত্র (Two-Regime ODE)', 80, 212);

      // Formula Box
      drawRoundedRect(ctx, 80, 230, 526, 74, 10, '#0f172a', '#38bdf8', 1.5);
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 15px monospace';
      ctx.fillText('R_ODE(z_ec, ñ) = α₁(m)·ñ^(β-1)', 96, 258);
      ctx.fillStyle = '#fbbf24';
      ctx.fillText('               + α₂(m)·σ(κ(ñ - ñ_knee))·exp(γ(ñ - ñ_knee))', 96, 286);

      // Dual Engine Visual (Gear 1: SEI, Switch: Sigmoid Gate, Gear 2: Knee Exponent)
      const gateOpen = (Math.sin(t * 2) + 1) / 2 > 0.45;
      drawRoundedRect(ctx, 80, 322, 245, 115, 10, 'rgba(56, 189, 248, 0.14)', '#38bdf8', 2);
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 16px "Noto Sans Bengali", sans-serif';
      ctx.fillText('⚙️ ১ম ইঞ্জিন: ধীর SEI ক্ষয়', 96, 350);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '14px "Noto Sans Bengali", sans-serif';
      ctx.fillText('• সূত্র: α₁ · ñ^(β - 1)', 96, 378);
      ctx.fillText('• শেখা মান: β = 0.61 (Sub-linear)', 96, 402);
      ctx.fillText('• শুরু থেকে শান্তভাবে কাজ করে', 96, 424);

      drawRoundedRect(ctx, 355, 322, 251, 115, 10, gateOpen ? 'rgba(245, 158, 11, 0.22)' : 'rgba(30, 41, 59, 0.6)', '#f59e0b', 2);
      ctx.fillStyle = '#fbbf24';
      ctx.font = 'bold 16px "Noto Sans Bengali", sans-serif';
      ctx.fillText('🔥 ২য় ইঞ্জিন: স্মার্ট Knee সুইচ', 370, 350);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '14px "Noto Sans Bengali", sans-serif';
      ctx.fillText('• সিগময়েড সুইচ σ(κ(ñ - ñ_knee))', 370, 378);
      ctx.fillText('• শেখা মান: κ = 4.31, γ = 0.17', 370, 402);
      ctx.fillStyle = '#10b981';
      ctx.fillText('• হাঁটুর বয়সে অটো-অন হয়ে বাঁক ধরে!', 370, 424);

      drawRoundedRect(ctx, 80, 454, 526, 92, 10, 'rgba(16, 185, 129, 0.12)', '#10b981', 1.5);
      ctx.fillStyle = '#a7f3d0';
      ctx.font = 'bold 16px "Noto Sans Bengali", sans-serif';
      ctx.fillText('💡 কেন এটি সেরা?', 98, 482);
      ctx.fillStyle = '#f8fafc';
      ctx.font = '15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('প্রতিটি ব্যাটারির পোলারাইজেশন ফিচার (m = ψ(z_ec)) দেখে মডেল নিজেই', 98, 508);
      ctx.fillText('বুঝে নেয় কোন ব্যাটারিটি ২৪০ সাইকেলে আর কোনটি ৪৫০ সাইকেলে হাঁটু ভাঙবে!', 98, 532);

      // Right Half: Innovation 2 - Collocation IC Derivative Guard
      drawRoundedRect(ctx, 652, 178, 570, 388, 14, '#020617', '#38bdf8', 2);
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 19px "Noto Sans Bengali", sans-serif';
      ctx.fillText('উদ্ভাবন ২: Auto-Diff ক্যালকুলাস পাহারাদার (L_IC)', 674, 212);

      drawRoundedRect(ctx, 674, 230, 526, 74, 10, '#0f172a', '#10b981', 1.5);
      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 15px monospace';
      ctx.fillText('L_IC = Mean( max(0, τ_IC - (1/σ_y)·∂u_θ(z)/∂z_IC)² )', 690, 258);
      ctx.fillStyle = '#e2e8f0';
      ctx.fillText('where τ_IC = 0.18 > 0 across Collocation Points z_col = z + ξ', 690, 286);

      // Animated Collocation Cloud & Gradient Vectors
      drawRoundedRect(ctx, 674, 320, 526, 226, 10, '#090d16', '#334155', 1);
      for (let k = 0; k < 18; k++) {
        const cxPt = 735 + (k % 6) * 82;
        const cyPt = 365 + Math.floor(k / 6) * 65;
        const jx = cxPt + Math.cos(t * 3 + k) * 9;
        const jy = cyPt + Math.sin(t * 2.5 + k) * 9;

        // Collocation halo
        ctx.beginPath();
        ctx.arc(jx, jy, 14, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(56, 189, 248, 0.15)';
        ctx.fill();

        // Point & positive gradient arrow pointing up-right
        ctx.beginPath();
        ctx.arc(jx, jy, 4, 0, Math.PI * 2);
        ctx.fillStyle = '#38bdf8';
        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(jx, jy);
        ctx.lineTo(jx + 16, jy - 14);
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('🛡️ প্রতিটি সবুজ তীর = ∂SOH/∂P_IC ≥ 0.18 (অবাস্তব স্বাস্থ্য বৃদ্ধি ১০০% নিষিদ্ধ!)', 692, 530);
    }

    function renderScene6(ctx, W, H, t, p) {
      // Scene 6: Innovation #3 (Locally-Weighted Split-Conformal UQ) & Code Improvisations (Ridge Warm-Start)
      drawRoundedRect(ctx, 36, 114, 600, 476, 16, 'rgba(15, 23, 42, 0.85)', '#38bdf8', 2);
      drawRoundedRect(ctx, 654, 114, 590, 476, 16, 'rgba(15, 23, 42, 0.85)', '#a855f7', 2);

      // Left Panel: Smart Rubber-Band Uncertainty (Locally-Weighted Split-Conformal)
      ctx.textAlign = 'left';
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 20px "Noto Sans Bengali", sans-serif';
      ctx.fillText('🛡️ উদ্ভাবন ৩: স্মার্ট রাবার-ব্যান্ড সেফটি বাউন্ডারি (Conformal UQ)', 56, 152);

      ctx.fillStyle = '#cbd5e1';
      ctx.font = '14px monospace';
      ctx.fillText('σ̂(x) = 0.22 + 0.55·r_ω(h,z) + 0.025·|du/dñ| + 0.25·d_KNN(z)', 56, 180);

      // Animated Plot showing Tight Early Band -> Auto-Widening Knee Band
      const px = 56, py = 196, pw = 560, ph = 368;
      drawRoundedRect(ctx, px, py, pw, ph, 12, '#020617', '#334155', 1.5);

      const pts = 90;
      const upperPts = [];
      const lowerPts = [];
      const meanPts = [];

      for (let i = 0; i <= pts; i++) {
        const u = i / pts;
        const sei = 8.5 * Math.pow(u, 0.65);
        const knee = u > 0.52 ? 14.0 * Math.pow((u - 0.52) / 0.48, 2.3) : 0;
        const soh = 100 - sei - knee;
        // Slope |du/dn| increases sharply after u = 0.52
        const slopeWidth = u <= 0.52 ? 1.45 : 1.45 + 3.8 * Math.pow((u - 0.52) / 0.48, 1.4);
        const x = px + 30 + u * (pw - 55);
        const yMean = py + 30 + ((100 - soh) / 24) * (ph - 65);
        const yHalf = (slopeWidth / 24) * (ph - 65) * (0.92 + 0.08 * Math.sin(t * 4));
        meanPts.push([x, yMean]);
        upperPts.push([x, yMean - yHalf]);
        lowerPts.push([x, yMean + yHalf]);
      }

      // Draw Shaded Adaptive Conformal Band
      ctx.beginPath();
      upperPts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      for (let i = lowerPts.length - 1; i >= 0; i--) {
        ctx.lineTo(lowerPts[i][0], lowerPts[i][1]);
      }
      ctx.closePath();
      ctx.fillStyle = 'rgba(16, 185, 129, 0.26)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(52, 211, 153, 0.7)';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Mean Trajectory
      ctx.beginPath();
      meanPts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 3.5;
      ctx.stroke();

      ctx.fillStyle = '#34d399';
      ctx.font = 'bold 15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('✔ শুরুতে চিকন ও শার্প ব্যান্ড (কম ঢাল)', px + 35, py + 115);
      ctx.fillStyle = '#fbbf24';
      ctx.fillText('⚡ হাঁটু ভাঙার সময় ঢাল |du/dñ| বেড়ে স্বয়ংক্রিয়ভাবে চওড়া সতর্কতা!', px + 55, py + 335);

      // Right Panel: Whole-Paper Engineering Improvisations
      ctx.fillStyle = '#c084fc';
      ctx.font = 'bold 20px "Noto Sans Bengali", sans-serif';
      ctx.fillText('⚙️ পুরো পেপারে আমাদের ৪টি বিশেষ কোড ইম্প্রোভাইজেশন', 676, 152);

      const imps = [
        {
          title: '১. Closed-Form Ridge Warm-Start (models.py)',
          desc: 'ট্রেনিং শুরুর আগেই ফিজিক্স বেসিস ও ৩৬-৯৬টি RBF কার্নেলের ওপর গাণিতিক রিজ সলভার (AᵀA + λI)⁻¹Aᵀy চালিয়ে নিখুঁত প্রাথমিক ওজন সেট করা হয়! ফলে মাত্র ১.৫৫ সেকেন্ডে ট্রেনিং শেষ হয়।',
          col: '#10b981'
        },
        {
          title: '২. Cycler Drift রোধে 4·tanh(z/4) Soft-Clipping',
          desc: 'ল্যাবের চার্জার চ্যানেলের অফসেট ও সেন্সর স্পাইক থামাতে Median/IQR স্কেলিং, রোলিং-মিডিয়ান ডিস্পাইকিং এবং কোরিলেশন রেলিভেন্স প্রায়র (Relevance Prior) যুক্ত করা হয়েছে।',
          col: '#38bdf8'
        },
        {
          title: '৩. বিশ্রামকালীন ক্ষমতা পুনরুদ্ধার (Rest Regeneration)',
          desc: 'NASA ব্যাটারি বিশ্রাম পেলে ১-২% ক্ষমতা ফিরে পায়। আমাদের 0.10% সহনশীল Pairwise Sign-Consistency লস স্বাভাবিক পুনরুদ্ধারকে বাধা না দিয়েই নয়েজ দূর করে।',
          col: '#f59e0b'
        },
        {
          title: '৪. ১০০% ডেটা-লিকেজ মুক্ত Out-of-Cell ক্যালিব্রেশন',
          desc: 'টেস্ট ব্যাটারির একটি সাইকেলও ট্রেনিং বা কনফরমাল ক্যালিব্রেশনে দেখা হয় না; সোর্স সেলগুলোকে K=2 ভাগে ভাগ করে সম্পূর্ণ অদেখা সেলের ত্রুটি দিয়ে ব্যান্ড তৈরি হয়।',
          col: '#c084fc'
        }
      ];

      imps.forEach((im, idx) => {
        const iy = 182 + idx * 96;
        drawRoundedRect(ctx, 676, iy, 546, 84, 10, '#020617', im.col, 1.5);
        ctx.fillStyle = im.col;
        ctx.font = 'bold 16px "Noto Sans Bengali", sans-serif';
        ctx.fillText(im.title, 694, iy + 25);

        const words = im.desc.split(' ');
        const mid = Math.ceil(words.length / 2);
        ctx.fillStyle = '#e2e8f0';
        ctx.font = '13.5px "Noto Sans Bengali", sans-serif';
        ctx.fillText(words.slice(0, mid).join(' '), 694, iy + 50);
        ctx.fillText(words.slice(mid).join(' '), 694, iy + 70);
      });
    }

    function renderScene7(ctx, W, H, t, p) {
      // Scene 7: Final 27-Cell Experimental Victory Scoreboard (9,397 Cycles)
      drawRoundedRect(ctx, 36, 114, 1208, 476, 16, 'rgba(15, 23, 42, 0.88)', '#10b981', 2.5);

      ctx.textAlign = 'left';
      ctx.fillStyle = '#10b981';
      ctx.font = 'bold 22px "Noto Sans Bengali", sans-serif';
      ctx.fillText('🏆 ২৭টি আসল বাণিজ্যিক ব্যাটারি (৯,৩৯৭ সাইকেল): রেফারেন্স পেপার বনাম আমাদের EC-PINN-UQ', 58, 152);

      // 4 Hero KPI Cards
      const kpis = [
        { label: 'সামগ্রিক গড় ত্রুটি (27 Cells)', val: '1.30%', sub: 'Wang PINN (1.75%) থেকে ২৫.৮% কম!', col: '#10b981' },
        { label: 'XJTU 2C ফাস্ট-চার্জিং RMSE', val: '0.72%', sub: 'Wang PINN (1.54%) থেকে ৫৩.২% কম!', col: '#38bdf8' },
        { label: 'হাঁটু ভাঙার অঞ্চল (Knee RMSE)', val: '1.70%', sub: 'সব মডেলের মধ্যে সর্বনিম্ন ত্রুটি!', col: '#fbbf24' },
        { label: '৯৫% সেফটি ব্যান্ড কভারেজ', val: '96.8%', sub: 'GPR (82.1%) ব্যর্থ, আমাদের শতভাগ সফল!', col: '#c084fc' }
      ];

      kpis.forEach((k, idx) => {
        const kx = 58 + idx * 295;
        drawRoundedRect(ctx, kx, 172, 278, 118, 12, '#020617', k.col, 2);
        ctx.fillStyle = '#94a3b8';
        ctx.font = 'bold 14px "Noto Sans Bengali", sans-serif';
        ctx.fillText(k.label, kx + 16, 200);

        ctx.fillStyle = k.col;
        ctx.font = 'bold 34px monospace';
        ctx.fillText(k.val, kx + 16, 244);

        ctx.fillStyle = '#e2e8f0';
        ctx.font = '13.5px "Noto Sans Bengali", sans-serif';
        ctx.fillText(k.sub, kx + 16, 272);
      });

      // Left Chart: RMSE Comparison Bar Chart
      drawRoundedRect(ctx, 58, 308, 575, 260, 12, '#020617', '#334155', 1.5);
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 17px "Noto Sans Bengali", sans-serif';
      ctx.fillText('📊 মডেল অনুযায়ী ত্রুটির তুলনা (ছোট বার = বেশি নিখুঁত)', 78, 338);

      const bars = [
        { name: 'Wang (2024) Single-Regime PINN', overall: 1.75, knee: 2.32, c1: '#ef4444' },
        { name: 'BiLSTM (8-Cycle Sequence)', overall: 1.75, knee: 2.27, c1: '#f97316' },
        { name: 'GPR (Gaussian Process)', overall: 1.45, knee: 2.01, c1: '#eab308' },
        { name: 'আমাদের প্রস্তাবিত EC-PINN-UQ', overall: 1.30, knee: 1.70, c1: '#10b981' }
      ];

      bars.forEach((b, idx) => {
        const by = 365 + idx * 50;
        ctx.fillStyle = '#cbd5e1';
        ctx.font = '14px "Noto Sans Bengali", sans-serif';
        ctx.fillText(b.name, 78, by + 15);

        const animScale = Math.min(1, p * 1.4);
        const wOverall = b.overall * 95 * animScale;
        const wKnee = b.knee * 95 * animScale;

        drawRoundedRect(ctx, 315, by, wOverall, 14, 4, b.c1, null);
        drawRoundedRect(ctx, 315, by + 17, wKnee, 12, 4, 'rgba(56, 189, 248, 0.75)', null);

        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 12px monospace';
        ctx.fillText(`RMSE: ${b.overall.toFixed(2)}% | Knee: ${b.knee.toFixed(2)}%`, 322 + Math.max(wOverall, wKnee), by + 18);
      });

      // Right Chart: XJTU 3C RUL Error & Fast Inference Badge
      drawRoundedRect(ctx, 655, 308, 565, 260, 12, '#020617', '#334155', 1.5);
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 17px "Noto Sans Bengali", sans-serif';
      ctx.fillText('⏱️ XJTU 3C ফাস্ট চার্জিংয়ে RUL (বাকি আয়ু) অনুমানের ভুল', 675, 338);

      const rulBars = [
        { name: 'Wang et al. (2024) PINN', cyc: 70.9, col: '#ef4444' },
        { name: 'BiLSTM Sequence Model', cyc: 64.2, col: '#f97316' },
        { name: 'আমাদের EC-PINN-UQ', cyc: 19.1, col: '#10b981' }
      ];

      rulBars.forEach((rb, idx) => {
        const ry = 372 + idx * 48;
        ctx.fillStyle = '#e2e8f0';
        ctx.font = '15px "Noto Sans Bengali", sans-serif';
        ctx.fillText(rb.name, 675, ry + 18);

        const rw = (rb.cyc / 75) * 240 * Math.min(1, p * 1.4);
        drawRoundedRect(ctx, 885, ry + 2, rw, 24, 6, rb.col, null);

        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 14px monospace';
        ctx.fillText(`${rb.cyc} cycles error`, 895 + rw, ry + 19);
      });

      drawRoundedRect(ctx, 675, 512, 525, 42, 8, 'rgba(16, 185, 129, 0.16)', '#10b981', 1.5);
      ctx.fillStyle = '#34d399';
      ctx.font = 'bold 15px "Noto Sans Bengali", sans-serif';
      ctx.fillText('⚡ রিয়েল-টাইম BMS রেডি: ট্রেনিং ১.৫৫ সেকেন্ড/সেল • ইনফারেন্স মাত্র ০.১৫ মিলিসেকেন্ড!', 690, 538);
    }

    // Main Render Dispatcher
    function renderAt(sceneIndex, elapsedSec) {
      const sc = SCENES[sceneIndex];
      const dur = sc.duration_s || 40;
      const progress = Math.min(1, Math.max(0, elapsedSec / dur));
      const W = canvas.width;
      const H = canvas.height;

      drawBackgroundGrid(ctx, W, H, elapsedSec);
      drawTopBanner(ctx, W, sc, progress);

      if (sc.id === 1) renderScene1(ctx, W, H, elapsedSec, progress);
      else if (sc.id === 2) renderScene2(ctx, W, H, elapsedSec, progress);
      else if (sc.id === 3) renderScene3(ctx, W, H, elapsedSec, progress);
      else if (sc.id === 4) renderScene4(ctx, W, H, elapsedSec, progress);
      else if (sc.id === 5) renderScene5(ctx, W, H, elapsedSec, progress);
      else if (sc.id === 6) renderScene6(ctx, W, H, elapsedSec, progress);
      else renderScene7(ctx, W, H, elapsedSec, progress);

      drawBottomCaptionBar(ctx, W, H, sc, progress);
    }

    // Expose deterministic frame stepping hook for headless MP4 rendering
    window.__renderFrameForVideo = function(sceneIdx, elapsedSec) {
      window.__headlessMode = true;
      startOverlay.classList.add('hidden');
      renderAt(sceneIdx, elapsedSec);
    };

    function loop(now) {
      const dt = (now - lastFrameTs) / 1000;
      lastFrameTs = now;

      if (!window.__headlessMode) {
        const sc = SCENES[currentSceneIdx];
        let curT = manualTime;
        if (isPlaying && !audio.paused && !isNaN(audio.currentTime) && audio.currentTime > 0) {
          curT = audio.currentTime;
          manualTime = curT;
        } else if (isPlaying) {
          manualTime += dt;
          curT = manualTime;
          if (curT >= sc.duration_s) {
            if (currentSceneIdx < SCENES.length - 1) {
              loadScene(currentSceneIdx + 1, true);
            } else {
              isPlaying = false;
              updatePlayBtn();
            }
          }
        }
        seekSlider.value = Math.min(1000, Math.floor((curT / sc.duration_s) * 1000));
        timeLabel.textContent = `${formatTime(curT)} / ${formatTime(sc.duration_s)}`;
        renderAt(currentSceneIdx, curT);
      }

      requestAnimationFrame(loop);
    }

    // Initialize first scene
    loadScene(0, false);
    requestAnimationFrame(loop);
  </script>
</body>
</html>
"""

html_out = HTML_TEMPLATE.replace("__SCENES_JSON__", scenes_json_str)
out_html_path = os.path.join(ART_DIR, "paper_01_motion_explainer.html")
with open(out_html_path, "w", encoding="utf-8") as f:
    f.write(html_out)

print("Wrote standalone HTML player to:", out_html_path, "Size:", os.path.getsize(out_html_path))
