"""Real-Time Live Training Monitor Dashboard for Connectome & Baseline PPO.

Serves a zero-dependency, self-contained HTML5 Canvas live dashboard that polls
the training CSV log every 2 seconds and renders 6 real-time diagnostic charts:
  1. Learning Rate (log scale) with frozen-LR warning detection
  2. Max X Progress & Flagpole Wins (X >= 3161)
  3. Raw Reward & Shaped Reward (with Moving Average)
  4. Policy Entropy (exploration vs convergence)
  5. PPO Policy Loss
  6. Critic Value Loss

Usage (standalone while training runs in another terminal):
    .venv\\Scripts\\python scripts/live_training_monitor.py
    .venv\\Scripts\\python scripts/live_training_monitor.py --csv logs/connectome_ppo_v2_metrics.csv --port 8765

Or automatically launched from training via:
    .venv\\Scripts\\python src/ppo_trainer.py --model-type connectome ... --live-plot
"""

from __future__ import annotations

import argparse
import csv
import json
import socket
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO_ROOT / "logs" / "connectome_ppo_v2_metrics.csv"


def parse_metrics_csv(csv_path: Path) -> Dict[str, Any]:
    """Safely parse training metrics CSV, tolerating partial trailing lines during live writes."""
    if not csv_path.exists():
        return {
            "exists": False,
            "csv_path": str(csv_path),
            "count": 0,
            "is_live": False,
            "last_modified_ago_sec": None,
            "data": {},
            "summary": {},
        }

    mtime = csv_path.stat().st_mtime
    ago = max(0.0, time.time() - mtime)
    is_live = ago < 90.0

    iters: List[int] = []
    steps: List[int] = []
    lr: List[float] = []
    raw_r: List[float] = []
    shaped_r: List[float] = []
    max_x: List[float] = []
    ploss: List[float] = []
    vloss: List[float] = []
    ent: List[float] = []
    dur: List[float] = []
    ts: List[str] = []

    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row:
                    continue
                try:
                    it = int(row["iteration"])
                    st = int(row["total_timesteps"])
                    l_v = float(row["lr"])
                    rr = float(row["mean_raw_reward"])
                    sr = float(row["mean_shaped_reward"])
                    mx = float(row["max_x"])
                    pl = float(row["policy_loss"])
                    vl = float(row["value_loss"])
                    en = float(row["entropy"])
                    du = float(row["duration_sec"])
                    t_s = str(row.get("timestamp", ""))
                except (KeyError, ValueError, TypeError):
                    # Skip incomplete line being flushed by trainer
                    continue
                iters.append(it)
                steps.append(st)
                lr.append(l_v)
                raw_r.append(rr)
                shaped_r.append(sr)
                max_x.append(mx)
                ploss.append(pl)
                vloss.append(vl)
                ent.append(en)
                dur.append(du)
                ts.append(t_s)
    except OSError:
        pass

    n = len(iters)
    if n > 0:
        recent_n = min(20, n)
        flagpoles = sum(1 for x in max_x if x >= 3161)
        summary = {
            "latest_iter": iters[-1],
            "latest_steps": steps[-1],
            "latest_lr": lr[-1],
            "lr_frozen": lr[-1] <= 1e-6,
            "latest_raw_r": raw_r[-1],
            "recent_raw_r": round(sum(raw_r[-recent_n:]) / recent_n, 2),
            "latest_shaped_r": shaped_r[-1],
            "recent_shaped_r": round(sum(shaped_r[-recent_n:]) / recent_n, 2),
            "latest_max_x": max_x[-1],
            "peak_max_x": max(max_x),
            "recent_max_x": round(sum(max_x[-recent_n:]) / recent_n, 1),
            "flagpoles": flagpoles,
            "latest_ploss": ploss[-1],
            "latest_vloss": vloss[-1],
            "latest_ent": ent[-1],
            "avg_sec_per_iter": round(sum(dur[-recent_n:]) / recent_n, 1),
            "total_hours": round(sum(dur) / 3600.0, 2),
            "latest_timestamp": ts[-1],
        }
    else:
        summary = {}

    return {
        "exists": True,
        "csv_path": str(csv_path),
        "count": n,
        "is_live": is_live,
        "last_modified_ago_sec": round(ago, 1),
        "summary": summary,
        "data": {
            "iter": iters,
            "steps": steps,
            "lr": lr,
            "raw_r": raw_r,
            "shaped_r": shaped_r,
            "max_x": max_x,
            "ploss": ploss,
            "vloss": vloss,
            "ent": ent,
            "dur": dur,
        },
    }


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Live Training Monitor — Connectome PPO</title>
<style>
  :root {
    --bg: #0b0d13;
    --panel: #131722;
    --panel-2: #1a2030;
    --border: rgba(255, 255, 255, 0.08);
    --text: #eceff4;
    --muted: #8b95a7;
    --cyan: #56d4ff;
    --green: #4ade80;
    --amber: #fbbf24;
    --pink: #f472b6;
    --purple: #a78bfa;
    --red: #f87171;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    padding: 18px 22px 28px;
    line-height: 1.4;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }
  .title-block h1 {
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .title-block .sub {
    color: var(--muted);
    font-size: 0.8rem;
    margin-top: 3px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }
  .badge.live { background: rgba(74, 222, 128, 0.14); color: var(--green); border: 1px solid rgba(74, 222, 128, 0.35); }
  .badge.idle { background: rgba(139, 149, 167, 0.14); color: var(--muted); border: 1px solid rgba(139, 149, 167, 0.3); }
  .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: currentColor;
  }
  .badge.live .dot { animation: pulse 1.4s infinite; }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.8); }
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .btn-group {
    display: inline-flex;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }
  .btn-group button {
    background: transparent;
    color: var(--muted);
    border: none;
    padding: 6px 11px;
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .btn-group button:hover { color: var(--text); background: rgba(255,255,255,0.04); }
  .btn-group button.active { background: #263149; color: var(--cyan); }
  .toggle-btn {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
  }
  .toggle-btn.active { border-color: rgba(86, 212, 255, 0.45); color: var(--cyan); }

  #alert-banner {
    display: none;
    background: rgba(248, 113, 113, 0.12);
    border: 1px solid rgba(248, 113, 113, 0.45);
    color: #fecaca;
    padding: 10px 14px;
    border-radius: 10px;
    margin-bottom: 14px;
    font-size: 0.86rem;
  }

  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 14px;
  }
  .kpi .label {
    font-size: 0.72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .kpi .val {
    font-size: 1.28rem;
    font-weight: 700;
    margin-top: 3px;
    font-variant-numeric: tabular-nums;
  }
  .kpi .hint {
    font-size: 0.73rem;
    color: var(--muted);
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
  }

  .charts-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }
  @media (max-width: 1020px) {
    .charts-grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px 10px;
    position: relative;
  }
  .card-hdr {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 8px;
    gap: 8px;
  }
  .card-title {
    font-size: 0.9rem;
    font-weight: 700;
  }
  .card-legend {
    font-size: 0.73rem;
    color: var(--muted);
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .leg-swatch { width: 10px; height: 3px; border-radius: 2px; display: inline-block; }
  .canvas-wrap {
    position: relative;
    width: 100%;
    height: 240px;
  }
  canvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(15, 19, 30, 0.96);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 0.76rem;
    color: var(--text);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
    z-index: 999;
    display: none;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  footer {
    margin-top: 14px;
    text-align: center;
    font-size: 0.75rem;
    color: var(--muted);
  }
</style>
</head>
<body>
  <header>
    <div class="title-block">
      <h1>
        Connectome PPO — Live Training Monitor
        <span id="status-badge" class="badge idle"><span class="dot"></span><span id="status-text">CONNECTING</span></span>
      </h1>
      <div class="sub" id="csv-label">Loading metrics...</div>
    </div>
    <div class="controls">
      <div class="btn-group" id="window-btns">
        <button data-win="0" class="active">All</button>
        <button data-win="500">Last 500</button>
        <button data-win="200">Last 200</button>
        <button data-win="50">Last 50</button>
      </div>
      <button id="ma-toggle" class="toggle-btn active">MA-20: ON</button>
      <button id="pause-toggle" class="toggle-btn">Auto-Refresh: 2s</button>
    </div>
  </header>

  <div id="alert-banner">
    <strong>LR Frozen Warning:</strong> Learning Rate is currently <code>&lt;= 1e-6</code>. Weight updates are effectively halted. Restart training with <code>--lr 1e-4 --resume</code> to resume learning.
  </div>

  <section class="kpi-grid">
    <div class="kpi"><div class="label">Iteration / Steps</div><div class="val" id="k-steps">—</div><div class="hint" id="k-iter">—</div></div>
    <div class="kpi"><div class="label">Learning Rate</div><div class="val" id="k-lr" style="color:var(--cyan)">—</div><div class="hint" id="k-lr-note">—</div></div>
    <div class="kpi"><div class="label">Max X (Recent / Peak)</div><div class="val" id="k-x" style="color:var(--green)">—</div><div class="hint" id="k-flags">—</div></div>
    <div class="kpi"><div class="label">Raw / Shaped Reward</div><div class="val" id="k-rew" style="color:var(--amber)">—</div><div class="hint" id="k-rew-sub">Last 20 avg</div></div>
    <div class="kpi"><div class="label">Policy Entropy</div><div class="val" id="k-ent" style="color:var(--purple)">—</div><div class="hint">Max ln(5) = 1.609</div></div>
    <div class="kpi"><div class="label">V-Loss / P-Loss</div><div class="val" id="k-loss" style="color:var(--pink)">—</div><div class="hint" id="k-speed">—</div></div>
  </section>

  <section class="charts-grid">
    <div class="card">
      <div class="card-hdr">
        <div class="card-title">1. Learning Rate (Log Scale)</div>
        <div class="card-legend">
          <span class="leg-item"><span class="leg-swatch" style="background:var(--cyan)"></span>LR</span>
          <span class="leg-item"><span class="leg-swatch" style="background:var(--amber)"></span>Healthy 1e-5</span>
        </div>
      </div>
      <div class="canvas-wrap"><canvas id="c-lr"></canvas></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div class="card-title">2. Max X Progress &amp; Flagpole Wins</div>
        <div class="card-legend">
          <span class="leg-item"><span class="leg-swatch" style="background:var(--green)"></span>Max X</span>
          <span class="leg-item"><span class="leg-swatch" style="background:var(--amber)"></span>Flagpole (3161)</span>
        </div>
      </div>
      <div class="canvas-wrap"><canvas id="c-x"></canvas></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div class="card-title">3. Raw Reward &amp; Shaped Reward</div>
        <div class="card-legend">
          <span class="leg-item"><span class="leg-swatch" style="background:var(--amber)"></span>RawR (Left)</span>
          <span class="leg-item"><span class="leg-swatch" style="background:var(--pink)"></span>ShapedR (Right)</span>
        </div>
      </div>
      <div class="canvas-wrap"><canvas id="c-rew"></canvas></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div class="card-title">4. Policy Entropy</div>
        <div class="card-legend">
          <span class="leg-item"><span class="leg-swatch" style="background:var(--purple)"></span>Entropy (nats)</span>
        </div>
      </div>
      <div class="canvas-wrap"><canvas id="c-ent"></canvas></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div class="card-title">5. PPO Policy Loss</div>
        <div class="card-legend">
          <span class="leg-item"><span class="leg-swatch" style="background:var(--red)"></span>P-Loss</span>
        </div>
      </div>
      <div class="canvas-wrap"><canvas id="c-ploss"></canvas></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div class="card-title">6. Critic Value Loss</div>
        <div class="card-legend">
          <span class="leg-item"><span class="leg-swatch" style="background:#fde047"></span>V-Loss</span>
        </div>
      </div>
      <div class="canvas-wrap"><canvas id="c-vloss"></canvas></div>
    </div>
  </section>

  <div class="tooltip" id="tooltip"></div>
  <footer id="footer-info">Polling /api/metrics every 2 seconds · Zero-dependency HTML5 Canvas</footer>

<script>
let state = { payload: null, win: 0, showMA: true, paused: false, hoverIdx: null };

function movingAvg(arr, w) {
  const out = new Array(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    sum += arr[i];
    if (i >= w) sum -= arr[i - w];
    out[i] = sum / Math.min(i + 1, w);
  }
  return out;
}

function sliceArr(arr, win) {
  if (!win || win <= 0 || arr.length <= win) return arr;
  return arr.slice(arr.length - win);
}

function fmtSteps(s) {
  if (s >= 1e6) return (s / 1e6).toFixed(2) + "M";
  if (s >= 1e3) return (s / 1e3).toFixed(0) + "k";
  return String(s);
}

function drawChart(canvasId, cfg) {
  const canvas = document.getElementById(canvasId);
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(200, Math.floor(rect.width));
  const H = Math.max(160, Math.floor(rect.height));
  if (canvas.width !== Math.floor(W * dpr) || canvas.height !== Math.floor(H * dpr)) {
    canvas.width = Math.floor(W * dpr);
    canvas.height = Math.floor(H * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 54, r: cfg.rightSeries ? 48 : 14, t: 10, b: 26 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const xs = cfg.x;
  const ys = cfg.y;
  if (!xs || xs.length === 0) {
    ctx.fillStyle = "#8b95a7";
    ctx.font = "13px sans-serif";
    ctx.fillText("Waiting for training data...", pad.l + 10, pad.t + 30);
    return;
  }

  const xMin = xs[0], xMax = Math.max(xs[xs.length - 1], xMin + 1);
  const toX = v => pad.l + ((v - xMin) / (xMax - xMin)) * pw;

  // Compute Y bounds
  const transformY = cfg.log ? (v => Math.log10(Math.max(v, 1e-9))) : (v => v);
  let yVals = ys.map(transformY);
  let yMin = Math.min(...yVals), yMax = Math.max(...yVals);
  if (cfg.refLines) {
    for (const rl of cfg.refLines) {
      const rv = transformY(rl.val);
      if (rl.includeInBounds) {
        yMin = Math.min(yMin, rv);
        yMax = Math.max(yMax, rv);
      }
    }
  }
  if (Math.abs(yMax - yMin) < 1e-9) { yMin -= 1; yMax += 1; }
  const yPad = (yMax - yMin) * 0.08;
  yMin -= yPad; yMax += yPad;
  const toY = v => pad.t + ph - ((transformY(v) - yMin) / (yMax - yMin)) * ph;

  // Shade frozen LR zones if provided
  if (cfg.frozenMask) {
    ctx.fillStyle = "rgba(248, 113, 113, 0.09)";
    let inZone = false, zStart = 0;
    for (let i = 0; i < xs.length; i++) {
      if (cfg.frozenMask[i] && !inZone) { inZone = true; zStart = toX(xs[i]); }
      else if (!cfg.frozenMask[i] && inZone) {
        inZone = false;
        ctx.fillRect(zStart, pad.t, Math.max(1, toX(xs[i]) - zStart), ph);
      }
    }
    if (inZone) ctx.fillRect(zStart, pad.t, Math.max(1, toX(xs[xs.length - 1]) - zStart), ph);
  }

  // Grid lines
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  ctx.font = "10.5px ui-monospace, monospace";
  ctx.fillStyle = "#8b95a7";
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const frac = i / yTicks;
    const py = pad.t + ph * (1 - frac);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    const val = yMin + frac * (yMax - yMin);
    const lbl = cfg.log ? Math.pow(10, val).toExponential(0) : (Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(2));
    ctx.textAlign = "right";
    ctx.fillText(lbl, pad.l - 6, py + 3.5);
  }
  const xTicks = 5;
  for (let i = 0; i <= xTicks; i++) {
    const frac = i / xTicks;
    const px = pad.l + pw * frac;
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
    const xv = xMin + frac * (xMax - xMin);
    ctx.textAlign = "center";
    ctx.fillText(fmtSteps(xv), px, H - 8);
  }

  // Reference lines
  if (cfg.refLines) {
    for (const rl of cfg.refLines) {
      const py = toY(rl.val);
      if (py >= pad.t && py <= pad.t + ph) {
        ctx.save();
        ctx.strokeStyle = rl.color;
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.1;
        ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
        ctx.restore();
      }
    }
  }

  // Raw series
  ctx.save();
  ctx.strokeStyle = cfg.color;
  ctx.globalAlpha = (state.showMA && cfg.ma) ? 0.25 : 0.95;
  ctx.lineWidth = (state.showMA && cfg.ma) ? 1.0 : 1.9;
  ctx.beginPath();
  for (let i = 0; i < xs.length; i++) {
    const px = toX(xs[i]), py = toY(ys[i]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();

  // Moving average series
  if (state.showMA && cfg.ma) {
    const ma = movingAvg(ys, 20);
    ctx.strokeStyle = cfg.color;
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {
      const px = toX(xs[i]), py = toY(ma[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  // Optional right-axis series (e.g., Shaped Reward)
  if (cfg.rightSeries) {
    const rs = state.showMA ? movingAvg(cfg.rightSeries, 20) : cfg.rightSeries;
    let rMin = Math.min(...rs), rMax = Math.max(...rs);
    if (Math.abs(rMax - rMin) < 1e-9) { rMin -= 1; rMax += 1; }
    const rPad = (rMax - rMin) * 0.08;
    rMin -= rPad; rMax += rPad;
    const toRY = v => pad.t + ph - ((v - rMin) / (rMax - rMin)) * ph;

    ctx.strokeStyle = cfg.rightColor;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {
      const px = toX(xs[i]), py = toRY(rs[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    ctx.fillStyle = cfg.rightColor;
    ctx.textAlign = "left";
    for (let i = 0; i <= 3; i++) {
      const frac = i / 3;
      const py = pad.t + ph * (1 - frac);
      const val = rMin + frac * (rMax - rMin);
      ctx.fillText(val.toFixed(0), pad.l + pw + 6, py + 3.5);
    }
  }

  // Flagpole star markers
  if (cfg.flagThreshold) {
    ctx.fillStyle = "#fde047";
    ctx.strokeStyle = "#f472b6";
    ctx.lineWidth = 1.2;
    for (let i = 0; i < xs.length; i++) {
      if (ys[i] >= cfg.flagThreshold) {
        const px = toX(xs[i]), py = toY(ys[i]);
        ctx.beginPath();
        ctx.arc(px, py, 4.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
  }

  // Synchronized hover crosshair
  if (state.hoverIdx !== null && state.hoverIdx >= 0 && state.hoverIdx < xs.length) {
    const hx = toX(xs[state.hoverIdx]);
    const hy = toY(ys[state.hoverIdx]);
    ctx.save();
    ctx.strokeStyle = "rgba(255,255,255,0.35)";
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + ph); ctx.stroke();
    ctx.restore();

    ctx.fillStyle = cfg.color;
    ctx.beginPath(); ctx.arc(hx, hy, 4, 0, Math.PI * 2); ctx.fill();
  }

  canvas._meta = { pad, pw, xMin, xMax, xs };
}

function renderAll() {
  const p = state.payload;
  if (!p || !p.exists) return;

  // Badge
  const badge = document.getElementById("status-badge");
  const stTxt = document.getElementById("status-text");
  if (p.is_live) {
    badge.className = "badge live";
    stTxt.textContent = "TRAINING LIVE";
  } else {
    badge.className = "badge idle";
    stTxt.textContent = "IDLE (" + (p.last_modified_ago_sec != null ? Math.round(p.last_modified_ago_sec) + "s ago" : "no file") + ")";
  }
  document.getElementById("csv-label").textContent = p.csv_path + "  ·  " + p.count.toLocaleString() + " rows";

  const s = p.summary || {};
  const alertEl = document.getElementById("alert-banner");
  alertEl.style.display = s.lr_frozen ? "block" : "none";

  if (p.count > 0) {
    document.getElementById("k-steps").textContent = s.latest_steps.toLocaleString();
    document.getElementById("k-iter").textContent = "Iter " + s.latest_iter.toLocaleString() + " · " + s.total_hours + "h total";
    document.getElementById("k-lr").textContent = s.latest_lr.toExponential(2);
    document.getElementById("k-lr").style.color = s.lr_frozen ? "var(--red)" : "var(--cyan)";
    document.getElementById("k-lr-note").textContent = s.lr_frozen ? "FROZEN (<= 1e-6)" : "Active learning";
    document.getElementById("k-x").textContent = s.recent_max_x + " / " + Math.round(s.peak_max_x);
    document.getElementById("k-flags").textContent = "Flagpoles (>=3161): " + s.flagpoles + "x";
    document.getElementById("k-rew").textContent = s.recent_raw_r + " / " + s.recent_shaped_r;
    document.getElementById("k-ent").textContent = s.latest_ent.toFixed(3);
    document.getElementById("k-loss").textContent = s.latest_vloss.toFixed(1) + " / " + s.latest_ploss.toFixed(4);
    document.getElementById("k-speed").textContent = s.avg_sec_per_iter + "s / iter (last 20)";
  }

  const d = p.data;
  const steps = sliceArr(d.steps || [], state.win);
  const lr = sliceArr(d.lr || [], state.win);
  const max_x = sliceArr(d.max_x || [], state.win);
  const raw_r = sliceArr(d.raw_r || [], state.win);
  const shaped_r = sliceArr(d.shaped_r || [], state.win);
  const ent = sliceArr(d.ent || [], state.win);
  const ploss = sliceArr(d.ploss || [], state.win);
  const vloss = sliceArr(d.vloss || [], state.win);
  const frozenMask = lr.map(v => v <= 1e-6);

  drawChart("c-lr", {
    x: steps, y: lr, color: "#56d4ff", log: true, ma: false, frozenMask,
    refLines: [{ val: 1e-5, color: "#fbbf24", includeInBounds: true }]
  });
  drawChart("c-x", {
    x: steps, y: max_x, color: "#4ade80", ma: true, frozenMask, flagThreshold: 3161,
    refLines: [
      { val: 3161, color: "#fbbf24", includeInBounds: false },
      { val: 1138, color: "#a78bfa", includeInBounds: false }
    ]
  });
  drawChart("c-rew", {
    x: steps, y: raw_r, color: "#fbbf24", ma: true, frozenMask,
    rightSeries: shaped_r, rightColor: "#f472b6"
  });
  drawChart("c-ent", {
    x: steps, y: ent, color: "#a78bfa", ma: true, frozenMask,
    refLines: [{ val: Math.log(5), color: "#64748b", includeInBounds: false }]
  });
  drawChart("c-ploss", {
    x: steps, y: ploss, color: "#f87171", ma: true, frozenMask,
    refLines: [{ val: 0, color: "#64748b", includeInBounds: true }]
  });
  drawChart("c-vloss", {
    x: steps, y: vloss, color: "#fde047", ma: true, frozenMask
  });
}

async function poll() {
  if (state.paused) return;
  try {
    const res = await fetch("/api/metrics", { cache: "no-store" });
    state.payload = await res.json();
    renderAll();
  } catch (e) {
    document.getElementById("status-text").textContent = "DISCONNECTED";
  }
}

// Controls
document.querySelectorAll("#window-btns button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#window-btns button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.win = Number(btn.dataset.win);
    state.hoverIdx = null;
    renderAll();
  });
});

document.getElementById("ma-toggle").addEventListener("click", e => {
  state.showMA = !state.showMA;
  e.target.textContent = "MA-20: " + (state.showMA ? "ON" : "OFF");
  e.target.classList.toggle("active", state.showMA);
  renderAll();
});

document.getElementById("pause-toggle").addEventListener("click", e => {
  state.paused = !state.paused;
  e.target.textContent = state.paused ? "Paused" : "Auto-Refresh: 2s";
  e.target.classList.toggle("active", !state.paused);
  if (!state.paused) poll();
});

// Synchronized hover tooltip across all 6 canvases
const tooltip = document.getElementById("tooltip");
document.querySelectorAll("canvas").forEach(cv => {
  cv.addEventListener("mousemove", ev => {
    const m = cv._meta;
    if (!m || !state.payload || !state.payload.data || !m.xs.length) return;
    const rect = cv.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const frac = Math.max(0, Math.min(1, (mx - m.pad.l) / m.pw));
    const idx = Math.round(frac * (m.xs.length - 1));
    state.hoverIdx = idx;
    renderAll();

    const d = state.payload.data;
    const offset = d.steps.length - m.xs.length;
    const gi = offset + idx;
    tooltip.innerHTML =
      `<b>Iter ${d.iter[gi].toLocaleString()}</b> · Steps ${d.steps[gi].toLocaleString()}<br>` +
      `LR: <span style="color:#56d4ff">${d.lr[gi].toExponential(2)}</span> · Max X: <span style="color:#4ade80">${d.max_x[gi]}</span><br>` +
      `RawR: <span style="color:#fbbf24">${d.raw_r[gi].toFixed(1)}</span> · ShapedR: <span style="color:#f472b6">${d.shaped_r[gi].toFixed(1)}</span><br>` +
      `P-Loss: <span style="color:#f87171">${d.ploss[gi].toFixed(4)}</span> · V-Loss: <span style="color:#fde047">${d.vloss[gi].toFixed(1)}</span> · Ent: <span style="color:#a78bfa">${d.ent[gi].toFixed(3)}</span>`;
    tooltip.style.display = "block";
    tooltip.style.left = Math.min(window.innerWidth - 260, ev.clientX + 14) + "px";
    tooltip.style.top = Math.min(window.innerHeight - 100, ev.clientY + 14) + "px";
  });
  cv.addEventListener("mouseleave", () => {
    state.hoverIdx = null;
    tooltip.style.display = "none";
    renderAll();
  });
});

window.addEventListener("resize", renderAll);
poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"""


def _make_handler(csv_path: Path):
    class MonitorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Silence noisy HTTP request logs in the training terminal
            return

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/metrics"):
                payload = parse_metrics_csv(csv_path)
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    return MonitorHandler


def _find_free_port(preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


def start_live_monitor_thread(
    csv_path: Path,
    port: int = 8765,
    open_browser: bool = True,
) -> tuple[ThreadingHTTPServer, str]:
    """Start the live training monitor in a background daemon thread."""
    chosen_port = _find_free_port(port)
    server = ThreadingHTTPServer(("127.0.0.1", chosen_port), _make_handler(Path(csv_path)))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{chosen_port}"
    print(f"[LiveMonitor] Real-time dashboard running at {url} (watching {csv_path})")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    return server, url


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Time Live Training Monitor Dashboard")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV), help="Path to PPO metrics CSV")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    chosen_port = _find_free_port(args.port)
    server = ThreadingHTTPServer(("127.0.0.1", chosen_port), _make_handler(csv_path))
    url = f"http://127.0.0.1:{chosen_port}"
    print(f"Live Training Monitor running at {url}")
    print(f"Watching CSV: {csv_path}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLive Training Monitor stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
