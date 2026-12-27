"""Original SaaS-style CSS, interactive waveform HTML builder, and offline JS for Dhwaj Studio.

Zero external CDNs or network requests — all fonts use crisp system geometric stacks.
All dynamic text interpolated into HTML is escaped with html.escape().
Dark theme is the explicit default directly on `body` / `.gradio-container` (zero
reliance on `:root` survival inside Gradio 3.23 CSS scoping); light theme toggles
cleanly via `.dw-light` on both `body` and `.gradio-container`.
"""

from __future__ import annotations

import html
import json
import urllib.parse
from typing import Any

STUDIO_CSS = r"""
/* ── Explicit Theme Tokens (Dark default, .dw-light override) ─────── */
body,
.gradio-container {
  --dw-bg: #0b0e14;
  --dw-surface: #121824;
  --dw-surface-2: #182030;
  --dw-surface-3: #202a3f;
  --dw-border: #2a364c;
  --dw-border-strong: #3b4c6b;
  --dw-text: #eef2f8;
  --dw-text-muted: #a4b1c8;
  --dw-text-dim: #7f8ea8;
  --dw-accent: #6c8cff;
  --dw-accent-2: #22d3ee;
  --dw-accent-soft: rgba(108, 140, 255, 0.16);
  --dw-ok: #34d399;
  --dw-ok-soft: rgba(16, 185, 129, 0.16);
  --dw-warn: #fbbf24;
  --dw-warn-soft: rgba(245, 158, 11, 0.16);
  --dw-err: #f87171;
  --dw-err-soft: rgba(239, 68, 68, 0.16);
  --dw-shadow: 0 10px 28px rgba(0, 0, 0, 0.42);
  --dw-glow: 0 0 0 1px rgba(108, 140, 255, 0.30), 0 10px 28px rgba(108, 140, 255, 0.22);
  --dw-radius: 14px;
  --dw-radius-sm: 10px;

  /* Override Gradio 3.23 native design variables */
  --body-background-fill: #0b0e14;
  --body-text-color: #eef2f8;
  --body-text-color-subdued: #a4b1c8;
  --background-fill-primary: #121824;
  --background-fill-secondary: #182030;
  --block-background-fill: #121824;
  --block-label-background-fill: #182030;
  --block-label-text-color: #a4b1c8;
  --block-title-text-color: #eef2f8;
  --block-border-color: #2a364c;
  --border-color-primary: #2a364c;
  --border-color-accent: #6c8cff;
  --input-background-fill: #182030;
  --input-border-color: #2a364c;
  --input-placeholder-color: #7f8ea8;
  --button-secondary-background-fill: #1b2436;
  --button-secondary-background-fill-hover: #243048;
  --button-secondary-text-color: #eef2f8;
  --button-secondary-border-color: #32415c;
  --checkbox-background-color: #182030;
  --checkbox-border-color: #3b4c6b;
  --color-accent: #6c8cff;
  --color-accent-soft: rgba(108, 140, 255, 0.16);
  --neutral-50: #182030;
  --neutral-100: #1f2839;
  --neutral-200: #2a364c;
  --neutral-300: #3b4c6b;
  --neutral-700: #cbd5e1;
  --neutral-800: #e2e8f0;
  --neutral-900: #eef2f8;

  background-color: #0b0e14 !important;
  color: #eef2f8 !important;
  font-family: "Segoe UI Variable", "Inter", system-ui, -apple-system, BlinkMacSystemFont, sans-serif !important;
  transition: background-color 0.2s ease, color 0.2s ease;
}

body.dw-light,
.gradio-container.dw-light,
body.dw-light .gradio-container {
  --dw-bg: #f1f4f9;
  --dw-surface: #ffffff;
  --dw-surface-2: #f6f8fc;
  --dw-surface-3: #e9eef6;
  --dw-border: #d5dceb;
  --dw-border-strong: #b9c5db;
  --dw-text: #0f172a;
  --dw-text-muted: #475569;
  --dw-text-dim: #64748b;
  --dw-accent: #3b5bdb;
  --dw-accent-2: #0891b2;
  --dw-accent-soft: rgba(59, 91, 219, 0.10);
  --dw-ok: #047857;
  --dw-ok-soft: rgba(5, 150, 105, 0.12);
  --dw-warn: #b45309;
  --dw-warn-soft: rgba(217, 119, 6, 0.12);
  --dw-err: #b91c1c;
  --dw-err-soft: rgba(220, 38, 38, 0.10);
  --dw-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
  --dw-glow: 0 0 0 1px rgba(59, 91, 219, 0.22), 0 8px 22px rgba(59, 91, 219, 0.16);

  --body-background-fill: #f1f4f9;
  --body-text-color: #0f172a;
  --body-text-color-subdued: #475569;
  --background-fill-primary: #ffffff;
  --background-fill-secondary: #f6f8fc;
  --block-background-fill: #ffffff;
  --block-label-background-fill: #f6f8fc;
  --block-label-text-color: #475569;
  --block-title-text-color: #0f172a;
  --block-border-color: #d5dceb;
  --border-color-primary: #d5dceb;
  --border-color-accent: #3b5bdb;
  --input-background-fill: #f8faff;
  --input-border-color: #cbd5e1;
  --input-placeholder-color: #64748b;
  --button-secondary-background-fill: #edf2f9;
  --button-secondary-background-fill-hover: #e2e8f2;
  --button-secondary-text-color: #0f172a;
  --button-secondary-border-color: #cbd5e1;
  --checkbox-background-color: #ffffff;
  --checkbox-border-color: #94a3b8;
  --color-accent: #3b5bdb;
  --color-accent-soft: rgba(59, 91, 219, 0.10);
  --neutral-50: #f8fafc;
  --neutral-100: #f1f5f9;
  --neutral-200: #e2e8f0;
  --neutral-300: #cbd5e1;
  --neutral-700: #334155;
  --neutral-800: #1e293b;
  --neutral-900: #0f172a;

  background-color: #f1f4f9 !important;
  color: #0f172a !important;
}

.gradio-container {
  max-width: 1440px !important;
  margin: 0 auto !important;
  padding: 14px 20px 28px !important;
}

footer { display: none !important; }

/* ── Topbar & Brand Header ────────────────────────────────────────── */
.dw-topbar {
  background: var(--dw-surface) !important;
  border: 1px solid var(--dw-border) !important;
  border-radius: var(--dw-radius) !important;
  padding: 12px 18px !important;
  margin-bottom: 10px !important;
  box-shadow: var(--dw-shadow) !important;
  align-items: center !important;
  gap: 12px !important;
}

.dw-topbar > div,
.dw-topbar .block {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}

.dw-header-inline {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
}

.dw-brand {
  display: flex;
  align-items: center;
  gap: 12px;
}

.dw-logo {
  width: 40px;
  height: 40px;
  border-radius: 12px;
  background: linear-gradient(135deg, #6c8cff, #22d3ee);
  display: grid;
  place-items: center;
  color: #ffffff;
  font-weight: 800;
  font-size: 18px;
  box-shadow: 0 6px 18px rgba(108, 140, 255, 0.35);
  flex-shrink: 0;
}

.dw-title {
  margin: 0;
  font-size: 1.24rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--dw-text);
  line-height: 1.15;
}

.dw-subtitle {
  margin: 2px 0 0;
  font-size: 0.78rem;
  color: var(--dw-text-muted);
}

.dw-badges {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.dw-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 0.73rem;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid var(--dw-border);
  background: var(--dw-surface-2);
  color: var(--dw-text-muted);
  white-space: nowrap;
}

.dw-badge-ok {
  color: var(--dw-ok);
  background: var(--dw-ok-soft);
  border-color: rgba(16, 185, 129, 0.35);
}

.dw-badge-accent {
  color: var(--dw-accent);
  background: var(--dw-accent-soft);
  border-color: rgba(108, 140, 255, 0.35);
}

.dw-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: currentColor;
  animation: dw-pulse 2.2s infinite ease-in-out;
}

@keyframes dw-pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.45; transform: scale(0.82); }
}

@keyframes dw-fade-up {
  from { opacity: 0; transform: translateY(5px); }
  to { opacity: 1; transform: translateY(0); }
}

/* ── Surface Cards ────────────────────────────────────────────────── */
.dw-card {
  background: var(--dw-surface) !important;
  border: 1px solid var(--dw-border) !important;
  border-radius: var(--dw-radius) !important;
  padding: 16px !important;
  box-shadow: var(--dw-shadow) !important;
}

.dw-panel-tight {
  padding: 12px !important;
  background: var(--dw-surface-2) !important;
  border: 1px solid var(--dw-border) !important;
  border-radius: var(--dw-radius-sm) !important;
}

/* ── Gradio Native Widget Contrast Fixes ──────────────────────────── */
.gradio-container .block,
.gradio-container .form,
.gradio-container .panel {
  background: transparent;
  border-color: var(--dw-border) !important;
  box-shadow: none !important;
}

.gradio-container p,
.gradio-container span,
.gradio-container label,
.gradio-container legend,
.gradio-container .label-wrap span {
  color: var(--dw-text-muted);
}

.gradio-container .label-wrap span,
.gradio-container label > span:first-child {
  font-size: 0.80rem !important;
  font-weight: 600 !important;
  color: var(--dw-text) !important;
}

.gradio-container textarea,
.gradio-container input[type="text"],
.gradio-container input[type="number"],
.gradio-container select {
  background: var(--dw-surface-2) !important;
  color: var(--dw-text) !important;
  border: 1px solid var(--dw-border) !important;
  border-radius: var(--dw-radius-sm) !important;
}

.gradio-container textarea::placeholder,
.gradio-container input::placeholder {
  color: var(--dw-text-dim) !important;
}

.gradio-container textarea:focus,
.gradio-container input:focus,
.gradio-container select:focus {
  border-color: var(--dw-accent) !important;
  box-shadow: 0 0 0 3px var(--dw-accent-soft) !important;
  outline: none !important;
}

/* Gradio 3.23 Dropdown menu & clear icon */
.gradio-container ul.options {
  background: var(--dw-surface-2) !important;
  border: 1px solid var(--dw-border-strong) !important;
  color: var(--dw-text) !important;
}

.gradio-container ul.options li {
  color: var(--dw-text) !important;
}

.gradio-container ul.options li:hover,
.gradio-container ul.options li.selected {
  background: var(--dw-accent-soft) !important;
  color: var(--dw-text) !important;
}

.gradio-container .token-remove {
  background: var(--dw-surface-3) !important;
  color: var(--dw-text) !important;
}

.gradio-container .wrap {
  background: var(--dw-surface-2) !important;
  border-color: var(--dw-border) !important;
  color: var(--dw-text) !important;
}

/* Radio pills */
.gradio-container .wrap label {
  background: var(--dw-surface-3) !important;
  border: 1px solid var(--dw-border) !important;
  border-radius: 10px !important;
  color: var(--dw-text) !important;
  transition: all 0.14s ease !important;
}

.gradio-container .wrap label.selected,
.gradio-container .wrap label:has(input:checked) {
  background: var(--dw-accent-soft) !important;
  border-color: var(--dw-accent) !important;
  color: var(--dw-text) !important;
}

/* Accordions & Tabs */
.gradio-container .label-wrap {
  background: var(--dw-surface-2) !important;
  color: var(--dw-text) !important;
  border-radius: var(--dw-radius-sm) !important;
}

.gradio-container .tab-nav {
  border-bottom: 1px solid var(--dw-border) !important;
}

.gradio-container .tab-nav button {
  color: var(--dw-text-muted) !important;
  font-weight: 600 !important;
  font-size: 0.80rem !important;
  background: transparent !important;
}

.gradio-container .tab-nav button.selected {
  color: var(--dw-accent) !important;
  border-bottom: 2px solid var(--dw-accent) !important;
}

.gradio-container .tabitem {
  border: none !important;
  padding: 10px 0 0 !important;
  background: transparent !important;
}

/* Buttons */
.gradio-container button.primary {
  background: linear-gradient(135deg, #6c8cff, #4f6ef7) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: var(--dw-radius-sm) !important;
  font-weight: 650 !important;
  box-shadow: var(--dw-glow) !important;
  transition: transform 0.12s ease, filter 0.12s ease !important;
}

.gradio-container button.primary:hover {
  filter: brightness(1.08) !important;
  transform: translateY(-1px) !important;
}

.gradio-container button.secondary {
  background: var(--dw-surface-3) !important;
  color: var(--dw-text) !important;
  border: 1px solid var(--dw-border-strong) !important;
  border-radius: var(--dw-radius-sm) !important;
  font-weight: 600 !important;
  white-space: nowrap !important;
}

.gradio-container button.secondary:hover {
  border-color: var(--dw-accent) !important;
}

.gradio-container button.stop {
  background: var(--dw-err-soft) !important;
  color: var(--dw-err) !important;
  border: 1px solid rgba(239, 68, 68, 0.40) !important;
  border-radius: var(--dw-radius-sm) !important;
  font-weight: 600 !important;
}

.dw-chip-row button {
  font-size: 0.74rem !important;
  padding: 4px 10px !important;
  min-height: 30px !important;
}

/* ── Script Metadata & ETA ────────────────────────────────────────── */
.dw-script-meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  font-family: "JetBrains Mono", "Cascadia Mono", ui-monospace, monospace;
  font-size: 0.75rem;
  color: var(--dw-text-muted);
  padding: 2px 2px 0;
}

.dw-eta-pill {
  color: var(--dw-accent-2);
  font-weight: 650;
}

.dw-warn-text { color: var(--dw-warn) !important; }

/* ── Status Banner ────────────────────────────────────────────────── */
.dw-status-banner {
  padding: 9px 14px;
  border-radius: var(--dw-radius-sm);
  font-size: 0.82rem;
  font-weight: 500;
  border: 1px solid var(--dw-border);
  background: var(--dw-surface);
  color: var(--dw-text);
  margin-bottom: 10px;
  animation: dw-fade-up 0.18s ease;
}

.dw-status-banner.is-ok {
  background: var(--dw-ok-soft);
  border-color: rgba(16, 185, 129, 0.40);
  color: var(--dw-ok);
}

.dw-status-banner.is-err {
  background: var(--dw-err-soft);
  border-color: rgba(239, 68, 68, 0.40);
  color: var(--dw-err);
}

.dw-status-banner.is-warn {
  background: var(--dw-warn-soft);
  border-color: rgba(245, 158, 11, 0.40);
  color: var(--dw-warn);
}

/* ── Reference Quality Card ───────────────────────────────────────── */
.dw-ref-card {
  background: var(--dw-surface);
  border: 1px solid var(--dw-border);
  border-radius: var(--dw-radius-sm);
  padding: 10px 12px;
  font-size: 0.78rem;
  color: var(--dw-text-muted);
  line-height: 1.45;
}

.dw-ref-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 6px;
}

.dw-ref-stat b {
  display: block;
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 0.86rem;
  color: var(--dw-text);
}

.dw-ref-stat span {
  font-size: 0.68rem;
  color: var(--dw-text-dim);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.dw-warn-banner {
  margin-top: 6px;
  padding: 6px 9px;
  border-radius: 8px;
  background: var(--dw-warn-soft);
  border: 1px solid rgba(245, 158, 11, 0.35);
  color: var(--dw-warn);
  font-size: 0.75rem;
}

.dw-ok-banner {
  margin-top: 4px;
  padding: 5px 9px;
  border-radius: 8px;
  background: var(--dw-ok-soft);
  border: 1px solid rgba(16, 185, 129, 0.30);
  color: var(--dw-ok);
  font-size: 0.75rem;
}

/* ── KPI Strip ────────────────────────────────────────────────────── */
.dw-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin: 10px 0 4px;
  animation: dw-fade-up 0.24s ease;
}

.dw-kpi {
  background: var(--dw-surface-2);
  border: 1px solid var(--dw-border);
  border-radius: var(--dw-radius-sm);
  padding: 10px 12px;
}

.dw-kpi-label {
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--dw-text-dim);
  font-weight: 600;
}

.dw-kpi-val {
  margin-top: 3px;
  font-family: "JetBrains Mono", "Cascadia Mono", ui-monospace, monospace;
  font-size: 1.12rem;
  font-weight: 700;
  color: var(--dw-text);
}

.dw-kpi-sub {
  margin-top: 2px;
  font-size: 0.70rem;
  color: var(--dw-text-muted);
}

/* ── Interactive Waveform & A/B Player ────────────────────────────── */
.dw-player {
  background: var(--dw-surface-2);
  border: 1px solid var(--dw-border);
  border-radius: var(--dw-radius);
  padding: 14px 16px;
}

.dw-player-empty {
  min-height: 126px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 6px;
  color: var(--dw-text-muted);
  border: 1px dashed var(--dw-border-strong);
  border-radius: var(--dw-radius-sm);
  text-align: center;
  padding: 16px;
}

.dw-player-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}

.dw-player-title {
  font-size: 0.90rem;
  font-weight: 700;
  color: var(--dw-text);
}

.dw-ab-switch {
  display: inline-flex;
  background: var(--dw-bg);
  border: 1px solid var(--dw-border);
  border-radius: 999px;
  padding: 2px;
  gap: 2px;
}

.dw-ab-btn {
  border: none;
  background: transparent;
  color: var(--dw-text-muted);
  font-size: 0.73rem;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 999px;
  cursor: pointer;
}

.dw-ab-btn.active {
  background: var(--dw-accent);
  color: #ffffff;
}

.dw-wave-wrap {
  width: 100%;
  height: 86px;
  border-radius: 10px;
  background: var(--dw-bg);
  border: 1px solid var(--dw-border);
  overflow: hidden;
  cursor: pointer;
}

.dw-wave-wrap canvas {
  display: block;
  width: 100%;
  height: 100%;
}

.dw-player-controls {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-top: 10px;
}

.dw-ctrl-group {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.dw-icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 32px;
  padding: 0 11px;
  border-radius: 8px;
  border: 1px solid var(--dw-border-strong);
  background: var(--dw-surface-3);
  color: var(--dw-text);
  font-size: 0.76rem;
  font-weight: 600;
  cursor: pointer;
}

.dw-icon-btn:hover { border-color: var(--dw-accent); }

.dw-icon-btn.primary {
  background: var(--dw-accent);
  border-color: transparent;
  color: #ffffff;
  min-width: 74px;
}

.dw-icon-btn.active {
  background: var(--dw-accent-soft);
  border-color: var(--dw-accent);
  color: var(--dw-accent);
}

.dw-time {
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 0.76rem;
  color: var(--dw-text);
  margin-left: 4px;
}

.dw-dl-link {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 32px;
  padding: 0 12px;
  border-radius: 8px;
  background: var(--dw-ok-soft);
  border: 1px solid rgba(16, 185, 129, 0.40);
  color: var(--dw-ok) !important;
  font-size: 0.76rem;
  font-weight: 650;
  text-decoration: none !important;
}

/* ── Diagnostics Table & Shortcuts ────────────────────────────────── */
.dw-diag-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.80rem;
}

.dw-diag-table th,
.dw-diag-table td {
  padding: 7px 10px;
  border-bottom: 1px solid var(--dw-border);
  text-align: left;
}

.dw-diag-table th {
  color: var(--dw-text-muted);
  font-weight: 600;
  width: 46%;
}

.dw-diag-table td {
  font-family: "JetBrains Mono", ui-monospace, monospace;
  color: var(--dw-text);
}

.dw-shortcuts {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 0.73rem;
  color: var(--dw-text-muted);
  padding-top: 8px;
}

.dw-kbd {
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 0.69rem;
  padding: 2px 6px;
  border-radius: 5px;
  border: 1px solid var(--dw-border-strong);
  background: var(--dw-surface-3);
  color: var(--dw-text);
}

/* ── Responsive Breakpoints ───────────────────────────────────────── */
@media (max-width: 900px) {
  .gradio-container { padding: 10px 10px 24px !important; }
  .dw-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .dw-ref-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .dw-topbar { padding: 10px 12px !important; }
}

@media (max-width: 520px) {
  .dw-player-controls { flex-direction: column; align-items: stretch; }
  .dw-title { font-size: 1.08rem; }
}
"""

STUDIO_INIT_JS = r"""
() => {
  if (!window.__dhwajInitDone) {
    window.__dhwajInitDone = true;

    const saved = (function () {
      try { return localStorage.getItem('dhwaj-theme-v2') || 'dark'; } catch { return 'dark'; }
    })();
    const applyTheme = (t) => {
      const isLight = t === 'light';
      document.body.classList.toggle('dw-light', isLight);
      const gc = document.querySelector('.gradio-container');
      if (gc) gc.classList.toggle('dw-light', isLight);
    };
    applyTheme(saved);
    window.__dhwajApplyTheme = applyTheme;

    window.__dhwajState = {
      track: 'gen',
      audio: null,
      rate: 1.0,
      loop: false,
      raf: null,
      lastGenUrl: null,
      lastRefUrl: null,
      genPeaks: [],
      refPeaks: [],
      dragging: false,
    };

    function getPalette() {
      const light = document.body.classList.contains('dw-light');
      return light
        ? { gen: '#3b5bdb', ref: '#0891b2', dim: '#c8d2e5', playhead: '#0f172a' }
        : { gen: '#7c94ff', ref: '#22d3ee', dim: '#2b374f', playhead: '#f8fafc' };
    }

    function fmtTime(sec) {
      if (!isFinite(sec) || sec < 0) return '0:00';
      const m = Math.floor(sec / 60);
      const s = Math.floor(sec % 60);
      return m + ':' + String(s).padStart(2, '0');
    }

    function drawWave() {
      const st = window.__dhwajState;
      const canvas = document.getElementById('dw-wave-canvas');
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const targetW = Math.round(rect.width * dpr);
      const targetH = Math.round(rect.height * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);

      const peaks = st.track === 'ref' ? st.refPeaks : st.genPeaks;
      const pal = getPalette();
      const activeColor = st.track === 'ref' ? pal.ref : pal.gen;
      const progress = (st.audio && st.audio.duration > 0) ? (st.audio.currentTime / st.audio.duration) : 0;

      if (!peaks || peaks.length === 0) return;
      const n = peaks.length;
      const step = rect.width / n;
      const barW = Math.max(1.5, step * 0.62);
      const mid = rect.height / 2;
      const maxH = rect.height * 0.80;

      for (let i = 0; i < n; i++) {
        const frac = i / n;
        const h = Math.max(3, peaks[i] * maxH);
        const x = i * step + (step - barW) / 2;
        ctx.fillStyle = frac <= progress ? activeColor : pal.dim;
        ctx.fillRect(x, mid - h / 2, barW, h);
      }

      if (progress > 0 && progress <= 1) {
        const px = progress * rect.width;
        ctx.strokeStyle = pal.playhead;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(px, 4);
        ctx.lineTo(px, rect.height - 4);
        ctx.stroke();
      }

      const timeEl = document.getElementById('dw-time-readout');
      if (timeEl && st.audio) {
        timeEl.textContent = fmtTime(st.audio.currentTime) + ' / ' + fmtTime(st.audio.duration || 0);
      }
    }

    function updatePlayBtn() {
      const btn = document.getElementById('dw-play-btn');
      const st = window.__dhwajState;
      if (!btn) return;
      const playing = st.audio && !st.audio.paused;
      btn.textContent = playing ? 'Pause' : 'Play';
      btn.setAttribute('aria-pressed', playing ? 'true' : 'false');
    }

    function loadTrack(track) {
      const root = document.getElementById('dw-player-root');
      if (!root) return;
      const st = window.__dhwajState;
      const url = track === 'ref' ? root.dataset.refUrl : root.dataset.genUrl;
      if (!url) return;
      st.track = track;
      if (!st.audio) {
        st.audio = new Audio();
        st.audio.addEventListener('timeupdate', drawWave);
        st.audio.addEventListener('loadedmetadata', drawWave);
        st.audio.addEventListener('ended', () => { updatePlayBtn(); drawWave(); });
        st.audio.addEventListener('play', () => { updatePlayBtn(); tick(); });
        st.audio.addEventListener('pause', () => { updatePlayBtn(); drawWave(); });
      }
      st.audio.pause();
      st.audio.src = url;
      st.audio.playbackRate = st.rate;
      st.audio.loop = st.loop;
      document.querySelectorAll('.dw-ab-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.track === track);
      });
      const badge = document.getElementById('dw-player-track-title');
      if (badge) {
        badge.textContent = track === 'ref'
          ? (root.dataset.refLabel || 'Reference Audio')
          : (root.dataset.genLabel || 'Generated Speech');
      }
      drawWave();
      updatePlayBtn();
    }

    function tick() {
      const st = window.__dhwajState;
      drawWave();
      if (st.audio && !st.audio.paused) {
        st.raf = requestAnimationFrame(tick);
      }
    }

    function syncPlayerFromDom() {
      const root = document.getElementById('dw-player-root');
      if (!root) return;
      const st = window.__dhwajState;
      const genUrl = root.dataset.genUrl || '';
      const refUrl = root.dataset.refUrl || '';
      if (genUrl === st.lastGenUrl && refUrl === st.lastRefUrl) return;
      st.lastGenUrl = genUrl;
      st.lastRefUrl = refUrl;
      try { st.genPeaks = JSON.parse(root.dataset.genPeaks || '[]'); } catch { st.genPeaks = []; }
      try { st.refPeaks = JSON.parse(root.dataset.refPeaks || '[]'); } catch { st.refPeaks = []; }
      if (genUrl) loadTrack('gen');
      else if (refUrl) loadTrack('ref');
    }

    function seekFromEvent(e) {
      const st = window.__dhwajState;
      const canvas = document.getElementById('dw-wave-canvas');
      if (!canvas || !st.audio || !isFinite(st.audio.duration) || st.audio.duration <= 0) return;
      const rect = canvas.getBoundingClientRect();
      const clientX = (e.touches && e.touches[0]) ? e.touches[0].clientX : e.clientX;
      const frac = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
      st.audio.currentTime = frac * st.audio.duration;
      drawWave();
    }

    document.addEventListener('click', (e) => {
      const t = e.target;
      const st = window.__dhwajState;
      if (t.closest('#dw-play-btn')) {
        if (!st.audio) syncPlayerFromDom();
        if (!st.audio || !st.audio.src) return;
        if (st.audio.paused) st.audio.play().catch(() => {});
        else st.audio.pause();
      } else if (t.closest('#dw-back-btn')) {
        if (st.audio) { st.audio.currentTime = Math.max(0, st.audio.currentTime - 5); drawWave(); }
      } else if (t.closest('#dw-fwd-btn')) {
        if (st.audio && isFinite(st.audio.duration)) {
          st.audio.currentTime = Math.min(st.audio.duration, st.audio.currentTime + 5);
          drawWave();
        }
      } else if (t.closest('#dw-loop-btn')) {
        st.loop = !st.loop;
        if (st.audio) st.audio.loop = st.loop;
        t.closest('#dw-loop-btn').classList.toggle('active', st.loop);
      } else if (t.closest('#dw-rate-btn')) {
        const rates = [0.75, 1.0, 1.25, 1.5];
        st.rate = rates[(rates.indexOf(st.rate) + 1) % rates.length];
        if (st.audio) st.audio.playbackRate = st.rate;
        t.closest('#dw-rate-btn').textContent = st.rate.toFixed(2).replace(/\.00$/, '') + 'x';
      } else if (t.closest('.dw-ab-btn')) {
        loadTrack(t.closest('.dw-ab-btn').dataset.track);
      }
    });

    document.addEventListener('pointerdown', (e) => {
      if (e.target && e.target.id === 'dw-wave-canvas') {
        window.__dhwajState.dragging = true;
        seekFromEvent(e);
      }
    });
    document.addEventListener('pointermove', (e) => {
      if (window.__dhwajState.dragging) seekFromEvent(e);
    });
    document.addEventListener('pointerup', () => {
      window.__dhwajState.dragging = false;
    });

    document.addEventListener('keydown', (e) => {
      const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
      const typing = tag === 'textarea' || tag === 'input' || tag === 'select' || (e.target && e.target.isContentEditable);
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        const btn = document.querySelector('#dw-generate-btn button, button#dw-generate-btn');
        if (btn) { e.preventDefault(); btn.click(); }
      } else if (e.key === 'Escape') {
        const btn = document.querySelector('#dw-cancel-btn button, button#dw-cancel-btn');
        if (btn && !btn.disabled) btn.click();
      } else if (e.code === 'Space' && !typing) {
        const playBtn = document.getElementById('dw-play-btn');
        if (playBtn) { e.preventDefault(); playBtn.click(); }
      }
    });

    window.addEventListener('resize', drawWave);
    window.__dhwajRedrawWave = drawWave;
    const observer = new MutationObserver(() => syncPlayerFromDom());
    observer.observe(document.body, { childList: true, subtree: true });
    syncPlayerFromDom();
  }
  return [];
}
"""

THEME_TOGGLE_JS = r"""
(_currentTheme) => {
  const wasLight = document.body.classList.contains('dw-light');
  const next = wasLight ? 'dark' : 'light';
  const isLight = next === 'light';
  document.body.classList.toggle('dw-light', isLight);
  const gc = document.querySelector('.gradio-container');
  if (gc) gc.classList.toggle('dw-light', isLight);
  try { localStorage.setItem('dhwaj-theme-v2', next); } catch {}
  if (window.__dhwajRedrawWave) setTimeout(window.__dhwajRedrawWave, 40);
  return next;
}
"""


def _file_url(path: str | None) -> str:
    if not path:
        return ""
    return "/file=" + urllib.parse.quote(path.replace("\\", "/"), safe="/:")


def render_header_html(status_text: str = "Local · 127.0.0.1", models_badge: str = "Lazy load") -> str:
    return f"""
    <div class="dw-header-inline" role="banner">
      <div class="dw-brand">
        <div class="dw-logo" aria-hidden="true">ध</div>
        <div>
          <h1 class="dw-title">Dhwaj Voice Studio</h1>
          <p class="dw-subtitle">Local Neural Text-to-Speech &amp; Zero-Shot Voice Cloning · CPU Optimized</p>
        </div>
      </div>
      <div class="dw-badges">
        <span class="dw-badge dw-badge-ok"><span class="dw-dot"></span>{html.escape(status_text)}</span>
        <span class="dw-badge dw-badge-accent">{html.escape(models_badge)}</span>
        <span class="dw-badge">No Cloud Upload</span>
      </div>
    </div>
    """


def render_status_html(message: str, level: str = "info") -> str:
    cls = {"ok": "is-ok", "err": "is-err", "warn": "is-warn"}.get(level, "")
    return f'<div class="dw-status-banner {cls}" role="status" aria-live="polite">{html.escape(message)}</div>'


def render_empty_player_html() -> str:
    return """
    <div id="dw-player-root" class="dw-player" data-gen-url="" data-ref-url="">
      <div class="dw-player-empty">
        <strong style="color:var(--dw-text);font-size:0.92rem;">No audio generated yet</strong>
        <span style="font-size:0.80rem;">Write a script and click <b>Generate Speech</b> (or press <span class="dw-kbd">Ctrl+Enter</span>).<br>Seek on the waveform, adjust playback speed, and A/B compare reference vs clone here.</span>
      </div>
    </div>
    """


def render_waveform_player_html(
    gen_path: str,
    gen_peaks: list[float],
    gen_label: str,
    download_name: str,
    ref_path: str | None = None,
    ref_peaks: list[float] | None = None,
    ref_label: str = "Reference Audio",
) -> str:
    gen_url = html.escape(_file_url(gen_path), quote=True)
    ref_url = html.escape(_file_url(ref_path), quote=True) if ref_path else ""
    gp_json = html.escape(json.dumps(gen_peaks), quote=True)
    rp_json = html.escape(json.dumps(ref_peaks or []), quote=True)
    dl_name = html.escape(download_name, quote=True)
    gl = html.escape(gen_label, quote=True)
    rl = html.escape(ref_label, quote=True)

    ab_html = ""
    if ref_path:
        ab_html = """
        <div class="dw-ab-switch" role="tablist" aria-label="Compare reference and generated audio">
          <button type="button" class="dw-ab-btn" data-track="ref" role="tab">A · Reference</button>
          <button type="button" class="dw-ab-btn active" data-track="gen" role="tab">B · Generated</button>
        </div>
        """

    return f"""
    <div id="dw-player-root" class="dw-player"
         data-gen-url="{gen_url}" data-gen-peaks="{gp_json}" data-gen-label="{gl}"
         data-ref-url="{ref_url}" data-ref-peaks="{rp_json}" data-ref-label="{rl}">
      <div class="dw-player-top">
        <div id="dw-player-track-title" class="dw-player-title">{gl}</div>
        {ab_html}
      </div>
      <div class="dw-wave-wrap" title="Click or drag to seek">
        <canvas id="dw-wave-canvas" aria-label="Interactive audio waveform"></canvas>
      </div>
      <div class="dw-player-controls">
        <div class="dw-ctrl-group">
          <button type="button" id="dw-play-btn" class="dw-icon-btn primary" aria-label="Play or pause">Play</button>
          <button type="button" id="dw-back-btn" class="dw-icon-btn" aria-label="Seek back 5 seconds">-5s</button>
          <button type="button" id="dw-fwd-btn" class="dw-icon-btn" aria-label="Seek forward 5 seconds">+5s</button>
          <button type="button" id="dw-rate-btn" class="dw-icon-btn" aria-label="Playback speed">1x</button>
          <button type="button" id="dw-loop-btn" class="dw-icon-btn" aria-label="Toggle loop">Loop</button>
          <span id="dw-time-readout" class="dw-time">0:00 / 0:00</span>
        </div>
        <a class="dw-dl-link" href="{gen_url}" download="{dl_name}" aria-label="Download WAV file">
          Download WAV
        </a>
      </div>
    </div>
    """


def render_kpi_strip_html(
    latency_s: float,
    audio_s: float,
    rtf: float,
    cosine: float | None = None,
    rms_dbfs: float | None = None,
    backend: str = "",
) -> str:
    fourth_label = "Speaker Cosine" if cosine is not None else "Loudness (RMS)"
    fourth_val = f"{cosine:.3f}" if cosine is not None else (f"{rms_dbfs:.1f} dB" if rms_dbfs is not None else "—")
    fourth_sub = "SV2TTS encoder proxy" if cosine is not None else "Generated speech level"
    rtf_note = "Faster than real-time" if rtf < 1.0 else "Near real-time"
    return f"""
    <div class="dw-kpi-grid" aria-label="Generation metrics">
      <div class="dw-kpi">
        <div class="dw-kpi-label">Latency</div>
        <div class="dw-kpi-val">{latency_s:.2f}s</div>
        <div class="dw-kpi-sub">{html.escape(backend or "CPU · 4 threads")}</div>
      </div>
      <div class="dw-kpi">
        <div class="dw-kpi-label">Audio Duration</div>
        <div class="dw-kpi-val">{audio_s:.2f}s</div>
        <div class="dw-kpi-sub">Synthesized output</div>
      </div>
      <div class="dw-kpi">
        <div class="dw-kpi-label">RTF</div>
        <div class="dw-kpi-val">{rtf:.2f}×</div>
        <div class="dw-kpi-sub">{rtf_note}</div>
      </div>
      <div class="dw-kpi">
        <div class="dw-kpi-label">{fourth_label}</div>
        <div class="dw-kpi-val">{fourth_val}</div>
        <div class="dw-kpi-sub">{fourth_sub}</div>
      </div>
    </div>
    """


def render_ref_quality_html(info: dict[str, Any] | None) -> str:
    if not info:
        return '<div class="dw-ref-card">Upload or record a 5–15 second clear voice sample to inspect its quality before cloning.</div>'
    warnings = info.get("warnings") or []
    if warnings:
        joined = " · ".join(html.escape(w) for w in warnings)
        banner = f'<div class="dw-warn-banner">{joined}</div>'
    else:
        banner = '<div class="dw-ok-banner">Clean reference detected — good duration, level, and headroom for cloning.</div>'
    return f"""
    <div class="dw-ref-card">
      <div class="dw-ref-grid">
        <div class="dw-ref-stat"><b>{info['duration_s']:.1f}s</b><span>Duration</span></div>
        <div class="dw-ref-stat"><b>{info['sample_rate']/1000:.1f} kHz</b><span>Sample Rate</span></div>
        <div class="dw-ref-stat"><b>{info['rms_dbfs']:.1f} dB</b><span>RMS Level</span></div>
        <div class="dw-ref-stat"><b>{info['clipping_pct']:.2f}%</b><span>Clipping</span></div>
      </div>
      {banner}
    </div>
    """


def render_diagnostics_table_html(metrics: dict[str, Any] | None, meta: dict[str, Any] | None) -> str:
    if not metrics or not meta:
        return '<div class="dw-ref-card">Acoustic diagnostics appear after your first generation.</div>'
    rows = [
        ("Engine / Model", str(meta.get("model", ""))),
        ("Backend", str(meta.get("vocoder_backend", "Coqui HiFi-GAN v2"))),
        ("Sample Rate", f"{metrics['sample_rate']:,} Hz"),
        ("Duration", f"{metrics['duration_s']:.2f} s"),
        ("Text Chunks", str(meta.get("chunks", 1))),
        ("RMS Loudness", f"{metrics['rms_dbfs']:.2f} dBFS"),
        ("Peak Amplitude", f"{metrics['peak_amplitude']:.4f}"),
        ("Clipping (≥0.99)", f"{metrics['clipping_pct']:.3f}%"),
        ("Noise Floor (p10)", f"{metrics['noise_floor_dbfs']:.2f} dBFS"),
        ("Dynamic Range", f"{metrics['dynamic_range_db']:.2f} dB"),
        ("Spectral Centroid", f"{metrics['spectral_centroid_hz']:.0f} Hz"),
        ("High-Freq Energy (>4 kHz)", f"{metrics['hf_energy_pct']:.2f}%"),
        ("Silence Frames (<-45 dB)", f"{metrics['silence_pct']:.1f}%"),
        ("Model Cache Hit", "Yes" if meta.get("model_cache_hit") else "No (loaded)"),
    ]
    if meta.get("embedding_cache_hit") is not None:
        rows.append(("Embedding Cache Hit", "Yes" if meta.get("embedding_cache_hit") else "No (computed)"))
    if meta.get("warnings"):
        rows.append(("Warnings", " | ".join(meta["warnings"])))
    trs = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in rows)
    return f'<table class="dw-diag-table" aria-label="Audio diagnostics">{trs}</table>'


def render_script_meta_html(text: str, mode: str, backend_key: str, eta_s: float | None) -> str:
    from audio_utils import MAX_TEXT_CHARS, normalize_text, split_text_chunks
    raw = text or ""
    chars = len(raw)
    cleaned = normalize_text(raw, preserve_paragraphs=True)
    words = len(cleaned.split()) if cleaned else 0
    if mode == "Voice Cloning" and (len(cleaned) > 280 or "\n\n" in cleaned):
        chunks = len(split_text_chunks(cleaned, max_chars=300))
    else:
        chunks = 1 if cleaned else 0
    warn_cls = "dw-warn-text" if chars > MAX_TEXT_CHARS else ""
    eta_text = f"Est. ~{eta_s:.1f}s (warm CPU)" if eta_s is not None else "Est. —"
    return (
        f'<div class="dw-script-meta">'
        f'<span class="{warn_cls}">{chars:,} / {MAX_TEXT_CHARS:,} chars · {words} words · {chunks} chunk{"s" if chunks != 1 else ""}</span>'
        f'<span class="dw-eta-pill">{html.escape(eta_text)}</span>'
        f'</div>'
    )
