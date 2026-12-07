"""
theme.py — Module 20: Professional Gradio Web Application
Medical AI Platform — Dual Dark/Light Medical Dashboard Theme, Centered Layout & Animations.
"""

from __future__ import annotations

try:
    import gradio as gr
    GRADIO_AVAILABLE = True
except ImportError:
    GRADIO_AVAILABLE = False


THEME_HEAD_HTML = """
<script>
(function () {
  var KEY = 'med_ai_theme';
  function getInitialTheme() {
    try {
      var saved = window.localStorage.getItem(KEY);
      if (saved === 'light' || saved === 'dark') return saved;
    } catch (e) {}
    return 'dark';
  }
  function applyTheme(theme) {
    var t = theme === 'light' ? 'light' : 'dark';
    var root = document.documentElement;
    root.setAttribute('data-theme', t);
    root.style.colorScheme = t;
    if (document.body) {
      document.body.setAttribute('data-theme', t);
      if (t === 'dark') {
        document.body.classList.add('dark');
      } else {
        document.body.classList.remove('dark');
      }
    }
    var btn = document.getElementById('med-theme-toggle');
    if (btn) {
      var icon = btn.querySelector('.theme-toggle-icon');
      var label = btn.querySelector('.theme-toggle-label');
      if (icon) icon.textContent = t === 'dark' ? '☀️' : '🌙';
      if (label) label.textContent = t === 'dark' ? 'Light Mode' : 'Dark Mode';
      btn.setAttribute('aria-pressed', t === 'light' ? 'true' : 'false');
      btn.setAttribute('title', t === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode');
    }
  }
  window.__applyMedTheme = applyTheme;
  window.__toggleMedTheme = function () {
    var current = document.documentElement.getAttribute('data-theme') || getInitialTheme();
    var next = current === 'dark' ? 'light' : 'dark';
    try {
      window.localStorage.setItem(KEY, next);
    } catch (e) {}
    applyTheme(next);
  };
  applyTheme(getInitialTheme());
  document.addEventListener('DOMContentLoaded', function () {
    applyTheme(getInitialTheme());
  });
})();
</script>
"""


THEME_JS = """
() => {
  const KEY = 'med_ai_theme';
  function currentTheme() {
    try {
      const saved = window.localStorage.getItem(KEY);
      if (saved === 'light' || saved === 'dark') return saved;
    } catch (e) {}
    return 'dark';
  }
  if (window.__applyMedTheme) {
    window.__applyMedTheme(currentTheme());
  }
  if (!window.__medThemeDelegated) {
    window.__medThemeDelegated = true;
    document.addEventListener('click', (ev) => {
      const btn = ev.target && ev.target.closest ? ev.target.closest('#med-theme-toggle') : null;
      if (btn && window.__toggleMedTheme) {
        ev.preventDefault();
        window.__toggleMedTheme();
      }
    });
  }
}
"""


MEDICAL_CSS = """
/* ═══════════════════════════════════════════════════════════════════
   0. GOOGLE FONTS
═══════════════════════════════════════════════════════════════════ */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap');

/* ═══════════════════════════════════════════════════════════════════
   1. DESIGN TOKENS — DARK (DEFAULT) & LIGHT THEMES
═══════════════════════════════════════════════════════════════════ */
:root,
:root[data-theme="dark"] {
    --bg-page: #0a0f1e;
    --bg-surface: #0d1b2e;
    --bg-elevated: #0f172a;
    --bg-subtle: #13233a;
    --bg-header: rgba(8, 13, 27, 0.92);
    --bg-footer: #020617;
    --bg-hover: #132c4a;
    --bg-track: #1e293b;

    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;

    --accent: #0ea5e9;
    --accent-hover: #0284c7;
    --accent-light: #38bdf8;
    --accent-soft: rgba(14, 165, 233, 0.14);

    --emerald: #10b981;
    --emerald-dark: #059669;
    --amber: #f59e0b;
    --red-500: #ef4444;
    --red-400: #f87171;
    --purple: #7c3aed;
    --purple-light: #a78bfa;

    --badge-success-text: #34d399;
    --badge-warning-text: #fbbf24;
    --badge-danger-text: #f87171;
    --badge-info-text: #38bdf8;
    --badge-purple-text: #a78bfa;

    --border-color: #1e3a5f;
    --card-border: #1a3a5c;
    --row-divider: rgba(30, 58, 95, 0.5);

    --shadow: 0 4px 24px rgba(0, 0, 0, 0.45);
    --shadow-card: 0 4px 20px rgba(2, 6, 23, 0.35);
    --shadow-glow: 0 0 36px rgba(14, 165, 233, 0.14);

    --gradient-1: linear-gradient(135deg, #0ea5e9 0%, #22d3ee 100%);
    --gradient-2: linear-gradient(135deg, #10b981 0%, #0ea5e9 100%);
    --gradient-3: linear-gradient(135deg, #7c3aed 0%, #0ea5e9 100%);
    --gradient-hero: linear-gradient(160deg, #060b19 0%, #0a1224 55%, #0d1b2e 100%);
    --hero-title-gradient: linear-gradient(135deg, #f8fafc 35%, #38bdf8 100%);

    --report-banner-bg: linear-gradient(90deg, #0f172a, #1e293b);
    --report-banner-label: #fbbf24;
    --report-banner-value: #f8fafc;

    /* Legacy token aliases */
    --navy-950: #020617;
    --navy-900: #0a0f1e;
    --navy-800: #0f172a;
    --navy-700: #1e293b;
    --navy-600: #334155;
    --med-blue: #0ea5e9;
    --med-blue-dark: #0284c7;
    --med-blue-light: #38bdf8;
    --cyan-400: #22d3ee;
    --cyan-300: #67e8f9;
    --white: #f8fafc;
    --card-bg: #0d1b2e;
    --card-bg-2: rgba(13, 27, 46, 0.95);
    --hover-bg: #132c4a;
    --glass-bg: rgba(14, 165, 233, 0.04);

    --radius: 12px;
    --radius-lg: 16px;
    --radius-xl: 24px;
    --transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    --transition-slow: all 0.5s cubic-bezier(0.4, 0, 0.2, 1);

    /* Gradio theme variable overrides */
    --body-background-fill: #0a0f1e;
    --background-fill-primary: #0d1b2e;
    --background-fill-secondary: #0f172a;
    --block-background-fill: #0d1b2e;
    --block-border-color: #1a3a5c;
    --block-label-background-fill: #0f172a;
    --block-label-text-color: #cbd5e1;
    --block-title-text-color: #f8fafc;
    --body-text-color: #f8fafc;
    --body-text-color-subdued: #94a3b8;
    --input-background-fill: #0f172a;
    --input-border-color: #1a3a5c;
    --border-color-primary: #1e3a5f;
    --panel-background-fill: #0d1b2e;
    --color-accent: #0ea5e9;
}

:root[data-theme="light"] {
    --bg-page: #f1f5f9;
    --bg-surface: #ffffff;
    --bg-elevated: #f8fafc;
    --bg-subtle: #e2e8f0;
    --bg-header: rgba(255, 255, 255, 0.95);
    --bg-footer: #e2e8f0;
    --bg-hover: #f1f5f9;
    --bg-track: #e2e8f0;

    --text-primary: #0f172a;
    --text-secondary: #334155;
    --text-muted: #475569;

    --accent: #0284c7;
    --accent-hover: #0369a1;
    --accent-light: #0284c7;
    --accent-soft: rgba(2, 132, 199, 0.10);

    --emerald: #059669;
    --emerald-dark: #047857;
    --amber: #d97706;
    --red-500: #dc2626;
    --red-400: #dc2626;
    --purple: #6d28d9;
    --purple-light: #6d28d9;

    --badge-success-text: #047857;
    --badge-warning-text: #b45309;
    --badge-danger-text: #b91c1c;
    --badge-info-text: #0369a1;
    --badge-purple-text: #6d28d9;

    --border-color: #cbd5e1;
    --card-border: #cbd5e1;
    --row-divider: rgba(148, 163, 184, 0.35);

    --shadow: 0 4px 20px rgba(15, 23, 42, 0.08);
    --shadow-card: 0 2px 12px rgba(15, 23, 42, 0.06);
    --shadow-glow: 0 8px 30px rgba(2, 132, 199, 0.10);

    --gradient-1: linear-gradient(135deg, #0284c7 0%, #0d9488 100%);
    --gradient-2: linear-gradient(135deg, #059669 0%, #0284c7 100%);
    --gradient-3: linear-gradient(135deg, #6d28d9 0%, #0284c7 100%);
    --gradient-hero: linear-gradient(160deg, #ffffff 0%, #f8fafc 60%, #e0f2fe 100%);
    --hero-title-gradient: linear-gradient(135deg, #0f172a 35%, #0284c7 100%);

    --report-banner-bg: linear-gradient(90deg, #f8fafc, #e0f2fe);
    --report-banner-label: #b45309;
    --report-banner-value: #0f172a;

    /* Legacy token aliases mapped to Light tokens */
    --navy-950: #e2e8f0;
    --navy-900: #f1f5f9;
    --navy-800: #f8fafc;
    --navy-700: #e2e8f0;
    --navy-600: #cbd5e1;
    --med-blue: #0284c7;
    --med-blue-dark: #0369a1;
    --med-blue-light: #0284c7;
    --white: #0f172a;
    --card-bg: #ffffff;
    --card-bg-2: rgba(255, 255, 255, 0.96);
    --hover-bg: #f1f5f9;
    --glass-bg: rgba(2, 132, 199, 0.05);

    /* Gradio theme variable overrides for Light Mode */
    --body-background-fill: #f1f5f9;
    --background-fill-primary: #ffffff;
    --background-fill-secondary: #f8fafc;
    --block-background-fill: #ffffff;
    --block-border-color: #cbd5e1;
    --block-label-background-fill: #f8fafc;
    --block-label-text-color: #334155;
    --block-title-text-color: #0f172a;
    --body-text-color: #0f172a;
    --body-text-color-subdued: #475569;
    --input-background-fill: #ffffff;
    --input-border-color: #cbd5e1;
    --border-color-primary: #cbd5e1;
    --panel-background-fill: #ffffff;
    --color-accent: #0284c7;
}

/* ═══════════════════════════════════════════════════════════════════
   2. GLOBAL RESET, CENTERED CONTAINER & RESPONSIVE LAYOUT
═══════════════════════════════════════════════════════════════════ */
* {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    box-sizing: border-box;
}

html, body {
    background: var(--bg-page) !important;
    color: var(--text-primary) !important;
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    min-height: 100vh !important;
    overflow-x: hidden;
    transition: background-color 0.25s ease, color 0.25s ease;
}

.gradio-container {
    background: var(--bg-page) !important;
    color: var(--text-primary) !important;
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 auto !important;
    padding: 0 !important;
    min-height: 100vh !important;
}

.gradio-container > .main,
.gradio-container .main {
    width: 100% !important;
    max-width: 1360px !important;
    margin-left: auto !important;
    margin-right: auto !important;
    padding: 0 24px 32px 24px !important;
    background: transparent !important;
}

.gradio-container .wrap,
.gradio-container .contain {
    width: 100% !important;
    max-width: 100% !important;
    margin-left: auto !important;
    margin-right: auto !important;
}

/* ═══════════════════════════════════════════════════════════════════
   3. HEADER BANNER & THEME TOGGLE
═══════════════════════════════════════════════════════════════════ */
.med-header {
    background: var(--bg-header);
    border-bottom: 1px solid var(--border-color);
    padding: 14px 24px;
    position: sticky;
    top: 0;
    z-index: 200;
    backdrop-filter: blur(16px);
    box-shadow: var(--shadow);
    width: 100%;
    transition: background-color 0.25s ease, border-color 0.25s ease;
}

.med-header-inner {
    max-width: 1360px;
    width: 100%;
    margin: 0 auto;
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
}

.med-header-logo {
    width: 44px;
    height: 44px;
    background: var(--gradient-1);
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    flex-shrink: 0;
    box-shadow: 0 0 20px rgba(14, 165, 233, 0.35);
}

.med-header-text {
    flex: 1;
    min-width: 200px;
}

.med-header-text h1 {
    font-size: 17px;
    font-weight: 800;
    color: var(--text-primary);
    margin: 0;
    letter-spacing: -0.3px;
}

.med-header-text p {
    font-size: 11px;
    color: var(--text-muted);
    margin: 2px 0 0 0;
}

.med-header-actions {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}

.med-header-badge {
    background: var(--accent-soft);
    border: 1px solid var(--border-color);
    color: var(--accent-light);
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.4px;
    white-space: nowrap;
}

.med-theme-toggle {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--bg-surface);
    color: var(--text-primary);
    border: 1px solid var(--border-color);
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    transition: var(--transition);
    box-shadow: var(--shadow-card);
    white-space: nowrap;
}

.med-theme-toggle:hover {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent-light);
    transform: translateY(-1px);
}

.med-theme-toggle:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
}

/* ═══════════════════════════════════════════════════════════════════
   4. LANDING HERO PAGE (CENTERED + SEQUENTIAL OPENING ANIMATION)
═══════════════════════════════════════════════════════════════════ */
#med-landing-overlay {
    width: 100% !important;
    max-width: 820px !important;
    margin: 28px auto 32px auto !important;
    padding: 0 12px !important;
    display: flex;
    flex-direction: column;
    align-items: center;
}

.hero-container {
    background: var(--gradient-hero);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-xl);
    padding: 52px 40px;
    text-align: center;
    max-width: 780px;
    width: 100%;
    margin: 0 auto;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow), var(--shadow-glow);
}

.hero-container::before {
    content: '';
    position: absolute;
    top: -60%;
    left: -20%;
    right: -20%;
    bottom: -20%;
    background: radial-gradient(ellipse at 50% 0%, rgba(14, 165, 233, 0.12) 0%, transparent 70%);
    pointer-events: none;
}

.hero-grid-bg {
    position: absolute;
    inset: 0;
    pointer-events: none;
    opacity: 0.04;
    background-image: linear-gradient(rgba(14, 165, 233, 0.5) 1px, transparent 1px),
                      linear-gradient(90deg, rgba(14, 165, 233, 0.5) 1px, transparent 1px);
    background-size: 40px 40px;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--accent-soft);
    border: 1px solid var(--border-color);
    border-radius: 20px;
    padding: 6px 16px;
    margin-bottom: 24px;
    font-size: 12px;
    font-weight: 700;
    color: var(--accent-light);
    letter-spacing: 0.5px;
}

.hero-badge-dot {
    width: 7px;
    height: 7px;
    background: var(--emerald);
    border-radius: 50%;
    animation: pulse-dot 2s infinite;
}

.hero-title {
    font-size: clamp(32px, 5vw, 44px);
    font-weight: 900;
    color: var(--text-primary);
    letter-spacing: -1.5px;
    line-height: 1.12;
    margin: 0 0 14px 0;
    background: var(--hero-title-gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-subtitle {
    font-size: 16px;
    color: var(--text-muted);
    margin: 0 auto 32px auto;
    line-height: 1.6;
    max-width: 540px;
}

.hero-pill-row {
    display: flex;
    gap: 10px;
    justify-content: center;
    flex-wrap: wrap;
    margin-bottom: 32px;
}

.hero-pill {
    background: var(--accent-soft);
    border: 1px solid var(--border-color);
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 12px;
    color: var(--text-secondary);
    font-weight: 600;
}

.hero-btn-primary {
    background: linear-gradient(135deg, #0284c7, #0ea5e9) !important;
    border: none !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    font-weight: 800 !important;
    font-size: 15px !important;
    padding: 14px 36px !important;
    cursor: pointer !important;
    transition: var(--transition) !important;
    box-shadow: 0 4px 20px rgba(14, 165, 233, 0.35) !important;
    letter-spacing: 0.3px !important;
}

.hero-btn-primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 28px rgba(14, 165, 233, 0.45) !important;
}

.hero-btn-demo {
    background: rgba(16, 185, 129, 0.12) !important;
    border: 1px solid rgba(16, 185, 129, 0.35) !important;
    border-radius: 12px !important;
    color: var(--badge-success-text) !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    padding: 14px 36px !important;
    cursor: pointer !important;
    transition: var(--transition) !important;
}

.hero-btn-demo:hover {
    background: rgba(16, 185, 129, 0.22) !important;
    transform: translateY(-2px) !important;
}

.hero-stats-row {
    display: flex;
    gap: 28px;
    justify-content: center;
    flex-wrap: wrap;
    margin-top: 32px;
    padding-top: 28px;
    border-top: 1px solid var(--row-divider);
}

.hero-stat { text-align: center; min-width: 90px; }
.hero-stat-val { font-size: 24px; font-weight: 900; color: var(--text-primary); letter-spacing: -1px; }
.hero-stat-lbl { font-size: 11px; color: var(--text-muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; margin-top: 4px; }

/* ═══════════════════════════════════════════════════════════════════
   5. OPENING ANIMATIONS (SEQUENTIAL + REDUCED MOTION SUPPORT)
═══════════════════════════════════════════════════════════════════ */
@keyframes med-fade-up {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}

.med-anim-header { animation: med-fade-up 0.4s cubic-bezier(0.22, 1, 0.36, 1) both; }
.med-anim-1 { animation: med-fade-up 0.45s cubic-bezier(0.22, 1, 0.36, 1) 0.05s both; }
.med-anim-2 { animation: med-fade-up 0.45s cubic-bezier(0.22, 1, 0.36, 1) 0.12s both; }
.med-anim-3 { animation: med-fade-up 0.45s cubic-bezier(0.22, 1, 0.36, 1) 0.19s both; }
.med-anim-4 { animation: med-fade-up 0.45s cubic-bezier(0.22, 1, 0.36, 1) 0.26s both; }
.med-anim-5 { animation: med-fade-up 0.45s cubic-bezier(0.22, 1, 0.36, 1) 0.33s both; }
.med-anim-tabs { animation: med-fade-up 0.5s cubic-bezier(0.22, 1, 0.36, 1) 0.16s both; }

/* ═══════════════════════════════════════════════════════════════════
   6. ANIMATED STAGED PROCESSING
═══════════════════════════════════════════════════════════════════ */
.pipeline-tracker {
    background: var(--bg-surface);
    border: 1px solid var(--card-border);
    border-radius: var(--radius-lg);
    padding: 20px 24px;
    margin: 16px 0;
    box-shadow: var(--shadow-card);
}
.pipeline-title {
    font-size: 11px; font-weight: 700; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 16px;
}
.stage-row {
    display: flex; align-items: center; gap: 12px;
    padding: 8px 0; font-size: 13px; color: var(--text-muted);
    opacity: 0.55; transition: var(--transition-slow);
}
.stage-row.active { opacity: 1; color: var(--accent-light); }
.stage-row.done { opacity: 1; color: var(--emerald); }
.stage-row.error { opacity: 1; color: var(--red-400); }
.stage-icon { font-size: 16px; width: 24px; text-align: center; flex-shrink: 0; }
.stage-spinner {
    width: 16px; height: 16px; flex-shrink: 0;
    border: 2px solid rgba(14, 165, 233, 0.2);
    border-top-color: var(--accent);
    border-radius: 50%; animation: spin 0.8s linear infinite;
}
.stage-check { color: var(--emerald); font-weight: 700; }
.stage-label { flex: 1; font-weight: 500; }
.stage-timing { font-size: 11px; color: var(--text-muted); font-family: 'JetBrains Mono', monospace !important; }
@keyframes spin { to { transform: rotate(360deg); } }

/* ═══════════════════════════════════════════════════════════════════
   7. CIRCULAR CONFIDENCE GAUGE (SVG-based)
═══════════════════════════════════════════════════════════════════ */
.gauge-container {
    display: flex; flex-direction: column; align-items: center;
    padding: 20px; gap: 12px;
}
.gauge-svg { width: 160px; height: 100px; overflow: visible; }
.gauge-track { stroke: var(--bg-track); }
.gauge-label { font-size: 12px; color: var(--text-muted); font-weight: 600; text-align: center; }
.gauge-value { font-size: 28px; font-weight: 900; text-align: center; line-height: 1; }
.gauge-value.high { color: var(--emerald); }
.gauge-value.moderate { color: var(--amber); }
.gauge-value.low { color: var(--red-400); }

/* ═══════════════════════════════════════════════════════════════════
   8. CLINICAL RISK BADGES
═══════════════════════════════════════════════════════════════════ */
.risk-badge {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 8px 18px; border-radius: 24px;
    font-size: 13px; font-weight: 800; letter-spacing: 0.5px;
    border: 1px solid; position: relative; overflow: hidden;
}
.risk-badge-dot { width: 8px; height: 8px; border-radius: 50%; animation: pulse-dot 1.5s infinite; }
.risk-badge.normal {
    background: rgba(16, 185, 129, 0.12);
    border-color: rgba(16, 185, 129, 0.35);
    color: var(--badge-success-text);
}
.risk-badge.normal .risk-badge-dot { background: var(--emerald); }
.risk-badge.warning {
    background: rgba(245, 158, 11, 0.12);
    border-color: rgba(245, 158, 11, 0.35);
    color: var(--badge-warning-text);
}
.risk-badge.warning .risk-badge-dot { background: var(--amber); }
.risk-badge.high-risk {
    background: rgba(239, 68, 68, 0.12);
    border-color: rgba(239, 68, 68, 0.35);
    color: var(--badge-danger-text);
}
.risk-badge.high-risk .risk-badge-dot { background: var(--red-500); }
.risk-badge.critical {
    background: rgba(124, 58, 237, 0.15);
    border-color: rgba(124, 58, 237, 0.4);
    color: var(--badge-purple-text);
}
.risk-badge.critical .risk-badge-dot { background: var(--purple); }

/* ═══════════════════════════════════════════════════════════════════
   9. IMAGE COMPARISON VIEWER
═══════════════════════════════════════════════════════════════════ */
.img-compare-row {
    display: grid; grid-template-columns: 1fr 1fr;
    gap: 12px; margin: 8px 0;
}
.img-compare-card {
    background: var(--bg-elevated);
    border: 1px solid var(--card-border);
    border-radius: var(--radius); overflow: hidden;
    transition: var(--transition);
}
.img-compare-card:hover {
    border-color: var(--accent);
    box-shadow: var(--shadow-card);
}
.img-compare-label {
    padding: 8px 12px;
    font-size: 11px; font-weight: 700;
    color: var(--text-muted); text-transform: uppercase; letter-spacing: 1px;
    background: var(--bg-elevated);
    border-bottom: 1px solid var(--card-border);
}
.img-compare-label.heatmap { color: #ea580c; }
.img-compare-label.overlay { color: var(--accent-light); }

/* ═══════════════════════════════════════════════════════════════════
   10. DEMO MODE OVERLAY
═══════════════════════════════════════════════════════════════════ */
.demo-banner {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.1), rgba(14, 165, 233, 0.1));
    border: 1px solid rgba(16, 185, 129, 0.3);
    border-radius: var(--radius); padding: 16px 20px;
    margin-bottom: 16px;
    display: flex; align-items: center; gap: 12px;
}
.demo-banner-icon { font-size: 20px; }
.demo-banner-text { flex: 1; }
.demo-banner-text strong { color: var(--badge-success-text); font-weight: 700; display: block; font-size: 13px; }
.demo-banner-text span { color: var(--text-muted); font-size: 12px; }

.demo-selector {
    background: var(--bg-surface);
    border: 1px solid var(--card-border);
    border-radius: var(--radius-lg); padding: 24px;
    margin: 12px 0;
}

/* ═══════════════════════════════════════════════════════════════════
   11. SECTION & TAB STYLES
═══════════════════════════════════════════════════════════════════ */
.section-title {
    font-size: 22px; font-weight: 800; color: var(--text-primary);
    margin: 0 0 4px 0; letter-spacing: -0.5px;
}
.section-sub { font-size: 13px; color: var(--text-muted); margin: 0; }

.subhead-title {
    font-size: 13px;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 10px;
}

.tab-nav, [role="tablist"] {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
    border-bottom: 1px solid var(--border-color) !important;
    padding: 12px 0 10px 0 !important;
    margin-bottom: 16px !important;
    background: transparent !important;
}

[role="tab"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--card-border) !important;
    color: var(--text-muted) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    transition: var(--transition) !important;
    padding: 10px 18px !important;
}

[role="tab"][aria-selected="true"],
[role="tab"]:hover {
    background: var(--accent-soft) !important;
    border-color: var(--accent) !important;
    color: var(--accent-light) !important;
}

/* ═══════════════════════════════════════════════════════════════════
   12. STAT CARDS
═══════════════════════════════════════════════════════════════════ */
.stat-card {
    background: var(--bg-surface) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: var(--radius-lg) !important;
    padding: 20px !important;
    transition: var(--transition) !important;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow-card);
}
.stat-card:hover {
    border-color: var(--accent) !important;
    box-shadow: var(--shadow) !important;
    transform: translateY(-2px);
}
.stat-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: var(--gradient-1);
}
.stat-card-icon { font-size: 28px; margin-bottom: 12px; display: block; }
.stat-card-value { font-size: 30px; font-weight: 800; color: var(--text-primary); letter-spacing: -1px; margin: 0; line-height: 1; }
.stat-card-label { font-size: 11px; color: var(--text-muted); margin: 6px 0 0 0; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }

/* ═══════════════════════════════════════════════════════════════════
   13. UPLOAD ZONE
═══════════════════════════════════════════════════════════════════ */
.upload-zone {
    border: 2px dashed var(--card-border) !important;
    border-radius: var(--radius-lg) !important;
    background: var(--bg-elevated) !important;
    min-height: 240px !important;
    transition: var(--transition) !important;
}
.upload-zone:hover {
    border-color: var(--accent) !important;
    background: var(--accent-soft) !important;
}

/* ═══════════════════════════════════════════════════════════════════
   14. ACTION BUTTONS
═══════════════════════════════════════════════════════════════════ */
.btn-primary {
    background: linear-gradient(135deg, #0284c7 0%, #0ea5e9 100%) !important;
    border: none !important; border-radius: 10px !important;
    color: #ffffff !important; font-weight: 700 !important;
    font-size: 15px !important; padding: 14px 32px !important;
    cursor: pointer !important; transition: var(--transition) !important;
    letter-spacing: 0.3px !important;
    box-shadow: 0 4px 16px rgba(14, 165, 233, 0.3) !important;
}
.btn-primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(14, 165, 233, 0.4) !important;
}
.btn-secondary {
    background: var(--bg-surface) !important;
    border: 1px solid var(--card-border) !important;
    color: var(--text-secondary) !important;
    border-radius: 8px !important; font-weight: 600 !important;
    font-size: 13px !important; transition: var(--transition) !important;
}
.btn-secondary:hover {
    border-color: var(--accent) !important;
    color: var(--accent-light) !important;
}

/* ═══════════════════════════════════════════════════════════════════
   15. RESULT CARDS & REPORTS
═══════════════════════════════════════════════════════════════════ */
.result-card {
    background: var(--bg-surface) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: var(--radius-lg) !important;
    padding: 20px !important; transition: var(--transition) !important;
    box-shadow: var(--shadow-card);
    animation: med-fade-up 0.35s ease;
}
.result-card-header {
    display: flex; align-items: center; gap: 10px;
    margin-bottom: 16px; padding-bottom: 12px;
    border-bottom: 1px solid var(--row-divider);
}
.result-card-title {
    font-size: 12px; font-weight: 700; color: var(--text-secondary);
    text-transform: uppercase; letter-spacing: 1px;
}
.disease-name {
    font-size: 26px; font-weight: 800; color: var(--text-primary);
    letter-spacing: -0.5px;
}
.confidence-value {
    font-size: 38px; font-weight: 900;
    background: var(--gradient-1);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}

.v3-report-box {
    background: var(--bg-elevated);
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 14px;
    color: var(--text-primary);
}

/* ═══════════════════════════════════════════════════════════════════
   16. CONFIDENCE BAR & TOP-K BARS
═══════════════════════════════════════════════════════════════════ */
.conf-bar-wrap {
    background: var(--bg-track); border-radius: 6px;
    height: 10px; overflow: hidden; margin: 10px 0;
}
.conf-bar-fill {
    height: 100%; border-radius: 6px;
    background: var(--gradient-1);
    transition: width 1s cubic-bezier(0.4, 0, 0.2, 1);
}
.topk-row { margin: 6px 0; }
.topk-label-row {
    display: flex; justify-content: space-between;
    font-size: 12px; margin-bottom: 4px;
}
.topk-label { color: var(--text-secondary); font-weight: 500; }
.topk-pct { color: var(--text-muted); font-family: 'JetBrains Mono', monospace !important; }
.topk-bar-wrap { background: var(--bg-track); border-radius: 4px; height: 6px; }
.topk-bar-fill { height: 100%; border-radius: 4px; background: var(--gradient-1); }

/* ═══════════════════════════════════════════════════════════════════
   17. BADGE SYSTEM
═══════════════════════════════════════════════════════════════════ */
.badge {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 4px 12px; border-radius: 20px;
    font-size: 12px; font-weight: 700; letter-spacing: 0.3px;
}
.badge-success { background: rgba(16, 185, 129, 0.14); color: var(--badge-success-text); border: 1px solid rgba(16, 185, 129, 0.3); }
.badge-warning { background: rgba(245, 158, 11, 0.14); color: var(--badge-warning-text); border: 1px solid rgba(245, 158, 11, 0.3); }
.badge-danger { background: rgba(239, 68, 68, 0.14); color: var(--badge-danger-text); border: 1px solid rgba(239, 68, 68, 0.3); }
.badge-info { background: var(--accent-soft); color: var(--badge-info-text); border: 1px solid var(--border-color); }
.badge-purple { background: rgba(124, 58, 237, 0.14); color: var(--badge-purple-text); border: 1px solid rgba(124, 58, 237, 0.3); }

/* ═══════════════════════════════════════════════════════════════════
   18. MODALITY GRID
═══════════════════════════════════════════════════════════════════ */
.modality-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr));
    gap: 12px; margin: 12px 0;
}
.modality-pill {
    background: var(--bg-elevated); border: 1px solid var(--card-border);
    border-radius: 10px; padding: 14px 8px;
    text-align: center; cursor: pointer; transition: var(--transition);
}
.modality-pill:hover, .modality-pill.active {
    background: var(--accent-soft);
    border-color: var(--accent); color: var(--accent-light);
    transform: translateY(-2px);
}
.modality-pill .mp-icon { font-size: 26px; display: block; margin-bottom: 6px; }
.modality-pill .mp-label { font-size: 11px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; }

/* ═══════════════════════════════════════════════════════════════════
   19. DATA TABLE
═══════════════════════════════════════════════════════════════════ */
table { width: 100% !important; border-collapse: collapse !important; }
th {
    background: var(--bg-elevated) !important;
    color: var(--text-muted) !important;
    font-size: 11px !important; font-weight: 700 !important;
    text-transform: uppercase !important; letter-spacing: 1px !important;
    padding: 12px 16px !important; text-align: left !important;
    border-bottom: 1px solid var(--border-color) !important;
}
td {
    padding: 12px 16px !important;
    border-bottom: 1px solid var(--row-divider) !important;
    font-size: 13px !important; color: var(--text-secondary) !important;
    vertical-align: middle !important;
}
tr:hover td { background: var(--bg-hover) !important; }

/* ═══════════════════════════════════════════════════════════════════
   20. CHART / GAUGE CONTAINERS
═══════════════════════════════════════════════════════════════════ */
.chart-card {
    background: var(--bg-surface) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: var(--radius-lg) !important;
    padding: 20px !important;
    box-shadow: var(--shadow-card);
}
.chart-title {
    font-size: 12px; font-weight: 700; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 1px; margin: 0 0 16px 0;
}

/* ═══════════════════════════════════════════════════════════════════
   21. ALERT MESSAGES
═══════════════════════════════════════════════════════════════════ */
.alert-warning {
    background: rgba(245, 158, 11, 0.10) !important;
    border: 1px solid rgba(245, 158, 11, 0.30) !important;
    border-radius: var(--radius) !important;
    padding: 12px 16px !important; font-size: 12px !important;
    color: var(--badge-warning-text) !important; line-height: 1.6 !important;
}
.alert-error {
    background: rgba(239, 68, 68, 0.10) !important;
    border: 1px solid rgba(239, 68, 68, 0.30) !important;
    border-radius: var(--radius) !important;
    padding: 12px 16px !important; font-size: 12px !important;
    color: var(--badge-danger-text) !important;
}
.alert-success {
    background: rgba(16, 185, 129, 0.10) !important;
    border: 1px solid rgba(16, 185, 129, 0.30) !important;
    border-radius: var(--radius) !important;
    padding: 12px 16px !important; font-size: 12px !important;
    color: var(--badge-success-text) !important;
}

/* ═══════════════════════════════════════════════════════════════════
   22. INFO ROWS
═══════════════════════════════════════════════════════════════════ */
.info-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 10px 0; border-bottom: 1px solid var(--row-divider);
}
.info-row:last-child { border-bottom: none; }
.info-label { font-size: 12px; color: var(--text-muted); font-weight: 500; }
.info-value { font-size: 13px; color: var(--text-primary); font-weight: 600; }

/* ═══════════════════════════════════════════════════════════════════
   23. ABOUT PAGE & STATUS
═══════════════════════════════════════════════════════════════════ */
.about-hero {
    background: var(--gradient-hero);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg); padding: 36px; text-align: center;
    margin-bottom: 24px; position: relative; overflow: hidden;
    box-shadow: var(--shadow-card);
}
.about-hero-title {
    font-size: 28px; font-weight: 900; color: var(--text-primary);
    letter-spacing: -0.5px; margin: 0 0 8px 0;
}
.about-hero-sub { font-size: 14px; color: var(--text-muted); margin: 0; }

@keyframes pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.5; transform: scale(1.4); }
}

/* ═══════════════════════════════════════════════════════════════════
   24. PROFESSIONAL FOOTER
═══════════════════════════════════════════════════════════════════ */
.med-footer {
    background: var(--bg-footer);
    border-top: 1px solid var(--border-color);
    padding: 28px 24px;
    margin-top: 40px;
    width: 100%;
    transition: background-color 0.25s ease, border-color 0.25s ease;
}
.med-footer-inner {
    max-width: 1360px;
    margin: 0 auto;
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 16px;
}
.med-footer-brand { font-size: 14px; font-weight: 700; color: var(--text-primary); }
.med-footer-sub { font-size: 11px; color: var(--text-muted); margin-top: 4px; }
.med-footer-links { display: flex; gap: 20px; flex-wrap: wrap; }
.med-footer-links a {
    font-size: 12px; color: var(--text-muted); text-decoration: none;
    font-weight: 500; transition: var(--transition);
}
.med-footer-links a:hover { color: var(--accent-light); }
.med-footer-disclaimer {
    max-width: 1360px;
    margin: 20px auto 0 auto;
    font-size: 11px; color: var(--text-muted);
    text-align: center; padding-top: 18px;
    border-top: 1px solid var(--row-divider); line-height: 1.6;
}

/* ═══════════════════════════════════════════════════════════════════
   25. GRADIO COMPONENT OVERRIDES
═══════════════════════════════════════════════════════════════════ */
.block { background: transparent !important; border: none !important; }
.gr-prose, .prose { color: var(--text-secondary) !important; }
.prose h1, .prose h2, .prose h3, .prose h4 { color: var(--text-primary) !important; }
.prose p, .prose li { color: var(--text-secondary) !important; }
input, textarea, select {
    background: var(--bg-surface) !important;
    border-color: var(--card-border) !important;
    color: var(--text-primary) !important;
}
label { color: var(--text-secondary) !important; font-weight: 500 !important; }
footer.svelte-1rjryqp { display: none !important; }

/* ═══════════════════════════════════════════════════════════════════
   26. BENCHMARK TABLE STYLES
═══════════════════════════════════════════════════════════════════ */
.bm-table-card {
    background: var(--bg-surface);
    border: 1px solid var(--card-border);
    border-radius: var(--radius-lg); overflow: hidden;
    box-shadow: var(--shadow-card);
}
.bm-model-row {
    display: flex; align-items: center; flex-wrap: wrap;
    padding: 14px 20px; gap: 16px;
    border-bottom: 1px solid var(--row-divider);
    transition: var(--transition);
}
.bm-model-row:last-child { border-bottom: none; }
.bm-model-row:hover { background: var(--bg-hover); }
.bm-rank { font-size: 18px; font-weight: 900; color: var(--text-muted); width: 28px; text-align: center; }
.bm-rank.first { color: #f59e0b; }
.bm-rank.second { color: #94a3b8; }
.bm-rank.third { color: #cd7c3d; }
.bm-modality { font-size: 13px; font-weight: 700; color: var(--text-primary); flex: 1; min-width: 120px; }
.bm-metric { text-align: right; }
.bm-metric-val { font-size: 16px; font-weight: 800; color: var(--text-primary); }
.bm-metric-lbl { font-size: 10px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; }
.bm-bar-wrap { width: 80px; background: var(--bg-track); border-radius: 4px; height: 6px; }
.bm-bar-fill { height: 100%; border-radius: 4px; background: var(--gradient-1); }

/* ═══════════════════════════════════════════════════════════════════
   27. RESPONSIVE BREAKPOINTS (TABLET & MOBILE)
═══════════════════════════════════════════════════════════════════ */
@media (max-width: 1024px) {
    .gradio-container > .main,
    .gradio-container .main {
        padding: 0 16px 24px 16px !important;
    }
    .med-header { padding: 12px 16px; }
}

@media (max-width: 768px) {
    .gradio-container > .main,
    .gradio-container .main {
        padding: 0 12px 20px 12px !important;
    }
    .hero-container { padding: 36px 20px; }
    .img-compare-row { grid-template-columns: 1fr; }
    .med-header-actions { margin-left: 0; width: 100%; justify-content: space-between; }
    .med-footer { padding: 24px 16px; }
    .bm-model-row { padding: 12px 14px; gap: 10px; }
}

/* ═══════════════════════════════════════════════════════════════════
   28. ACCESSIBILITY: REDUCED MOTION
═══════════════════════════════════════════════════════════════════ */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
"""


def get_theme():
    """Build Gradio theme with medical styling."""
    if not GRADIO_AVAILABLE:
        return None
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.sky,
        secondary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Inter"),
        font_mono=gr.themes.GoogleFont("JetBrains Mono"),
    )


__all__ = ["MEDICAL_CSS", "THEME_HEAD_HTML", "THEME_JS", "get_theme"]
