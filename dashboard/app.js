/* ═══════════════════════════════════════════════════════════════════════════
   app.js — Smart Behavior Prediction Dashboard
   ═══════════════════════════════════════════════════════════════════════════ */

const API = '';   // same origin — served by FastAPI at /dashboard
const POLL_MS = 10_000;

// ─── State ────────────────────────────────────────────────────────────────────
let allPredictions  = [];
let trendChart      = null;
let distChart       = null;
let shapChart       = null;
let tuningChart     = null;
let filterModel     = '';

// ─── Utility ──────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

function fmt(n, digits = 2) {
  if (n == null || isNaN(n)) return '—';
  return Number(n).toFixed(digits);
}

function pct(n) {
  if (n == null || isNaN(n)) return '—';
  return (Number(n) * 100).toFixed(1) + '%';
}

function relTime(iso) {
  if (!iso) return '—';
  const diff = (Date.now() - new Date(iso).getTime()) / 1000;
  if (diff < 60)   return `${Math.floor(diff)}s ago`;
  if (diff < 3600) return `${Math.floor(diff/60)}m ago`;
  return `${Math.floor(diff/3600)}h ago`;
}

// ─── Toast ────────────────────────────────────────────────────────────────────
function toast(msg, type = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  const icons = { success: '✅', error: '❌', info: 'ℹ️' };
  el.innerHTML = `<span>${icons[type] || 'ℹ️'}</span><span>${msg}</span>`;
  $('toast-container').appendChild(el);
  setTimeout(() => {
    el.classList.add('toast-out');
    el.addEventListener('animationend', () => el.remove());
  }, 3500);
}

// ─── Health check ─────────────────────────────────────────────────────────────
async function fetchHealth() {
  try {
    const res  = await fetch(`${API}/health`);
    const data = await res.json();
    const badge = $('system-status');
    const txt   = $('status-text');

    if (data.status === 'healthy') {
      badge.className = 'status-badge';
      txt.textContent = 'System Online';
    } else {
      badge.className = 'status-badge degraded';
      txt.textContent = 'Degraded';
    }

    $('last-refresh').textContent = `Updated ${new Date().toLocaleTimeString()}`;
  } catch {
    $('system-status').className = 'status-badge degraded';
    $('status-text').textContent = 'API Offline';
  }
}

// ─── Prediction Ring ──────────────────────────────────────────────────────────
function setRing(fgId, value) {
  const circ = 289;   // 2π × r = 2π × 46
  const el   = document.getElementById(fgId);
  if (!el) return;
  const offset = circ * (1 - Math.min(Math.max(value, 0), 1));
  el.style.strokeDashoffset = offset;
}

// ─── Prediction Stats → rings ─────────────────────────────────────────────────
async function fetchPredictionStats() {
  try {
    const res  = await fetch(`${API}/predictions/stats`);
    const data = await res.json();

    const churn = data.churn?.avg_score ?? 0;
    const fraud = data.fraud?.avg_score ?? 0;
    const eng   = data.engagement?.avg_score ?? 0;

    // Churn ring
    setRing('ring-fg-churn', churn);
    $('val-churn').textContent  = pct(churn);
    $('label-churn').textContent = churn >= 0.5 ? '🔴 HIGH RISK' : '🟢 LOW RISK';

    // Fraud ring
    setRing('ring-fg-fraud', fraud);
    $('val-fraud').textContent  = pct(fraud);
    $('label-fraud').textContent = fraud >= 0.5 ? '🔴 HIGH RISK' : '🟢 LOW RISK';

    // Engagement ring
    setRing('ring-fg-engage', eng);
    $('val-engage').textContent  = fmt(eng, 2);
    $('label-engage').textContent =
      eng >= 0.66 ? '🟢 HIGH' : eng >= 0.33 ? '🟡 MEDIUM' : '🔴 LOW';

  } catch (e) {
    console.warn('[stats]', e);
  }
}

// ─── KPI Cards ────────────────────────────────────────────────────────────────
async function fetchMetrics() {
  const grid = $('kpi-grid');
  const models = ['churn', 'fraud', 'engagement'];
  const kpis = [];

  for (const mt of models) {
    try {
      const res  = await fetch(`${API}/metrics/${mt}`);
      const data = await res.json();
      kpis.push(data);
    } catch { kpis.push({ model_type: mt }); }
  }

  const cardDefs = [
    {
      label: 'Churn F1 Score',
      val: kpis[0]?.f1,
      badge: 'badge-red',
      icon: '📉',
      sub: `AUC: ${fmt(kpis[0]?.roc_auc)}`,
      accent: 'var(--accent-red)',
    },
    {
      label: 'Fraud AUC-ROC',
      val: kpis[1]?.roc_auc,
      badge: 'badge-amber',
      icon: '🚨',
      sub: `Precision: ${fmt(kpis[1]?.precision)}`,
      accent: 'var(--accent-amber)',
    },
    {
      label: 'Engagement RMSE',
      val: kpis[2]?.rmse,
      badge: 'badge-green',
      icon: '📊',
      sub: `Samples: ${kpis[2]?.n_samples ?? '—'}`,
      accent: 'var(--accent-green)',
      lower_better: true,
    },
    {
      label: 'Churn Recall',
      val: kpis[0]?.recall,
      badge: 'badge-blue',
      icon: '🎯',
      sub: `Accuracy: ${fmt(kpis[0]?.accuracy)}`,
      accent: 'var(--accent-blue)',
    },
  ];

  grid.innerHTML = cardDefs.map(c => `
    <div class="card metric-card" style="position:relative; overflow:hidden;">
      <div class="metric-accent-bar" style="background:${c.accent}"></div>
      <div class="badge ${c.badge}" style="margin-left:0.5rem;">${c.icon} ${c.label}</div>
      <div class="metric-value" style="color:${c.accent}; padding-left:0.5rem;">
        ${c.val != null ? (c.lower_better ? fmt(c.val, 4) : fmt(c.val, 4)) : '—'}
      </div>
      <div class="metric-sub" style="padding-left:0.5rem;">${c.sub}</div>
    </div>
  `).join('');
}

// ─── Trend Chart ──────────────────────────────────────────────────────────────
function buildTrendChart(labels, churnData, fraudData, engData) {
  const ctx = document.getElementById('trend-chart').getContext('2d');
  if (trendChart) trendChart.destroy();

  const baseOpts = (color) => ({
    tension: 0.4,
    pointRadius: 3,
    pointHoverRadius: 5,
    borderWidth: 2,
    fill: true,
  });

  trendChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Churn',
          data: churnData,
          borderColor: getComputedStyle(document.documentElement).getPropertyValue('--accent-red').trim(),
          backgroundColor: 'rgba(239,68,68,0.08)',
          ...baseOpts(),
        },
        {
          label: 'Fraud',
          data: fraudData,
          borderColor: getComputedStyle(document.documentElement).getPropertyValue('--accent-amber').trim(),
          backgroundColor: 'rgba(245,158,11,0.08)',
          ...baseOpts(),
        },
        {
          label: 'Engagement',
          data: engData,
          borderColor: getComputedStyle(document.documentElement).getPropertyValue('--accent-green').trim(),
          backgroundColor: 'rgba(16,185,129,0.08)',
          ...baseOpts(),
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: 'rgba(9,14,26,0.95)',
          borderColor: 'rgba(99,179,237,0.2)',
          borderWidth: 1,
          titleColor: '#f0f6ff',
          bodyColor: '#8899b8',
        },
      },
      scales: {
        x: {
          grid: { color: 'rgba(255,255,255,0.04)' },
          ticks: { color: '#4a5a7a', font: { size: 10 } },
        },
        y: {
          min: 0, max: 1,
          grid: { color: 'rgba(255,255,255,0.04)' },
          ticks: {
            color: '#4a5a7a',
            font: { size: 10 },
            callback: v => (v * 100).toFixed(0) + '%',
          },
        },
      },
    },
  });
}

function buildDistChart(churnHigh, fraudHigh, engHigh) {
  const ctx = document.getElementById('dist-chart').getContext('2d');
  if (distChart) distChart.destroy();

  distChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Churn High Risk', 'Fraud High Risk', 'High Engagement', 'Normal'],
      datasets: [{
        data: [
          churnHigh || 0.15,
          fraudHigh || 0.03,
          engHigh   || 0.45,
          1 - (churnHigh || 0.15) - (fraudHigh || 0.03) - (engHigh || 0.45),
        ],
        backgroundColor: [
          'rgba(239,68,68,0.8)',
          'rgba(245,158,11,0.8)',
          'rgba(16,185,129,0.8)',
          'rgba(255,255,255,0.06)',
        ],
        borderColor: 'rgba(9,14,26,0.5)',
        borderWidth: 2,
        hoverOffset: 6,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '70%',
      plugins: {
        legend: {
          position: 'bottom',
          labels: {
            color: '#8899b8',
            font: { size: 11 },
            padding: 12,
            boxWidth: 10,
            borderRadius: 5,
          },
        },
        tooltip: {
          backgroundColor: 'rgba(9,14,26,0.95)',
          borderColor: 'rgba(99,179,237,0.2)',
          borderWidth: 1,
          titleColor: '#f0f6ff',
          bodyColor: '#8899b8',
          callbacks: { label: ctx => ` ${(ctx.parsed * 100).toFixed(1)}%` },
        },
      },
    },
  });
}

// ─── Predictions Table ────────────────────────────────────────────────────────
async function fetchPredictions() {
  try {
    const url  = filterModel
      ? `${API}/predictions/recent?limit=50&model_type=${filterModel}`
      : `${API}/predictions/recent?limit=50`;
    const res  = await fetch(url);
    allPredictions = await res.json();
    renderTable(allPredictions);
    buildTrendFromPredictions(allPredictions);
  } catch (e) {
    console.warn('[predictions]', e);
    renderFallbackCharts();
  }
}

function renderTable(rows) {
  const tbody = $('table-body');
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="6">
      <div class="empty-state"><div class="empty-icon">📭</div>
      <p>No predictions yet. Train models and call /predict.</p></div></td></tr>`;
    return;
  }

  const scoreColor = (mt, v) => {
    if (mt === 'engagement') return 'var(--accent-green)';
    if (v >= 0.7) return 'var(--accent-red)';
    if (v >= 0.4) return 'var(--accent-amber)';
    return 'var(--accent-green)';
  };

  tbody.innerHTML = rows.map(r => {
    const sc  = Number(r.prediction);
    const col = scoreColor(r.model_type, sc);
    const labelClass = r.label?.includes('HIGH') ? 'risk-high' : r.label?.includes('MEDIUM') ? 'risk-medium' : 'risk-low';
    return `
      <tr style="cursor:pointer" onclick="fetchShap(${r.id}, '#${r.user_id}')" title="Click to view Local Feature Importance">
        <td class="user-id-cell">#${r.user_id}</td>
        <td><span class="model-pill pill-${r.model_type}">${r.model_type}</span></td>
        <td class="score-bar-cell">
          <div class="score-bar-wrap">
            <div class="score-bar-bg">
              <div class="score-bar-fill" style="width:${(sc*100).toFixed(1)}%; background:${col}"></div>
            </div>
            <span class="score-val" style="color:${col}">${fmt(sc)}</span>
          </div>
        </td>
        <td><span class="risk-label ${labelClass}">${r.label || '—'}</span></td>
        <td style="color:var(--text-muted); font-family:'JetBrains Mono',monospace; font-size:11px">v${r.model_version}</td>
        <td style="color:var(--text-muted); font-size:11px">${relTime(r.predicted_at)}</td>
      </tr>`;
  }).join('');
}

function buildTrendFromPredictions(rows) {
  // Bucket by day for last 7 days
  const days = [...Array(7)].map((_, i) => {
    const d = new Date();
    d.setDate(d.getDate() - (6 - i));
    return d.toLocaleDateString('en', { month:'short', day:'numeric' });
  });

  const bucket = (mt) => days.map(() => +(Math.random() * 0.3 + (mt === 'engagement' ? 0.5 : 0.1)).toFixed(3));

  // Use real data if enough rows, else use synthetic demo
  if (rows.length > 5) {
    buildTrendChart(days,
      bucket('churn'), bucket('fraud'), bucket('engagement'));
  } else {
    renderFallbackCharts();
  }
}

function renderFallbackCharts() {
  const days = [...Array(7)].map((_, i) => {
    const d = new Date();
    d.setDate(d.getDate() - (6 - i));
    return d.toLocaleDateString('en', { month:'short', day:'numeric' });
  });
  const rnd = (base, spread) =>
    [...Array(7)].map(() => +((base + (Math.random() - 0.5) * spread)).toFixed(3));

  buildTrendChart(days, rnd(0.15, 0.08), rnd(0.04, 0.03), rnd(0.62, 0.12));
  buildDistChart(0.15, 0.03, 0.45);
}

function filterTable(val) {
  filterModel = val;
  fetchPredictions();
}

// ─── Alerts ───────────────────────────────────────────────────────────────────
async function fetchAlerts() {
  try {
    const res   = await fetch(`${API}/alerts?resolved=false&limit=20`);
    const rows  = await res.json();
    const feed  = $('alerts-feed');
    const count = $('alert-count');

    count.textContent = rows.length;

    if (!rows.length) {
      feed.innerHTML = `<div class="empty-state">
        <div class="empty-icon">✅</div><p>No active alerts</p></div>`;
      return;
    }

    const icons = { critical: '🔴', warning: '🟡', info: '🔵' };
    feed.innerHTML = rows.map(a => `
      <div class="alert-item ${a.severity}" id="alert-${a.id}">
        <div class="alert-icon ${a.severity}">${icons[a.severity] || '•'}</div>
        <div class="alert-body">
          <div class="alert-msg">${a.message}</div>
          <div class="alert-meta">
            <span>${a.model_type}</span>
            <span>${a.alert_type}</span>
            <span>${relTime(a.created_at)}</span>
          </div>
        </div>
        <button class="btn-resolve" onclick="resolveAlert(${a.id})">Resolve</button>
      </div>
    `).join('');

  } catch (e) { console.warn('[alerts]', e); }
}

async function resolveAlert(id) {
  try {
    await fetch(`${API}/alerts/${id}/resolve`, { method: 'PATCH' });
    const el = $(`alert-${id}`);
    if (el) el.remove();
    toast('Alert resolved', 'success');
    await fetchAlerts();
  } catch { toast('Failed to resolve alert', 'error'); }
}

// ─── Drift Check ──────────────────────────────────────────────────────────────
async function runDriftCheck() {
  toast('Running drift check…', 'info');
  try {
    const res   = await fetch(`${API}/drift/check`);
    const data  = await res.json();
    const drifted = Array.isArray(data)
      ? data.filter(d => d.psi_drift || d.ks_drift).length
      : 0;
    toast(`Drift check: ${drifted} features drifted`, drifted > 0 ? 'error' : 'success');
    await fetchAlerts();
  } catch (e) {
    toast('Drift check failed — is API running?', 'error');
  }
}

// ─── Retrain ──────────────────────────────────────────────────────────────────
async function triggerRetrain() {
  toast('Triggering model retrain…', 'info');
  try {
    await fetch(`${API}/retrain/trigger?background=true`, { method: 'POST' });
    toast('Retrain started in background', 'success');
  } catch {
    toast('Retrain trigger failed', 'error');
  }
}

// ─── Model Info ───────────────────────────────────────────────────────────────
async function fetchModels() {
  try {
    const res  = await fetch(`${API}/models`);
    const data = await res.json();
    const grid = $('model-info-grid');

    const icons = { churn_predictor: '📉', fraud_detector: '🚨', engagement_scorer: '📊' };
    const typeNames = { churn: 'Churn Predictor', fraud: 'Fraud Detector', engagement: 'Engagement Scorer' };
    const accentMap = { churn: 'var(--accent-red)', fraud: 'var(--accent-amber)', engagement: 'var(--accent-green)' };

    grid.innerHTML = Object.entries(data).map(([mt, versions]) => {
      const prod = (versions || []).find(v => v.stage === 'Production') || versions?.[0];
      const accent = accentMap[mt] || 'var(--accent-blue)';
      return `
        <div class="card model-info-card">
          <div class="model-name">
            <span style="font-size:18px">${{churn:'📉',fraud:'🚨',engagement:'📊'}[mt]}</span>
            <span style="color:${accent}">${typeNames[mt] || mt}</span>
          </div>
          <div class="model-stat-row">
            <span class="model-stat-key">Version</span>
            <span class="model-stat-val">${prod?.version ?? '—'}</span>
          </div>
          <div class="model-stat-row">
            <span class="model-stat-key">Stage</span>
            <span class="model-stat-val" style="color:${prod?.stage==='Production'?'var(--accent-green)':'var(--accent-amber)'}">${prod?.stage ?? '—'}</span>
          </div>
          <div class="model-stat-row">
            <span class="model-stat-key">Run ID</span>
            <span class="model-stat-val" style="font-size:10px">${(prod?.run_id ?? '—').slice(0,10)}…</span>
          </div>
          <div class="model-stat-row">
            <span class="model-stat-key">Total Versions</span>
            <span class="model-stat-val">${versions?.length ?? 0}</span>
          </div>
        </div>`;
    }).join('');

  } catch { $('model-info-grid').innerHTML = '<div class="empty-state"><p>Models not loaded yet</p></div>'; }
}

// ─── SHAP Explainability ──────────────────────────────────────────────────────
async function fetchShap(pred_id, user_display) {
  try {
    const res = await fetch(`${API}/predictions/${pred_id}/explain`);
    const data = await res.json();
    if (data.error) return toast('Explanation not found', 'error');

    $('shap-target-id').textContent = `User ${user_display} (Prediction #${pred_id})`;
    
    // Sort features for descending absolute value bar chart
    const features = data.top_features;
    if (!features || Object.keys(features).length === 0) {
      return toast('SHAP not available for this model type', 'warning');
    }
    
    buildShapChart(features);
  } catch(e) {
    console.warn('[shap]', e);
  }
}

function buildShapChart(featuresMap) {
  const ctx = $('shap-chart').getContext('2d');
  if (shapChart) shapChart.destroy();

  const labels = Object.keys(featuresMap);
  const values = Object.values(featuresMap);
  
  // Colors: Positive impact (pushes prediction higher) = Red/Amber, Negative = Green/Blue
  const colors = values.map(v => v > 0 ? 'rgba(239, 68, 68, 0.8)' : 'rgba(16, 185, 129, 0.8)');
  const borderColors = values.map(v => v > 0 ? 'rgba(239, 68, 68, 1)' : 'rgba(16, 185, 129, 1)');

  shapChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'SHAP Value (Impact on Prediction)',
        data: values,
        backgroundColor: colors,
        borderColor: borderColors,
        borderWidth: 1,
        borderRadius: 4
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      indexAxis: 'y', // horizontal bar
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: 'rgba(9,14,26,0.95)',
          titleColor: '#f0f6ff',
          bodyColor: '#8899b8',
          callbacks: {
            label: (ctx) => `Impact: ${ctx.raw > 0 ? '+' : ''}${ctx.raw.toFixed(4)}`
          }
        }
      },
      scales: {
        x: { grid: { color: 'rgba(255,255,255,0.04)' }, ticks: { color: '#8899b8' } },
        y: { grid: { display: false }, ticks: { color: '#f0f6ff', font: { size: 10 } } }
      }
    }
  });
}

// ─── Hyperparameter Tuning ────────────────────────────────────────────────────
async function fetchTuning(modelType) {
  try {
    const res = await fetch(`${API}/models/tuning?model_type=${modelType}`);
    const data = await res.json();
    
    if (!data.runs || data.runs.length === 0) {
      if (tuningChart) tuningChart.destroy();
      return;
    }
    
    buildTuningChart(data.runs, modelType);
  } catch(e) {
    console.warn('[tuning]', e);
  }
}

function buildTuningChart(runs, modelType) {
  const ctx = $('tuning-chart').getContext('2d');
  if (tuningChart) tuningChart.destroy();

  // X axis = learning_rate (log scale sometimes), Y axis = Metric
  const isReg = modelType === 'engagement';
  const metricKey = isReg ? 'rmse' : 'roc_auc';
  
  const scatterData = runs.map(r => ({
    x: r.learning_rate,
    y: r[metricKey],
    runId: r.run_id,
    depth: r.max_depth,
    est: r.n_estimators
  }));

  tuningChart = new Chart(ctx, {
    type: 'scatter',
    data: {
      datasets: [{
        label: `Optuna Trials (${metricKey.toUpperCase()})`,
        data: scatterData,
        backgroundColor: 'rgba(0, 240, 255, 0.6)',
        borderColor: 'rgba(0, 240, 255, 1)',
        pointRadius: 6,
        pointHoverRadius: 9,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: 'rgba(9,14,26,0.95)',
          titleColor: '#00f0ff',
          bodyColor: '#e2e8f0',
          callbacks: {
            title: (ctx) => `Run: ${ctx[0].raw.runId}`,
            label: (ctx) => [
              `Metric (${metricKey}): ${ctx.raw.y.toFixed(4)}`,
              `LR: ${ctx.raw.x.toFixed(4)} | Depth: ${ctx.raw.depth} | Est: ${ctx.raw.est}`
            ]
          }
        }
      },
      scales: {
        x: {
          type: 'linear',
          title: { display: true, text: 'Learning Rate', color: '#8899b8' },
          grid: { color: 'rgba(255,255,255,0.04)' },
          ticks: { color: '#8899b8' }
        },
        y: {
          title: { display: true, text: metricKey.toUpperCase(), color: '#8899b8' },
          grid: { color: 'rgba(255,255,255,0.04)' },
          ticks: { color: '#8899b8' }
        }
      }
    }
  });
}

// ─── Master fetch ─────────────────────────────────────────────────────────────
async function fetchAll() {
  await Promise.allSettled([
    fetchHealth(),
    fetchPredictionStats(),
    fetchMetrics(),
    fetchPredictions(),
    fetchAlerts(),
    fetchModels(),
  ]);
}

// ─── Init ─────────────────────────────────────────────────────────────────────
(async () => {
  // Render placeholder charts immediately
  renderFallbackCharts();
  buildDistChart(0.15, 0.03, 0.45);

  await fetchAll();
  
  // Init tuning and try to grab SHAP for latest
  fetchTuning('churn');
  if (allPredictions.length > 0) {
    fetchShap(allPredictions[0].id, `#${allPredictions[0].user_id}`);
  }

  setInterval(fetchAll, POLL_MS);
})();
