import { useState, useRef, useEffect, useMemo } from "react";

// ─── Advertising Dataset (TV, Radio, Newspaper → Sales) ───────────────────
// Based on classic ISLR Advertising dataset (200 samples)
const RAW_DATA = [
  [230.1,37.8,69.2,22.1],[44.5,39.3,45.1,10.4],[17.2,45.9,69.3,9.3],[151.5,41.3,58.5,18.5],
  [180.8,10.8,58.4,12.9],[8.7,48.9,75.0,7.2],[57.5,32.8,23.5,11.8],[120.2,19.6,11.6,13.2],
  [8.6,2.1,1.0,4.8],[199.8,2.6,21.2,10.6],[66.1,5.8,24.2,8.6],[214.7,24.0,4.0,17.4],
  [23.8,35.1,65.9,9.2],[97.5,7.6,7.2,9.7],[204.1,32.9,46.0,19.0],[195.4,47.7,52.9,22.4],
  [67.8,36.6,114.0,12.5],[281.4,39.6,55.8,24.4],[69.2,20.5,18.3,11.3],[147.3,23.9,19.1,14.6],
  [218.4,27.7,53.4,18.0],[237.4,5.1,23.5,12.5],[13.2,15.9,49.6,5.6],[228.3,16.9,26.2,15.5],
  [62.3,12.6,18.3,9.7],[262.9,3.5,19.5,12.0],[142.9,29.3,12.6,15.0],[240.1,16.7,22.9,15.9],
  [248.8,27.1,22.9,18.9],[70.6,16.0,40.8,10.5],[292.9,28.3,43.2,21.4],[112.9,17.4,38.6,11.9],
  [97.2,1.5,30.0,9.6],[265.6,20.0,0.3,17.4],[95.7,1.4,7.4,9.5],[290.7,4.1,8.5,12.8],
  [266.9,43.8,5.0,25.4],[74.7,49.4,45.7,14.7],[43.1,26.7,35.1,10.1],[228.0,37.7,32.0,21.5],
  [202.5,22.3,31.6,16.6],[177.0,33.4,38.7,17.1],[293.6,27.7,1.8,20.7],[206.9,8.4,26.4,12.9],
  [25.1,25.7,43.3,8.5],[175.1,22.5,31.5,14.9],[89.7,9.9,35.7,10.6],[239.9,41.5,18.5,23.2],
  [227.2,15.8,49.9,14.8],[66.9,11.7,36.8,9.7],[199.8,3.1,34.6,11.4],[100.4,9.6,3.6,10.7],
  [216.4,41.7,39.6,22.6],[182.6,46.2,58.7,21.2],[262.7,28.8,15.9,20.2],[198.9,49.4,60.0,23.7],
  [7.3,28.1,41.4,5.5],[136.2,19.2,16.6,13.2],[210.8,49.6,37.7,23.8],[210.7,29.5,9.3,18.4],
  [53.5,2.0,21.4,8.1],[261.3,42.7,54.7,24.2],[239.3,15.5,27.3,15.7],[102.7,29.6,8.4,14.0],
  [131.1,42.8,28.9,18.0],[69.0,9.3,0.9,9.3],[31.5,24.6,2.2,9.5],[139.3,14.5,10.2,13.4],
  [237.4,27.5,11.0,18.9],[216.8,43.9,27.2,22.3],[199.1,30.6,38.7,18.3],[109.8,14.3,31.7,12.4],
  [26.8,33.0,19.3,8.8],[129.4,5.7,31.3,11.0],[213.4,24.6,13.1,17.0],[16.9,43.7,89.4,8.7],
  [27.5,1.6,20.7,6.9],[120.5,28.5,14.2,14.2],[5.4,29.9,9.4,5.3],[116.0,7.7,23.1,11.0],
  [76.4,26.7,22.3,11.8],[239.8,4.1,36.9,12.3],[75.3,20.3,32.5,11.3],[68.4,44.5,35.6,13.6],
  [213.5,43.0,33.8,21.7],[193.2,18.4,65.7,15.2],[76.3,27.5,16.0,12.0],[110.7,40.6,63.2,16.0],
  [88.3,25.5,73.4,12.9],[109.8,47.8,51.4,16.7],[134.3,4.9,9.3,11.2],[28.6,1.5,33.0,7.3],
  [217.7,33.5,59.0,19.4],[250.9,36.5,72.3,22.2],[107.4,14.0,10.1,11.5],[163.3,31.6,52.9,16.9],
  [197.6,3.5,5.9,11.7],[184.9,21.0,22.0,15.5],[289.7,42.3,51.2,25.4],[135.2,41.7,45.9,17.2],
  [222.4,4.3,49.8,11.7],[149.7,35.6,6.0,18.7],[218.5,5.4,27.4,12.8],[191.1,28.7,39.2,18.4],
];
// Feature names
const CHANNEL_NAMES = ["TV", "Radio", "Newspaper"];
const CHANNEL_COLORS = ["#6366f1", "#10b981", "#f59e0b"];
const CHANNEL_ICONS = ["📺", "📻", "📰"];

// ─── Multiple Linear Regression (OLS via normal equations) ────────────────
function fitLinearRegression(data) {
  const n = data.length;
  // X matrix [1, tv, radio, newspaper], y = sales
  const X = data.map(r => [1, r[0], r[1], r[2]]);
  const y = data.map(r => r[3]);

  // X^T X
  const XT = X[0].map((_, ci) => X.map(r => r[ci]));
  const XTX = XT.map(row => XT[0].map((_, ci) => row.reduce((s, v, ri) => s + v * X[ri][ci], 0)));
  const XTy = XT.map(row => row.reduce((s, v, i) => s + v * y[i], 0));

  // Gauss-Jordan inversion of XTX
  const size = XTX.length;
  const aug = XTX.map((row, i) => [...row, ...Array(size).fill(0).map((_, j) => i === j ? 1 : 0)]);
  for (let col = 0; col < size; col++) {
    let maxRow = col;
    for (let r = col + 1; r < size; r++) if (Math.abs(aug[r][col]) > Math.abs(aug[maxRow][col])) maxRow = r;
    [aug[col], aug[maxRow]] = [aug[maxRow], aug[col]];
    const pivot = aug[col][col];
    for (let j = 0; j < size * 2; j++) aug[col][j] /= pivot;
    for (let r = 0; r < size; r++) {
      if (r !== col) {
        const f = aug[r][col];
        for (let j = 0; j < size * 2; j++) aug[r][j] -= f * aug[col][j];
      }
    }
  }
  const inv = aug.map(r => r.slice(size));
  const coefs = inv.map(row => row.reduce((s, v, i) => s + v * XTy[i], 0));

  // Compute R², RMSE
  const yHat = data.map(r => coefs[0] + coefs[1]*r[0] + coefs[2]*r[1] + coefs[3]*r[2]);
  const yMean = y.reduce((a, b) => a + b, 0) / n;
  const ssTot = y.reduce((s, v) => s + (v - yMean) ** 2, 0);
  const ssRes = y.reduce((s, v, i) => s + (v - yHat[i]) ** 2, 0);
  const r2 = 1 - ssRes / ssTot;
  const rmse = Math.sqrt(ssRes / n);

  return { coefs, r2, rmse, yHat, yMean };
}

// ─── Canvas Chart ─────────────────────────────────────────────────────────
function LineChart({ data, predictions, channel, budgets, userSales }) {
  const canvasRef = useRef(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height, PAD = { t: 20, r: 20, b: 50, l: 52 };
    const DW = W - PAD.l - PAD.r, DH = H - PAD.t - PAD.b;

    const xs = data.map(r => r[channel]);
    const ys = data.map(r => r[3]);
    const xMin = 0, xMax = Math.max(...xs) * 1.05;
    const yMin = 0, yMax = Math.max(...ys) * 1.1;
    const tx = v => PAD.l + ((v - xMin) / (xMax - xMin)) * DW;
    const ty = v => PAD.t + DH - ((v - yMin) / (yMax - yMin)) * DH;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0f172a"; ctx.fillRect(0, 0, W, H);

    // Grid
    ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gy = PAD.t + (i / 4) * DH;
      ctx.beginPath(); ctx.moveTo(PAD.l, gy); ctx.lineTo(W - PAD.r, gy); ctx.stroke();
      const val = yMax - (i / 4) * (yMax - yMin);
      ctx.fillStyle = "#475569"; ctx.font = "10px sans-serif"; ctx.textAlign = "right";
      ctx.fillText(val.toFixed(0), PAD.l - 6, gy + 4);
    }
    for (let i = 0; i <= 4; i++) {
      const gx = PAD.l + (i / 4) * DW;
      ctx.beginPath(); ctx.moveTo(gx, PAD.t); ctx.lineTo(gx, PAD.t + DH); ctx.stroke();
      const val = xMin + (i / 4) * (xMax - xMin);
      ctx.fillStyle = "#475569"; ctx.font = "10px sans-serif"; ctx.textAlign = "center";
      ctx.fillText(val.toFixed(0), gx, PAD.t + DH + 16);
    }

    // Regression line
    const pts = [[xMin, predictions[0].tv], [xMax, predictions[0].tv]]; // placeholder
    // Sort data by channel value and draw smooth regression
    const sorted = [...Array(100).keys()].map(i => xMin + (i / 99) * xMax);
    ctx.beginPath(); ctx.strokeStyle = CHANNEL_COLORS[channel]; ctx.lineWidth = 2.5;
    sorted.forEach((xv, i) => {
      const pred = predictions.find(p => Math.abs(p.xv - xv) < xMax / 100);
      const { coefs } = fitLinearRegression(data);
      const baseVals = channel === 0 ? [xv, budgets[1], budgets[2]]
                      : channel === 1 ? [budgets[0], xv, budgets[2]]
                      : [budgets[0], budgets[1], xv];
      const y = coefs[0] + coefs[1]*baseVals[0] + coefs[2]*baseVals[1] + coefs[3]*baseVals[2];
      const px = tx(xv), py = ty(Math.max(yMin, Math.min(yMax, y)));
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // Scatter points
    data.forEach((row, i) => {
      const px = tx(row[channel]), py = ty(row[3]);
      ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = CHANNEL_COLORS[channel] + "55"; ctx.fill();
      ctx.strokeStyle = CHANNEL_COLORS[channel] + "99"; ctx.lineWidth = 1; ctx.stroke();
    });

    // User prediction dot
    const upx = tx(budgets[channel]), upy = ty(Math.min(yMax * 0.95, userSales));
    ctx.beginPath(); ctx.arc(upx, upy, 7, 0, Math.PI * 2);
    ctx.fillStyle = "#FCD34D"; ctx.fill();
    ctx.strokeStyle = "#F59E0B"; ctx.lineWidth = 2; ctx.stroke();

    // Axis labels
    ctx.fillStyle = "#64748b"; ctx.font = "11px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(`${CHANNEL_ICONS[channel]} ${CHANNEL_NAMES[channel]} Budget ($k)`, PAD.l + DW / 2, H - 6);
    ctx.save(); ctx.translate(12, PAD.t + DH / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText("Sales ($k)", 0, 0); ctx.restore();
  }, [data, channel, budgets, userSales]);

  return <canvas ref={canvasRef} width={480} height={260} style={{ width: "100%", borderRadius: 10 }} />;
}

// ─── Main App ─────────────────────────────────────────────────────────────
export default function SalesApp() {
  const [budgets, setBudgets] = useState([150, 30, 20]);
  const [activeChannel, setActiveChannel] = useState(0);
  const [showData, setShowData] = useState(false);

  const model = useMemo(() => fitLinearRegression(RAW_DATA), []);
  const { coefs, r2, rmse } = model;

  const predictedSales = coefs[0] + coefs[1]*budgets[0] + coefs[2]*budgets[1] + coefs[3]*budgets[2];
  const roi = budgets.reduce((a, b) => a + b, 0) > 0
    ? ((predictedSales * 1000 / (budgets.reduce((a, b) => a + b, 0) * 1000)) * 100).toFixed(1) : 0;

  const historicalPredictions = RAW_DATA.map(r => ({
    tv: coefs[0] + coefs[1]*r[0] + coefs[2]*r[1] + coefs[3]*r[2], xv: r[activeChannel]
  }));

  return (
    <div style={{ minHeight: "100vh", background: "#0f172a", color: "#f1f5f9",
      fontFamily: "'Inter', system-ui, sans-serif", padding: "24px 16px" }}>
      <div style={{ maxWidth: 820, margin: "0 auto" }}>

        {/* Header */}
        <div style={{ textAlign: "center", marginBottom: 28 }}>
          <div style={{ fontSize: 11, letterSpacing: 4, color: "#10b981", textTransform: "uppercase", fontWeight: 600, marginBottom: 8 }}>
            Task 4 · Regression Analysis
          </div>
          <h1 style={{ fontSize: "clamp(24px, 5vw, 40px)", fontWeight: 800, margin: 0, lineHeight: 1.1,
            background: "linear-gradient(135deg, #34d399, #60a5fa)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>
            Sales Prediction Engine
          </h1>
          <p style={{ color: "#64748b", marginTop: 8, fontSize: 14 }}>
            Multiple Linear Regression · Advertising Dataset · R² = {(r2 * 100).toFixed(1)}%
          </p>
        </div>

        {/* Model Stats */}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 12, marginBottom: 24 }}>
          {[
            { label: "Model", value: "MLR", icon: "📐" },
            { label: "R² Score", value: (r2 * 100).toFixed(1) + "%", icon: "📈" },
            { label: "RMSE", value: rmse.toFixed(2) + "k", icon: "📉" },
            { label: "Samples", value: RAW_DATA.length, icon: "🗃️" },
          ].map(s => (
            <div key={s.label} style={{ background: "#1e293b", borderRadius: 12, padding: "12px 8px",
              border: "1px solid #334155", textAlign: "center" }}>
              <div style={{ fontSize: 20 }}>{s.icon}</div>
              <div style={{ fontSize: 16, fontWeight: 800, color: "#34d399", marginTop: 4 }}>{s.value}</div>
              <div style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: 1 }}>{s.label}</div>
            </div>
          ))}
        </div>

        {/* Budget Controls */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, marginBottom: 20 }}>
          <div style={{ background: "#1e293b", borderRadius: 16, padding: 20, border: "1px solid #334155" }}>
            <h2 style={{ fontSize: 13, fontWeight: 700, color: "#e2e8f0", margin: "0 0 20px",
              textTransform: "uppercase", letterSpacing: 2 }}>💰 Advertising Budget</h2>
            {CHANNEL_NAMES.map((ch, i) => (
              <div key={ch} style={{ marginBottom: 20 }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
                  <span style={{ fontSize: 13, color: "#94a3b8", fontWeight: 500 }}>
                    {CHANNEL_ICONS[i]} {ch}
                  </span>
                  <span style={{ fontSize: 14, fontWeight: 800, color: CHANNEL_COLORS[i], fontFamily: "monospace" }}>
                    ${budgets[i]}k
                  </span>
                </div>
                <input type="range" min={0} max={ch === "TV" ? 300 : 60} step={1} value={budgets[i]}
                  onChange={e => { const b = [...budgets]; b[i] = Number(e.target.value); setBudgets(b); }}
                  style={{ width: "100%", accentColor: CHANNEL_COLORS[i], cursor: "pointer" }} />
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "#475569", marginTop: 2 }}>
                  <span>$0k</span><span>{ch === "TV" ? "$300k" : "$60k"}</span>
                </div>
              </div>
            ))}
            {/* Coefficient info */}
            <div style={{ background: "#0f172a", borderRadius: 10, padding: 12, marginTop: 8 }}>
              <div style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: 2, marginBottom: 8 }}>
                Model Coefficients
              </div>
              <div style={{ fontSize: 11, fontFamily: "monospace", color: "#94a3b8", lineHeight: 1.8 }}>
                <span style={{ color: "#475569" }}>Sales = </span>
                <span style={{ color: "#f1f5f9" }}>{coefs[0].toFixed(2)}</span>
                {CHANNEL_NAMES.map((n, i) => (
                  <span key={n}>
                    <span style={{ color: "#475569" }}> + </span>
                    <span style={{ color: CHANNEL_COLORS[i] }}>{coefs[i+1].toFixed(4)}</span>
                    <span style={{ color: "#475569" }}>×{n}</span>
                  </span>
                ))}
              </div>
            </div>
          </div>

          {/* Prediction Result */}
          <div style={{ background: "#1e293b", borderRadius: 16, padding: 20, border: "1px solid #334155",
            display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", textAlign: "center" }}>
            <div style={{ fontSize: 12, color: "#64748b", textTransform: "uppercase", letterSpacing: 3, marginBottom: 8 }}>
              Predicted Sales
            </div>
            <div style={{ fontSize: "clamp(36px, 8vw, 60px)", fontWeight: 900, lineHeight: 1,
              background: "linear-gradient(135deg, #34d399, #60a5fa)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>
              ${predictedSales.toFixed(1)}k
            </div>
            <div style={{ fontSize: 12, color: "#64748b", marginTop: 6 }}>per period</div>

            <div style={{ width: "100%", height: 1, background: "#334155", margin: "20px 0" }} />

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, width: "100%" }}>
              <div>
                <div style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: 2 }}>Total Budget</div>
                <div style={{ fontSize: 18, fontWeight: 800, color: "#f1f5f9" }}>
                  ${budgets.reduce((a, b) => a + b, 0)}k
                </div>
              </div>
              <div>
                <div style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: 2 }}>Sales ROI</div>
                <div style={{ fontSize: 18, fontWeight: 800, color: "#10b981" }}>{roi}%</div>
              </div>
            </div>

            <div style={{ width: "100%", height: 1, background: "#334155", margin: "20px 0" }} />

            {/* Channel impact bars */}
            <div style={{ width: "100%", textAlign: "left" }}>
              <div style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: 2, marginBottom: 10 }}>
                Channel Impact on Sales
              </div>
              {CHANNEL_NAMES.map((n, i) => {
                const impact = Math.abs(coefs[i+1] * budgets[i]);
                const total = CHANNEL_NAMES.reduce((s, _, j) => s + Math.abs(coefs[j+1] * budgets[j]), 0);
                const pct = total > 0 ? (impact / total * 100).toFixed(0) : 0;
                return (
                  <div key={n} style={{ marginBottom: 8 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
                      <span style={{ fontSize: 12, color: "#94a3b8" }}>{CHANNEL_ICONS[i]} {n}</span>
                      <span style={{ fontSize: 12, fontWeight: 700, color: CHANNEL_COLORS[i] }}>{pct}%</span>
                    </div>
                    <div style={{ background: "#0f172a", borderRadius: 4, height: 6, overflow: "hidden" }}>
                      <div style={{ width: pct + "%", height: "100%",
                        background: CHANNEL_COLORS[i], borderRadius: 4, transition: "width 0.3s ease" }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Chart */}
        <div style={{ background: "#1e293b", borderRadius: 16, padding: 20, border: "1px solid #334155", marginBottom: 20 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16, flexWrap: "wrap", gap: 10 }}>
            <h2 style={{ fontSize: 13, fontWeight: 700, color: "#e2e8f0", margin: 0,
              textTransform: "uppercase", letterSpacing: 2 }}>📊 Budget vs Sales</h2>
            <div style={{ display: "flex", gap: 6 }}>
              {CHANNEL_NAMES.map((n, i) => (
                <button key={n} onClick={() => setActiveChannel(i)} style={{
                  padding: "5px 12px", borderRadius: 8, border: "1px solid",
                  borderColor: activeChannel === i ? CHANNEL_COLORS[i] : "#334155",
                  background: activeChannel === i ? CHANNEL_COLORS[i] + "22" : "transparent",
                  color: activeChannel === i ? CHANNEL_COLORS[i] : "#64748b",
                  cursor: "pointer", fontSize: 12, fontWeight: 600
                }}>{CHANNEL_ICONS[i]} {n}</button>
              ))}
            </div>
          </div>
          <LineChart data={RAW_DATA} predictions={historicalPredictions}
            channel={activeChannel} budgets={budgets} userSales={predictedSales} />
          <p style={{ fontSize: 11, color: "#475569", textAlign: "center", marginTop: 8 }}>
            ⭐ Yellow dot = your budget. Line = regression. Dots = historical data.
          </p>
        </div>

        {/* Data preview toggle */}
        <div style={{ background: "#1e293b", borderRadius: 16, padding: 20, border: "1px solid #334155" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h2 style={{ fontSize: 13, fontWeight: 700, color: "#e2e8f0", margin: 0,
              textTransform: "uppercase", letterSpacing: 2 }}>🗃️ Dataset Preview</h2>
            <button onClick={() => setShowData(!showData)} style={{
              background: "#0f172a", border: "1px solid #334155", color: "#94a3b8",
              borderRadius: 8, padding: "6px 14px", cursor: "pointer", fontSize: 12
            }}>{showData ? "Hide" : "Show"}</button>
          </div>
          {showData && (
            <div style={{ overflowX: "auto", marginTop: 16 }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                <thead>
                  <tr>
                    {["#", "📺 TV ($k)", "📻 Radio ($k)", "📰 Newspaper ($k)", "💰 Sales ($k)", "🤖 Predicted"].map(h => (
                      <th key={h} style={{ padding: "8px 10px", color: "#64748b", textAlign: "right",
                        fontWeight: 600, borderBottom: "1px solid #334155", whiteSpace: "nowrap" }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {RAW_DATA.slice(0, 15).map((row, i) => {
                    const pred = coefs[0] + coefs[1]*row[0] + coefs[2]*row[1] + coefs[3]*row[2];
                    const err = Math.abs(pred - row[3]);
                    return (
                      <tr key={i} style={{ borderBottom: "1px solid #1e293b" }}>
                        <td style={{ padding: "7px 10px", color: "#475569", textAlign: "right" }}>{i+1}</td>
                        <td style={{ padding: "7px 10px", color: CHANNEL_COLORS[0], textAlign: "right" }}>{row[0]}</td>
                        <td style={{ padding: "7px 10px", color: CHANNEL_COLORS[1], textAlign: "right" }}>{row[1]}</td>
                        <td style={{ padding: "7px 10px", color: CHANNEL_COLORS[2], textAlign: "right" }}>{row[2]}</td>
                        <td style={{ padding: "7px 10px", color: "#f1f5f9", textAlign: "right", fontWeight: 700 }}>{row[3]}</td>
                        <td style={{ padding: "7px 10px", textAlign: "right",
                          color: err < 1 ? "#10b981" : err < 2 ? "#f59e0b" : "#f87171", fontFamily: "monospace" }}>
                          {pred.toFixed(2)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <p style={{ fontSize: 11, color: "#475569", textAlign: "center", marginTop: 10 }}>
                Showing 15 of {RAW_DATA.length} rows · Green = error &lt;1k, Yellow = &lt;2k, Red = &gt;2k
              </p>
            </div>
          )}
        </div>

        <p style={{ textAlign: "center", fontSize: 11, color: "#334155", marginTop: 20 }}>
          Data Science Internship Task 4 · OLS Multiple Linear Regression · ISLR Advertising Dataset
        </p>
      </div>
    </div>
  );
}
