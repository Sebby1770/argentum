const form = document.querySelector("#form");
const kind = document.querySelector("#kind");
const err = document.querySelector("#err");
const metrics = document.querySelector("#metrics");
const chart = document.querySelector("#chart");
const summary = document.querySelector("#summary");
const table = document.querySelector("#table");

const COLORS = {
  black_scholes: "rgba(236,230,216,0.6)",
  local_vol: "#e8d5a3",
  slv: "#c9a0dc",
  heston: "#d67860",
  bates: "#7fb0d6",
};

let latest = null;

function metric(label, value) {
  const el = document.createElement("div");
  el.className = "metric";
  const caption = document.createElement("span");
  const number = document.createElement("strong");
  caption.textContent = label;
  number.textContent = value;
  el.append(caption, number);
  return el;
}

function showFields() {
  for (const label of form.querySelectorAll("label[data-for]")) {
    const on = label.dataset.for.split(" ").includes(kind.value);
    label.hidden = !on;
    for (const input of label.querySelectorAll("input")) input.disabled = !on;
  }
}

// Horizontal price bars with ±2 SE whiskers, one row per model.
function paintBars() {
  if (!latest) return;
  const ctx = chart.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = chart.clientWidth;
  const h = chart.clientHeight;
  chart.width = Math.floor(w * dpr);
  chart.height = Math.floor(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const rows = latest.rows;
  const hi = Math.max(...rows.map((r) => r.price + 2 * r.std_error)) * 1.08 || 1;
  ctx.font = "12px 'IBM Plex Mono', monospace";
  // Label column sized to the longest model name so text never runs into a bar.
  const labelWidth = Math.max(...rows.map((r) => ctx.measureText(r.label).width));
  const pad = { l: Math.min(labelWidth + 20, w * 0.45), r: 70, t: 18, b: 18 };
  const band = (h - pad.t - pad.b) / rows.length;
  const xOf = (x) => pad.l + (Math.max(x, 0) / hi) * (w - pad.l - pad.r);
  rows.forEach((r, i) => {
    const y = pad.t + i * band + band * 0.2;
    const bh = band * 0.6;
    ctx.fillStyle = COLORS[r.model] || "#c4a574";
    ctx.fillRect(pad.l, y, Math.max(xOf(r.price) - pad.l, 1), bh);
    ctx.strokeStyle = "#ece6d8";
    ctx.beginPath();
    ctx.moveTo(xOf(r.price - 2 * r.std_error), y + bh / 2);
    ctx.lineTo(xOf(r.price + 2 * r.std_error), y + bh / 2);
    ctx.stroke();
    ctx.fillStyle = "#cfc8b8";
    ctx.fillText(r.label, 8, y + bh / 2 + 4);
    ctx.fillText(r.price.toFixed(3), xOf(r.price + 2 * r.std_error) + 8, y + bh / 2 + 4);
  });
}

function cells(tr, tag, values) {
  for (const value of values) {
    const el = document.createElement(tag);
    el.textContent = value;
    tr.appendChild(el);
  }
}

function paint(data) {
  latest = data;
  const prices = data.rows.map((r) => r.price);
  metrics.replaceChildren(
    metric("Lowest", Math.min(...prices).toFixed(4)),
    metric("Highest", Math.max(...prices).toFixed(4)),
    metric("Model spread", `${(data.relative_spread * 100).toFixed(1)}%`),
    metric("Strike vol", `${(data.strike_vol * 100).toFixed(2)}%`)
  );
  summary.textContent =
    `Every model reprices the ${data.vanilla_kind} with the same strike and expiry (market ${data.market_vanilla.toFixed(4)}) — ` +
    `the exotic spread is model risk, not calibration error. ${data.n_paths.toLocaleString()} paths × ${data.n_steps} steps, seed ${data.seed}.`;
  table.replaceChildren();
  const head = document.createElement("tr");
  cells(head, "th", ["model", "exotic", "± SE", `vanilla ${data.vanilla_kind}`, "± SE", "calibration"]);
  table.appendChild(head);
  for (const r of data.rows) {
    const tr = document.createElement("tr");
    const calib = Object.entries(r.calibration)
      .map(([k, v]) => (k === "rmse_vol" ? `RMSE ${(v * 100).toFixed(2)} vp` : `${k} ${Number(v).toPrecision(3)}`))
      .join(" · ");
    cells(tr, "td", [r.label, r.price.toFixed(4), r.std_error.toFixed(4), r.vanilla.toFixed(4), r.vanilla_std_error.toFixed(4), calib]);
    table.appendChild(tr);
  }
  paintBars();
}

async function run() {
  err.textContent = "";
  const body = Object.fromEntries([...new FormData(form).entries()]);
  const res = await fetch("/api/exotics", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    err.textContent = data.error || "pricing failed";
    return;
  }
  paint(data);
}

kind.addEventListener("change", showFields);
form.addEventListener("submit", (event) => {
  event.preventDefault();
  run().catch((exc) => {
    err.textContent = String(exc);
  });
});
window.addEventListener("resize", () => paintBars());
showFields();
run().catch((exc) => {
  err.textContent = String(exc);
});
