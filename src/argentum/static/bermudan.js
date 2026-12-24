const form = document.querySelector("#form");
const err = document.querySelector("#err");
const metrics = document.querySelector("#metrics");
const summary = document.querySelector("#summary");
const table = document.querySelector("#table");
const boundaryChart = document.querySelector("#boundary");
const sweepChart = document.querySelector("#sweep");

let latest = null;

const bp = (x) => `${(x * 1e4).toFixed(1)} bp`;
const pct = (x) => (x === null ? "—" : `${(x * 100).toFixed(3)}%`);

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

function cells(tr, tag, values) {
  for (const value of values) {
    const el = document.createElement(tag);
    el.textContent = value;
    tr.appendChild(el);
  }
}

function paintCharts() {
  if (!latest) return;
  const dates = latest.boundary.map((b) => b.exercise);
  multiLineChart(
    boundaryChart,
    dates,
    [
      { ys: latest.boundary.map((b) => (b.critical_rate === null ? null : b.critical_rate * 100)), color: "#d67860", width: 2 },
      { ys: latest.forwards.map((f) => f * 100), color: "#c4a574" },
    ],
    { yLabel: "critical (red) vs forward (gold) swap rate %", digits: 1, yDigits: 2 }
  );
  multiLineChart(
    sweepChart,
    latest.sweep.mean_reversion.map((a) => a * 100),
    [{ ys: latest.sweep.price.map((p) => p * 1e4), color: "#7fb0d6", width: 2 }],
    { yLabel: "price (bp) vs mean reversion (%)", digits: 0, yDigits: 0, marker: latest.mean_reversion * 100 }
  );
}

function paint(data) {
  latest = data;
  metrics.replaceChildren(
    metric("Bermudan", bp(data.price)),
    metric("Best European", bp(data.best_european)),
    metric("Switch value", bp(data.switch_value)),
    metric("Strike", pct(data.strike))
  );
  const first = data.boundary[0];
  const verb = data.side === "payer" ? "above" : "below";
  summary.textContent =
    first.critical_rate === null
      ? "On the first date exercise is never optimal in this set-up."
      : `At ${first.exercise} y, exercise only if the swap rate is ${verb} ${pct(first.critical_rate)}. ` +
        "By the last date there is nothing left to wait for, so the rule is simply the strike.";
  table.replaceChildren();
  const head = document.createElement("tr");
  cells(head, "th", ["exercise", "forward rate", "normal vol", "European", "exercise if rate is " + verb]);
  table.appendChild(head);
  data.europeans.forEach((e, i) => {
    const tr = document.createElement("tr");
    cells(tr, "td", [
      `${e.exercise} y`,
      pct(data.forwards[i]),
      `${(data.normal_vols[i] * 1e4).toFixed(1)} bp`,
      bp(e.price),
      pct(data.boundary[i].critical_rate),
    ]);
    table.appendChild(tr);
  });
  paintCharts();
}

async function run() {
  err.textContent = "";
  const res = await fetch("/api/bermudan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(Object.fromEntries(new FormData(form).entries())),
  });
  const data = await res.json();
  if (!res.ok) {
    err.textContent = data.error || "pricing failed";
    return;
  }
  paint(data);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  run().catch((exc) => {
    err.textContent = String(exc);
  });
});
window.addEventListener("resize", () => paintCharts());
run().catch((exc) => {
  err.textContent = String(exc);
});
