const id = (key) => document.getElementById(key);
const n = (value) => new Intl.NumberFormat("en-CA").format(value);
const percent = (part, total = 1) => (part / total * 100).toFixed(1) + "%";
const names = { model: "Purchase-history model", baseline: "Days since last order" };

function node(tag, text = "", attrs = {}) {
  const element = document.createElement(tag);
  element.textContent = text;
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  return element;
}

function list(target, items) {
  target.replaceChildren(...items.map(([label, value]) => {
    const row = node("div");
    row.append(node("dt", label), node("dd", value));
    return row;
  }));
}

function render(evidence) {
  const split = id("split").value;
  const rate = Number(id("rate").value);
  const { eligible, inactive, ranking } = evidence.evaluations[split];
  id("cohort").textContent = "Cohort cutoff " + evidence.cutoffs[split][0];
  list(id("context"), [
    ["Customers eligible for outreach", n(eligible)],
    ["Made no purchase in 60 days", n(inactive)],
    ["Observed inactivity prevalence", percent(inactive, eligible)],
  ]);
  const rows = [];
  for (const metric of ["model", "baseline"]) {
    const policy = ranking[metric].workload.find((row) => row.rate === rate);
    const article = node("article");
    const head = node("div", "", { class: "compare-head" });
    head.append(node("h3", names[metric]), node("strong", n(policy.inactiveContacted) + " of " +
      n(policy.contacted) + " contacts became inactive"));
    const bar = node("div", "", { class: "bar", "aria-hidden": "true" });
    const fill = node("span");
    fill.style.width = percent(policy.inactiveContacted, policy.contacted);
    bar.append(fill);
    article.append(head, bar);
    rows.push(article);
  }
  id("comparison").replaceChildren(...rows);
  list(id("summary"), [
    ["Average precision · Purchase-history model", percent(ranking.model.averagePrecision)],
    ["Average precision · Days since last order", percent(ranking.baseline.averagePrecision)],
  ]);
}

async function start() {
  const response = await fetch(new URL("retail.json", import.meta.url));
  if (!response.ok) throw new Error("Evidence is unavailable");
  const evidence = await response.json();
  const quality = evidence.quality;
  id("quality").textContent = n(quality.eligiblePurchaseLines) +
    " purchase lines remained after excluding missing customer IDs, non-qualifying purchases and exact duplicates.";
  for (const choice of evidence.rates) id("rate").append(node("option", choice + "%", { value: choice }));
  id("rate").value = "10";
  id("split").addEventListener("change", () => render(evidence));
  id("rate").addEventListener("change", () => render(evidence));
  render(evidence);
  id("status").hidden = true;
  id("plan").hidden = false;
}

start().catch((error) => {
  id("status").textContent = "The results could not be loaded. The study is available in the GitHub repository.";
  console.error(error);
});
