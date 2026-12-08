"use strict";
/* BiteSmart web app. No framework, no network except the same server. All text goes in as text, never as HTML. */

const $ = (s, r = document) => r.querySelector(s);
const view = $("#view");

/* ------------------------------------------------------------ helpers */
function h(tag, props = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "style") node.setAttribute("style", v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
}
const svg = (inner, size = 18) => {
  const w = document.createElement("span");
  w.innerHTML = `<svg viewBox="0 0 24 24" width="${size}" height="${size}" aria-hidden="true">${inner}</svg>`; // static icons only
  return w.firstChild;
};
const HEART = '<path d="M12 21s-7-4.6-9.3-9A5.4 5.4 0 0 1 12 6.2 5.4 5.4 0 0 1 21.3 12C19 16.4 12 21 12 21z" fill="currentColor"/>';
const store = {
  get(key, fallback) { try { const v = localStorage.getItem("bs_" + key); return v ? JSON.parse(v) : fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem("bs_" + key, JSON.stringify(value)); } catch { /* private mode */ } },
};
const state = {
  rules: { vegan: false, lactose: false, samecat: false, healthier: false, allergens: [],
    nutrient: "", nutMode: "lte", nutValue: "", nova: [], ...store.get("rules", {}) },
  saved: store.get("saved", []),
  recent: store.get("recent", []),
  cache: new Map(),
  health: null,
};
const titleCase = (t) => (t || "").replace(/[-_]/g, " ").replace(/^./, (c) => c.toUpperCase());
const num = (v, d = 1) => (v == null ? "n/a" : Number(v).toFixed(d).replace(/\.0+$/, ""));

async function api(path, options = {}) {
  const res = await fetch(path, { ...options, headers: { "Content-Type": "application/json", ...(options.headers || {}) } });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error?.message || res.statusText);
  return body;
}
function toast(text) {
  const t = h("div", { class: "toast" }, text);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), 2600);
}
async function details(ids) {
  const missing = [...new Set(ids)].filter((i) => !state.cache.has(i));
  for (let i = 0; i < missing.length; i += 100) {
    const data = await api("/products/lookup", { method: "POST", body: JSON.stringify({ ids: missing.slice(i, i + 100) }) });
    data.items.forEach((p) => state.cache.set(p.id, p));
  }
  return ids.map((i) => state.cache.get(i)).filter(Boolean);
}
const remember = (items) => items.forEach((p) => state.cache.set(p.id, p));

/* ------------------------------------------------------------ product facts */
const ICONS = [
  [/yogurt|yoghurt|skyr|kefir/, "🥣", "#e8f0ff"], [/chocolate|cocoa/, "🍫", "#f1e4da"], [/candy|candies|confection|sweet/, "🍬", "#fde4f1"],
  [/biscuit|cookie|cake|pastr/, "🍪", "#f6ead2"], [/cheese/, "🧀", "#fff1c9"], [/milk|dairy|dairies|cream/, "🥛", "#e8f1fb"],
  [/oat|plant-based-beverage|soy|almond/, "🌾", "#f3edd4"], [/cereal|muesli|corn-flake|granola/, "🥣", "#f7ecd0"],
  [/bread|bakery|bun|toast/, "🍞", "#f6e7d0"], [/pasta|noodle|spaghetti/, "🍝", "#fbeccb"], [/rice/, "🍚", "#f2f2ea"],
  [/juice|nectar/, "🧃", "#ffe9d2"], [/soda|cola|lemonade|soft-drink|carbonated/, "🥤", "#e5f4ee"], [/water/, "💧", "#e1f1fb"],
  [/coffee/, "☕", "#efe3d8"], [/tea/, "🍵", "#e5f1dd"], [/beer|wine|alcohol/, "🍺", "#fbf0c8"],
  [/chips|crisps|snack|pretzel|popcorn/, "🍿", "#fdeccd"], [/nut|peanut|almond|hazelnut/, "🥜", "#f1e3d1"],
  [/spread|jam|honey/, "🍯", "#fbecc4"], [/sauce|ketchup|mayonnaise|dressing/, "🥫", "#fbe0dc"],
  [/meat|sausage|ham|beef|pork|chicken|poultry/, "🥩", "#fbe2e2"], [/fish|tuna|salmon|seafood/, "🐟", "#e0f0f8"],
  [/egg/, "🥚", "#fbf1e0"], [/fruit|apple|berry|banana/, "🍎", "#fde3e0"], [/vegetable|legume|bean|salad|tomato/, "🥦", "#e1f3df"],
  [/soup|meal|pizza|sandwich|frozen/, "🍲", "#fbe8d6"], [/oil|fat|butter|margarine/, "🧈", "#fbf3c8"],
];
function iconFor(p) {
  const text = `${p.categories.join(" ")} ${p.product_name}`.toLowerCase();
  for (const [re, emoji, bg] of ICONS) if (re.test(text)) return { emoji, bg };
  return { emoji: "🍽️", bg: "#eef1ec" };
}
function tile(p, cls = "") {
  const { emoji, bg } = iconFor(p);
  return h("div", { class: "tile " + cls, style: `background:${bg}`, "aria-hidden": "true" }, emoji);
}
const grade = (p) => (p.nutriscore && /^[a-e]$/.test(p.nutriscore) ? p.nutriscore : "?");
const nsBadge = (p) => h("span", { class: "ns", "data-g": grade(p), title: "Nutri-Score " + grade(p).toUpperCase() }, grade(p).toUpperCase());
function nsScale(p) {
  const g = grade(p);
  return h("span", { class: "ns-scale", role: "img", "aria-label": g === "?" ? "Nutri-Score unknown" : "Nutri-Score " + g.toUpperCase() },
    ["a", "b", "c", "d", "e"].map((x) => h("span", { class: "ns" + (x === g ? " on" : ""), "data-g": x }, x.toUpperCase())));
}
const NOVA = { 1: "unprocessed", 2: "culinary ingredient", 3: "processed", 4: "ultra processed" };
// NOVA sorts food by how much industry has processed it, not by nutrients (researchers at the University of Sao Paulo)
const NOVA_INFO = {
  1: ["Unprocessed or minimally processed", "Fresh, dried or frozen fruit and vegetables, plain milk, eggs, meat, fish, plain rice and pasta, nuts."],
  2: ["Processed culinary ingredients", "Oils, butter, sugar, salt, honey and flour. They are used to cook other food and are rarely eaten alone."],
  3: ["Processed foods", "Group 1 foods with salt, sugar or oil added, for example canned vegetables, cheese, simple bread and salted nuts."],
  4: ["Ultra-processed foods", "Industrial recipes with additives that you would not use at home, for example soft drinks, packaged snacks, sweet cereals, instant noodles and many ready meals."],
};
const novaBadge = (p) => (p.nova ? h("span", { class: "nova", title: `NOVA group ${p.nova}. ${NOVA_INFO[p.nova]?.[0] || ""}` }, `NOVA ${p.nova}, ${NOVA[p.nova] || ""}`) : null);
const novaNote = (p) => (p.nova && NOVA_INFO[p.nova]
  ? h("p", { class: "muted small", style: "margin-top:10px" }, h("b", {}, `NOVA ${p.nova}. ${NOVA_INFO[p.nova][0]}. `), NOVA_INFO[p.nova][1]) : null);
function novaExplainer() {
  return h("details", { class: "how nova-info" }, h("summary", {}, "What is NOVA?"),
    h("p", { style: "margin-top:8px" }, "NOVA sorts food into four groups by how much it is processed. It looks at the processing, not at sugar, salt or calories, so a product can have little sugar and still be in group 4."),
    h("ul", { class: "nova-list" }, [1, 2, 3, 4].map((n) => h("li", {}, h("b", {}, `${n}. ${NOVA_INFO[n][0]}. `), NOVA_INFO[n][1]))),
    h("p", { class: "small" }, "About a quarter of the products in the catalog have no NOVA group in the data. They are hidden when you pick a group."));
}
const nut = (p, key) => p?.nutriments?.[key + "_100g"];

// traffic light limits per 100 g (UK front of pack guidance)
const LEVELS = { sugars: [5, 22.5], "saturated-fat": [1.5, 5], salt: [0.3, 1.5] };
function level(key, v) {
  const lim = LEVELS[key];
  if (v == null || !lim) return null;
  return v <= lim[0] ? "low" : v > lim[1] ? "high" : "mid";
}
const NUTRIENTS = [
  ["energy-kcal", "Energy", "kcal", true, 0], ["sugars", "Sugars", "g", true, 1], ["saturated-fat", "Saturated fat", "g", true, 1],
  ["salt", "Salt", "g", true, 2], ["fiber", "Fibre", "g", false, 1], ["proteins", "Protein", "g", false, 1],
];

function deltaBadges(src, alt) {
  const out = [];
  for (const [key, label, unit, lowerBetter, d] of NUTRIENTS.slice(0, 4)) {
    const a = nut(src, key), b = nut(alt, key);
    if (a == null || b == null) continue;
    const diff = b - a, tiny = Math.abs(diff) < (key === "salt" ? 0.02 : 0.2);
    if (tiny) continue;
    const better = lowerBetter ? diff < 0 : diff > 0;
    out.push(h("span", { class: "delta " + (better ? "good" : "bad"), title: `${label} per 100 g` },
      `${label.toLowerCase()} ${diff > 0 ? "+" : "-"}${num(Math.abs(diff), d)} ${unit}`));
  }
  return out;
}

/* ------------------------------------------------------------ saved, recent */
const isSaved = (id) => state.saved.includes(id);
function toggleSaved(id) {
  state.saved = isSaved(id) ? state.saved.filter((x) => x !== id) : [id, ...state.saved];
  store.set("saved", state.saved);
  $("#savedCount").textContent = state.saved.length;
  toast(isSaved(id) ? "Saved to your list" : "Removed from your list");
}
function saveButton(p) {
  const btn = h("button", { class: "save", "aria-pressed": isSaved(p.id), "aria-label": "Save " + p.product_name, title: "Save" }, svg(HEART));
  btn.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); toggleSaved(p.id); btn.setAttribute("aria-pressed", isSaved(p.id)); });
  return btn;
}
function pushRecent(id) {
  state.recent = [id, ...state.recent.filter((x) => x !== id)].slice(0, 8);
  store.set("recent", state.recent);
}

/* ------------------------------------------------------------ rules (diet and allergens) */
const ALLERGENS = ["milk", "gluten", "nuts", "peanuts", "eggs", "soybeans", "fish", "sesame-seeds"];
// One nutrient limit per 100 g. The start values are the "low" level of the traffic lights.
const NUTRIENT_FILTERS = {
  sugars: { label: "Sugars", unit: "g", mode: "lte", value: 5, step: 0.5 },
  salt: { label: "Salt", unit: "g", mode: "lte", value: 0.3, step: 0.1 },
  "saturated-fat": { label: "Saturated fat", unit: "g", mode: "lte", value: 1.5, step: 0.5 },
  "energy-kcal": { label: "Energy", unit: "kcal", mode: "lte", value: 150, step: 10 },
  proteins: { label: "Protein", unit: "g", mode: "gte", value: 10, step: 1 },
  fiber: { label: "Fibre", unit: "g", mode: "gte", value: 3, step: 0.5 },
};
function constraints() {
  const r = state.rules;
  const caps = {}, floors = {};
  const value = Number(r.nutValue);
  if (NUTRIENT_FILTERS[r.nutrient] && r.nutValue !== "" && Number.isFinite(value) && value >= 0) {
    (r.nutMode === "gte" ? floors : caps)[r.nutrient + "_100g"] = value;
  }
  return {
    forbidden_allergens: r.allergens.map((a) => "en:" + a),
    same_category_as_source: r.samecat,
    dietary: { vegan: r.vegan, lactose_free: r.lactose },
    source_nutrients: { enforce: r.healthier },
    nutrient_caps: caps,
    nutrient_floors: floors,
    nova_groups: r.nova.filter((n) => [1, 2, 3, 4].includes(n)),
  };
}
const rulesActive = () => state.rules.vegan || state.rules.lactose || state.rules.healthier || state.rules.allergens.length
  || state.rules.nutrient || state.rules.nova.length;
function rulesBar(onChange, { showSameCategory = false, showHealthier = false } = {}) {
  const box = h("div", { class: "rules", role: "group", "aria-label": "Your rules" });
  const change = () => { store.set("rules", state.rules); draw(); onChange(); };
  let timer;
  const pickNutrient = (key) => {
    state.rules.nutrient = key;
    const nf = NUTRIENT_FILTERS[key];
    state.rules.nutMode = nf ? nf.mode : "lte";
    state.rules.nutValue = nf ? nf.value : "";
    change();
  };
  const nutrientRow = () => {
    const nf = NUTRIENT_FILTERS[state.rules.nutrient];
    return h("div", { class: "rules-row" },
      h("span", { class: "muted small" }, "Nutrient per 100 g"),
      h("select", { "aria-label": "Nutrient to limit", onchange: (e) => pickNutrient(e.target.value) },
        h("option", { value: "", selected: !nf }, "No limit"),
        Object.entries(NUTRIENT_FILTERS).map(([k, v]) => h("option", { value: k, selected: k === state.rules.nutrient }, v.label))),
      nf ? [
        h("select", { "aria-label": "At most or at least", onchange: (e) => { state.rules.nutMode = e.target.value; change(); } },
          h("option", { value: "lte", selected: state.rules.nutMode === "lte" }, "at most"),
          h("option", { value: "gte", selected: state.rules.nutMode === "gte" }, "at least")),
        h("input", { type: "number", min: "0", step: String(nf.step), value: String(state.rules.nutValue), "aria-label": `${nf.label} per 100 g`,
          oninput: (e) => {
            state.rules.nutValue = e.target.value; store.set("rules", state.rules);
            clearTimeout(timer); timer = setTimeout(onChange, 450);
          } }),
        h("span", { class: "muted small" }, nf.unit),
      ] : null);
  };
  const toggle = (key, text) => h("button", { class: "btn small", "aria-pressed": !!state.rules[key],
    onclick: () => { state.rules[key] = !state.rules[key]; change(); } }, text);
  function draw() {
    box.replaceChildren(...[
      h("div", { class: "rules-row" },
        h("b", {}, "My rules"),
        toggle("vegan", "Vegan"), toggle("lactose", "Lactose free"),
        showSameCategory ? toggle("samecat", "Same category") : null,
        showHealthier ? toggle("healthier", "Not worse in sugar, salt, fat, energy") : null),
      h("div", { class: "rules-row" },
        h("span", { class: "muted small" }, "Never contains"),
        state.rules.allergens.map((a) => h("span", { class: "chip danger" }, titleCase(a),
          h("button", { "aria-label": "Remove " + a, onclick: () => { state.rules.allergens = state.rules.allergens.filter((x) => x !== a); change(); } }, "×"))),
        ALLERGENS.filter((a) => !state.rules.allergens.includes(a)).slice(0, 6).map((a) =>
          h("button", { class: "chip link", onclick: () => { state.rules.allergens = [...state.rules.allergens, a]; change(); } }, "+ " + titleCase(a)))),
      nutrientRow(),
      h("div", { class: "rules-row" },
        h("span", { class: "muted small" }, "NOVA group"),
        [1, 2, 3, 4].map((n) => h("button", { class: "btn small", "aria-pressed": state.rules.nova.includes(n), title: NOVA_INFO[n][0],
          onclick: () => {
            state.rules.nova = state.rules.nova.includes(n) ? state.rules.nova.filter((x) => x !== n) : [...state.rules.nova, n].sort();
            change();
          } }, `${n} ${NOVA[n]}`))),
      (state.rules.nutrient || state.rules.nova.length)
        ? h("p", { class: "muted small" }, "Products with no data for the chosen nutrient or NOVA group are hidden, because the rule cannot be checked for them.") : null,
      novaExplainer(),
    ].filter(Boolean));
  }
  draw();
  return box;
}

/* ------------------------------------------------------------ cards */
function productCard(p, { extra = null, source = null } = {}) {
  const deltas = source ? deltaBadges(source, p) : [];
  return h("article", { class: "card" },
    h("div", { class: "head" }, tile(p),
      h("div", { style: "min-width:0;flex:1" },
        h("a", { class: "name", href: "#/product/" + encodeURIComponent(p.id) }, p.product_name),
        h("div", { class: "meta" }, [p.brand, titleCase(p.categories.at(-1))].filter(Boolean).join(", ")))),
    h("div", { class: "foot-row" }, nsBadge(p),
      p.allergens.length ? h("span", { class: "chip danger" }, "contains " + p.allergens.slice(0, 2).map(titleCase).join(", ") + (p.allergens.length > 2 ? "..." : "")) : null,
      saveButton(p)),
    extra, deltas.length ? h("div", { class: "foot-row", style: "margin-top:0" }, deltas) : null);
}
const skeletons = (n = 6) => h("div", { class: "grid" }, Array.from({ length: n }, () => h("div", { class: "skel" })));
const emptyBox = (title, text) => h("div", { class: "empty" }, h("h3", {}, title), h("p", { style: "margin-top:6px" }, text));
const errorBox = (e) => h("div", { class: "err", role: "alert" }, "Something went wrong. " + (e.message || e));

/* ------------------------------------------------------------ views */
let token = 0;
const mount = (...nodes) => view.replaceChildren(...nodes);
function crumbs(...parts) {
  return h("nav", { class: "crumbs", "aria-label": "Breadcrumb" },
    parts.flatMap((p, i) => [i ? "/" : null, p.href ? h("a", { href: p.href }, p.text) : h("span", {}, p.text)]));
}

async function homeView(my) {
  const input = h("input", { type: "search", placeholder: "Try nutella, greek yogurt or oat drink", "aria-label": "Search products" });
  const go = (q) => { location.hash = "#/search?q=" + encodeURIComponent(q); };
  const form = h("form", { class: "search", onsubmit: (e) => { e.preventDefault(); if (input.value.trim()) go(input.value.trim()); } },
    svg('<circle cx="11" cy="11" r="7" fill="none" stroke="currentColor" stroke-width="2"/><path d="M20 20l-4-4" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>'), input);
  form.firstChild.style.flex = "none";
  Object.assign(input.style, { flex: 1, border: 0, background: "none", color: "var(--ink)", font: "inherit", padding: "13px 10px", outline: "none", minWidth: 0 });
  const surprise = h("div", {}, skeletons(4));
  const recent = h("div");
  mount(
    h("section", { class: "hero" },
      h("h1", {}, "Find a better swap for any food."),
      h("p", { class: "lead" }, "Pick a product and see close alternatives that follow your rules. Allergens and diets are hard rules, never a soft score."),
      h("div", { class: "hero-box" }, form, h("button", { class: "btn primary", onclick: () => randomOne() }, "Surprise me")),
      h("div", { class: "chips" }, ["Nutella", "greek yogurt", "oat drink", "corn flakes", "шоколадный батончик"].map((t) =>
        h("button", { class: "chip link", onclick: () => go(t) }, t)))),
    h("section", { class: "section" }, h("header", {}, h("h2", {}, "Set your rules once")),
      rulesBar(() => {}, {})),
    h("section", { class: "section" }, h("header", {}, h("h2", {}, "How it works")),
      h("div", { class: "steps" },
        h("div", { class: "step" }, h("b", {}, "1"), h("h3", {}, "Pick a product"), h("p", { class: "muted small" }, "Search by name, or describe it in your own words and language.")),
        h("div", { class: "step" }, h("b", {}, "2"), h("h3", {}, "We find close products"), h("p", { class: "muted small" }, "A language model turns names into vectors and a fast index finds the nearest ones.")),
        h("div", { class: "step" }, h("b", {}, "3"), h("h3", {}, "Your rules are checked"), h("p", { class: "muted small" }, "Every candidate is verified against your allergens and diet before it is shown.")))),
    h("section", { class: "section" }, h("header", {}, h("h2", {}, "Discover"), h("button", { class: "btn small", onclick: () => homeView(++token) }, "Shuffle")), surprise),
    state.recent.length ? h("section", { class: "section" }, h("header", {}, h("h2", {}, "Recently viewed")), recent) : null);
  async function randomOne() {
    try {
      const head = await api("/products?limit=1");
      const data = await api(`/products?limit=1&offset=${Math.floor(Math.random() * head.total)}`);
      if (data.items[0]) location.hash = "#/product/" + encodeURIComponent(data.items[0].id);
    } catch (e) { toast(e.message); }
  }
  try {
    const head = await api("/products?limit=1");
    const data = await api(`/products?limit=80&offset=${Math.floor(Math.random() * Math.max(1, head.total - 80))}`);
    if (my !== token) return;
    remember(data.items);
    const pool = data.items.filter((p) => grade(p) !== "?").sort(() => Math.random() - 0.5).slice(0, 8);
    surprise.replaceChildren(h("div", { class: "grid" }, pool.map((p) => productCard(p))));
    if (state.recent.length) recent.replaceChildren(h("div", { class: "grid" }, (await details(state.recent)).slice(0, 4).map((p) => productCard(p))));
  } catch (e) { surprise.replaceChildren(errorBox(e)); }
}

async function searchView(q, my) {
  document.title = `${q}, BiteSmart`;
  const byName = h("div", {}, skeletons(3)), byMeaning = h("div", {}, skeletons(3));
  const rules = rulesBar(runMeaning);
  mount(crumbs({ text: "Home", href: "#/" }, { text: "Search" }),
    h("h1", { style: "font-size:clamp(24px,3.4vw,34px)" }, `Results for "${q}"`),
    h("div", { style: "margin:16px 0" }, rules),
    h("section", { class: "section" }, h("header", {}, h("h2", {}, "Closest by meaning"),
      h("span", { class: "muted small" }, "Understands words and languages, follows your rules")), byMeaning),
    h("section", { class: "section" }, h("header", {}, h("h2", {}, "Name matches"),
      h("span", { class: "muted small" }, "Plain text match in name and brand")), byName));
  api(`/products?limit=12&q=${encodeURIComponent(q)}`).then((d) => {
    if (my !== token) return;
    remember(d.items);
    byName.replaceChildren(d.items.length ? h("div", { class: "grid" }, d.items.map((p) => productCard(p)))
      : emptyBox("No product has this text in its name", "Look at the meaning results above."));
  }).catch((e) => byName.replaceChildren(errorBox(e)));
  async function runMeaning() {
    byMeaning.replaceChildren(skeletons(3));
    try {
      const d = await api("/v1/search", { method: "POST", body: JSON.stringify({ query: q, k: 12, constraints: constraints() }) });
      if (my !== token) return;
      const items = await details(d.hits.map((x) => x.id));
      const sim = new Map(d.hits.map((x) => [x.id, x.similarity]));
      byMeaning.replaceChildren(items.length
        ? h("div", { class: "grid" }, items.map((p) => productCard(p, { extra: matchRow(sim.get(p.id)) })))
        : emptyBox("Nothing passes your rules", "Relax a rule above to see more products."));
    } catch (e) { byMeaning.replaceChildren(errorBox(e)); }
  }
  runMeaning();
}
const matchRow = (s) => h("div", { class: "match", title: "Cosine similarity " + s.toFixed(3) },
  h("span", { class: "meter" }, h("i", { style: `width:${Math.max(0, Math.min(1, (s - 0.6) / 0.4)) * 100}%` })), `${Math.round(s * 100)}% match`);

const hasNutrition = (p) => NUTRIENTS.some(([key]) => nut(p, key) != null);
function nutritionTable(p) {
  if (!hasNutrition(p)) return h("p", { class: "muted" }, "This product has no nutrition data in Open Food Facts.");
  return h("table", { class: "nut" },
    h("caption", { class: "small muted", style: "text-align:left;padding-bottom:6px" }, "Per 100 g"),
    h("tbody", {}, NUTRIENTS.map(([key, label, unit, , d]) => {
      const v = nut(p, key), l = level(key, v);
      return h("tr", {}, h("th", { scope: "row", style: "font-weight:500" }, l ? h("span", { class: "lvl", "data-l": l, title: l + " level" }) : null, label),
        h("td", { class: "num" }, v == null ? h("span", { class: "muted" }, "n/a") : `${num(v, d)} ${unit}`));
    })));
}

async function productView(id, my) {
  mount(h("div", { class: "pdp" }, h("div", {}, h("div", { class: "skel", style: "height:320px" })), h("div", {}, skeletons(2))));
  let p;
  try { p = (await details([id]))[0]; } catch (e) { mount(errorBox(e)); return; }
  if (my !== token) return;
  if (!p) { mount(crumbs({ text: "Home", href: "#/" }, { text: "Not found" }), emptyBox("Product not found", "It may have been removed. Search again.")); return; }
  document.title = `${p.product_name}, BiteSmart`;
  pushRecent(p.id);
  const swaps = h("div", {}, skeletons(4));
  const stats = h("p", { class: "muted small", style: "margin-top:12px" });
  const more = h("div", { style: "margin-top:14px;text-align:center" });
  const rules = rulesBar(loadSwaps, { showSameCategory: true, showHealthier: true });
  const cat = p.categories.at(-1);

  mount(
    crumbs({ text: "Home", href: "#/" }, p.categories[0] ? { text: titleCase(p.categories[0]), href: "#/search?q=" + encodeURIComponent(p.categories[0].replace(/-/g, " ")) } : { text: "Products" }, { text: p.product_name }),
    h("div", { class: "pdp" },
      h("div", {},
        h("section", { class: "panel" },
          h("div", { class: "pdp-head" }, tile(p),
            h("div", { style: "min-width:0" }, h("h1", {}, p.product_name),
              h("p", { class: "muted" }, [p.brand, cat ? titleCase(cat) : null].filter(Boolean).join(", ")))),
          h("div", { class: "badges" }, nsScale(p), novaBadge(p)),
          novaNote(p),
          h("div", { class: "btnrow" },
            h("button", { class: "btn primary", onclick: () => $("#swaps").scrollIntoView() }, "See better swaps"),
            (() => { const b = h("button", { class: "btn", "aria-pressed": isSaved(p.id) }, isSaved(p.id) ? "Saved" : "Save"); b.onclick = () => { toggleSaved(p.id); b.setAttribute("aria-pressed", isSaved(p.id)); b.textContent = isSaved(p.id) ? "Saved" : "Save"; }; return b; })())),
        h("section", { class: "panel" }, h("h2", { style: "margin-bottom:10px" }, "Allergens and labels"),
          p.allergens.length ? h("div", { class: "chips" }, p.allergens.map((a) => h("span", { class: "chip danger" }, "contains " + titleCase(a)))) : h("p", { class: "muted small" }, "No allergen is listed in the data. That is not a guarantee."),
          p.traces.length ? h("div", { class: "chips", style: "margin-top:8px" }, p.traces.map((a) => h("span", { class: "chip" }, "may contain " + titleCase(a)))) : null,
          p.labels.length ? h("div", { class: "chips", style: "margin-top:10px" }, p.labels.slice(0, 12).map((l) => h("span", { class: "chip good" }, titleCase(l)))) : null),
        p.ingredients ? h("section", { class: "panel" }, h("h2", { style: "margin-bottom:8px" }, "Ingredients"), h("p", { class: "muted" }, p.ingredients)) : null),
      h("div", {},
        h("section", { class: "panel" }, h("h2", { style: "margin-bottom:6px" }, "Nutrition facts"), nutritionTable(p),
          h("div", { class: "legend" }, h("span", {}, h("i", { class: "lvl", "data-l": "low" }), "low"), h("span", {}, h("i", { class: "lvl", "data-l": "mid" }), "medium"), h("span", {}, h("i", { class: "lvl", "data-l": "high" }), "high"))),
        h("section", { class: "panel" }, h("h2", { style: "margin-bottom:8px" }, "Categories"),
          h("div", { class: "chips" }, p.categories.slice(0, 10).map((c) => h("a", { class: "chip link", href: "#/search?q=" + encodeURIComponent(c.replace(/-/g, " ")) }, titleCase(c)))),
          p.countries.length ? h("p", { class: "muted small", style: "margin-top:12px" }, "Sold in " + p.countries.slice(0, 6).map(titleCase).join(", ")) : null))),
    h("section", { class: "section", id: "swaps" },
      h("header", {}, h("h2", {}, "Better swaps for this product"), h("span", { class: "muted small" }, "Close in meaning and checked against your rules")),
      rules, h("div", { style: "margin-top:16px" }, swaps), more, stats,
      h("details", { class: "how" }, h("summary", {}, "How were these chosen?"),
        h("p", { style: "margin-top:8px" }, "The product name and categories are turned into a 384 number vector by the multilingual-e5-small model. A vector index returns the nearest products, then each one is verified against your hard rules. Allergens and diets are never traded against similarity."))));

  async function loadSwaps() {
    swaps.replaceChildren(skeletons(4)); more.replaceChildren(); stats.textContent = "";
    try {
      const d = await api("/v1/recommend", { method: "POST", body: JSON.stringify({ source_id: p.id, top_n: 24, config: { candidate_search: { hard_constraints: constraints() } } }) });
      if (my !== token) return;
      const items = await details(d.items.map((x) => x.id));
      const info = new Map(d.items.map((x) => [x.id, x]));
      const render = (n) => {
        swaps.replaceChildren(items.length
          ? h("div", { class: "grid" }, items.slice(0, n).map((a) => productCard(a, { source: p, extra: h("div", {},
              matchRow(info.get(a.id).similarity),
              h("div", { class: "reason" }, (info.get(a.id).reasons || []).slice(0, 2).join(". ")),
              h("div", { class: "btnrow", style: "position:relative;z-index:2" },
                h("a", { class: "btn small", href: `#/compare?a=${encodeURIComponent(p.id)}&b=${encodeURIComponent(a.id)}` }, "Compare with this one"))) })))
          : emptyBox("Nothing passes your rules", "Relax a rule above, or this product has no close match in the catalog."));
        more.replaceChildren(items.length > n ? h("button", { class: "btn", onclick: () => render(items.length) }, `Show ${items.length - n} more`) : null);
      };
      render(8);
      const s = d.stats;
      stats.textContent = `Index ${s.index}. ${s.retrieved} candidates found, ${s.after_verification} passed your rules, ${s.returned} returned, ${s.latency_ms} ms.`;
    } catch (e) { swaps.replaceChildren(errorBox(e)); }
  }
  loadSwaps();
}

function compareRow(label, a, b, key, lowerBetter, unit, d) {
  const va = nut(a, key), vb = nut(b, key);
  let diffCell = h("td", { class: "num muted" }, "n/a");
  if (va != null && vb != null) {
    const diff = vb - va;
    const same = Math.abs(diff) < Math.pow(10, -d) / 2;
    const better = lowerBetter ? diff < 0 : diff > 0;
    diffCell = h("td", { class: "num" }, same ? h("span", { class: "muted" }, "same") :
      h("span", { class: "delta " + (better ? "good" : "bad") }, `${diff > 0 ? "+" : "-"}${num(Math.abs(diff), d)} ${unit}`));
  }
  const cell = (p, v) => h("td", { class: "num" }, level(key, v) ? h("span", { class: "lvl", "data-l": level(key, v) }) : null, v == null ? "n/a" : `${num(v, d)} ${unit}`);
  return h("tr", {}, h("th", { scope: "row", style: "font-weight:500" }, label), cell(a, va), cell(b, vb), diffCell);
}
async function compareView(aId, bId, my) {
  mount(skeletons(2));
  let a, b;
  try { [a, b] = await details([aId, bId]); } catch (e) { mount(errorBox(e)); return; }
  if (my !== token) return;
  if (!a || !b) { mount(emptyBox("Cannot compare", "One of the products was not found."), h("a", { class: "btn", href: "#/" }, "Home")); return; }
  document.title = "Compare, BiteSmart";
  const facts = [];
  for (const [key, label, unit, lower, d] of NUTRIENTS) {
    const va = nut(a, key), vb = nut(b, key);
    if (va == null || vb == null || Math.abs(vb - va) < Math.pow(10, -d) / 2) continue;
    const better = lower ? vb < va : vb > va;
    if (better) facts.push(`${num(Math.abs(vb - va), d)} ${unit} ${lower ? "less" : "more"} ${label.toLowerCase()}`);
  }
  const worse = NUTRIENTS.filter(([key, , , lower]) => { const va = nut(a, key), vb = nut(b, key); return va != null && vb != null && (lower ? vb > va : vb < va) && Math.abs(vb - va) > 0.05; }).map(([, label]) => label.toLowerCase());
  const newAllergens = b.allergens.filter((x) => !a.allergens.includes(x)), dropped = a.allergens.filter((x) => !b.allergens.includes(x));
  const head = (p, tag) => h("div", { class: "panel" }, h("p", { class: "muted small" }, tag),
    h("div", { class: "pdp-head", style: "margin-top:6px" }, tile(p), h("div", { style: "min-width:0" },
      h("h2", {}, h("a", { href: "#/product/" + encodeURIComponent(p.id) }, p.product_name)), h("p", { class: "muted small" }, p.brand || titleCase(p.categories.at(-1))))),
    h("div", { class: "badges" }, nsScale(p)), novaBadge(p),
    p.allergens.length ? h("div", { class: "chips", style: "margin-top:10px" }, p.allergens.map((x) => h("span", { class: "chip danger" }, "contains " + titleCase(x)))) : h("p", { class: "muted small", style: "margin-top:10px" }, "No allergen listed"));
  mount(crumbs({ text: "Home", href: "#/" }, { text: a.product_name, href: "#/product/" + encodeURIComponent(a.id) }, { text: "Compare" }),
    h("h1", { style: "font-size:clamp(24px,3.4vw,34px)" }, "Compare"),
    h("div", { class: "verdict", role: "status" }, h("b", {}, "Summary"),
      h("ul", {}, facts.length ? facts.map((f) => h("li", {}, `Swap has ${f}.`))
        : h("li", {}, hasNutrition(a) && hasNutrition(b) ? "No nutrition advantage in the data." : "Not enough nutrition data to compare, one product has none."),
        worse.length ? h("li", {}, `Swap is worse in ${worse.join(", ")}.`) : null,
        dropped.length ? h("li", {}, `Swap no longer lists ${dropped.map(titleCase).join(", ")}.`) : null,
        newAllergens.length ? h("li", { style: "color:var(--danger);font-weight:700" }, `Swap adds ${newAllergens.map(titleCase).join(", ")}.`) : null)),
    h("div", { class: "cmp" }, head(a, "Your product"), head(b, "The swap")),
    h("section", { class: "panel", style: "margin-top:16px" }, h("h2", { style: "margin-bottom:6px" }, "Nutrition per 100 g"),
      h("table", { class: "nut" }, h("thead", {}, h("tr", {}, h("th", {}, ""), h("th", { class: "num" }, "Yours"), h("th", { class: "num" }, "Swap"), h("th", { class: "num" }, "Change"))),
        h("tbody", {}, NUTRIENTS.map(([key, label, unit, lower, d]) => compareRow(label, a, b, key, lower, unit, d))))),
    h("div", { class: "btnrow", style: "margin-top:16px" },
      h("a", { class: "btn", href: `#/compare?a=${encodeURIComponent(b.id)}&b=${encodeURIComponent(a.id)}` }, "Swap sides"),
      h("a", { class: "btn primary", href: "#/product/" + encodeURIComponent(b.id) }, "Open the swap"),
      h("button", { class: "btn", onclick: () => { if (!isSaved(b.id)) toggleSaved(b.id); else toast("Already saved"); } }, "Save the swap")));
}

async function savedView(my) {
  mount(crumbs({ text: "Home", href: "#/" }, { text: "Saved" }), h("h1", { style: "font-size:clamp(24px,3.4vw,34px)" }, "Your saved products"), skeletons(3));
  let items = [];
  try { items = await details(state.saved); } catch (e) { mount(errorBox(e)); return; }
  if (my !== token) return;
  const box = h("div");
  function draw() {
    items = items.filter((p) => isSaved(p.id));
    box.replaceChildren(items.length ? h("div", { class: "grid" }, items.map((p) => productCard(p, { extra: h("div", { class: "btnrow", style: "position:relative;z-index:2" },
      h("a", { class: "btn small", href: "#/product/" + encodeURIComponent(p.id) }, "Find swaps")) })))
      : emptyBox("Nothing saved yet", "Tap the heart on any product to keep it here."));
  }
  draw();
  mount(crumbs({ text: "Home", href: "#/" }, { text: "Saved" }),
    h("div", { style: "display:flex;justify-content:space-between;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:16px" },
      h("h1", { style: "font-size:clamp(24px,3.4vw,34px)" }, "Your saved products"),
      h("div", { class: "btnrow" },
        h("button", { class: "btn small", onclick: async () => {
          const text = items.map((p) => `- ${p.product_name}${p.brand ? " (" + p.brand + ")" : ""}`).join("\n");
          try { await navigator.clipboard.writeText(text); toast("List copied"); } catch { toast("Copy is not allowed here"); } } }, "Copy list"),
        h("button", { class: "btn small", onclick: () => { state.saved = []; store.set("saved", []); $("#savedCount").textContent = 0; draw(); } }, "Clear all"))),
    box);
  box.addEventListener("click", (e) => { if (e.target.closest(".save")) setTimeout(draw, 0); });
}

/* ------------------------------------------------------------ router */
function route() {
  const my = ++token;
  const [path, query = ""] = location.hash.replace(/^#/, "").split("?");
  const params = new URLSearchParams(query);
  const parts = path.split("/").filter(Boolean);
  window.scrollTo(0, 0);
  document.title = "BiteSmart, smarter food swaps";
  if (parts[0] !== "search") $("#q").value = "";
  if (!parts.length) return homeView(my);
  if (parts[0] === "search") { $("#q").value = params.get("q") || ""; return searchView(params.get("q") || "", my); }
  if (parts[0] === "product" && parts[1]) return productView(decodeURIComponent(parts[1]), my);
  if (parts[0] === "compare") return compareView(params.get("a"), params.get("b"), my);
  if (parts[0] === "saved") return savedView(my);
  mount(emptyBox("Page not found", "Go back to the home page."), h("p", { style: "text-align:center;margin-top:12px" }, h("a", { class: "btn primary", href: "#/" }, "Home")));
}
addEventListener("hashchange", route);

/* ------------------------------------------------------------ header search with suggestions */
(function header() {
  const input = $("#q"), list = $("#suggest"), form = $("#searchForm");
  let timer, items = [], active = -1;
  const close = () => { list.hidden = true; active = -1; };
  const mark = () => [...list.children].forEach((li, i) => li.setAttribute("aria-selected", i === active));
  input.addEventListener("input", () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (q.length < 2) return close();
    timer = setTimeout(async () => {
      try {
        const d = await api(`/products?limit=6&q=${encodeURIComponent(q)}`);
        items = d.items; remember(items);
        list.replaceChildren(...items.map((p) => h("li", { role: "option", onmousedown: (e) => { e.preventDefault(); location.hash = "#/product/" + encodeURIComponent(p.id); close(); } },
          tile(p), h("div", {}, h("div", {}, p.product_name), h("div", { class: "sub" }, [p.brand, titleCase(p.categories.at(-1))].filter(Boolean).join(", "))))));
        list.append(h("li", { role: "option", onmousedown: (e) => { e.preventDefault(); form.requestSubmit(); } }, h("div", { class: "sub" }, `Search by meaning for "${q}"`)));
        list.hidden = false; active = -1;
      } catch { close(); }
    }, 200);
  });
  input.addEventListener("keydown", (e) => {
    if (list.hidden) return;
    const n = list.children.length;
    if (e.key === "ArrowDown") { active = (active + 1) % n; mark(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { active = (active - 1 + n) % n; mark(); e.preventDefault(); }
    else if (e.key === "Escape") close();
    else if (e.key === "Enter" && active >= 0) { e.preventDefault(); list.children[active].dispatchEvent(new MouseEvent("mousedown")); }
  });
  input.addEventListener("blur", () => setTimeout(close, 120));
  addEventListener("hashchange", () => { clearTimeout(timer); close(); });
  form.addEventListener("submit", (e) => { e.preventDefault(); const q = input.value.trim(); close(); if (q) location.hash = "#/search?q=" + encodeURIComponent(q); });
  $("#theme").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark"; store.set("theme", root.dataset.theme);
  });
  const theme = store.get("theme", null); if (theme) document.documentElement.dataset.theme = theme;
  $("#savedCount").textContent = state.saved.length;
})();

/* ------------------------------------------------------------ start */
(async () => {
  try {
    const hl = await (await fetch("/healthz")).json();
    state.health = hl;
    $("#status").textContent = `${hl.catalog_size.toLocaleString("en-US")} products, index ${hl.index}, model ${hl.model}`;
  } catch { $("#status").textContent = "The server is not reachable."; }
  route();
})();
