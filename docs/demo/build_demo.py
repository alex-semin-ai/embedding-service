"""Builds docs/demo/index.html, a single offline page that shows the system without Docker.

Everything on the page comes from files in the repository. Nothing is invented.
  - benchmark tables from docs/benchmarks/kaggle_20261122/*/results.csv
  - the scripted tour from a real compose demo log (see TOUR_LOG)
Run from the repository root:  uv run python docs/demo/build_demo.py
"""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs" / "benchmarks" / "kaggle_20261122"
TOUR_LOG = ROOT / "docs" / "demo" / "tour_run.log"
OUT = ROOT / "docs" / "demo" / "index.html"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def numeric(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for row in rows:
        item: dict[str, object] = {}
        for key, value in row.items():
            try:
                item[key] = float(value)
            except (TypeError, ValueError):
                item[key] = value
        out.append(item)
    return out


def tour_steps(log: Path) -> list[dict[str, str]]:
    """Steps 1 to 5 of the scripted demo, copied from a real run."""
    lines = []
    for raw in log.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^\S*demo-1\s+\|\s?(.*)$", raw)
        if match:
            lines.append(match.group(1).rstrip())
    steps: list[dict[str, str]] = []
    current: dict[str, list[str]] | None = None
    for line in lines:
        head = re.match(r"^== (\d+)\. (.*)$", line)
        if head:
            if int(head.group(1)) >= 6:
                break
            current = {"title": [head.group(2)], "body": []}
            steps.append(current)  # type: ignore[arg-type]
        elif current is not None and line.strip():
            current["body"].append(line)
    return [{"title": s["title"][0], "body": "\n".join(s["body"])} for s in steps]  # type: ignore[index]


def main() -> None:
    data = {
        "f1": numeric(read_csv(BENCH / "f1_recall_latency" / "results.csv")),
        "f2": numeric(read_csv(BENCH / "f2_scaling" / "results.csv")),
        "f3": numeric(read_csv(BENCH / "f3_filters" / "results.csv")),
        "f5": numeric(read_csv(BENCH / "f5_quality" / "results.csv")),
        "env": json.loads((BENCH / "environment.json").read_text(encoding="utf-8")),
        "tour": tour_steps(TOUR_LOG),
    }
    page = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    OUT.write_text(page, encoding="utf-8")
    logger.info("wrote %s (%d KB)", OUT, len(page) // 1024)


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BiteSmart RecSys demo</title>
<style>
:root{
  --bg:#f6f7f9;--panel:#fff;--ink:#16202b;--muted:#5d6b7a;--line:#dde2e8;--accent:#2563eb;
  --good:#15803d;--warn:#b45309;--code:#0f172a;--codeink:#e2e8f0;
  --c-numpy_exact:#64748b;--c-faiss_flat:#0891b2;--c-faiss_hnsw:#2563eb;--c-faiss_ivf:#d97706;
  --c-hnswlib:#16a34a;--c-qdrant:#c026d3;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#0e141b;--panel:#161e27;--ink:#e6edf3;--muted:#93a1b0;--line:#27323e;--accent:#6ea8fe;
  --good:#4ade80;--warn:#fbbf24;--code:#0a0f15;--codeink:#d6e0ea;
  --c-numpy_exact:#94a3b8;--c-faiss_flat:#22d3ee;--c-faiss_hnsw:#60a5fa;--c-faiss_ivf:#fbbf24;
  --c-hnswlib:#4ade80;--c-qdrant:#e879f9;}}
:root[data-theme="dark"]{
  --bg:#0e141b;--panel:#161e27;--ink:#e6edf3;--muted:#93a1b0;--line:#27323e;--accent:#6ea8fe;
  --good:#4ade80;--warn:#fbbf24;--code:#0a0f15;--codeink:#d6e0ea;
  --c-numpy_exact:#94a3b8;--c-faiss_flat:#22d3ee;--c-faiss_hnsw:#60a5fa;--c-faiss_ivf:#fbbf24;
  --c-hnswlib:#4ade80;--c-qdrant:#e879f9;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,Segoe UI,Roboto,sans-serif}
header{padding:28px 16px 8px;max-width:1080px;margin:0 auto}
h1{font-size:28px;margin:0 0 4px}
.sub{color:var(--muted);margin:0}
nav{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);z-index:5}
nav .in{max-width:1080px;margin:0 auto;padding:0 16px;display:flex;gap:4px;overflow-x:auto}
nav button{background:none;border:0;border-bottom:3px solid transparent;color:var(--muted);
  padding:12px 12px;font:inherit;cursor:pointer;white-space:nowrap}
nav button[aria-selected="true"]{color:var(--ink);border-bottom-color:var(--accent);font-weight:600}
main{max-width:1080px;margin:0 auto;padding:20px 16px 60px}
section{display:none}section.on{display:block}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px;margin:0 0 16px}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(200px,1fr))}
.stat b{display:block;font-size:26px}
.stat span{color:var(--muted);font-size:14px}
h2{font-size:20px;margin:0 0 8px}h3{font-size:16px;margin:0 0 6px}
p{margin:0 0 10px}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.flow .box{border:1px solid var(--line);border-radius:10px;padding:10px 12px;background:var(--bg);font-size:14px}
.flow .arrow{color:var(--muted)}
pre{background:var(--code);color:var(--codeink);padding:12px;border-radius:10px;overflow-x:auto;
  font:13px/1.5 ui-monospace,Consolas,monospace;margin:8px 0 0;white-space:pre-wrap;word-break:break-word}
.step{display:none}.step.on{display:block}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:10px}
select,button.pill,input[type=checkbox]{font:inherit}
select{background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:6px 8px}
button.pill{background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:999px;padding:6px 14px;cursor:pointer}
button.pill[aria-pressed="true"]{border-color:var(--accent);color:var(--accent);font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 0}
.legend button{border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:999px;
  padding:3px 10px;font-size:13px;cursor:pointer;display:inline-flex;gap:6px;align-items:center}
.legend button[aria-pressed="false"]{opacity:.4}
.legend i{width:10px;height:10px;border-radius:50%;display:inline-block}
canvas{width:100%;height:380px;display:block}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
.tablewrap{overflow-x:auto}
.note{color:var(--muted);font-size:14px}
.tip{position:fixed;pointer-events:none;background:var(--panel);border:1px solid var(--line);
  border-radius:8px;padding:6px 9px;font-size:13px;display:none;z-index:9;box-shadow:0 4px 14px #0003}
.bar{height:8px;border-radius:4px;background:var(--accent);min-width:2px}
.good{color:var(--good)}.warn{color:var(--warn)}
@media (max-width:560px){h1{font-size:23px}canvas{height:300px}}
</style>
</head>
<body>
<header>
  <h1>BiteSmart RecSys</h1>
  <p class="sub">OpenAI compatible embeddings server with dynamic batching, a comparison of vector indexes, and a product substitution recommender.</p>
</header>
<nav><div class="in" role="tablist" id="tabs"></div></nav>
<main>

<section id="overview">
  <div class="card">
    <h2>What the system does</h2>
    <p>It turns product names into vectors, finds similar products quickly, and treats allergens and diets as hard rules. A vegan or milk free filter is never a soft score, so an unsafe product cannot be returned.</p>
    <div class="flow" aria-label="Pipeline">
      <span class="box">Client or OpenAI SDK</span><span class="arrow">to</span>
      <span class="box">FastAPI <code>/v1/embeddings</code></span><span class="arrow">to</span>
      <span class="box">Dynamic batcher</span><span class="arrow">to</span>
      <span class="box">ONNX model e5-small, 384 d</span><span class="arrow">to</span>
      <span class="box">Vector index with filters</span><span class="arrow">to</span>
      <span class="box">Hard constraint check, scoring, reasons</span>
    </div>
  </div>
  <div class="grid" id="stats"></div>
  <div class="card" style="margin-top:16px">
    <h2>About this page</h2>
    <p>This page runs offline and needs no Docker. The tour and all charts show real output from the project. The tour is a captured run of the compose demo and the charts come from the Kaggle benchmark over 100,000 Open Food Facts products.</p>
    <p class="note">The page does not run the model itself. To talk to the live server, see the last tab.</p>
  </div>
</section>

<section id="tour">
  <div class="card">
    <h2>Scripted tour of the live system</h2>
    <p>This is the output of the one command demo, step by step. Use the buttons to move through it.</p>
    <div class="controls" id="tourbtns"></div>
    <div id="tourbody"></div>
  </div>
</section>

<section id="bench">
  <div class="card">
    <h2>Index benchmark explorer</h2>
    <div class="controls">
      <label>Stage <select id="stage">
        <option value="f1">F1 Recall against latency (99K vectors, no filter)</option>
        <option value="f2">F2 Latency against collection size</option>
        <option value="f3">F3 Behaviour under metadata filters</option>
      </select></label>
      <label id="effortWrap">Search effort <select id="effort">
        <option value="0">Low</option><option value="1" selected>Medium</option><option value="2">High</option>
      </select></label>
      <label id="familyWrap">Filter type <select id="family">
        <option value="random">Random subset of products</option><option value="category">Product category</option>
      </select></label>
      <label id="metricWrap">Y axis <select id="metric">
        <option value="recall_at_k">Recall@10</option><option value="p50_ms">p50 latency (ms)</option>
      </select></label>
    </div>
    <canvas id="chart" role="img" aria-label="Benchmark chart"></canvas>
    <div class="legend" id="legend"></div>
    <p class="note" id="chartnote"></p>
  </div>
  <div class="card">
    <h3>Rows behind the chart</h3>
    <div class="tablewrap"><table id="benchtable"></table></div>
  </div>
</section>

<section id="quality">
  <div class="card">
    <h2>Search quality with approximate indexes (F5)</h2>
    <p>Task A looks up a product from a noisy version of its name. Task B finds the substitutes chosen in the thesis. Higher is better. An approximate index loses only a little against exact search, and Task B is hard for every method.</p>
    <div class="controls">
      <label>Metric <select id="qmetric">
        <option value="A_mrr@10">Task A MRR@10</option><option value="A_hit@1">Task A hit@1</option>
        <option value="A_recall@10">Task A recall@10</option><option value="A_ndcg@10">Task A nDCG@10</option>
        <option value="B_mrr@10">Task B MRR@10</option><option value="B_recall@10">Task B recall@10</option>
        <option value="B_ndcg@10">Task B nDCG@10</option>
      </select></label>
    </div>
    <div class="tablewrap"><table id="qtable"></table></div>
  </div>
</section>

<section id="conclusions">
  <div class="card">
    <h2>Conclusions</h2>
    <ul id="concl"></ul>
  </div>
  <div class="card">
    <h2>Run the live system</h2>
    <p>The published image is public on Docker Hub. With Docker running, use these two commands.</p>
    <pre>docker pull seminaleksandr/bitesmart-recsys:latest
docker run --rm -p 8000:8000 -e BITESMART_ONNX_FILE=onnx/model_qint8_avx512_vnni.onnx seminaleksandr/bitesmart-recsys:latest</pre>
    <p style="margin-top:12px">The full demo with Qdrant and the scripted tour runs with one command from the repository.</p>
    <pre>docker compose --profile demo up --build --abort-on-container-exit --exit-code-from demo</pre>
    <p class="note" style="margin-top:12px">Limits. The Kaggle benchmark ran each point once on a shared CPU with one query at a time. Qdrant is measured over HTTP, so its latency is not comparable with the in-process libraries.</p>
  </div>
</section>

</main>
<div class="tip" id="tip"></div>
<script>
const D = __DATA__;
const NAMES = {numpy_exact:"NumPy exact",faiss_flat:"FAISS Flat",faiss_hnsw:"FAISS HNSW",faiss_ivf:"FAISS IVF",hnswlib:"hnswlib",qdrant:"Qdrant (HTTP)"};
const ORDER = Object.keys(NAMES);
const $ = (s) => document.querySelector(s);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (x, d=3) => (typeof x === "number" ? (Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(d)) : x);

/* ---------- tabs ---------- */
const TABS = [["overview","Overview"],["tour","Live tour"],["bench","Benchmarks"],["quality","Search quality"],["conclusions","Conclusions"]];
const tabsEl = $("#tabs");
function show(id){
  TABS.forEach(([k]) => {$("#"+k).classList.toggle("on", k===id);});
  [...tabsEl.children].forEach(b => b.setAttribute("aria-selected", b.dataset.id===id));
  if(id==="bench") drawBench();
  try{history.replaceState(null,"","#"+id)}catch(e){}
}
TABS.forEach(([k,label]) => {const b=document.createElement("button");b.textContent=label;b.dataset.id=k;
  b.setAttribute("role","tab");b.onclick=()=>show(k);tabsEl.appendChild(b);});

/* ---------- overview stats ---------- */
(function(){
  const n99 = D.f1.filter(r=>r.filter==="none");
  const best = (idx, key, cmp) => D.f1.filter(r=>r.index===idx&&r.filter==="none").sort(cmp)[0];
  const exact = D.f1.find(r=>r.index==="faiss_flat"&&r.filter==="none");
  const hnsw = D.f1.filter(r=>r.index==="faiss_hnsw"&&r.filter==="none"&&r.recall_at_k>=0.95).sort((a,b)=>a.p50_ms-b.p50_ms)[0];
  const stats = [
    [D.f1[0].n.toLocaleString("en-US"), "products indexed in the benchmark"],
    [exact? exact.p50_ms.toFixed(1)+" ms":"", "exact search, p50 per query"],
    [hnsw? hnsw.p50_ms.toFixed(2)+" ms":"", "HNSW at recall "+(hnsw?hnsw.recall_at_k.toFixed(2):"")+" (about "+(hnsw?Math.round(exact.p50_ms/hnsw.p50_ms):"")+" times faster)"],
    [D.env.cpu_count+" CPU, "+D.env.ram_gb+" GB", "Kaggle machine used for the benchmark"],
  ];
  $("#stats").innerHTML = stats.map(([b,s])=>`<div class="card stat"><b>${b}</b><span>${s}</span></div>`).join("");
})();

/* ---------- tour ---------- */
(function(){
  const steps = D.tour; let cur = 0;
  const btns = $("#tourbtns"), body = $("#tourbody");
  steps.forEach((s,i)=>{const b=document.createElement("button");b.className="pill";
    b.textContent=(i+1)+". "+s.title.replace(/^server is up.*/,"Server is up");
    b.onclick=()=>go(i);btns.appendChild(b);});
  function go(i){
    cur=i;[...btns.children].forEach((b,j)=>b.setAttribute("aria-pressed",j===i));
    const s=steps[i];
    body.innerHTML=`<h3>${i+1}. ${esc(s.title)}</h3><pre>${esc(s.body)}</pre>`;
  }
  function esc(t){return t.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));}
  if(steps.length) go(0);
})();

/* ---------- benchmark chart ---------- */
const canvas = $("#chart"), ctx = canvas.getContext("2d");
let hits = [], hidden = new Set(), logx = false;
function series(stage){
  const eff = +$("#effort").value;
  if(stage==="f1"){
    const rows = D.f1.filter(r=>r.filter==="none");
    return ORDER.map(k=>({k,pts:rows.filter(r=>r.index===k&&r["build_params"]===firstBuild(rows,k)).map(r=>({x:r.p50_ms,y:r.recall_at_k,r}))})).filter(s=>s.pts.length);
  }
  if(stage==="f2"){
    return ORDER.map(k=>{
      const rows=D.f2.filter(r=>r.index===k&&r.filter==="none");
      const params=[...new Set(rows.map(r=>r.search_params))];
      const pick=params[Math.min(params.length-1, Math.round(eff/2*(params.length-1)))];
      return {k,pts:rows.filter(r=>r.search_params===pick).sort((a,b)=>a.n-b.n).map(r=>({x:r.n,y:r[$("#metric").value],r}))};
    }).filter(s=>s.pts.length);
  }
  return ORDER.map(k=>{
    const fam=$("#family").value;
    const rows=D.f3.filter(r=>r.index===k&&(r.filter==="none"||String(r.filter).startsWith(fam)));
    const params=[...new Set(rows.map(r=>r.search_params))];
    const pick=params[Math.min(params.length-1, Math.round(eff/2*(params.length-1)))];
    return {k,pts:rows.filter(r=>r.search_params===pick).sort((a,b)=>a.selectivity-b.selectivity).map(r=>({x:r.selectivity*100,y:r[$("#metric").value],r}))};
  }).filter(s=>s.pts.length);
}
function firstBuild(rows,k){return rows.find(r=>r.index===k)["build_params"];}
function xLabel(stage){return stage==="f1"?"p50 latency per query (ms, log scale)":stage==="f2"?"collection size (vectors)":"share of products that pass the filter (%, log scale)";}
function drawBench(){
  const stage=$("#stage").value;
  $("#effortWrap").style.display = stage==="f1"?"none":"";
  $("#metricWrap").style.display = stage==="f1"?"none":"";
  $("#familyWrap").style.display = stage==="f3"?"":"none";
  const all=series(stage);
  const dpr=window.devicePixelRatio||1, W=canvas.clientWidth, H=canvas.clientHeight;
  canvas.width=W*dpr;canvas.height=H*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
  const m={l:56,r:14,t:12,b:44}, pw=W-m.l-m.r, ph=H-m.t-m.b;
  const vis=all.filter(s=>!hidden.has(s.k));
  const xs=vis.flatMap(s=>s.pts.map(p=>p.x)), ys=vis.flatMap(s=>s.pts.map(p=>p.y));
  const metric = stage==="f1"?"recall_at_k":$("#metric").value;
  const xlog = stage!=="f2", ylog = metric==="p50_ms";
  const tr=(v,l)=>l?Math.log10(Math.max(v,1e-4)):v;
  let x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  if(!isFinite(x0)){ctx.fillStyle=css("--muted");ctx.fillText("Select at least one index",m.l,40);return;}
  if(metric==="recall_at_k"){y0=Math.max(0,Math.floor(y0*10)/10-0.02);y1=1.02;}
  else if(!ylog){y0=0;}
  const X=v=>m.l+(tr(v,xlog)-tr(x0,xlog))/((tr(x1,xlog)-tr(x0,xlog))||1)*pw;
  const Y=v=>m.t+ph-(tr(v,ylog)-tr(y0,ylog))/((tr(y1,ylog)-tr(y0,ylog))||1)*ph;
  ctx.strokeStyle=css("--line");ctx.fillStyle=css("--muted");ctx.font="12px system-ui";ctx.lineWidth=1;
  for(let i=0;i<=4;i++){
    const yv=ylog?Math.pow(10,tr(y0,true)+(tr(y1,true)-tr(y0,true))*i/4):y0+(y1-y0)*i/4;
    const yy=Y(yv);ctx.beginPath();ctx.moveTo(m.l,yy);ctx.lineTo(W-m.r,yy);ctx.stroke();
    ctx.textAlign="right";ctx.fillText(metric==="recall_at_k"?yv.toFixed(2):fmt(yv,2),m.l-6,yy+4);
  }
  for(let i=0;i<=4;i++){
    const xv=xlog?Math.pow(10,tr(x0,true)+(tr(x1,true)-tr(x0,true))*i/4):x0+(x1-x0)*i/4;
    const xx=X(xv);ctx.textAlign="center";ctx.fillText(stage==="f2"?Math.round(xv).toLocaleString("en-US"):fmt(xv,2),xx,H-m.b+16);
  }
  ctx.textAlign="center";ctx.fillText(xLabel(stage),m.l+pw/2,H-6);
  ctx.save();ctx.translate(14,m.t+ph/2);ctx.rotate(-Math.PI/2);
  ctx.fillText(metric==="recall_at_k"?"recall@10":"p50 latency (ms)",0,0);ctx.restore();
  hits=[];
  vis.forEach(s=>{
    const col=css("--c-"+s.k);ctx.strokeStyle=col;ctx.fillStyle=col;ctx.lineWidth=2;
    if(s.pts.length>1){ctx.beginPath();s.pts.forEach((p,i)=>{const px=X(p.x),py=Y(p.y);i?ctx.lineTo(px,py):ctx.moveTo(px,py);});ctx.stroke();}
    s.pts.forEach(p=>{const px=X(p.x),py=Y(p.y);ctx.beginPath();ctx.arc(px,py,4,0,7);ctx.fill();hits.push({px,py,s,p});});
  });
  $("#legend").innerHTML="";
  all.forEach(s=>{const b=document.createElement("button");b.setAttribute("aria-pressed",!hidden.has(s.k));
    b.innerHTML=`<i style="background:${css("--c-"+s.k)}"></i>${NAMES[s.k]}`;
    b.onclick=()=>{hidden.has(s.k)?hidden.delete(s.k):hidden.add(s.k);drawBench();};$("#legend").appendChild(b);});
  $("#chartnote").textContent = {
    f1:"Each dot is one search setting. Up and to the left is better. Qdrant is measured over HTTP, so it sits further right.",
    f2:"Latency grows with collection size for exact search, and stays almost flat for graph indexes.",
    f3:"Strict filters hurt FAISS HNSW most. hnswlib keeps recall but slows down, exact search with a filter mask gets faster, and Qdrant stays close to 1."}[stage];
  table(all,stage);
}
function table(all,stage){
  const rows=all.flatMap(s=>s.pts.map(p=>p.r));
  const cols=stage==="f3"?["index","search_params","filter","selectivity","recall_at_k","p50_ms","p95_ms"]:
    stage==="f2"?["index","search_params","n","recall_at_k","p50_ms","p95_ms","index_mb"]:
    ["index","search_params","recall_at_k","p50_ms","p95_ms","qps","index_mb"];
  $("#benchtable").innerHTML="<tr>"+cols.map(c=>`<th>${c}</th>`).join("")+"</tr>"+
    rows.slice(0,120).map(r=>"<tr>"+cols.map(c=>`<td>${c==="index"?NAMES[r[c]]:fmt(r[c])}</td>`).join("")+"</tr>").join("");
}
canvas.addEventListener("mousemove",e=>{
  const rect=canvas.getBoundingClientRect(),mx=e.clientX-rect.left,my=e.clientY-rect.top;
  let best=null,bd=14*14;hits.forEach(h=>{const d=(h.px-mx)**2+(h.py-my)**2;if(d<bd){bd=d;best=h;}});
  const tip=$("#tip");
  if(!best){tip.style.display="none";return;}
  const r=best.p.r;tip.style.display="block";tip.style.left=Math.min(e.clientX+12,innerWidth-230)+"px";tip.style.top=(e.clientY+12)+"px";
  tip.innerHTML=`<b>${NAMES[best.s.k]}</b><br>${r.search_params}<br>recall@10 ${fmt(r.recall_at_k)}<br>p50 ${fmt(r.p50_ms)} ms`+(r.filter&&r.filter!=="none"?`<br>filter ${r.filter}`:"");
});
canvas.addEventListener("mouseleave",()=>$("#tip").style.display="none");
["stage","effort","metric","family"].forEach(id=>$("#"+id).addEventListener("change",drawBench));
addEventListener("resize",()=>$("#bench").classList.contains("on")&&drawBench());

/* ---------- quality ---------- */
function drawQuality(){
  const key=$("#qmetric").value, rows=D.f5;
  const max=Math.max(...rows.map(r=>r[key]));
  $("#qtable").innerHTML="<tr><th>index</th><th>search params</th><th>"+key+"</th><th style='width:30%'></th></tr>"+
    rows.map(r=>`<tr><td>${NAMES[r.index]||r.index}</td><td>${r.search_params}</td><td>${fmt(r[key])}</td>
    <td><div class="bar" style="width:${max?100*r[key]/max:0}%;background:var(--c-${r.index})"></div></td></tr>`).join("");
}
$("#qmetric").addEventListener("change",drawQuality);drawQuality();

/* ---------- conclusions ---------- */
(function(){
  const f1=D.f1.filter(r=>r.filter==="none");
  const ex=f1.find(r=>r.index==="faiss_flat");
  const h=f1.filter(r=>r.index==="faiss_hnsw"&&r.recall_at_k>=0.95).sort((a,b)=>a.p50_ms-b.p50_ms)[0];
  const f3=D.f3;
  const lowest=(idx)=>Math.min(...f3.filter(r=>r.index===idx).map(r=>r.recall_at_k));
  const items=[
   `Graph and clustered indexes reach recall above 0.95 about ${h?Math.round(ex.p50_ms/h.p50_ms):""} times faster than exact search on 99,000 vectors (${h?h.p50_ms.toFixed(2):""} ms against ${ex.p50_ms.toFixed(1)} ms).`,
   `Under strict metadata filters plain FAISS HNSW loses recall (its lowest measured recall is ${lowest("faiss_hnsw").toFixed(2)}), because the filter is applied after the graph walk.`,
   `Exact search with a filter mask becomes faster as the filter gets stricter, so it is the right choice for very selective filters.`,
   `Qdrant keeps recall close to 1 under filters because it filters during the search, at the price of HTTP latency.`,
   `Names alone are a weak signal for finding the thesis substitutes (Task B), for every index and every text variant.`
  ];
  $("#concl").innerHTML=items.map(t=>`<li>${t}</li>`).join("");
})();

show((location.hash||"#overview").slice(1).replace(/[^a-z]/g,"")||"overview");
if(!TABS.some(([k])=>k===(location.hash||"").slice(1)))show("overview");
</script>
</body>
</html>
"""

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
