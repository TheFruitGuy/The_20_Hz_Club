"""Interactive event explorer: one self-contained HTML file for the whole event set.

    python -m aivis.phase2.explorer [--out outputs/phase2/explorer.html] [--no-ig]

For every event and variant: the spectrogram with the label box and YOLO's boxes, the evidence maps of
the three models side by side on the same grid (RISE or IG), each model's score track over
the clip, and the numbers behind them (relevance shares, interventions, IG channel shares). Filters for
category, class and Phase I outcome. Needs the maps of aivis.phase2.evidence. Opens from disk in any
current browser (the data are embedded, gzip-compressed).
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json

import numpy as np
import pandas as pd

from . import common, events
from .common import CLASSES, COLOURS, MODEL_NAMES, MODELS, ROOT, say

MAPS = ROOT / "evidence" / "maps"
DS_T, DS_F = 4, 2          # downsampling of the shared grid for the page: 0.4 s x 1.95 Hz


def tag(msg):
    say("explorer", msg)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def pool(m: np.ndarray, op=np.mean) -> np.ndarray:
    F, T = m.shape
    F2, T2 = F // DS_F, T // DS_T
    return op(op(m[:F2 * DS_F, :T2 * DS_T].reshape(F2, DS_F, T2, DS_T), axis=3), axis=1)


def q_map(m: np.ndarray) -> dict:
    m = pool(np.nan_to_num(m.astype(np.float64)), np.sum)
    s = float(np.max(np.abs(m))) or 1.0
    return {"scale": s, "data": b64(np.clip(np.round(m / s * 127), -127, 127).astype(np.int8)), "F": m.shape[0], "T": m.shape[1]}


def q_spec(s: np.ndarray) -> dict:
    s = pool(s.astype(np.float64))
    lo, hi = np.percentile(s, 2), np.percentile(s, 99.7)
    return {"lo": float(lo), "hi": float(hi), "data": b64(np.clip((s - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)),
            "F": s.shape[0], "T": s.shape[1]}


def q_track(p: np.ndarray, step: int = 5) -> str:
    p = np.asarray(p, np.float32)
    n = len(p) // step
    p = p[:n * step].reshape(n, step, -1).max(1)
    return b64(np.clip(np.round(p * 255), 0, 255).astype(np.uint8))


def build(a) -> None:
    ev = events.load()
    tabs = {n: (pd.read_parquet(common.TABLES / f"{n}.parquet") if (common.TABLES / f"{n}.parquet").exists() else None)
            for n in ("evidence", "interventions", "ig_channels")}
    clips = []
    for r in ev.itertuples():
        for v in events.variants_of(r):
            f = MAPS / f"{r.event_id}_{v}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            c = {"id": r.event_id, "variant": v, "spec": q_spec(z["spec_db"]), "box": [float(x) for x in z["box"]],
                 "maps": {}, "tracks": {}, "dets": z["dets_yolo"].round(3).tolist() if "dets_yolo" in z.files else []}
            for m in MODELS:
                if f"rise_{m}" in z.files:
                    c["maps"][f"rise_{m}"] = q_map(z[f"rise_{m}"])
                if a.ig and f"ig_{m}" in z.files:
                    c["maps"][f"ig_{m}"] = q_map(z[f"ig_{m}"])
                if f"track_{m}" in z.files:
                    c["tracks"][m] = q_track(z[f"track_{m}"])
            if a.ig and "eigencam_yolo" in z.files:
                c["maps"]["eigencam_yolo"] = q_map(z["eigencam_yolo"])
            st = {}
            e = tabs["evidence"]
            if e is not None:
                g = e[(e.event_id == r.event_id) & (e.variant == v)]
                for row in g.itertuples():
                    st.setdefault(row.model, {})[row.method] = {k: (None if pd.isna(getattr(row, k)) else round(float(getattr(row, k)), 4))
                                                                for k in [f"share_{x}" for x in common.REGIONS] + ["area_box", "rise_ig_corr", "centroid_hz"]
                                                                if hasattr(row, k)}
            iv = tabs["interventions"]
            if iv is not None:
                for row in iv[(iv.event_id == r.event_id) & (iv.variant == v)].itertuples():
                    st.setdefault(row.model, {})["interv"] = {k: round(float(getattr(row, k)), 4) for k in
                                                              ("score_orig", "score_bg", "box_removed", "box_only", "band_removed", "context_removed")}
            ig = tabs["ig_channels"]
            if ig is not None:
                for row in ig[(ig.event_id == r.event_id) & (ig.variant == v)].itertuples():
                    st.setdefault(row.model, {}).setdefault("channels", {})[row.channel] = round(float(row.share_abs), 4)
            c["stats"] = st
            clips.append(c)
    if not clips:
        raise SystemExit(f"no maps in {MAPS} (run aivis.phase2.evidence first)")
    meta = []
    for r in ev.itertuples():
        meta.append({"id": r.event_id, "category": r.category, "cls": r.cls, "dataset": r.dataset, "filename": r.filename,
                     "start": round(float(r.start_s), 2), "end": round(float(r.end_s), 2),
                     "fine": "" if pd.isna(r.fine) else str(r.fine), "snr": None if pd.isna(r.snr_db) else round(float(r.snr_db), 1),
                     "out": {m: ("" if pd.isna(getattr(r, f"out_{m}")) else str(getattr(r, f"out_{m}"))) for m in MODELS},
                     "theme": "" if pd.isna(r.theme) else str(r.theme)})
    payload = {"events": meta, "clips": clips, "models": list(MODELS), "names": MODEL_NAMES, "colours": COLOURS,
               "classes": CLASSES, "grid": {"dt": common.GRID_HOP_S * DS_T, "df": float(common.GRID_FREQS[1]) * DS_F},
               "track_dt": 0.1, "draft": not events.FROZEN.exists()}
    blob = base64.b64encode(gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), 9)).decode()
    out = a.out or (ROOT / "explorer.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__DATA__", blob), encoding="utf-8")
    tag(f"{len(clips)} clips of {len(meta)} events -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase II Event Explorer</title>
<style>
:root{--bg:#f7f7f5;--panel:#ffffff;--ink:#1f1f1f;--muted:#6b6b6b;--line:#e2e2de;--accent:#1F6FB2;--chip:#efefeb;--sel:#e8f0f8}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#17181a;--panel:#202124;--ink:#ececec;--muted:#a0a0a0;--line:#34363a;--accent:#6aa6dc;--chip:#2b2d31;--sel:#26323f}}
:root[data-theme="dark"]{--bg:#17181a;--panel:#202124;--ink:#ececec;--muted:#a0a0a0;--line:#34363a;--accent:#6aa6dc;--chip:#2b2d31;--sel:#26323f}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:13px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{display:flex;gap:16px;align-items:baseline;padding:12px 16px;border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap}
header h1{font-size:16px;margin:0}header .sub{color:var(--muted)}
.wrap{display:grid;grid-template-columns:330px 1fr;min-height:calc(100vh - 50px)}
@media (max-width:900px){.wrap{grid-template-columns:1fr}}
aside{border-right:1px solid var(--line);background:var(--panel);display:flex;flex-direction:column;max-height:calc(100vh - 50px)}
.filters{padding:10px 12px;display:flex;flex-direction:column;gap:8px;border-bottom:1px solid var(--line)}
.filters select,.filters input{width:100%;padding:5px 7px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);font:inherit}
.row{display:flex;gap:6px;flex-wrap:wrap}.chip{padding:3px 9px;border-radius:12px;background:var(--chip);cursor:pointer;user-select:none;border:1px solid transparent}
.chip.on{border-color:var(--accent);color:var(--accent)}
#list{overflow:auto;flex:1}.item{padding:7px 12px;border-bottom:1px solid var(--line);cursor:pointer;display:grid;grid-template-columns:52px 1fr auto;gap:6px;align-items:center}
.item:hover{background:var(--sel)}.item.sel{background:var(--sel);box-shadow:inset 3px 0 0 var(--accent)}
.item .cat{color:var(--muted);font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dots{display:flex;gap:3px}.dot{width:9px;height:9px;border-radius:50%;border:1.5px solid}
main{padding:14px 16px;overflow:auto;max-height:calc(100vh - 50px)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:12px}
.card h2{font-size:13px;margin:0 0 8px}.meta{color:var(--muted)}
.tabs{display:flex;gap:6px;margin:6px 0 10px;flex-wrap:wrap}.tab{padding:4px 10px;border-radius:6px;background:var(--chip);cursor:pointer}.tab.on{background:var(--accent);color:#fff}
.maps{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}@media (max-width:1100px){.maps{grid-template-columns:repeat(2,minmax(0,1fr))}}
.cv{position:relative}.cv canvas{width:100%;aspect-ratio:1.6/1;border-radius:6px;border:1px solid var(--line);display:block;image-rendering:pixelated}
.cv .lab{font-weight:600;margin-bottom:4px;display:flex;justify-content:space-between}.cv .lab span{font-weight:400;color:var(--muted)}
#tip{position:fixed;pointer-events:none;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 8px;font-size:12px;display:none;z-index:9;box-shadow:0 2px 8px rgba(0,0,0,.15)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:4px 6px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600}.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);margin-top:6px}.sw{display:inline-block;width:12px;height:3px;vertical-align:middle;margin-right:5px}
.note{color:var(--muted);font-size:12px}.badge{background:#C62828;color:#fff;border-radius:4px;padding:1px 6px;font-size:11px}
</style></head><body>
<header><h1>Phase II Event Explorer</h1><span class="sub" id="sub"></span><span id="draft"></span>
<span style="flex:1"></span><span class="chip" id="theme">light / dark</span></header>
<div class="wrap"><aside><div class="filters">
<select id="fcat"><option value="">all categories</option></select>
<div class="row" id="fcls"></div>
<select id="fout"><option value="">any Phase I outcome</option></select>
<input id="fq" placeholder="search id, site, file">
<div class="note" id="count"></div></div><div id="list"></div></aside>
<main id="main"><div class="card"><div class="note">Loading...</div></div></main></div><div id="tip"></div>
<script id="data" type="application/octet-stream">__DATA__</script>
<script>
"use strict";
const $=s=>document.querySelector(s);let D,byId={},clipsBy={},state={id:null,variant:"orig",method:"rise",cls:new Set(),zoom:true};
function dec(b64,T){const s=atob(b64),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return T===Int8Array?new Int8Array(u.buffer):u}
async function load(){const raw=dec($("#data").textContent.trim());const txt=await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"))).text();D=JSON.parse(txt);
 D.events.forEach(e=>byId[e.id]=e);D.clips.forEach(c=>{(clipsBy[c.id]=clipsBy[c.id]||[]).push(c)});
 $("#sub").textContent=`${D.events.length} events, ${D.clips.length} clips with maps`;if(D.draft)$("#draft").innerHTML='<span class="badge">draft event set</span>';
 const cats=[...new Set(D.events.map(e=>e.category))].sort();cats.forEach(c=>$("#fcat").insertAdjacentHTML("beforeend",`<option>${c}</option>`));
 D.classes.forEach(c=>{const el=document.createElement("span");el.className="chip";el.textContent=c;el.onclick=()=>{state.cls.has(c)?state.cls.delete(c):state.cls.add(c);el.classList.toggle("on");renderList()};$("#fcls").appendChild(el)});
 D.models.forEach(m=>["hit","missed"].forEach(o=>$("#fout").insertAdjacentHTML("beforeend",`<option value="${m}:${o}">${D.names[m]} ${o==="hit"?"hit":"did not hit"}</option>`)));
 ["#fcat","#fout"].forEach(s=>$(s).onchange=renderList);$("#fq").oninput=renderList;renderList();
 const first=D.events.find(e=>clipsBy[e.id]);if(first)select(first.id)}
function visible(){const cat=$("#fcat").value,out=$("#fout").value,q=$("#fq").value.toLowerCase();return D.events.filter(e=>clipsBy[e.id]&&(!cat||e.category===cat)&&(!state.cls.size||state.cls.has(e.cls))&&(!q||(e.id+e.dataset+e.filename).toLowerCase().includes(q))&&(!out||(()=>{const[m,o]=out.split(":");return o==="hit"?e.out[m]==="hit":(e.out[m]&&e.out[m]!=="hit")})()))}
function renderList(){const v=visible();$("#count").textContent=`${v.length} events shown`;$("#list").innerHTML=v.map(e=>`<div class="item${e.id===state.id?" sel":""}" data-id="${e.id}"><b>${e.id}</b><div><div>${e.dataset} · ${e.cls}${e.fine?" ("+e.fine+")":""}</div><div class="cat">${e.category}</div></div><div class="dots">${D.models.map(m=>`<span class="dot" title="${D.names[m]}: ${e.out[m]||"n/a"}" style="border-color:${D.colours[m]};background:${e.out[m]==="hit"?D.colours[m]:"transparent"}"></span>`).join("")}</div></div>`).join("");
 document.querySelectorAll(".item").forEach(el=>el.onclick=()=>select(el.dataset.id))}
function select(id){state.id=id;const cl=clipsBy[id]||[];if(!cl.find(c=>c.variant===state.variant))state.variant=cl.length?cl[0].variant:"orig";renderList();renderMain()}
function grey(v,dark){return dark?v:255-v}
function crop(c){const s=c.spec,dt=D.grid.dt,df=D.grid.df,[t0,t1,f0,f1]=c.box;if(!state.zoom)return{ta:0,tb:s.T,fa:0,fb:s.F};
 return{ta:Math.max(0,Math.floor((t0-12)/dt)),tb:Math.min(s.T,Math.ceil((t1+12)/dt)),fa:Math.max(0,Math.floor((f0-15)/df)),fb:Math.min(s.F,Math.ceil((f1+15)/df))}}
function drawSpec(cv,c,overlay){const s=c.spec,F=s.F,T=s.T,u=dec(s.data),k=crop(c),W=k.tb-k.ta,H=k.fb-k.fa;cv.width=W;cv.height=H;const ctx=cv.getContext("2d"),img=ctx.createImageData(W,H);
 const dark=matchMedia("(prefers-color-scheme: dark)").matches&&document.documentElement.dataset.theme!=="light"||document.documentElement.dataset.theme==="dark";
 let ov=null,sc=1;if(overlay){ov=dec(overlay.data,Int8Array)}
 for(let f=k.fa;f<k.fb;f++)for(let t=k.ta;t<k.tb;t++){const i=f*T+t,o=((k.fb-1-f)*W+(t-k.ta))*4;let g=grey(u[i],dark);let r=g,gg=g,b=g;
  if(ov){const v=ov[i]/127;const a=Math.min(1,Math.abs(v)*1.3);if(v>0){r=r*(1-a)+214*a;gg=gg*(1-a)+39*a;b=b*(1-a)+40*a}else{r=r*(1-a)+31*a;gg=gg*(1-a)+111*a;b=b*(1-a)+178*a}}
  img.data[o]=r;img.data[o+1]=gg;img.data[o+2]=b;img.data[o+3]=255}
 ctx.putImageData(img,0,0);const dt=D.grid.dt,df=D.grid.df,[t0,t1,f0,f1]=c.box;ctx.setLineDash([3,2]);ctx.strokeStyle=dark?"#fff":"#111";ctx.lineWidth=1;
 ctx.strokeRect(t0/dt-k.ta,k.fb-1-f1/df,(t1-t0)/dt,(f1-f0)/df);ctx.setLineDash([]);return {F,T,ov,k,scale:overlay?overlay.scale:1}}
function drawDets(cv,c,k){const ctx=cv.getContext("2d"),dt=D.grid.dt,df=D.grid.df,ci=D.classes.indexOf(byId[c.id].cls);ctx.strokeStyle=D.colours.yolo;ctx.lineWidth=1;
 c.dets.forEach(d=>{if(d[4]!==ci)return;ctx.globalAlpha=Math.min(1,0.3+d[5]);ctx.strokeRect(d[0]/dt-k.ta,k.fb-1-d[3]/df,(d[1]-d[0])/dt,(d[3]-d[2])/df)});ctx.globalAlpha=1}
function hover(cv,info,label){const k=info.k;cv.onmousemove=ev=>{const r=cv.getBoundingClientRect(),t=k.ta+Math.floor((ev.clientX-r.left)/r.width*(k.tb-k.ta)),f=k.fb-1-Math.floor((ev.clientY-r.top)/r.height*(k.fb-k.fa));
 if(t<0||f<0||t>=info.T||f>=info.F)return;let txt=`${(t*D.grid.dt).toFixed(1)} s · ${(f*D.grid.df).toFixed(1)} Hz`;if(info.ov)txt+=`<br>${label}: ${(info.ov[f*info.T+t]/127*info.scale).toExponential(2)}`;
 const tip=$("#tip");tip.innerHTML=txt;tip.style.display="block";tip.style.left=(ev.clientX+12)+"px";tip.style.top=(ev.clientY+12)+"px"};cv.onmouseleave=()=>$("#tip").style.display="none"}
function drawTracks(cv,c,e){const W=900,H=150,pad=28;cv.width=W;cv.height=H;const ctx=cv.getContext("2d");const ci=D.classes.indexOf(e.cls);const cs=getComputedStyle(document.documentElement);
 ctx.fillStyle=cs.getPropertyValue("--panel");ctx.fillRect(0,0,W,H);const x=t=>pad+t/60*(W-pad-6),y=v=>H-18-v*(H-30);
 ctx.fillStyle=cs.getPropertyValue("--chip");ctx.fillRect(x(c.box[0]),6,x(c.box[1])-x(c.box[0]),H-24);
 ctx.strokeStyle=cs.getPropertyValue("--line");ctx.lineWidth=1;[0,0.5,1].forEach(v=>{ctx.beginPath();ctx.moveTo(pad,y(v));ctx.lineTo(W-6,y(v));ctx.stroke()});
 ctx.fillStyle=cs.getPropertyValue("--muted");ctx.font="11px system-ui";[0,0.5,1].forEach(v=>ctx.fillText(v,4,y(v)+4));[0,10,20,30,40,50,60].forEach(t=>ctx.fillText(t+" s",x(t)-8,H-4));
 const series={};D.models.forEach(m=>{if(!c.tracks[m])return;const u=dec(c.tracks[m]);const n=u.length/3;const arr=new Float32Array(n);for(let i=0;i<n;i++)arr[i]=u[i*3+ci]/255;series[m]=arr;
  ctx.strokeStyle=D.colours[m];ctx.lineWidth=2;ctx.beginPath();for(let i=0;i<n;i++){const X=x(i*D.track_dt),Y=y(arr[i]);i?ctx.lineTo(X,Y):ctx.moveTo(X,Y)}ctx.stroke()});
 cv.onmousemove=ev=>{const r=cv.getBoundingClientRect(),px=(ev.clientX-r.left)/r.width*W,t=(px-pad)/(W-pad-6)*60;if(t<0||t>60)return;const i=Math.round(t/D.track_dt);
  const tip=$("#tip");tip.innerHTML=`${t.toFixed(1)} s`+Object.entries(series).map(([m,a])=>`<br><span class="sw" style="background:${D.colours[m]}"></span>${D.names[m]}: ${(a[i]||0).toFixed(2)}`).join("");tip.style.display="block";tip.style.left=(ev.clientX+12)+"px";tip.style.top=(ev.clientY+12)+"px"};
 cv.onmouseleave=()=>$("#tip").style.display="none"}
function fmt(v){return v==null||isNaN(v)?"-":(+v).toFixed(2)}
function renderMain(){const e=byId[state.id],cl=clipsBy[state.id]||[],c=cl.find(x=>x.variant===state.variant)||cl[0];if(!c){$("#main").innerHTML='<div class="card">No maps for this event.</div>';return}
 const methods=["rise"].concat(Object.keys(c.maps).some(k=>k.startsWith("ig_"))?["ig"]:[]);
 $("#main").innerHTML=`<div class="card"><h2>${e.id} · ${e.category} <span class="meta">(${e.theme})</span></h2>
 <div class="meta">${e.dataset} · ${e.filename} · ${e.start} to ${e.end} s · class ${e.cls}${e.fine?" ("+e.fine+")":""}${e.snr!=null?" · SNR "+e.snr+" dB":""} · Phase I: ${D.models.map(m=>D.names[m]+" "+(e.out[m]||"n/a")).join(", ")}</div>
 <div class="tabs">${cl.map(x=>`<span class="tab${x.variant===c.variant?" on":""}" data-v="${x.variant}">${x.variant}</span>`).join("")}<span style="width:18px"></span>${methods.map(m=>`<span class="tab${m===state.method?" on":""}" data-m="${m}">${m==="rise"?"RISE (masking)":"Integrated Gradients"}</span>`).join("")}<span style="width:18px"></span><span class="tab${state.zoom?" on":""}" data-z="1">zoom to the call</span></div>
 <div class="maps"><div class="cv"><div class="lab">Spectrogram <span>YOLO boxes of the class</span></div><canvas id="cv_spec"></canvas></div>
 ${D.models.map(m=>`<div class="cv"><div class="lab" style="color:${D.colours[m]}">${D.names[m]} <span>${state.method.toUpperCase()}</span></div><canvas id="cv_${m}"></canvas></div>`).join("")}</div>
 <div class="legend"><span><span class="sw" style="background:#d62728"></span>keeping this part raises the score</span><span><span class="sw" style="background:#1f6fb2"></span>lowers it</span><span>dashed: label box</span><span>each map scaled to its own maximum</span></div></div>
 <div class="card"><h2>Score tracks of the event's class</h2><canvas id="cv_tr" style="width:100%;height:auto"></canvas>
 <div class="legend">${D.models.map(m=>`<span><span class="sw" style="background:${D.colours[m]}"></span>${D.names[m]}</span>`).join("")}<span>grey: label span</span></div></div>
 <div class="card"><h2>Numbers</h2>${table(c)}</div>`;
 document.querySelectorAll(".tab[data-v]").forEach(t=>t.onclick=()=>{state.variant=t.dataset.v;renderMain()});document.querySelectorAll(".tab[data-m]").forEach(t=>t.onclick=()=>{state.method=t.dataset.m;renderMain()});document.querySelectorAll(".tab[data-z]").forEach(t=>t.onclick=()=>{state.zoom=!state.zoom;renderMain()});
 const sp=$("#cv_spec"),info=drawSpec(sp,c,null);drawDets(sp,c,info.k);hover(sp,info,"");
 D.models.forEach(m=>{const cv=$("#cv_"+m),mp=c.maps[state.method+"_"+m];if(!mp)return;const inf=drawSpec(cv,c,mp);hover(cv,inf,D.names[m])});
 drawTracks($("#cv_tr"),c,e)}
function table(c){const st=c.stats||{};const regs=["box","band_before","band_after","off_band","elsewhere"];
 let h=`<table><tr><th>model</th><th>method</th>${regs.map(r=>`<th>${r.replace("_"," ")}</th>`).join("")}<th>box area</th><th>RISE~IG</th></tr>`;
 D.models.forEach(m=>["rise","ig","eigencam"].forEach(me=>{const s=(st[m]||{})[me];if(!s)return;h+=`<tr><td style="color:${D.colours[m]}">${D.names[m]}</td><td>${me}</td>${regs.map(r=>`<td>${fmt(s["share_"+r])}</td>`).join("")}<td>${fmt(s.area_box)}</td><td>${fmt(s.rise_ig_corr)}</td></tr>`}));
 h+=`</table><p class="note">Shares of the positive relevance per region; "box area" is what an even spread would give.</p>`;
 h+=`<table><tr><th>model</th><th>score</th><th>background</th><th>box removed</th><th>box only</th><th>band removed</th><th>context removed</th></tr>`;
 D.models.forEach(m=>{const s=(st[m]||{}).interv;if(!s)return;h+=`<tr><td style="color:${D.colours[m]}">${D.names[m]}</td>${["score_orig","score_bg","box_removed","box_only","band_removed","context_removed"].map(k=>`<td>${fmt(s[k])}</td>`).join("")}</tr>`});
 h+=`</table>`;const ch=D.models.filter(m=>(st[m]||{}).channels);if(ch.length){h+=`<table style="margin-top:10px"><tr><th>model</th><th>IG share per input channel</th></tr>`;ch.forEach(m=>h+=`<tr><td style="color:${D.colours[m]}">${D.names[m]}</td><td>${Object.entries(st[m].channels).map(([k,v])=>`${k} ${fmt(v)}`).join(" · ")}</td></tr>`);h+="</table>"}
 return h}
$("#theme").onclick=()=>{const r=document.documentElement;r.dataset.theme=r.dataset.theme==="dark"?"light":"dark";if(state.id)renderMain()};
load().catch(err=>{$("#main").innerHTML='<div class="card">Could not load the data: '+err+'</div>'});
</script></body></html>
"""


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=lambda s: __import__("pathlib").Path(s))
    p.add_argument("--no-ig", dest="ig", action="store_false", help="leave out the IG and EigenCAM maps (smaller file)")
    a = p.parse_args(argv)
    build(a)


if __name__ == "__main__":
    main()
