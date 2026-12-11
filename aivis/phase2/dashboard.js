const D=window.WD,TH=D.theme;
const MODELS=['yolo','whalevad','nave'],MN={yolo:'YOLO',whalevad:'Whale-VAD',nave:'NAVE'},MC=TH.models;
const CLS=['bmabz','d','bp'],CN={bmabz:'blue whale song (Z, A, B)',d:'blue whale D-call',bp:'fin whale 20 Hz pulse'},CS={bmabz:'song',d:'D',bp:'fin'},CC=TH.classes;
const FINE={bma:'A-call',bmb:'B-call',bmz:'Z-call',bmd:'D-call',bpd:'fin downsweep',bp20:'20 Hz pulse',bp20plus:'20 Hz pulse with overtone'};
const INK=TH.ink,GREY=TH.grey,GRID=TH.grid,NS='http://www.w3.org/2000/svg',FLO=D.grid.flo,FHI=D.grid.fhi;
function S(tag,at,parent){const e=document.createElementNS(NS,tag);for(const k in at||{})e.setAttribute(k,at[k]);if(parent)parent.appendChild(e);return e}
function T(p,x,y,str,at){const e=S('text',Object.assign({x:x,y:y,'font-size':12,fill:GREY},at||{}),p);e.textContent=str;return e}
function H(tag,at,html){const e=document.createElement(tag);for(const k in at||{})e.setAttribute(k,at[k]);if(html!=null)e.innerHTML=html;return e}
function lin(d0,d1,r0,r1){const f=v=>r0+(v-d0)/(d1-d0)*(r1-r0);f.r0=r0;f.r1=r1;f.inv=p=>d0+(p-r0)/(r1-r0)*(d1-d0);return f}
function chart(parent,W,Hh,label){const s=S('svg',{viewBox:'0 0 '+W+' '+Hh,class:'chart',role:'img','aria-label':label||''});parent.appendChild(s);return s}
function pt(svg,ev){const p=svg.createSVGPoint();p.x=ev.clientX;p.y=ev.clientY;return p.matrixTransform(svg.getScreenCTM().inverse())}
const tip=document.getElementById('tip');
function showTip(ev,html){tip.innerHTML=html;tip.style.display='block';const r=tip.getBoundingClientRect();let x=ev.clientX+14,y=ev.clientY+14;if(x+r.width>innerWidth-8)x=ev.clientX-r.width-14;if(y+r.height>innerHeight-8)y=ev.clientY-r.height-14;tip.style.left=Math.max(4,x)+'px';tip.style.top=Math.max(4,y)+'px'}
function hideTip(){tip.style.display='none'}
const dot=(c,cls)=>'<i class="sw'+(cls?' '+cls:'')+'" data-c="'+c+'"></i>';
function paintOne(e){if(e.dataset.c){if(e.classList.contains('ring'))e.style.borderColor=e.dataset.c;else e.style.background=e.dataset.c}if(e.dataset.w)e.style.width=e.dataset.w+'px'}
function paint(el){if(el.matches&&el.matches('[data-c],[data-w]'))paintOne(el);el.querySelectorAll('[data-c],[data-w]').forEach(paintOne);return el}
new MutationObserver(ms=>ms.forEach(m=>m.addedNodes.forEach(n=>{if(n.nodeType===1)paint(n)}))).observe(document.body,{childList:true,subtree:true});
paint(document.body);
const fmt=(v,n)=>v==null?'n/a':(+v).toFixed(n==null?2:n);
const pct=v=>v==null?'n/a':Math.round(100*v)+' %';
const med=a=>{const s=a.filter(v=>v!=null).slice().sort((x,y)=>x-y);const n=s.length;return n?(n%2?s[(n-1)/2]:(s[n/2-1]+s[n/2])/2):null};
const mean=a=>{const s=a.filter(v=>v!=null);return s.length?s.reduce((x,y)=>x+y,0)/s.length:null};
const jit=i=>((i*9301+49297)%233280)/233280-0.5;
function dec(s){const b=atob(s),a=new Uint8Array(b.length);for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);return a}
function bytes(img){return img._a||(img._a=dec(img.d))}
function mix(p,q,u){u=Math.max(0,Math.min(1,u));return [p[0]+(q[0]-p[0])*u,p[1]+(q[1]-p[1])*u,p[2]+(q[2]-p[2])*u]}
function ramp(t){const s=TH.sal;return t<s.k?mix(s.a,s.b,t/s.k):mix(s.b,s.c,(t-s.k)/(1-s.k))}
function heat(img,mode,under){const c=document.createElement('canvas');c.width=img.w;c.height=img.h;const x=c.getContext('2d'),I=x.createImageData(img.w,img.h),a=bytes(img),u=under?bytes(under):null;
 for(let i=0;i<a.length;i++){let r,g,b;if(mode==='spec'){[r,g,b]=mix(TH.spec.lo,TH.spec.hi,Math.pow(a[i]/255,TH.spec.gamma||1))}else if(mode==='sal'){[r,g,b]=ramp(a[i]/255)}else{const o=TH.over;[r,g,b]=mix(mix(o.lo,o.hi,Math.pow(u[i]/255,o.gamma||1)),o.tint,a[i]/255*1.25)}
  I.data[4*i]=r;I.data[4*i+1]=g;I.data[4*i+2]=b;I.data[4*i+3]=255}
 x.putImageData(I,0,0);return c.toDataURL()}
function image(s,url,x,y,w,h){const e=S('image',{x:x,y:y,width:w,height:h,preserveAspectRatio:'none'},s);e.setAttribute('href',url);S('rect',{x:x,y:y,width:w,height:h,fill:'none',stroke:TH.frame},s);return e}
function xTicks(s,x,ticks,y,label,f){ticks.forEach(v=>{S('line',{x1:x(v),x2:x(v),y1:y,y2:y+4,stroke:TH.tick},s);T(s,x(v),y+17,f?f(v):v,{'text-anchor':'middle'})});if(label)T(s,(x.r0+x.r1)/2,y+36,label,{'text-anchor':'middle','font-size':12.5})}
function yTicks(s,y,ticks,x0,x1,label,f,nogrid){ticks.forEach(v=>{if(!nogrid)S('line',{x1:x0,x2:x1,y1:y(v),y2:y(v),stroke:GRID},s);T(s,x0-6,y(v)+4,f?f(v):v,{'text-anchor':'end'})});if(label)T(s,0,0,label,{'text-anchor':'middle','font-size':12.5,transform:'translate('+(x0-36)+','+(y.r0+y.r1)/2+') rotate(-90)'})}
function sel(label,opts,val,on){const l=H('label',{},label+' ');const s=H('select');opts.forEach(o=>{const e=H('option',{value:o[0]},o[1]);if(o[0]===val)e.selected=true;s.appendChild(e)});s.onchange=()=>on(s.value);l.appendChild(s);return l}
function mname(s,x,y,m,at,nodot){if(!nodot)S('circle',{cx:x+5,cy:y-4.5,r:5,fill:MC[m]},s);return T(s,x+15,y,MN[m],Object.assign({'font-size':14,'font-weight':700,fill:INK},at||{}))}

/* ---------- view 1: the task ---------- */
let AU=null;const TST={i:0};
const KIND={bmz:'Z-call',bma:'A-call',bmb:'B-call',bmd:'D-call',bpd:'fin whale downsweep',copy:'copied label',bp20:'fin whale pulse',bp20plus:'fin whale pulse'},KORD=['Z-call','A-call','B-call','D-call','fin whale downsweep','copied label','fin whale pulse'],CK={bmabz:'song call',d:'D label',bp:'fin whale pulse'};
function kindOf(e,i){return e.fine?KIND[e.fine[i]]:CK[e.labels[i][4]]}
function minuteName(e){const n={};e.labels.forEach((l,i)=>{const k=kindOf(e,i);n[k]=(n[k]||0)+1});
 return e.site+': '+(e.fine?KORD:['song call','D label','fin whale pulse']).filter(k=>n[k]).map(k=>n[k]+' '+k+(n[k]>1?'s':'')).join(', ')+(e.note?' ('+e.note+')':'')}
function viewTask(root){
 root.innerHTML='<div class="sec"><p><span class="pill pill-t">the problem</span></p><h2>Task: mark each whale call with start, end and type</h2><p class="note" id="tnote"></p><div class="ctrl" id="tctrl"></div><div class="row"><div class="grow f26" id="tmain"></div><div class="grow stack" id="tside"></div></div></div>';
 const ctrl=root.querySelector('#tctrl'),main=root.querySelector('#tmain'),note=root.querySelector('#tnote'),PLAY='▶ Play the minute (8× faster)';
 if(D.minutes.length>1)ctrl.appendChild(sel('minute',D.minutes.map((e,i)=>[String(i),minuteName(e)]),String(TST.i),v=>{TST.i=+v;minute()}));
 const btn=H('button',{class:'btn',type:'button'},PLAY);ctrl.appendChild(btn);
 ctrl.appendChild(H('div',{class:'legend'},CLS.map(c=>'<span>'+dot(CC[c],'sq')+CN[c]+'</span>').join('')+'<span>'+dot(GREY)+'label found</span><span><i class="ring"></i>label missed</span>'));
 function minute(){
 if(AU){AU.pause();AU=null}
 const ex=D.minutes[TST.i];main.innerHTML='';hideTip();
 const nd=ex.fine?ex.fine.filter(k=>k==='bpd').length:0,nc=ex.fine?ex.fine.filter(k=>k==='copy').length:0;
 note.textContent='One minute from '+ex.site+(ex.when?' ('+ex.when+')':'')+'. Boxes = expert labels. Below: the raw scores of each model for the three call types. Dots = labels, filled if the model found it.'+(ex.audio?' Play is 8× faster, otherwise the calls are too low to hear.':'')+(nd?(nd===1?' One D label here is a fin whale downsweep':' '+nd+' of the D labels here are fin whale downsweeps')+' (see Q3).':'')+(nc?(nc===1?' One D label here is a copy':' '+nc+' D labels here are copies')+' with no call inside (see Q3).':'');
 const W=880,L=104,R=12,X=lin(0,60,L,W-R),sy0=30,sh=190,Y=lin(FLO,FHI,sy0+sh,sy0),rh=64,gap=16,ry=m=>sy0+sh+40+MODELS.indexOf(m)*(rh+gap),Hh=ry('nave')+rh+44;
 const s=chart(main,W,Hh,'Spectrogram of the example minute with labels, and the scores of the three models');
 image(s,heat(ex.spec,'spec'),L,sy0,W-R-L,sh);
 [26,50,80,100].forEach(f=>T(s,L-6,Y(f)+4,f+' Hz',{'text-anchor':'end'}));
 T(s,L-6,sy0-10,'input, 60 s',{'text-anchor':'end','font-weight':700,fill:INK});
 ex.labels.forEach(l=>{const x0=X(Math.max(0,l[0])),x1=X(Math.min(60,l[1]));S('rect',{x:x0,y:Y(Math.min(l[3],FHI)),width:x1-x0,height:Y(Math.max(l[2],FLO))-Y(Math.min(l[3],FHI)),fill:'none',stroke:TH.bg,'stroke-width':4.5},s);S('rect',{x:x0,y:Y(Math.min(l[3],FHI)),width:x1-x0,height:Y(Math.max(l[2],FLO))-Y(Math.min(l[3],FHI)),fill:'none',stroke:CC[l[4]],'stroke-width':2.2},s)});
 MODELS.forEach(m=>{const y0=ry(m),ys=lin(0,1,y0+rh,y0+14);S('rect',{x:L,y:y0,width:W-R-L,height:rh,fill:TH.panel},s);
  mname(s,6,y0+26,m,null,true);const n=ex.found[m].filter(Boolean).length;T(s,21,y0+44,n+' / '+ex.labels.length+' found');
  CLS.forEach(c=>{const tr=ex.tracks[m][c];S('polyline',{points:tr.map((v,i)=>X((i+.5)/tr.length*60).toFixed(1)+','+ys(v).toFixed(1)).join(' '),fill:'none',stroke:CC[c],'stroke-width':1.6,'stroke-linejoin':'round'},s)});
  ex.labels.forEach((l,i)=>{const f=ex.found[m][i];S('circle',{cx:X(Math.max(0,Math.min(60,(l[0]+l[1])/2))),cy:y0+7,r:ex.labels.length>20?3.6:5,fill:f?CC[l[4]]:TH.panel,stroke:CC[l[4]],'stroke-width':ex.labels.length>20?1.6:2},s)})});
 xTicks(s,X,[0,10,20,30,40,50,60],ry('nave')+rh,'time in the minute (s)');
 const play=S('line',{x1:L,x2:L,y1:sy0,y2:ry('nave')+rh,stroke:TH.play,'stroke-width':2.5,visibility:'hidden'},s),cross=S('line',{x1:L,x2:L,y1:sy0,y2:ry('nave')+rh,stroke:INK,'stroke-width':1,visibility:'hidden'},s);
 const ov=S('rect',{x:L,y:sy0,width:W-R-L,height:ry('nave')+rh-sy0,fill:'transparent'},s);
 ov.addEventListener('mousemove',ev=>{const p=pt(s,ev),t=Math.max(0,Math.min(59.99,X.inv(p.x)));cross.setAttribute('x1',p.x);cross.setAttribute('x2',p.x);cross.setAttribute('visibility','visible');
  let h='<b>'+t.toFixed(1)+' s</b><table class="tt"><tr><td></td>'+CLS.map(c=>'<td class="m">'+CS[c]+'</td>').join('')+'</tr>';
  MODELS.forEach(m=>{h+='<tr><td>'+dot(MC[m])+MN[m]+'</td>'+CLS.map(c=>{const tr=ex.tracks[m][c],v=tr[Math.floor(t/60*tr.length)];return '<td>'+(v>=D.thr[m][c]?'<b>'+fmt(v)+' ✓</b>':'<span class="m">'+fmt(v)+'</span>')+'</td>'}).join('')+'</tr>'});
  h+='</table><span class="m">✓ = above the threshold</span>';
  const here=ex.labels.map((l,i)=>i).filter(i=>t>=ex.labels[i][0]-.3&&t<=ex.labels[i][1]+.3);
  here.slice(0,4).forEach(i=>{const f=MODELS.filter(m=>ex.found[m][i]);h+='<div class="mt3">'+dot(CC[ex.labels[i][4]])+'<b>'+kindOf(ex,i)+'</b>: '+(f.length===3?'found by all three':f.length?'found by '+f.map(m=>MN[m]).join(' and '):'missed by all three')+'</div>'});
  if(here.length>4)h+='<div class="m">and '+(here.length-4)+' more labels here</div>';
  showTip(ev,h)});
 ov.addEventListener('mouseleave',()=>{cross.setAttribute('visibility','hidden');hideTip()});
 btn.textContent=PLAY;btn.style.display=ex.audio?'':'none';btn.onclick=null;
 if(ex.audio){const au=new Audio(ex.audio);AU=au;
  const step=()=>{if(au.paused||au.ended){play.setAttribute('visibility','hidden');btn.textContent=PLAY;return}const x=X(Math.min(60,au.currentTime*8));play.setAttribute('x1',x);play.setAttribute('x2',x);play.setAttribute('visibility','visible');requestAnimationFrame(step)};
  btn.onclick=()=>{if(au.paused){au.currentTime=0;au.play();btn.textContent='■ Stop';requestAnimationFrame(step)}else{au.pause()}}}
 }
 minute();
 const side=root.querySelector('#tside');
 side.appendChild(H('div',{class:'card'},'<div class="num g">8 + 3</div><div class="cap">site-years, train + test, 2005 to 2017. The test sites were never used in training.</div>'));
 const fc=H('div',{class:'card'},'<div class="cap cap-h">Labels found per model</div><div class="ctrl ctrl-tight"></div><div id="fbar"></div><div class="cap" id="fn"></div>');side.appendChild(fc);
 const st={site:'all',cls:'all'};
 const draw=()=>{const r=D.overview.found.find(o=>o.site===st.site&&o.cls===st.cls),host=fc.querySelector('#fbar');host.innerHTML='';const s2=chart(host,330,112,'Share of labelled calls found per model'),bx=lin(0,1,96,270);
  MODELS.forEach((m,i)=>{const y=8+i*34;T(s2,0,y+17,MN[m],{'font-size':13.5,'font-weight':700,fill:INK});S('rect',{x:96,y:y,width:174,height:22,rx:4,fill:TH.track},s2);S('rect',{x:96,y:y,width:Math.max(2,bx(r[m])-96),height:22,rx:4,fill:TH.neutral},s2);T(s2,bx(r[m])+7,y+16,pct(r[m]),{'font-size':14,'font-weight':700,fill:INK})});
  fc.querySelector('#fn').textContent='of '+r.n.toLocaleString('en-US')+' labels, overlap IoU ≥ 0.3'};
 const c2=fc.querySelector('.ctrl');c2.appendChild(sel('site',[['all','all three test sites'],['casey2017','casey2017'],['kerguelen2014','kerguelen2014'],['kerguelen2015','kerguelen2015']],'all',v=>{st.site=v;draw()}));c2.appendChild(sel('call type',[['all','all']].concat(CLS.map(c=>[c,CN[c]])),'all',v=>{st.cls=v;draw()}));draw();
}

/* ---------- view 2: probes ---------- */
const PST={probe:'shift',cls:'bmabz',xi:null,call:null};
function tick(p,v){if(p==='context'&&v===30)return 'all';if(p==='transient'&&v===0)return 'none';if(p==='trunc_start'||p==='trunc_end')return Math.round(v*100)+' %';if(p==='shift'||p==='level'||p==='snr')return (v>0?'+':v<0?'−':'')+Math.abs(v);return v}
function viewProbes(root){
 root.innerHTML='<div class="sec"><p><span class="pill pill-h">Pair A (human-only)</span><span class="pill pill-a">Pair B (AI-aided)</span><span class="pill pill-t">Phase I probes · ICE</span></p><h2 id="ptitle"></h2><p class="note">Real calls from the test sites, one change at a time. Thin line = one call (ICE curve), thick line = average, dashed = threshold. Hover to follow one call through the three models.</p><div class="ctrl" id="pctrl"></div><div class="row" id="prow"></div></div><div class="row"><div class="grow sec f125"><h2>Calls found</h2><p class="note" id="pfn"></p><div id="pfound"></div></div><div class="grow sec"><h2>Z-call pitch at Kerguelen, 150 calls per year</h2><p class="note">Training data ends in 2017. 2019/20 has no labels, these are calls all three models still detected.</p><div id="ppitch"></div></div></div>';
 const ctrl=root.querySelector('#pctrl');
 ctrl.appendChild(sel('what we change',Object.keys(D.probes).map(k=>[k,D.probes[k].title]),PST.probe,v=>{PST.probe=v;PST.xi=null;PST.call=null;if(!D.probes[v].cls[PST.cls])PST.cls='bmabz';viewProbes(root)}));
 ctrl.appendChild(sel('call type',CLS.filter(c=>D.probes[PST.probe].cls[c]).map(c=>[c,CN[c]]),PST.cls,v=>{PST.cls=v;PST.xi=null;PST.call=null;viewProbes(root)}));
 const P=D.probes[PST.probe],E=P.cls[PST.cls],vals=E.values,n=vals.length,N=E.calls.length;
 const bi=P.base!=null?vals.indexOf(P.base):(PST.probe==='shift'?vals.indexOf(0):-1);
 {const pt0=D.probes[PST.probe].title;root.querySelector('#ptitle').textContent=PST.probe==='shift'&&PST.cls==='bmabz'?'All three models lose calls below the training pitch':pt0.charAt(0).toUpperCase()+pt0.slice(1)+' · '+CN[PST.cls]}
 const W=410,Hh=300,l=44,r=8,t=38,b=48,xi=i=>l+14+i/(n-1)*(W-l-r-28),y=lin(0,1,Hh-b,t),fi=v=>{for(let i=0;i<n-1;i++)if(v>=vals[i]&&v<=vals[i+1])return i+(v-vals[i])/(vals[i+1]-vals[i]);return v<vals[0]?0:n-1};
 const panels=[],row=root.querySelector('#prow');
 const found=(m,i)=>E.det[m].reduce((a,d)=>a+(d[i]!=null&&d[i]>=.5?1:0),0);
 MODELS.forEach(m=>{const host=H('div',{class:'grow'});row.appendChild(host);const s=chart(host,W,Hh,'ICE curves of '+MN[m]);
  yTicks(s,y,[0,.25,.5,.75,1],l,W-r,m==='yolo'?'highest score for the call':null);
  if(PST.probe==='shift'&&PST.cls==='bmabz'){const a=xi(fi(-0.7)),c=xi(fi(-0.5));S('rect',{x:a,y:t,width:c-a,height:Hh-b-t,fill:INK,opacity:.12},s);[a,c].forEach(x=>S('line',{x1:x,x2:x,y1:t,y2:Hh-b,stroke:INK,'stroke-width':1.4},s));T(s,c+5,t+11,'2019/20 calls',{'font-weight':700,fill:INK,'font-size':11.5,stroke:TH.bg,'stroke-width':3.5,'paint-order':'stroke'})}
  const g=S('g',{},s),lines=E.peak[m].map(pk=>S('polyline',{points:pk.map((v,i)=>v==null?'':xi(i).toFixed(1)+','+y(v).toFixed(1)).join(' '),fill:'none',stroke:MC[m],'stroke-width':1,opacity:.32},g));
  const mu=vals.map((_,i)=>mean(E.peak[m].map(pk=>pk[i]))),mp=mu.map((v,i)=>xi(i).toFixed(1)+','+y(v).toFixed(1)).join(' ');
  S('polyline',{points:mp,fill:'none',stroke:TH.bg,'stroke-width':6,'stroke-linejoin':'round'},s);S('polyline',{points:mp,fill:'none',stroke:MC[m],'stroke-width':3.2,'stroke-linejoin':'round'},s);
  const th=D.thr[m][PST.cls];S('line',{x1:l,x2:W-r,y1:y(th),y2:y(th),stroke:INK,'stroke-width':1.2,'stroke-dasharray':'4 3'},s);
  const tl=T(s,W-r-3,y(th)-5,'threshold '+th,{'text-anchor':'end',fill:INK,'font-size':11.5,stroke:TH.bg,'stroke-width':3,'paint-order':'stroke'});
  vals.forEach((v,i)=>{if(n<=10||i%2===0||i===bi){S('line',{x1:xi(i),x2:xi(i),y1:Hh-b,y2:Hh-b+4,stroke:TH.tick},s);T(s,xi(i),Hh-b+17,tick(PST.probe,v),{'text-anchor':'middle','font-weight':i===bi?700:400,fill:i===bi?INK:GREY})}});
  T(s,(l+W-r)/2,Hh-b+36,P.xlabel,{'text-anchor':'middle','font-size':12.5});
  mname(s,l,20,m);const info=T(s,W-r,20,'',{'text-anchor':'end','font-size':12.5,fill:INK});
  const guide=S('line',{y1:t,y2:Hh-b,stroke:INK,'stroke-width':1,opacity:.55},s),hl=S('polyline',{fill:'none',stroke:INK,'stroke-width':2.2,'stroke-linejoin':'round'},s);
  const ov=S('rect',{x:l,y:t,width:W-l-r,height:Hh-b-t,fill:'transparent'},s);
  ov.addEventListener('mousemove',ev=>{const p=pt(s,ev);let k=0,bd=1e9;for(let i=0;i<n;i++){const d=Math.abs(xi(i)-p.x);if(d<bd){bd=d;k=i}}let c=null,cd=1e9;E.peak[m].forEach((pk,j)=>{if(pk[k]==null)return;const d=Math.abs(y(pk[k])-p.y);if(d<cd){cd=d;c=j}});PST.xi=k;PST.call=cd<26?c:null;upd();
   const cl=PST.call!=null?E.calls[PST.call]:null;let h='<b>'+tick(PST.probe,vals[k])+'</b> <span class="m">'+P.xlabel+'</span><br>';
   h+=MODELS.map(mm=>dot(MC[mm])+MN[mm]+': '+found(mm,k)+' of '+N+' found'+(cl?' · this call '+fmt(E.peak[mm][PST.call][k]):'')).join('<br>');
   if(cl)h+='<br><span class="m">call '+cl.id+' · '+(FINE[cl.fine]||cl.fine)+' · '+cl.site+' · SNR '+cl.snr+' dB</span>';showTip(ev,h)});
  ov.addEventListener('mouseleave',()=>{PST.xi=null;PST.call=null;upd();hideTip()});
  panels.push({m:m,guide:guide,hl:hl,info:info,lines:lines})});
 /* found chart */
 const fh=root.querySelector('#pfound'),FW=640,FH=270,fl=46,fr=92,ft=14,fb=48,fx=i=>fl+14+i/(n-1)*(FW-fl-fr-28),fy=lin(0,1,FH-fb,ft),fs=chart(fh,FW,FH,'Share of probe calls found per model');
 yTicks(fs,fy,[0,.25,.5,.75,1],fl,FW-fr,'calls found',v=>Math.round(v*100)+' %');
 vals.forEach((v,i)=>{if(n<=10||i%2===0||i===bi){S('line',{x1:fx(i),x2:fx(i),y1:FH-fb,y2:FH-fb+4,stroke:TH.tick},fs);T(fs,fx(i),FH-fb+17,tick(PST.probe,v),{'text-anchor':'middle','font-weight':i===bi?700:400,fill:i===bi?INK:GREY})}});
 T(fs,(fl+FW-fr)/2,FH-fb+36,P.xlabel,{'text-anchor':'middle','font-size':12.5});
 const ends=MODELS.map(m=>({m:m,y:fy(found(m,n-1)/N)})).sort((a,b)=>a.y-b.y);for(let i=1;i<ends.length;i++)if(ends[i].y-ends[i-1].y<15)ends[i].y=ends[i-1].y+15;
 MODELS.forEach(m=>{const sh=vals.map((_,i)=>found(m,i)/N);S('polyline',{points:sh.map((v,i)=>fx(i).toFixed(1)+','+fy(v).toFixed(1)).join(' '),fill:'none',stroke:MC[m],'stroke-width':2.4,'stroke-linejoin':'round'},fs);sh.forEach((v,i)=>S('circle',{cx:fx(i),cy:fy(v),r:4,fill:MC[m],stroke:TH.bg,'stroke-width':1.5},fs));const e=ends.find(o=>o.m===m);S('circle',{cx:FW-fr+12,cy:e.y,r:4.5,fill:MC[m]},fs);T(fs,FW-fr+21,e.y+4,MN[m],{'font-weight':700,fill:INK,'font-size':12.5})});
 const fg=S('line',{y1:ft,y2:FH-fb,stroke:INK,'stroke-width':1,opacity:.55},fs),fo=S('rect',{x:fl,y:ft,width:FW-fl-fr,height:FH-fb-ft,fill:'transparent'},fs);
 fo.addEventListener('mousemove',ev=>{const p=pt(fs,ev);let k=0,bd=1e9;for(let i=0;i<n;i++){const d=Math.abs(fx(i)-p.x);if(d<bd){bd=d;k=i}}PST.xi=k;PST.call=null;upd();showTip(ev,'<b>'+tick(PST.probe,vals[k])+'</b> <span class="m">'+P.xlabel+'</span><br>'+MODELS.map(m=>dot(MC[m])+MN[m]+': '+found(m,k)+' of '+N+' ('+pct(found(m,k)/N)+')').join('<br>'))});
 fo.addEventListener('mouseleave',()=>{PST.xi=null;upd();hideTip()});
 root.querySelector('#pfn').textContent=N+' calls through the full pipeline of each model.'+(bi>=0?' Bold tick = unchanged call.':'');
 function upd(){const k=PST.xi!=null?PST.xi:(bi>=0?bi:n-1);panels.forEach(p=>{p.guide.setAttribute('x1',xi(k));p.guide.setAttribute('x2',xi(k));p.info.textContent='at '+tick(PST.probe,vals[k])+': '+found(p.m,k)+' of '+N+' found';
   p.hl.setAttribute('points',PST.call!=null?E.peak[p.m][PST.call].map((v,i)=>v==null?'':xi(i).toFixed(1)+','+y(v).toFixed(1)).join(' '):'')});fg.setAttribute('x1',fx(k));fg.setAttribute('x2',fx(k))}
 upd();
 /* pitch per year */
 const ph=root.querySelector('#ppitch'),PW=520,PH=270,ps=chart(ph,PW,PH,'Z-call pitch per year at Kerguelen'),px=lin(2003.5,2021.5,50,PW-10),py=lin(24.7,27.9,PH-40,12);
 S('rect',{x:50,y:py(27.0),width:PW-60,height:py(25.4)-py(27.0),fill:TH.pitch.fill},ps);[25.4,27.0].forEach(v=>S('line',{x1:50,x2:PW-10,y1:py(v),y2:py(v),stroke:TH.pitch.line,'stroke-width':1.4,'stroke-dasharray':'5 4'},ps));
 yTicks(ps,py,[25,26,27],50,PW-10,'Z-call pitch (Hz)',null,true);xTicks(ps,px,[2005,2010,2015,2020],PH-40);
 T(ps,PW-14,py(27.0)+15,'where NAVE listens',{'text-anchor':'end','font-weight':700,fill:TH.pitch.line});
 const yrs={};D.pitch.forEach((d,i)=>{S('circle',{cx:px(d[0]+jit(i)*.9),cy:py(Math.max(24.75,Math.min(27.85,d[1]))),r:2.6,fill:d[0]>=2019?TH.pitch.new:TH.pitch.old,opacity:d[0]>=2019?TH.pitch.newOp:TH.pitch.oldOp},ps);(yrs[d[0]]=yrs[d[0]]||[]).push(d[1])});
 Object.keys(yrs).forEach(yv=>{const m=med(yrs[yv]);S('line',{x1:px(+yv-.6),x2:px(+yv+.6),y1:py(m),y2:py(m),stroke:INK,'stroke-width':2.4},ps);const hit=S('rect',{x:px(+yv-.7),y:12,width:px(+yv+.7)-px(+yv-.7),height:PH-52,fill:'transparent'},ps);hit.addEventListener('mousemove',ev=>showTip(ev,'<b>'+yv+'</b><br>median pitch '+fmt(m)+' Hz · '+yrs[yv].length+' calls'+(+yv>=2019?'<br><span class="m">from detections, no labels</span>':'')));hit.addEventListener('mouseleave',hideTip)});
 T(ps,PW-14,py(24.88),'2019/20: at the lower edge',{'text-anchor':'end','font-weight':700,fill:TH.pitch.newText});
}

/* ---------- view 3: chorus cue ---------- */
const CST={cls:'d',site:'all',meas:'f1',thr:'best'};
function viewChorus(root){
 const C=D.chorus,c=CST.cls;
 root.innerHTML='<div class="sec"><p><span class="pill pill-h">Pair A</span><span class="pill pill-t">Q2 · saliency · taking the band away · retraining</span></p><h2>Does a model use more than the call?</h2><p class="note">Saliency, mean over 60 calls per type. '+TH.txt.more+' = the score reacts more to this spot. The call is at 0 s. For D-calls, NAVE and Whale-VAD react most at 26 Hz, the chorus of far-away Z-calls.</p><div class="ctrl" id="cctrl"></div><div class="row" id="cmaps"></div></div><div class="row"><div class="grow sec f15"><h2>Score lost without 24 to 28 Hz</h2><p class="note">We removed 24 to 28 Hz around each call (not inside the label box), and 100 to 104 Hz as a control. One dot per call, line and number = median.</p><div id="cflat"></div></div><div class="grow sec"><h2>Plain tone, no call</h2><p class="note">Median output on 20 call-free backgrounds: no tone, a 26 Hz tone, a 102 Hz tone.</p><div id="ctone"></div></div></div><div class="sec"><h2>NAVE retrained without the chorus, 5 seeds</h2><p class="note">Grey = normal model. Open '+TH.txt.flat+' = band flattened in training (first try, failed: the flat band became a sign of a D-call). '+TH.txt.trans+' = band replaced by call-free audio. Arrow: normal → transplanted.</p><div class="ctrl" id="rctrl"></div><div id="cret" class="mw860"></div></div>';
 const ctrl=root.querySelector('#cctrl');ctrl.appendChild(sel('saliency for the score of',CLS.map(k=>[k,CN[k]]),c,v=>{CST.cls=v;viewChorus(root)}));
 ctrl.appendChild(H('div',{class:'legend'},'<span>'+dot(TH.band,'sq')+'24 to 28 Hz, the band we take away</span><span>'+dot(TH.ctrl,'sq')+'100 to 104 Hz, control band</span>'));
 const row=root.querySelector('#cmaps'),W=300,Hh=262,l=44,t=30,pw=W-l-8,ph=190,Y=lin(FLO,FHI,t+ph,t),X=lin(-10,10,l,l+pw);
 const marks=s=>{S('rect',{x:l-7,y:Y(28),width:5,height:Y(24)-Y(28),fill:TH.band},s);S('rect',{x:l-7,y:Y(104),width:5,height:Y(100)-Y(104),fill:TH.ctrl},s)};
 MODELS.forEach((m,i)=>{const host=H('div',{class:'grow mw230'});row.appendChild(host);const s=chart(host,W,Hh,'Average saliency of '+MN[m]),im=C.maps[m+'|'+c];
  image(s,heat(im,'sal'),l,t,pw,ph);mname(s,l,18,m);[26,50,80,100].forEach(f=>T(s,l-10,Y(f)+4,f,{'text-anchor':'end'}));if(i===0)T(s,0,0,'frequency (Hz)',{'text-anchor':'middle','font-size':12.5,transform:'translate(10,'+(t+ph/2)+') rotate(-90)'});
  marks(s);xTicks(s,X,[-10,-5,0,5,10],t+ph,'seconds around the call');const a=bytes(im);
  const ov=S('rect',{x:l,y:t,width:pw,height:ph,fill:'transparent'},s);ov.addEventListener('mousemove',ev=>{const p=pt(s,ev),cx=Math.min(im.w-1,Math.max(0,Math.floor((p.x-l)/pw*im.w))),cy=Math.min(im.h-1,Math.max(0,Math.floor((p.y-t)/ph*im.h)));showTip(ev,dot(MC[m])+'<b>'+MN[m]+'</b><br>'+fmt(Y.inv(p.y),0)+' Hz · '+fmt(X.inv(p.x),1)+' s<br>saliency '+Math.round(a[cy*im.w+cx]/2.55)+' % of the map maximum')});ov.addEventListener('mouseleave',hideTip)});
 {const host=H('div',{class:'grow mw230'});row.appendChild(host);const s=chart(host,W,Hh,'Saliency by frequency for the three models');let mx=0;MODELS.forEach(m=>C.profile[m+'|'+c].forEach(v=>{if(v>mx)mx=v}));const PX=lin(0,mx*1.05,l,l+pw);
  S('rect',{x:l,y:Y(28),width:pw,height:Y(24)-Y(28),fill:TH.bandFill},s);S('rect',{x:l,y:Y(104),width:pw,height:Y(100)-Y(104),fill:TH.ctrlFill},s);S('line',{x1:PX(1),x2:PX(1),y1:t,y2:t+ph,stroke:TH.tick,'stroke-dasharray':'3 3'},s);
  T(s,l,18,'Saliency by frequency',{'font-size':14,'font-weight':700,fill:INK});[26,50,80,100].forEach(f=>T(s,l-10,Y(f)+4,f,{'text-anchor':'end'}));marks(s);
  S('rect',{x:l,y:t,width:pw,height:ph,fill:'none',stroke:TH.frame},s);
  MODELS.forEach(m=>S('polyline',{points:C.profile[m+'|'+c].map((v,i)=>PX(v).toFixed(1)+','+Y(C.freqs[i]).toFixed(1)).join(' '),fill:'none',stroke:MC[m],'stroke-width':2,'stroke-linejoin':'round'},s));
  xTicks(s,PX,[0,1,2,4,6,8,12,16].filter(v=>v<=mx*1.02&&(v<2||mx<5||v>=4||v===2&&mx<5)),t+ph,'saliency, 1 = average over all frequencies');
  const ov=S('rect',{x:l,y:t,width:pw,height:ph,fill:'transparent'},s);ov.addEventListener('mousemove',ev=>{const p=pt(s,ev),f=Y.inv(p.y);let k=0,bd=1e9;C.freqs.forEach((v,i)=>{if(Math.abs(v-f)<bd){bd=Math.abs(v-f);k=i}});showTip(ev,'<b>'+fmt(C.freqs[k],0)+' Hz</b><br>'+MODELS.map(m=>dot(MC[m])+MN[m]+': '+fmt(C.profile[m+'|'+c][k],1)+'× the average').join('<br>'))});ov.addEventListener('mouseleave',hideTip)}
 /* band removal strip */
 {const host=root.querySelector('#cflat'),FW=680,FH=300,fl=58,fr=10,ft=30,fb=54;let all=[];MODELS.forEach(m=>{const f=C.flatten[m+'|'+c];all=all.concat(f.z,f.ctrl)});const srt=all.slice().sort((a,b)=>a-b),lo=Math.min(-10,Math.floor(srt[Math.floor(srt.length*.03)]/10)*10),hi=Math.max(20,Math.ceil(srt[Math.floor(srt.length*.97)]/10)*10),y=lin(lo,hi,FH-fb,ft),s=chart(host,FW,FH,'Score lost per call with the band removed'),gw=(FW-fl-fr)/3;
  const tk=[],stp=(hi-lo)>80?20:10;for(let v=Math.ceil(lo/stp)*stp;v<=hi;v+=stp)tk.push(v);yTicks(s,y,tk,fl,FW-fr,'score lost (%)');S('line',{x1:fl,x2:FW-fr,y1:y(0),y2:y(0),stroke:TH.axis},s);
  MODELS.forEach((m,i)=>{const f=C.flatten[m+'|'+c],x0=fl+i*gw;mname(s,x0+gw/2-40,16,m);[['z','24 to 28 Hz removed',MC[m]],['ctrl','control band removed',TH.ctrlDot]].forEach((kk,j)=>{const cx=x0+gw*(.28+.44*j),arr=f[kk[0]],md=med(arr);
    arr.forEach((v,q)=>{const d=S('circle',{cx:cx+jit(q*7+j)*gw*.3,cy:y(Math.max(lo,Math.min(hi,v))),r:3.2,fill:kk[2],opacity:.55},s);d.addEventListener('mousemove',ev=>showTip(ev,dot(MC[m])+'<b>'+MN[m]+'</b> · '+kk[1]+'<br>score lost '+fmt(v,1)+' %<br><span class="m">label '+f.id[q]+' · '+f.site[q]+'</span>'));d.addEventListener('mouseleave',hideTip)});
    S('line',{x1:cx-gw*.19,x2:cx+gw*.19,y1:y(md),y2:y(md),stroke:INK,'stroke-width':2.6},s);T(s,cx,FH-fb+17,j?'control band':'24 to 28 Hz',{'text-anchor':'middle'});T(s,cx,FH-fb+34,Math.abs(md)<0.05?'0.0 %':fmt(Math.abs(md),1)+' % '+(md>0?'lost':'gained'),{'text-anchor':'middle','font-weight':700,fill:INK,'font-size':12.5})})});
  T(s,FW-fr,FH-4,'Below 0 = the score went up. Dots beyond the axis sit at its edge.',{'text-anchor':'end','font-size':11})}
 {const host=root.querySelector('#ctone');let h='<table class="t"><tr><th>'+CS[c]+' output of</th><th>no tone</th><th>26 Hz</th><th>102 Hz</th><th>26 Hz vs none</th></tr>';MODELS.forEach(m=>{const o=C.tone[m+'|'+c];h+='<tr><td>'+dot(MC[m])+'<b>'+MN[m]+'</b></td><td>'+fmt(o.none,3)+'</td><td>'+fmt(o.tone_26,3)+'</td><td>'+fmt(o.tone_102,3)+'</td><td><b>'+(o.none>0.0005?'×'+fmt(o.tone_26/o.none,1):'n/a')+'</b></td></tr>'});
  host.innerHTML=h+'</table><p class="note mt8">Thresholds: YOLO '+D.thr.yolo[c]+', Whale-VAD '+D.thr.whalevad[c]+', NAVE '+D.thr.nave[c]+'.'+(c==='d'?' The 26 Hz tone raises the D output of NAVE from '+fmt(C.tone['nave|d'].none,3)+' to '+fmt(C.tone['nave|d'].tone_26,3)+', still far below its threshold.':'')+'</p>'}
 /* retraining */
 const rc=root.querySelector('#rctrl');
 rc.appendChild(sel('site',[['all','all three test sites']].concat(['casey2017','kerguelen2014','kerguelen2015'].map(v=>[v,v])),CST.site,v=>{CST.site=v;drawRet()}));
 rc.appendChild(sel('measure',[['f1','D-call F1'],['fp','D false alarms'],['tp','D-calls found']],CST.meas,v=>{CST.meas=v;drawRet()}));
 rc.appendChild(sel('thresholds',[['best','best per site'],['loso','set on the other two sites']],CST.thr,v=>{CST.thr=v;drawRet()}));
 rc.appendChild(H('div',{class:'legend'},'<span>'+dot(TH.ret.normal)+'normal</span><span>'+dot(TH.ret.flat,'ring')+'band flattened</span><span>'+dot(TH.ret.trans)+'band transplanted</span>'));
 function val(rung,seed){const r=C.sites.filter(o=>o.rung===rung&&o.seed===seed&&o.thr===CST.thr&&(CST.site==='all'||o.site===CST.site));const tp=r.reduce((a,o)=>a+o.tp,0),fp=r.reduce((a,o)=>a+o.fp,0),fn=r.reduce((a,o)=>a+o.fn,0);return CST.meas==='f1'?2*tp/(2*tp+fp+fn):CST.meas==='fp'?fp:tp}
 function drawRet(){const host=root.querySelector('#cret');host.innerHTML='';const seeds=[0,1,42,666,1337],rows=seeds.map(sd=>({name:'seed '+sd,base:val('base',sd),band:val('band',sd),trans:val('trans',sd)}));rows.push({name:'mean',base:mean(rows.map(r=>r.base)),band:mean(rows.map(r=>r.band)),trans:mean(rows.map(r=>r.trans)),mean:true});
  const W=860,Hh=318,l=84,r=120,t=34,b=44,all=[];rows.forEach(o=>all.push(o.base,o.band,o.trans));let lo=Math.min.apply(null,all),hi=Math.max.apply(null,all);const pad=(hi-lo)*.08||1;lo-=pad;hi+=pad;const x=lin(lo,hi,l,W-r),s=chart(host,W,Hh,'Retraining result per seed'),f=v=>CST.meas==='f1'?fmt(v,3):Math.round(v),step=CST.meas==='f1'?((hi-lo)>.12?.04:.02):Math.pow(10,Math.floor(Math.log10(hi-lo)))/((hi-lo)/Math.pow(10,Math.floor(Math.log10(hi-lo)))<3?2:1),tk=[];
  for(let v=Math.ceil(lo/step)*step;v<=hi;v+=step)tk.push(+v.toFixed(4));tk.forEach(v=>{S('line',{x1:x(v),x2:x(v),y1:t,y2:Hh-b,stroke:GRID},s);T(s,x(v),Hh-b+17,CST.meas==='f1'?fmt(v,2):v,{'text-anchor':'middle'})});
  T(s,(l+W-r)/2,Hh-b+36,({f1:'D-call F1',fp:'D false alarms',tp:'D-calls found'})[CST.meas]+(CST.site==='all'?' on the three test sites':' at '+CST.site),{'text-anchor':'middle','font-size':12.5});
  S('defs',{},s).innerHTML='<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="'+TH.ret.trans+'"/></marker>';
  rows.forEach((o,i)=>{const y=t+18+i*((Hh-b-t-30)/5)+(o.mean?8:0);T(s,l-12,y+4,o.name,{'text-anchor':'end','font-weight':o.mean?700:400,fill:o.mean?INK:GREY,'font-size':13});
   const d=x(o.trans)-x(o.base);if(Math.abs(d)>16)S('line',{x1:x(o.base)+(d>0?8:-8),x2:x(o.trans)-(d>0?9:-9),y1:y,y2:y,stroke:TH.ret.trans,'stroke-width':o.mean?2.6:1.6,'marker-end':'url(#ah)'},s);
   S('circle',{cx:x(o.base),cy:y,r:6.5,fill:TH.ret.normal,stroke:TH.bg,'stroke-width':1.5},s);S('circle',{cx:x(o.band),cy:y,r:5.5,fill:'none',stroke:TH.ret.flat,'stroke-width':2.4},s);S('circle',{cx:x(o.trans),cy:y,r:6.5,fill:TH.ret.trans,stroke:TH.bg,'stroke-width':1.5},s);
   const dl=o.trans-o.base;T(s,W-r+12,y+4,(dl>0?'+':'−')+f(Math.abs(dl)),{'font-weight':o.mean?700:400,fill:o.mean?TH.ret.trans:GREY,'font-size':o.mean?15:12.5});
   const hit=S('rect',{x:l,y:y-13,width:W-r-l,height:26,fill:'transparent'},s);hit.addEventListener('mousemove',ev=>showTip(ev,'<b>'+o.name+'</b><br>'+dot(TH.ret.normal)+'normal: '+f(o.base)+'<br>'+dot(TH.ret.flat,'ring')+'band flattened: '+f(o.band)+'<br>'+dot(TH.ret.trans)+'band transplanted: '+f(o.trans)));hit.addEventListener('mouseleave',hideTip)});
  T(s,W-r+12,12,'transplanted',{'font-size':11});T(s,W-r+12,24,'minus normal',{'font-size':11})}
 drawRet();
}

/* ---------- view 4: missed calls ---------- */
const MST={ex:0,map:'sal',model:'nave',pairs:'nocopy'};
function viewMisses(root){
 const M=D.misses,dA=M.missed_by_all.find(o=>o.labels==='official'&&o.cls==='d'),dB=M.missed_by_all.find(o=>o.labels==='no_copies'&&o.cls==='d');
 root.innerHTML='<div class="sec"><p><span class="pill pill-a">Pair B</span><span class="pill pill-t">Q3 · saliency on misses · label check</span></p><h2>Where does a model look when it misses?</h2><p class="note">'+pct(dA.all)+' of the D-calls are missed by all models (YOLO, Whale-VAD, five NAVE seeds). '+TH.txt.sal+' = where the D score of each model reacts. Dashed box = the label.</p><div class="ctrl" id="mctrl"></div><div class="row" id="mmaps"></div></div><div class="row"><div class="grow sec f115"><h2>Missed vs found D-calls of equal loudness</h2><p class="note">Each line is a pair: one missed and one found D-call of equal loudness. Focus = how much more the model looks at the label box than around it (share of the saliency in the box / share of the area). Bold = median.</p><div class="ctrl" id="pctrl2"></div><div id="mpairs"></div></div><div class="grow sec"><h2>Class D holds three kinds of labels</h2><p class="note">Class D also holds fin whale downsweeps (kerguelen2014) and copies of those labels in kerguelen2015: same boxes, no calls. The organisers confirmed the copies.</p><div id="mkinds"></div><div class="row mt12"><div class="card grow"><div class="num b">'+pct(dA.all)+' → '+pct(dB.all)+'</div><div class="cap">D-calls missed by all, without the copied labels</div></div><div class="card grow"><div class="num o">1 in '+Math.round(dA.n/(dA.n-dB.n))+'</div><div class="cap">D labels is a copy ('+(dA.n-dB.n)+' of '+dA.n.toLocaleString('en-US')+')</div></div></div></div></div>';
 const ctrl=root.querySelector('#mctrl');ctrl.appendChild(sel('example',M.examples.map((e,i)=>[String(i),e.title+' ('+e.meta.replace(/\s+/g,' ')+')']),String(MST.ex),v=>{MST.ex=+v;viewMisses(root)}));
 ctrl.appendChild(sel('map',[['sal','input saliency (gradient)'],['cam_last','Grad-CAM, last front-end layer'],['cam_first','Grad-CAM, first front-end layer']],MST.map,v=>{MST.map=v;viewMisses(root)}));
 const e=M.examples[MST.ex],row=root.querySelector('#mmaps'),W=380,Hh=262,l=44,t=30,pw=W-l-8,ph=190,Y=lin(FLO,FHI,t+ph,t),X=lin(-10,10,l,l+pw);
 MODELS.forEach((m,i)=>{const host=H('div',{class:'grow mw260'});row.appendChild(host);const s=chart(host,W,Hh,'Saliency of '+MN[m]+' on the example call'),im=e.maps[m+'|'+MST.map];image(s,heat(im,'over',e.spec),l,t,pw,ph);mname(s,l,18,m);
  [26,50,80,100].forEach(f=>T(s,l-6,Y(f)+4,f,{'text-anchor':'end'}));if(i===0)T(s,0,0,'frequency (Hz)',{'text-anchor':'middle','font-size':12.5,transform:'translate(10,'+(t+ph/2)+') rotate(-90)'});xTicks(s,X,[-10,-5,0,5,10],t+ph,'seconds around the call');
  const bx={x:X(e.box[0])-3,y:Y(e.box[3])-3,width:X(e.box[1])-X(e.box[0])+6,height:Y(e.box[2])-Y(e.box[3])+6,fill:'none'};S('rect',Object.assign({stroke:TH.bg,'stroke-width':4},bx),s);S('rect',Object.assign({stroke:INK,'stroke-width':1.8,'stroke-dasharray':'6 4'},bx),s);
  const a=bytes(im),ov=S('rect',{x:l,y:t,width:pw,height:ph,fill:'transparent'},s);ov.addEventListener('mousemove',ev=>{const p=pt(s,ev),cx=Math.min(im.w-1,Math.max(0,Math.floor((p.x-l)/pw*im.w))),cy=Math.min(im.h-1,Math.max(0,Math.floor((p.y-t)/ph*im.h)));showTip(ev,dot(MC[m])+'<b>'+MN[m]+'</b><br>'+fmt(Y.inv(p.y),0)+' Hz · '+fmt(X.inv(p.x),1)+' s<br>'+Math.round(a[cy*im.w+cx]/2.55)+' % of the map maximum')});ov.addEventListener('mouseleave',hideTip)});
 const pc=root.querySelector('#pctrl2');pc.appendChild(sel('model',MODELS.map(m=>[m,MN[m]]),MST.model,v=>{MST.model=v;drawPairs()}));pc.appendChild(sel('pairs',[['all','all pairs'],['nocopy','no copied label in the pair'],['bmd','both blue whale D-calls']],MST.pairs,v=>{MST.pairs=v;drawPairs()}));
 function drawPairs(){const host=root.querySelector('#mpairs');host.innerHTML='';const m=MST.model,rows=M.pairs[m].filter(o=>MST.pairs==='all'||(MST.pairs==='nocopy'?!o.copy:o.bmd)),W=560,Hh=340,l=56,r=16,t=22,b=46,hi=Math.max(16,Math.ceil(Math.max.apply(null,rows.map(o=>Math.max(o.miss,o.hit)))/4)*4),y=lin(0,hi,Hh-b,t),xa=l+(W-l-r)*.28,xb=l+(W-l-r)*.72,s=chart(host,W,Hh,'Focus on the label box for missed and found calls');
  const tk=[];for(let v=0;v<=hi;v+=4)tk.push(v);yTicks(s,y,tk,l,W-r,'focus on the label box',v=>v+'×');S('line',{x1:l,x2:W-r,y1:y(1),y2:y(1),stroke:TH.axis,'stroke-dasharray':'4 3'},s);T(s,W-r-2,y(1)-5,'1× = no more than its area',{'text-anchor':'end','font-size':11});
  const g=S('g',{},s),els=rows.map((o,i)=>{const ja=jit(i)*26,jb=jit(i+31)*26,ln=S('line',{x1:xa+ja,x2:xb+jb,y1:y(o.miss),y2:y(o.hit),stroke:MC[m],'stroke-width':1,opacity:.28},g),ca=S('circle',{cx:xa+ja,cy:y(o.miss),r:4,fill:MC[m],opacity:.7,stroke:TH.bg},g),cb=S('circle',{cx:xb+jb,cy:y(o.hit),r:4,fill:MC[m],opacity:.7,stroke:TH.bg},g);
   [ca,cb,ln].forEach(q=>{q.addEventListener('mousemove',ev=>{ln.setAttribute('stroke',INK);ln.setAttribute('opacity',1);ln.setAttribute('stroke-width',2);showTip(ev,'<b>pair of equal loudness</b><br>missed: focus '+fmt(o.miss,1)+'× <span class="m">· label '+o.id[0]+' · '+o.site[0]+' · '+o.dur[0]+' s · SNR '+o.snr[0]+' dB</span><br>found: focus '+fmt(o.hit,1)+'× <span class="m">· label '+o.id[1]+' · '+o.site[1]+' · '+o.dur[1]+' s · SNR '+o.snr[1]+' dB</span>')});q.addEventListener('mouseleave',()=>{ln.setAttribute('stroke',MC[m]);ln.setAttribute('opacity',.28);ln.setAttribute('stroke-width',1);hideTip()})})});
  [['miss',xa,'missed by '+MN[m]],['hit',xb,'found by '+MN[m]]].forEach(k=>{const md=med(rows.map(o=>o[k[0]]));S('line',{x1:k[1]-46,x2:k[1]+46,y1:y(md),y2:y(md),stroke:TH.bg,'stroke-width':6},s);S('line',{x1:k[1]-46,x2:k[1]+46,y1:y(md),y2:y(md),stroke:INK,'stroke-width':3},s);T(s,k[1]+(k[0]==='miss'?-54:54),y(md)+5,fmt(md,1)+'×',{'text-anchor':k[0]==='miss'?'end':'start','font-weight':700,fill:INK,'font-size':16,stroke:TH.bg,'stroke-width':4,'paint-order':'stroke'});T(s,k[1],Hh-b+18,k[2],{'text-anchor':'middle','font-weight':700,fill:INK,'font-size':13});T(s,k[1],Hh-b+35,rows.length+' calls',{'text-anchor':'middle'})})}
 drawPairs();
 {const host=root.querySelector('#mkinds'),nm={bmd:'blue whale D-calls',bpd:'fin whale downsweeps',bpd_copy:'copies of those labels'};let h='<table class="t"><tr><th>kind of D label</th><th>labels</th><th>median length</th>'+MODELS.map(m=>'<th>'+dot(MC[m])+MN[m]+' finds</th>').join('')+'</tr>';
  M.kinds.forEach(k=>{h+='<tr><td><b>'+nm[k.kind]+'</b></td><td>'+k.n.toLocaleString('en-US')+'</td><td>'+fmt(k.dur,1)+' s</td>'+MODELS.map(m=>'<td><span class="kbar" data-w="'+Math.max(1,Math.round(30*k[m]))+'" data-c="'+MC[m]+'"></span>'+pct(k[m])+'</td>').join('')+'</tr>'});host.innerHTML=h+'</table>'}
}

/* ---------- tabs ---------- */
const VIEWS=[['The task',viewTask],['Q1 · Probes',viewProbes],['Q2 · Chorus cue',viewChorus],['Q3 · Missed calls',viewMisses]];
const tabs=document.getElementById('tabs'),view=document.getElementById('view');
function go(i){if(AU){AU.pause();AU=null}const lg=document.getElementById('mlegend');if(lg)lg.hidden=i===0;[...tabs.children].forEach((b,j)=>b.setAttribute('aria-selected',j===i?'true':'false'));hideTip();VIEWS[i][1](view);history.replaceState(null,'','#'+i)}
VIEWS.forEach((v,i)=>{const b=H('button',{role:'tab',type:'button'},v[0]);b.onclick=()=>go(i);tabs.appendChild(b)});
go(Math.min(VIEWS.length-1,Math.max(0,parseInt(location.hash.slice(1))||0)));
