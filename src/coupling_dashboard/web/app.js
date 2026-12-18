'use strict';
const $ = id => document.getElementById(id);
const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (v, digits=4) => Number.isFinite(v) ? Number(v).toFixed(digits) : '—';
const sig = v => !Number.isFinite(v) ? '—' : v === 0 ? '< 1e−300' : v < .001 ? v.toExponential(2) : v.toFixed(4);
const num = v => Number(v).toLocaleString('en-US');
const palette = {'50–59':'#167b79','60–69':'#53a8a1','70–79':'#d79d56','80+':'#d97565'};
const zh = {1:'中小腦腳',2:'橋腦交叉纖維',3:'胼胝體膝部',4:'胼胝體體部',5:'胼胝體壓部',6:'穹窿柱與穹窿體',7:'右皮質脊髓束',8:'左皮質脊髓束',9:'右內側丘系',10:'左內側丘系',11:'右下小腦腳',12:'左下小腦腳',13:'右上小腦腳',14:'左上小腦腳',15:'右大腦腳',16:'左大腦腳',17:'右內囊前肢',18:'左內囊前肢',19:'右內囊後肢',20:'左內囊後肢',21:'右內囊豆狀核後部',22:'左內囊豆狀核後部',23:'右前放射冠',24:'左前放射冠',25:'右上放射冠',26:'左上放射冠',27:'右後放射冠',28:'左後放射冠',29:'右後丘腦放射（含視放射）',30:'左後丘腦放射（含視放射）',31:'右矢狀層',32:'左矢狀層',33:'右外囊',34:'左外囊',35:'右扣帶束（扣帶回）',36:'左扣帶束（扣帶回）',37:'右扣帶束（海馬部）',38:'左扣帶束（海馬部）',39:'右穹窿腳／終紋',40:'左穹窿腳／終紋',41:'右上縱束',42:'左上縱束',43:'右上額枕束',44:'左上額枕束',45:'右下額枕束',46:'左下額枕束',47:'右鉤束',48:'左鉤束',49:'右胼胝體毯部',50:'左胼胝體毯部'};
const state = {overview:null,spatial:null,scope:6,metric:'median',tab:'tract',cursor:[45,54,45],tractData:null,voxelData:null,mapMetric:'slope10',onlySig:false,sort:'address',asc:true,page:0,rows:[],tractSeq:0,voxelSeq:0,spatialPromise:null};
const charts = {};
const slices = {};
let ecdfSdMultiplier = 1;
let ecdfDisplayMode = 'sd';
async function api(url) {
  const response = await fetch(url, {cache:'no-store'});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `讀取失敗 (${response.status})`);
  return data;
}
function error(message) { $('global-error').textContent=message; $('global-error').hidden=false; }
function notice(message='') { $('voxel-notice').textContent=message; $('voxel-notice').hidden=!message; }
function currentTract() { return state.overview.tracts.find(t=>t.label===state.scope); }
function world(ijk) { return state.overview.meta.affine.slice(0,3).map(row=>row[0]*ijk[0]+row[1]*ijk[1]+row[2]*ijk[2]+row[3]); }
function fitLabel(stats) { return !Number.isFinite(stats.q) ? '此位置無法進行年齡斜率推論' : stats.q<.05 ? 'FDR 校正後 q < 0.05' : 'FDR 校正後未達 q < 0.05'; }
function statsCards(id,s) {
  if (!s) { $(id).innerHTML=''; return; }
  $(id).innerHTML=`<div class="stat-card primary"><span class="stat-label">年齡斜率 / 每 10 歲</span><span class="stat-value">${s.slope10>0?'+':''}${fmt(s.slope10)}</span><span class="stat-sub">coupling 差異；不是百分比</span></div>
  <div class="stat-card ci"><span class="stat-label">斜率 95% 信賴區間</span><span class="stat-value">[${fmt(s.ci_low)}, ${fmt(s.ci_high)}]</span><span class="stat-sub">HC3 · 未調整其他因素</span></div>
  <div class="stat-card"><span class="stat-label">Pearson r</span><span class="stat-value">${s.constant?'無變異':fmt(s.r,3)}</span><span class="stat-sub">−1 至 +1 · 描述線性相關</span></div>
  <div class="stat-card"><span class="stat-label">FDR q 值</span><span class="stat-value ${Number.isFinite(s.q)&&s.q<.05?'significant':''}">${esc(sig(s.q))}</span><span class="stat-sub">雙尾原始 p = ${esc(sig(s.p))} · ${esc(s.status||'ok')}</span></div>
  <div class="stat-card"><span class="stat-label">有效人數</span><span class="stat-value">${num(s.n)}</span><span class="stat-sub">每個人一筆資料</span></div>`;
}
function sidebar() {
  $('tract-select').value=state.scope===null?'':String(state.scope);
  const search=$('tract-search').value.trim().toLowerCase();
  const tracts=state.overview.tracts.filter(t=>`${t.label} ${t.name} ${zh[t.label]||''}`.toLowerCase().includes(search));
  $('tract-list').innerHTML=tracts.length ? tracts.map(t=>`<button class="tract-item ${t.label===state.scope?'active':''}" type="button" data-label="${t.label}" aria-pressed="${t.label===state.scope}"><span class="tract-number">${String(t.label).padStart(2,'0')}</span><span class="tract-text">${esc(zh[t.label]||t.name)}<small>${esc(t.name)}</small></span></button>`).join('') : '<p class="sidebar-loading">找不到符合的神經束</p>';
  $('all-mask').classList.toggle('active',state.scope===null);
  $('all-mask').setAttribute('aria-pressed',state.scope===null);
}
async function selectScope(label) {
  state.scope=label; state.page=0; sidebar();
  const tract=currentTract();
  if (tract) {
    state.cursor=tract.center_ijk.slice();
    $('tract-subtitle').textContent=`JHU LABEL ${String(label).padStart(2,'0')}`;
    $('tract-name').textContent=tract.name;
    $('tract-description').textContent=zh[label]||'JHU 白質區域';
    $('tract-voxel-count').textContent=num(tract.voxel_count);
    $('voxel-scope-name').textContent=`${zh[label]||tract.name} · ${tract.name}`;
    $('voxel-scope-count').textContent=`${num(tract.voxel_count)} 個位置`;
    loadTract();
  } else {
    $('voxel-scope-name').textContent='全共同遮罩 · 包含 JHU 未標記的位置';
    $('voxel-scope-count').textContent=`${num(state.overview.meta.n_voxels)} 個位置`;
    setTab('voxel');
  }
  if (state.spatial) { updateScopeRows(); syncCoordinates(); drawSlices(); await chooseCursor(); }
  else if (state.tab==='voxel') await ensureSpatial();
}
async function loadTract() {
  if (state.scope===null) return;
  const seq=++state.tractSeq;
  state.tractData=null;
  charts.tract.set(null);
  statsCards('tract-stats',null);
  $('group-results').textContent='正在讀取四組統計…';
  $('normal-qq-results').textContent='正在讀取 Q–Q 圖…';
  $('group-subtitle').textContent='正在讀取所選 label 與摘要方法…';
  $('tract-reading').textContent='正在讀取所選神經束的分析結果…';
  $('tract-chart-subtitle').textContent='正在讀取所選摘要方法…';
  $('tract-loading').hidden=false;
  try {
    const data=await api(`/api/tract?label=${state.scope}&metric=${state.metric}`);
    if (seq!==state.tractSeq || data.label!==state.scope) return;
    state.tractData=data;
    statsCards('tract-stats',data.stats);
    const metric=state.metric==='median'?'中位數':'平均值';
    $('tract-chart-subtitle').textContent=`每人的神經束${metric} · 點上停留查看受試者 · 未調整其他因素`;
    $('tract-reading').innerHTML=`在這個區域，年齡相差 10 歲，${metric} coupling 的估計差異為 <strong>${data.stats.slope10>0?'+':''}${fmt(data.stats.slope10)}</strong>。<br>${fitLabel(data.stats)}。這是跨人的年齡關聯，不能直接解讀成同一人的老化速度。`;
    charts.tract.set(data);
    $('normal-qq-results').innerHTML=normalQQPanel(data);
    renderGroups(data);
    $('tract-loading').hidden=true;
  } catch(e) { if(seq===state.tractSeq && state.scope!==null) { $('tract-loading').hidden=true; $('group-results').textContent='統計資料讀取失敗，請重新選取或重新整理。'; $('normal-qq-results').textContent='Q–Q 資料讀取失敗，請重新選取。'; $('tract-reading').textContent='資料讀取失敗，請重新選取或重新整理。'; error(e.message); } }
}
function groupTable(headers, rows) {
  return `<div class="group-table-scroll" tabindex="0"><table class="group-table"><thead><tr>${headers.map(h=>`<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function groupP(value) {
  return !Number.isFinite(value) ? '無法檢定' : `<span class="${value<.05?'significant':''}">${esc(sig(value))}${value<.05?' *':''}</span>`;
}
const ecdfColors=['#2457d6','#27873e','#e18b20','#d52f2f'];
function voxelECDFSvg(data, multiplier=ecdfSdMultiplier, mode=ecdfDisplayMode) {
  const showVariance=mode==='variance',height=showVariance?910:590;
  const curves=data.voxel_ecdf,x=curves.thresholds;
  const clamp=v=>Math.min(1,Math.max(0,v));
  const active=curves.groups.filter(g=>g.mean&&g.n>0);
  const total=active.reduce((sum,g)=>sum+g.n,0);
  const pooled=x.map((_,i)=>total?active.reduce((sum,g)=>sum+g.n*g.mean[i],0)/total:0);
  const crossing=p=>{
    const i=pooled.findIndex(y=>y>=p);
    if(i<0)return x[x.length-1];if(i===0)return x[0];
    const t=(p-pooled[i-1])/(pooled[i]-pooled[i-1]);
    return x[i-1]+t*(x[i]-x[i-1]);
  };
  const bands=curves.groups.map(g=>!showVariance&&g.mean&&g.sd?{
    lower:g.mean.map((m,i)=>clamp(m-multiplier*g.sd[i])),
    upper:g.mean.map((m,i)=>clamp(m+multiplier*g.sd[i]))
  }:null);
  const interpolate=(values,value)=>{
    const i=x.findIndex(v=>v>=value);
    if(i<=0)return values[i===0?0:values.length-1];
    const t=(value-x[i-1])/(x[i]-x[i-1]);return values[i-1]*(1-t)+values[i]*t;
  };
  const main={left:94,top:78,width:764,height:414,xmin:x[0],xmax:x[x.length-1],ymin:0,ymax:1};
  const zx0=crossing(.2),zx1=crossing(.8);
  const hasZoom=total>0&&zx1>zx0;
  let zoom=null;
  if(hasZoom){
    const visible=[];
    curves.groups.forEach((g,i)=>{
      if(!g.mean)return;
      for(const values of bands[i]?[bands[i].lower,bands[i].upper]:[g.mean]){
        visible.push(interpolate(values,zx0),interpolate(values,zx1));
        x.forEach((v,j)=>{if(v>=zx0&&v<=zx1)visible.push(values[j]);});
      }
    });
    const ymin=Math.min(...visible),ymax=Math.max(...visible),pad=Math.max(.03,(ymax-ymin)*.06);
    zoom={left:502,top:298,width:326,height:160,xmin:zx0,xmax:zx1,ymin:clamp(ymin-pad),ymax:clamp(ymax+pad)};
  }
  const sx=(r,v)=>r.left+r.width*(v-r.xmin)/(r.xmax-r.xmin);
  const sy=(r,v)=>r.top+r.height-r.height*(v-r.ymin)/(r.ymax-r.ymin);
  const point=(r,i,y)=>`${sx(r,x[i]).toFixed(2)},${sy(r,y).toFixed(2)}`;
  const line=(r,values)=>values.map((y,i)=>(i?'L':'M')+point(r,i,y)).join('');
  const area=(r,b)=>line(r,b.upper)+b.lower.map((_,j)=>{const i=x.length-1-j;return 'L'+point(r,i,b.lower[i]);}).join('')+'Z';
  const tick=v=>Number(v.toPrecision(3)).toString();
  const id=`ecdf-label-${data.label}`;
  let svg=`<svg xmlns="http://www.w3.org/2000/svg" width="900" height="${height}" viewBox="0 0 900 ${height}" role="img" aria-label="${showVariance?'四年齡組 voxel 平均 ECDF 與獨立變異數曲線':'四年齡組 voxel 平均 ECDF 與標準差帶'}" style="background:white;font-family:Arial,'Microsoft JhengHei',sans-serif;font-size:16px;fill:#111"><title>JHU label ${esc(data.label)}：${showVariance?'平均 ECDF 與 variance':`voxel 累積比例平均 ± ${multiplier} SD`}</title><desc>每個 coupling 門檻的跨受試者累積 voxel 比例平均與離散程度；變異數單位為比例平方，獨立繪圖。曲線以取樣點直線連接。放大圖顯示全體平均 ECDF 20% 至 80% 對應的 coupling 範圍，不刪除資料。</desc><rect width="900" height="${height}" fill="white"/><defs><clipPath id="${id}-main"><rect x="${main.left}" y="${main.top}" width="${main.width}" height="${main.height}"/></clipPath>`;
  if(zoom)svg+=`<clipPath id="${id}-zoom"><rect x="${zoom.left}" y="${zoom.top}" width="${zoom.width}" height="${zoom.height}"/></clipPath>`;
  svg+='</defs>';
  svg+=`<text x="94" y="31" font-size="21" font-weight="600">JHU label ${String(data.label).padStart(2,'0')} · ${esc(zh[data.label]||'Voxel ECDF')}</text><text x="94" y="55" font-size="14" fill="#444">${showVariance?'Group mean + separate variance panel':`Group mean ± ${multiplier} SD`} · ${num(curves.n_voxels_per_subject)} voxels / subject</text>`;
  function plot(r,key){
    let result=`<g clip-path="url(#${id}-${key})">`;
    bands.forEach((b,i)=>{if(b)result+=`<path class="ecdf-sd-band" d="${area(r,b)}" fill="${ecdfColors[i]}" fill-opacity="0.16" stroke="none"/>`;});
    curves.groups.forEach((g,i)=>{if(g.mean)result+=`<path class="ecdf-mean-curve" d="${line(r,g.mean)}" fill="none" stroke="${ecdfColors[i]}" stroke-width="${key==='main'?2.7:2.1}" stroke-linejoin="round"/>`;});
    return result+'</g>';
  }
  svg+=plot(main,'main');
  svg+=`<path d="M${main.left} ${main.top}V${main.top+main.height}H${main.left+main.width}" fill="none" stroke="#111" stroke-width="2"/>`;
  for(let i=0;i<=5;i++){
    const y=i/5,py=sy(main,y),value=main.xmin+(main.xmax-main.xmin)*i/5,px=sx(main,value);
    svg+=`<path d="M${main.left-6} ${py}H${main.left} M${px} ${main.top+main.height}V${main.top+main.height+6}" stroke="#111" stroke-width="1.5"/><text x="${main.left-12}" y="${py+5}" text-anchor="end">${tick(y)}</text><text x="${px}" y="${main.top+main.height+27}" text-anchor="middle">${tick(value)}</text>`;
  }
  svg+='<text x="476" y="549" font-size="22" text-anchor="middle">Coupling</text><text transform="translate(30 285) rotate(-90)" font-size="22" text-anchor="middle">Cumulative voxel proportion</text>';
  curves.groups.forEach((g,i)=>{
    const y=116+i*27;
    svg+=`<path d="M520 ${y}H554" stroke="${ecdfColors[i]}" stroke-width="3"/><text x="565" y="${y+5}" font-size="16">${esc(g.group)} years (n = ${g.n})${g.n<2?' · dispersion unavailable':''}</text>`;
  });
  if(zoom){
    const rx=sx(main,zoom.xmin),ry=sy(main,zoom.ymax),rw=sx(main,zoom.xmax)-rx,rh=sy(main,zoom.ymin)-ry;
    svg+=`<rect class="ecdf-zoom-source" x="${rx}" y="${ry}" width="${rw}" height="${rh}" fill="none" stroke="#222" stroke-width="1.3"/>`;
    svg+=`<rect x="${zoom.left-40}" y="${zoom.top-25}" width="${zoom.width+53}" height="${zoom.height+58}" fill="white"/><text x="${zoom.left}" y="${zoom.top-11}" font-size="13">Zoom · ${showVariance?'group mean':'same mean and SD band'}</text>`;
    svg+=plot(zoom,'zoom');
    svg+=`<rect x="${zoom.left}" y="${zoom.top}" width="${zoom.width}" height="${zoom.height}" fill="none" stroke="#333" stroke-width="1.2"/>`;
    for(let i=0;i<=2;i++){
      const xv=zoom.xmin+(zoom.xmax-zoom.xmin)*i/2,yv=zoom.ymin+(zoom.ymax-zoom.ymin)*i/2;
      svg+=`<text x="${sx(zoom,xv)}" y="${zoom.top+zoom.height+18}" text-anchor="middle" font-size="11">${tick(xv)}</text><text x="${zoom.left-7}" y="${sy(zoom,yv)+4}" text-anchor="end" font-size="11">${tick(yv)}</text>`;
    }
  }
  if(showVariance){
    // Older API responses expose SD only; variance is still exactly SD squared.
    const variance=curves.groups.map(g=>g.variance??g.sd?.map(v=>v*v)??null);
    const maxVariance=Math.max(0,...variance.filter(Boolean).flat());
    const panel={...main,top:620,height:180,ymin:0,ymax:maxVariance>0?maxVariance*1.12:.01};
    svg+='<text x="94" y="600" font-size="17">Between-subject variance at each coupling threshold</text>';
    variance.forEach((v,i)=>{if(v)svg+=`<path class="ecdf-variance-curve" d="${line(panel,v)}" fill="none" stroke="${ecdfColors[i]}" stroke-width="2.7"/>`;});
    svg+=`<path d="M${panel.left} ${panel.top}V800H858" fill="none" stroke="#111" stroke-width="2"/>`;
    for(let i=0;i<=4;i++){
      const value=panel.ymax*i/4,py=sy(panel,value);
      svg+=`<path d="M88 ${py}H94" stroke="#111"/><text x="82" y="${py+5}" text-anchor="end" font-size="13">${tick(value)}</text>`;
    }
    for(let i=0;i<=5;i++){
      const value=panel.xmin+(panel.xmax-panel.xmin)*i/5,px=sx(panel,value);
      svg+=`<path d="M${px} 800V806" stroke="#111"/><text x="${px}" y="827" text-anchor="middle">${tick(value)}</text>`;
    }
    svg+='<text transform="translate(24 710) rotate(-90)" font-size="19" text-anchor="middle">Variance (proportion²)</text><text x="476" y="858" font-size="22" text-anchor="middle">Coupling</text><text x="94" y="894" font-size="12" fill="#555">Variance = SD² across subjects, not mean ± variance. Same coupling axis; all values retained.</text>';
  }else{
    svg+='<text x="94" y="578" font-size="12" fill="#555">Bands: between-subject SD at each threshold; not confidence intervals. All voxel values retained.</text>';
  }
  svg+='</svg>';
  return svg;
}
function groupECDF(data) {
  const curves=data.voxel_ecdf;
  if(!curves)return '<p class="group-note">請重新啟動本機服務，以載入 voxel 累積比例及離散程度。</p>';
  const showVariance=ecdfDisplayMode==='variance';
  const control=`<div class="ecdf-toolbar"><label class="ecdf-control" for="ecdf-display-mode">離散程度 <select id="ecdf-display-mode"><option value="sd" ${showVariance?'':'selected'}>SD（標準差陰影）</option><option value="variance" ${showVariance?'selected':''}>Variance（變異數）</option></select></label>${showVariance?'':`<label class="ecdf-control" for="ecdf-sd-multiplier">陰影範圍 <select id="ecdf-sd-multiplier">${[1,2,3].map(k=>`<option value="${k}" ${k===ecdfSdMultiplier?'selected':''}>平均比例 ± ${k} SD</option>`).join('')}</select></label>`}<button class="button small" type="button" data-ecdf-export="svg">下載 SVG</button><button class="button small" type="button" data-ecdf-export="png">下載 PNG</button></div>`;
  const explanation=showVariance?
    '上圖為各年齡組的平均 voxel 累積比例，下圖為同一 coupling 門檻下跨受試者的樣本變異數（variance = SD²，分母 n−1）。兩張圖共用 coupling 範圍；下圖越高，表示個體的累積比例差異越大。變異數單位為「比例平方」，因此獨立呈現，不與平均比例相加。':
    `實線表示平均 voxel 累積比例，半透明陰影表示平均 ± ${ecdfSdMultiplier} 個跨受試者樣本 SD；陰影顯示範圍限制於 0–100%，不是信賴區間。`;
  return control+`<div class="group-ecdf">${voxelECDFSvg(data)}</div><p class="group-note">${explanation}</p>`+
    '<p class="group-note">黑框對應上圖右下角的局部放大圖。每個門檻先算每人的 voxel 累積比例，再跨人統計，每人權重相同。保留全部值、取樣點直線連接，沒有因切換顯示而刪除極值或重算檢定。此圖不受「平均值／中位數」按鈕影響；下方檢定仍使用每人的區域摘要值。</p>';
}
async function exportECDF(format){
  if(!state.tractData?.voxel_ecdf)return;
  const data=state.tractData,multiplier=ecdfSdMultiplier,mode=ecdfDisplayMode;
  const svg=new Blob([voxelECDFSvg(data,multiplier,mode)],{type:'image/svg+xml;charset=utf-8'});
  const filename=`JHU_${String(data.label).padStart(2,'0')}_voxel_ECDF_${mode==='variance'?'variance':`${multiplier}SD`}`;
  const download=(blob,ext)=>{const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`${filename}.${ext}`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
  if(format==='svg'){download(svg,'svg');return;}
  const url=URL.createObjectURL(svg);
  try{
    const img=new Image();img.src=url;await img.decode();
    const canvas=document.createElement('canvas');canvas.width=2700;canvas.height=mode==='variance'?2730:1770;
    const ctx=canvas.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0,canvas.width,canvas.height);
    const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
    if(!blob)throw new Error('無法產生 PNG');download(blob,'png');
  }catch(e){error(`ECDF 圖片匯出失敗：${e.message}`);}finally{URL.revokeObjectURL(url);}
}
function subjectMeanSvg(data) {
  const distribution=data.subject_mean_distribution;
  if(!distribution)return '';
  const groups=distribution.groups,values=groups.flatMap(g=>g.values);
  if(!values.length)return '';
  const min=Math.min(...values),max=Math.max(...values),pad=(max-min||Math.max(Math.abs(max)*.1,.01))*.07;
  const lo=min-pad,hi=max+pad,sy=v=>420-(v-lo)/(hi-lo)*330,sx=v=>710+(v-lo)/(hi-lo)*400;
  const py=p=>420-p*330;
  let svg=`<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="550" viewBox="0 0 1160 550" role="img" aria-label="四年齡組每人平均 coupling 盒狀圖及累積人數比例" style="background:white;font-family:Arial,'Microsoft JhengHei',sans-serif;color:#20252b"><rect width="1160" height="550" fill="white"/><g fill="#20252b" font-size="14"><text x="580" y="29" text-anchor="middle" font-size="20">JHU ${String(data.label).padStart(2,'0')} · ${esc(zh[data.label]||data.name)}</text><text x="320" y="64" text-anchor="middle" font-size="17">A · 每人平均 coupling：盒狀圖與個人資料點</text><text x="910" y="64" text-anchor="middle" font-size="17">B · 累積人數比例（ECDF）</text>`;
  for(let k=0;k<=4;k++){
    const value=lo+(hi-lo)*k/4,y=sy(value),p=k/4;
    svg+=`<path d="M90 ${y}H550 M710 ${py(p)}H1110" stroke="#e8ebee"/><text x="80" y="${y+5}" text-anchor="end">${fmt(value,3)}</text><text x="699" y="${py(p)+5}" text-anchor="end">${p*100}%</text><path d="M${sx(value)} 420v5" stroke="#222"/><text x="${sx(value)}" y="447" text-anchor="middle">${fmt(value,3)}</text>`;
  }
  svg+='<path d="M90 90V420H550 M710 90V420H1110" fill="none" stroke="#222" stroke-width="1.5"/>';
  groups.forEach((g,i)=>{
    const cx=147.5+i*115,color=ecdfColors[i];
    svg+=`<text x="${cx}" y="446" text-anchor="middle">${esc(g.group)}</text><text x="${cx}" y="466" text-anchor="middle" fill="${color}">n = ${g.n}</text>`;
    if(!g.n)return;
    svg+=`<g stroke="${color}" stroke-width="1.8"><path d="M${cx} ${sy(g.whisker_low)}V${sy(g.whisker_high)} M${cx-15} ${sy(g.whisker_low)}h30 M${cx-15} ${sy(g.whisker_high)}h30"/><rect x="${cx-30}" y="${sy(g.q3)}" width="60" height="${sy(g.q1)-sy(g.q3)}" fill="${color}" fill-opacity=".08"/></g>`;
    g.values.forEach((v,j)=>{
      const index=g.subject_indices[j],subject=state.overview.subjects[index];
      const x=cx+(((index*.6180339887498949)%1)-.5)*68;
      svg+=`<circle class="subject-mean-point" data-subject-index="${index}" cx="${x}" cy="${sy(v)}" r="2.4" fill="${color}" fill-opacity=".43"><title>${esc(subject.id)} · ${subject.age} 歲 · 平均 coupling ${v.toPrecision(8)}</title></circle>`;
    });
    svg+=`<path d="M${cx-30} ${sy(g.median)}h60" stroke="#20252b" stroke-width="2.3"/>`;
    const sorted=[...g.values].sort((a,b)=>a-b);
    let path=`M710 420`;
    sorted.forEach((v,j)=>{path+=`H${sx(v)}V${py((j+1)/g.n)}`;});
    svg+=`<path class="subject-mean-ecdf" d="${path}H1110" fill="none" stroke="${color}" stroke-width="2"/>`;
  });
  svg+='<rect x="873" y="277" width="232" height="112" fill="white" fill-opacity=".9"/>';
  groups.forEach((g,i)=>{svg+=`<path d="M887 ${294+i*26}h23" stroke="${ecdfColors[i]}" stroke-width="2.5"/><text x="918" y="${299+i*26}">${esc(g.group)} years (n = ${g.n})</text>`;});
  svg+='<text x="320" y="495" text-anchor="middle">年齡組（歲）</text><text x="910" y="495" text-anchor="middle">每人的區域平均 coupling</text><text transform="translate(27 255) rotate(-90)" text-anchor="middle">每人的區域平均 coupling</text><text transform="translate(641 255) rotate(-90)" text-anchor="middle">累積人數比例</text><text x="580" y="532" text-anchor="middle" font-size="13">每點一人；盒內橫線為中位數，盒子為 Q1–Q3，鬚線為 1.5 IQR 內最遠值。保留所有資料點。</text></g></svg>';
  return svg;
}
function subjectMeanAucTable(distribution){
  const groups=distribution.groups,values=groups.flatMap(g=>g.values);
  if(!values.length)return '<p class="group-note">沒有可用的每人區域平均值，無法計算 ECDF 面積。</p>';
  const min=Math.min(...values),max=Math.max(...values);
  const pad=(max-min||Math.max(Math.abs(max)*.1,.01))*.07,lo=min-pad,hi=max+pad,span=hi-lo;
  const rows=groups.map(g=>{
    if(!g.values.length)return [esc(g.group),num(g.n),'—','—'];
    const sorted=[...g.values].sort((a,b)=>a-b);
    let previous=lo,cumulative=0,area=0;
    for(const value of sorted){area+=(value-previous)*cumulative;previous=value;cumulative+=1/sorted.length;}
    area+=(hi-previous);
    return [esc(g.group),num(g.n),fmt(area/span,4),fmt(area,5)];
  });
  return '<h5>各年齡組累積面積（ECDF AUC）</h5>'+groupTable(
    ['年齡組','受試者數','範圍正規化 AUC（0–1）','原始 AUC（coupling 單位）'],rows
  )+`<p class="group-note">依右圖相同的 coupling 範圍 [${fmt(lo,5)}, ${fmt(hi,5)}] 積分階梯 ECDF。正規化 AUC = 原始 AUC ÷ 範圍寬度，無單位、介於 0–1；不做 z-score。AUC 越高表示累積比例通常越早上升、區域平均 coupling 越低。此面積等於範圍上限減去組平均值，因此摘要的是位置，不保留完整分布形狀。這是年齡組描述值，不可直接當作個人模型輸入。</p>`;
}
function subjectMeanPanel(data){
  if(!data.subject_mean_distribution)return '<p class="group-note">請重新啟動本機服務，載入每人平均值盒狀圖。</p>';
  return '<h4>每人平均 coupling · 四組盒狀圖與累積人數比例</h4><div class="ecdf-toolbar"><button class="button small" type="button" data-subject-export="svg">下載 SVG</button><button class="button small" type="button" data-subject-export="png">下載 PNG</button><button class="button small" type="button" data-subject-export="csv">下載每人數值 CSV</button><a class="button small" href="/download/subject_mean_plots.zip" download>下載全部 50 個 label 圖檔</a></div>'+`<div class="group-ecdf subject-mean-chart">${subjectMeanSvg(data)}</div>`+subjectMeanAucTable(data.subject_mean_distribution)+'<p class="group-note">每點代表一位受試者在此 label 內的 voxel 平均 coupling，滑鼠停在點上可查看編號、年齡與數值；只有水平方向錯開以減少重疊。固定使用平均值，不受上方平均值／中位數切換影響。年齡分組為 50 ≤ 年齡 &lt; 60、60 ≤ 年齡 &lt; 70、70 ≤ 年齡 &lt; 80、年齡 ≥ 80。</p><p class="group-note">右圖 F(x) = 組內平均 coupling ≤ x 的人數 ÷ 該組總人數。50% 的位置對應各組中位數附近；此圖的比例單位是「人」，下方 voxel ECDF 的比例單位是「voxel」。</p>';
}
function subjectMeanCsv(data){
  const rows=[['subject_id','age','age_group','label','mean_coupling']];
  data.subject_mean_distribution.groups.forEach(g=>g.values.forEach((value,j)=>{
    const subject=state.overview.subjects[g.subject_indices[j]];
    rows.push([subject.id,subject.age,g.group,data.label,value]);
  }));
  return '\ufeff'+rows.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n');
}
async function exportSubjectMean(format){
  const data=state.tractData;
  if(!data?.subject_mean_distribution)return;
  const filename=`JHU_${String(data.label).padStart(2,'0')}_subject_mean`;
  const download=(blob,ext)=>{const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`${filename}.${ext}`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
  if(format==='csv'){download(new Blob([subjectMeanCsv(data)],{type:'text/csv;charset=utf-8'}),'csv');return;}
  const svg=new Blob([subjectMeanSvg(data)],{type:'image/svg+xml;charset=utf-8'});
  if(format==='svg'){download(svg,'svg');return;}
  const url=URL.createObjectURL(svg);
  try{
    const img=new Image();img.src=url;await img.decode();
    const canvas=document.createElement('canvas');canvas.width=3480;canvas.height=1650;
    canvas.getContext('2d').drawImage(img,0,0,canvas.width,canvas.height);
    const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
    if(!blob)throw new Error('無法產生 PNG');download(blob,'png');
  }catch(e){error(`盒狀圖匯出失敗：${e.message}`);}finally{URL.revokeObjectURL(url);}
}
function normalQQChart(title, sample, unit) {
  if (!sample) return `<div><h5>${esc(title)}</h5><p class="group-note">缺少與目前受試者及年齡相符的覆蓋率稽核資料。</p></div>`;
  const {n,r,points,fit,reason}=sample;
  const summary=r===null ? (reason==='constant'?'數值相同，r 無法定義':'至少需要三筆資料') :
    `r = ${fmt(r,5)} · ${r>.99?'高度接近直線':r>.95?'接近直線':'偏離直線'}`;
  let chart='';
  if (points.length) {
    const [xmin,ymin]=points[0], [xmax,ymax]=points[points.length-1];
    const ref=fit ? [fit[0]*xmin+fit[1],fit[0]*xmax+fit[1]] : [ymin,ymax];
    const bottom=Math.min(ymin,...ref),top=Math.max(ymax,...ref);
    const x=v=>68+270*(v-xmin)/(xmax-xmin);
    const y=v=>bottom===top?88:150-126*(v-bottom)/(top-bottom);
    const ticks=bottom===top?[bottom]:[bottom,(bottom+top)/2,top];
    chart=`<svg viewBox="0 0 355 202" role="img" aria-label="${esc(title)} Q–Q 圖">
      <text x="68" y="13">${esc(unit)}</text>
      <path d="M68 24V150H339" fill="none" stroke="#aabbbb"/>
      ${ticks.map(v=>`<text x="63" y="${y(v)+4}" text-anchor="end">${Number(v.toPrecision(5))}</text>`).join('')}
      ${[xmin,0,xmax].map(v=>`<text x="${x(v)}" y="166" text-anchor="middle">${fmt(v,2)}</text>`).join('')}
      <text x="203" y="188" text-anchor="middle">理論標準常態分位數</text>
      ${fit?`<path d="M68 ${y(ref[0])}L338 ${y(ref[1])}" stroke="#ae6550" stroke-dasharray="5 3"/>`:''}
      <g fill="#167b79" fill-opacity=".55">${points.map(([a,b])=>`<circle cx="${x(a).toFixed(2)}" cy="${y(b).toFixed(2)}" r="1.6"/>`).join('')}</g>
    </svg>`;
  }
  return `<div><h5>${esc(title)}</h5><p class="group-note">${summary} · n = ${num(n)}</p>${chart}</div>`;
}
function normalQQPanel(data) {
  const qq=data.normal_qq;
  if (!qq) return '<p class="group-note">請重新啟動本機服務以載入各 label 的 Q–Q 圖。</p>';
  const metric=data.metric==='mean'?'平均值':'中位數';
  return `<h4>常態 Q–Q 圖與 Pearson r · JHU ${String(data.label).padStart(2,'0')} ${esc(zh[data.label]||data.name)}</h4>
    <p class="group-note">Coupling 每人一筆，採用所選神經束的${metric}。Pearson r 使用全部 Q–Q 點計算。r &gt; 0.99 與 r &gt; 0.95 為描述性參考門檻，正式檢定的臨界值依樣本數而異。</p>
    <div class="qq-grid">${normalQQChart('全體受試者 · coupling',qq.coupling,'排序後的 coupling')}
      ${normalQQChart('遮罩套用前 · 全白質 voxel 數',qq.coverage,'排序後的 voxel 數')}</div>
    <p class="group-note">覆蓋率稽核提供每人有限且非零的 voxel 數，此圖涵蓋全白質。套用共同遮罩後，所選神經束每人固定為 ${num(currentTract().voxel_count)} 個 voxel，全共同遮罩每人固定為 ${num(state.overview.meta.n_voxels)} 個 voxel。兩組固定計數的 Pearson r 皆無法定義。</p>
    <details><summary>查看四個年齡組的 coupling Q–Q 圖</summary>
      <div class="qq-grid">${qq.groups.map(g=>normalQQChart(`${g.group} 歲 · coupling`,g,'排序後的 coupling')).join('')}</div>
    </details>`;
}
function renderGroups(data) {
  const a=data.age_groups;
  if(!a){$('group-results').textContent='請重新啟動本機服務以載入新版統計。';return;}
  const o=a.omnibus;
  $('group-subtitle').textContent=`JHU ${String(data.label).padStart(2,'0')} · ${data.name} · 每人區域${data.metric==='mean'?'平均值':'中位數'}`;
  let html='<h4>四組描述統計</h4>'+groupTable(['年齡組','人數','平均值','標準差','中位數','Q1–Q3'],a.groups.map(g=>[
    esc(g.group),num(g.n),fmt(g.mean),fmt(g.sd),fmt(g.median),`${fmt(g.q1)} – ${fmt(g.q3)}`]));
  html=subjectMeanPanel(data)+html;
  html+='<h4>Voxel 累積分布（ECDF）與跨人離散程度</h4>'+groupECDF(data);
  html+='<h4>ANOVA · 四組平均值是否有差異</h4>'+groupTable(['方法','F','原始 p','FDR q','判讀'],[
    ['傳統單因子 ANOVA',fmt(o.anova_F),groupP(o.anova_p),groupP(o.anova_q),o.anova_p===null?'無法檢定':o.anova_p<.05?'至少一組平均值不同':'未達顯著'],
    ['Welch ANOVA（不要求等變異）',fmt(o.welch_F),groupP(o.welch_p),groupP(o.welch_q),o.welch_p===null?'無法檢定':o.welch_p<.05?'至少一組平均值不同':'未達顯著'],
    ['Levene（變異數診斷）',fmt(o.levene_F),groupP(o.levene_p),'—',o.levene_p===null?'無法檢定':o.levene_p<.05?'有變異數不等的證據':'未偵測到變異數差異']]);
  html+=`<p class="group-note">傳統 ANOVA：自由度 (${o.df_between}, ${o.df_within})；η² = ${fmt(o.eta_squared)}。Welch ANOVA：自由度 (${fmt(o.welch_df_between,0)}, ${fmt(o.welch_df_within,2)})。ANOVA 比較平均值；完整分布差異看下方 KS。傳統 ANOVA 假設組內常態、等變異及樣本獨立。</p>`;
  const issues=[['ANOVA',o.anova_status],['Welch ANOVA',o.welch_status],['Levene',o.levene_status],...a.pairs.flatMap(r=>[[`${r.group_a}/${r.group_b} t-test`,r.t_status],[`${r.group_a}/${r.group_b} KS`,r.ks_status]])].filter(([,status])=>status&&status!=='ok');
  if(issues.length)html+='<p class="group-note">檢定狀態：'+issues.map(([name,status])=>`${esc(name)}: ${esc(status)}`).join('；')+'</p>';
  html+='<h4>Welch t-test · 六種兩兩比較</h4>'+groupTable(['A 組 vs B 組','n（A / B）','平均差 A−B','差值 95% CI','t','自由度','原始 p','FDR q'],a.pairs.map(r=>[
    `${esc(r.group_a)} vs ${esc(r.group_b)}`,`${r.n_a} / ${r.n_b}`,fmt(r.mean_difference),`[${fmt(r.ci_low)}, ${fmt(r.ci_high)}]`,fmt(r.t,3),fmt(r.t_df,1),groupP(r.t_p),groupP(r.t_q)]));
  html+='<h4>Kolmogorov–Smirnov · 每人區域摘要值的兩組分布</h4>'+groupTable(['A 組 vs B 組','KS D','原始 p','FDR q','重複值'],a.pairs.map(r=>[
    `${esc(r.group_a)} vs ${esc(r.group_b)}`,fmt(r.ks_D),groupP(r.ks_p),groupP(r.ks_q),r.ks_ties?'有；p 須審慎解讀':r.ks_ties===null?'—':'無']));
  const labels=state.overview.tracts.length;
  html+=`<p class="group-note">* 表示該欄數值 &lt; 0.05。雙尾 t-test 與 KS 各將全部 ${labels} 個 label × 2 種摘要 × 6 組對（${labels*12} 次）做 BH 校正；兩種 ANOVA 各校正 ${labels*2} 次。信賴區間與 Levene p 未做多重比較校正。所有六組比較皆預先計算，未經 ANOVA 篩選。</p>`;
  html+='<p class="group-note">KS 的樣本是每人的區域摘要值，D 為兩條累積分布的最大距離；p 值以連續分布為前提。p ≥ 0.05 表示未達顯著，不能證明兩組相同。檢定未調整其他因素。</p>';
  $('group-results').innerHTML=html;
}
function setTab(tab) {
  if(tab==='tract'&&state.scope===null) {state.scope=state.overview.tracts.some(t=>t.label===6)?6:state.overview.tracts[0]?.label??null; if(state.scope!==null)selectScope(state.scope);}
  state.tab=tab;
  for(const key of ['tract','voxel']) {
    $(`panel-${key}`).hidden=key!==tab;
    $(`tab-${key}`).classList.toggle('active',key===tab);
    $(`tab-${key}`).setAttribute('aria-selected',String(key===tab));
  }
  if(tab==='voxel') ensureSpatial();
  requestAnimationFrame(()=>{charts[tab].draw(); if(tab==='voxel')drawSlices();});
}
class Scatter {
  constructor(key) {
    this.key=key; this.canvas=$(`${key}-chart`); this.tooltip=$(`${key}-tooltip`); this.data=null; this.points=[];
    this.canvas.addEventListener('mousemove',e=>this.hover(e));
    this.canvas.addEventListener('mouseleave',()=>this.tooltip.hidden=true);
    new ResizeObserver(()=>this.draw()).observe(this.canvas.parentElement);
  }
  set(data) {this.data=data;this.tooltip.hidden=true;this.draw();}
  draw() {
    const canvas=this.canvas, w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    const dpr=window.devicePixelRatio||1;
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
    const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);ctx.fillStyle='#fffefa';ctx.fillRect(0,0,w,h);
    this.points=[];
    if(!this.data){ctx.fillStyle='#77827c';ctx.font='12px "Microsoft JhengHei",sans-serif';ctx.textAlign='center';ctx.fillText('選擇一個有資料的位置',w/2,h/2);return;}
    const subjects=state.overview.subjects,data=this.data;
    const padding={l:64,r:18,t:26,b:49},pw=w-padding.l-padding.r,ph=h-padding.t-padding.b;
    if(pw<40||ph<40)return;
    const xmin=state.overview.meta.age_min-1,xmax=state.overview.meta.age_max+1;
    let ymin=Math.min(...data.values,...data.fit.lower), ymax=Math.max(...data.values,...data.fit.upper);
    const yrange=ymax-ymin||Math.max(.01,Math.abs(ymax)*.1);
    ymin-=yrange*.075;ymax+=yrange*.075;
    const sx=x=>padding.l+(x-xmin)/(xmax-xmin)*pw,sy=y=>padding.t+ph-(y-ymin)/(ymax-ymin)*ph;
    ctx.font='10px "Segoe UI",sans-serif';ctx.lineWidth=1;
    for(let j=0;j<=4;j++){
      const y=ymin+(ymax-ymin)*j/4,py=sy(y);
      ctx.strokeStyle='#edf0e8';ctx.beginPath();ctx.moveTo(padding.l,py);ctx.lineTo(w-padding.r,py);ctx.stroke();
      ctx.fillStyle='#7c8a7c';ctx.textAlign='right';ctx.fillText(Math.abs(y)>100?y.toExponential(1):fmt(y,3),padding.l-9,py+3);
    }
    for(let age=Math.ceil(xmin/10)*10;age<=xmax;age+=10){
      const px=sx(age);ctx.strokeStyle='#f0f2ec';ctx.beginPath();ctx.moveTo(px,padding.t);ctx.lineTo(px,padding.t+ph);ctx.stroke();
      ctx.fillStyle='#7c8a7c';ctx.textAlign='center';ctx.fillText(age,px,h-padding.b+19);
    }
    ctx.save();ctx.beginPath();ctx.rect(padding.l,padding.t,pw,ph);ctx.clip();
    ctx.beginPath();data.fit.age.forEach((a,i)=>{i?ctx.lineTo(sx(a),sy(data.fit.lower[i])):ctx.moveTo(sx(a),sy(data.fit.lower[i]));});
    for(let i=data.fit.age.length-1;i>=0;i--)ctx.lineTo(sx(data.fit.age[i]),sy(data.fit.upper[i]));
    ctx.closePath();ctx.fillStyle='#ccdfd380';ctx.fill();
    subjects.forEach((subject,i)=>{
      const px=sx(subject.age),py=sy(data.values[i]);
      ctx.fillStyle=palette[subject.group]||'#187a72';ctx.globalAlpha=.44;
      ctx.beginPath();ctx.arc(px,py,2.5,0,Math.PI*2);ctx.fill();
      this.points.push({x:px,y:py,subject,value:data.values[i]});
    });ctx.globalAlpha=1;
    ctx.strokeStyle='#174f45';ctx.lineWidth=2;ctx.beginPath();
    data.fit.age.forEach((a,i)=>{i?ctx.lineTo(sx(a),sy(data.fit.pred[i])):ctx.moveTo(sx(a),sy(data.fit.pred[i]));});ctx.stroke();ctx.restore();
    ctx.fillStyle='#596e60';ctx.font='11px "Microsoft JhengHei",sans-serif';ctx.textAlign='center';ctx.fillText('年齡（歲）',padding.l+pw/2,h-9);
    ctx.save();ctx.translate(14,padding.t+ph/2);ctx.rotate(-Math.PI/2);ctx.fillText('Coupling',0,0);ctx.restore();
    ctx.textAlign='right';ctx.font='9px "Microsoft JhengHei",sans-serif';ctx.fillStyle='#8b9788';ctx.fillText(`n = ${num(data.stats.n)} · 全部數值，無截尾`,w-padding.r,14);
  }
  hover(e){
    const rect=this.canvas.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;
    let best=null,dist=64;
    for(const point of this.points){const d=(point.x-x)**2+(point.y-y)**2;if(d<dist){dist=d;best=point;}}
    if(!best){this.tooltip.hidden=true;return;}
    this.tooltip.innerHTML=`<strong>${esc(best.subject.id)}</strong>年齡 ${best.subject.age} 歲<br>Coupling ${fmt(best.value,6)}`;
    this.tooltip.hidden=false;
    this.tooltip.style.left=`${Math.min(x+12,Math.max(0,rect.width-175))}px`;
    this.tooltip.style.top=`${Math.max(0,Math.min(y+12,rect.height-90))}px`;
  }
  export(){
    if(!this.data)return;
    const canvas=document.createElement('canvas'),dpr=window.devicePixelRatio||1;
    canvas.width=this.canvas.width;canvas.height=this.canvas.height+100*dpr;
    const ctx=canvas.getContext('2d');ctx.fillStyle='#fffefa';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.scale(dpr,dpr);
    ctx.fillStyle='#233b3a';ctx.font='14px "Microsoft JhengHei",sans-serif';
    const title=this.key==='tract'?`${zh[this.data.label]||this.data.name} · ${this.data.metric==='median'?'中位數':'平均值'}`:`Voxel [${this.data.ijk.join(', ')}] · ${this.data.name}`;
    ctx.fillText(title,20,26,canvas.width/dpr-40);ctx.font='10px sans-serif';
    ctx.fillText(`n=${this.data.stats.n} | slope/10y=${fmt(this.data.stats.slope10)} | r=${fmt(this.data.stats.r,3)} | FDR q=${sig(this.data.stats.q)}`,20,46);
    ctx.drawImage(this.canvas,0,60,this.canvas.width/dpr,this.canvas.height/dpr);
    ctx.fillStyle='#6c7d70';ctx.font='10px "Microsoft JhengHei",sans-serif';ctx.fillText('未調整其他因素；橫斷面年齡關聯。陰影為平均趨勢95% HC3信賴帶。',20,canvas.height/dpr-13);
    canvas.toBlob(blob=>{const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`coupling_${this.key}_${this.key==='tract'?this.data.label:this.data.index}.png`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
  }
}
async function ensureSpatial(){
  if(state.spatial){drawSlices();return;}
  if(state.spatialPromise)return state.spatialPromise;
  notice('正在讀取 55,146 個位置的空間統計…');
  state.spatialPromise=(async()=>{
    try{
      state.spatial=await api('/api/spatial');
      const [nx,ny,nz]=state.spatial.shape;
      state.volume=new Int32Array(nx*ny*nz).fill(-1);
      state.spatial.voxels.forEach(row=>{state.volume[(row[1]*ny+row[2])*nz+row[3]]=row[0];});
      updateScopeRows();syncCoordinates();drawSlices();await chooseCursor();
    }catch(e){error(e.message);notice('空間資料載入失敗，請重新整理。');state.spatialPromise=null;}
  })();return state.spatialPromise;
}
function indexAt(ijk){
  if(!state.spatial)return -1;
  const [nx,ny,nz]=state.spatial.shape,[i,j,k]=ijk;
  if(!ijk.every(Number.isInteger)||i<0||i>=nx||j<0||j>=ny||k<0||k>=nz)return -1;
  return state.volume[(i*ny+j)*nz+k];
}
function syncCoordinates(){
  ['i','j','k'].forEach((axis,d)=>{
    $(`coord-${axis}`).value=state.cursor[d];$(`slice-${axis}`).value=state.cursor[d];$(`slice-${axis}-out`).textContent=state.cursor[d];
  });
  const w=world(state.cursor);$('world-coordinate').textContent=`MNI 座標 (${w.map(x=>fmt(x,0)).join(', ')}) mm`;
  $('slice-axial-coord').textContent=`z = ${fmt(w[2],0)} mm`;
  $('slice-coronal-coord').textContent=`y = ${fmt(w[1],0)} mm`;
  $('slice-sagittal-coord').textContent=`x = ${fmt(w[0],0)} mm`;
}
async function chooseCursor(){
  if(!state.spatial)return;
  const index=indexAt(state.cursor),seq=++state.voxelSeq;
  const row=index>=0?state.spatial.voxels[index]:null;
  state.voxelData=null;charts.voxel.set(null);statsCards('voxel-stats',null);$('voxel-loading').hidden=true;
  $('voxel-chart-subtitle').textContent=`地址 [${state.cursor.join(', ')}] · 尚未載入有效資料`;
  $('voxel-label').textContent='—';
  if(!row){$('voxel-label').textContent='共同遮罩外';notice('此地址不在共同遮罩內。請點選有資料的格子，或由位置表選取。');renderTable();return;}
  if(state.scope!==null&&row[4]!==state.scope){$('voxel-label').textContent='所選神經束範圍外';notice('此地址不屬於目前神經束。請選取彩色位置，或切換左側「全共同遮罩」。');renderTable();return;}
  $('voxel-loading').hidden=false;notice();
  try{
    const data=await api(`/api/voxel?index=${index}`);
    if(seq!==state.voxelSeq)return;
    state.voxelData=data;statsCards('voxel-stats',data.stats);charts.voxel.set(data);
    $('voxel-label').textContent=data.label?`JHU ${data.label} · ${zh[data.label]||data.name}`:'JHU 未標記';
    $('voxel-chart-subtitle').textContent=`地址 [${data.ijk.join(', ')}] · 每點一人 · voxel q 在全部共同位置校正`;
    $('voxel-loading').hidden=true;renderTable();
    if(state.onlySig&&(!Number.isFinite(data.stats.q)||data.stats.q>=.05))notice('目前選取的位置未達 q < 0.05，因此地圖不以效果顏色上色；散點圖仍顯示實際資料。');
  }catch(e){if(seq===state.voxelSeq){$('voxel-loading').hidden=true;notice(e.message);}}
}
function selectVoxelRow(row){state.cursor=row.slice(1,4);syncCoordinates();drawSlices();chooseCursor();}
function updateScopeRows(){
  if(!state.spatial)return;
    state.rows=state.spatial.voxels.filter(row=>(state.scope===null||row[4]===state.scope)&&(!state.onlySig||(Number.isFinite(row[9])&&row[9]<.05)));
  const col={address:0,slope10:6,q:9}[state.sort],sign=state.asc?1:-1;
  state.rows.sort((a,b)=>sign*(a[col]-b[col])||a[0]-b[0]);
  state.page=Math.min(state.page,Math.max(0,Math.ceil(state.rows.length/15)-1));renderTable();
}
function renderTable(){
  const size=15,pages=Math.max(1,Math.ceil(state.rows.length/size)),selected=indexAt(state.cursor);
  $('voxel-table-caption').textContent=`${num(state.rows.length)} 個位置${state.onlySig?' · q < 0.05':''}；點選列以定位`;
  $('voxel-table-body').innerHTML=state.rows.slice(state.page*size,(state.page+1)*size).map(row=>`<tr tabindex="0" data-index="${row[0]}" class="${row[0]===selected?'selected':''}" aria-label="voxel ${row.slice(1,4).join(', ')}"><td>${row.slice(1,4).join(', ')}</td><td>${fmt(row[6])}</td><td class="${Number.isFinite(row[9])&&row[9]<.05?'sig':''}">${esc(sig(row[9]))}</td></tr>`).join('')||'<tr><td colspan="3" class="empty-row">此範圍沒有符合條件的位置。</td></tr>';
  $('table-page').textContent=`${state.page+1} / ${pages}`;$('table-prev').disabled=state.page===0;$('table-next').disabled=state.page+1>=pages;
}
function mix(a,b,t){return a.map((v,i)=>Math.round(v+(b[i]-v)*Math.max(0,Math.min(1,t))));}
function mapScale(){
  const rows=state.spatial.voxels.filter(row=>state.scope===null||row[4]===state.scope),col={slope10:6,r:7,mean:5}[state.mapMetric];
  if(state.mapMetric==='r')return {col,min:-1,max:1};
  const values=rows.map(row=>state.mapMetric==='mean'?row[col]:Math.abs(row[col])).sort((a,b)=>a-b);
  const max=values[Math.floor((values.length-1)*.98)]||1;
  return {col,min:state.mapMetric==='mean'?0:-max,max};
}
function drawSlices(){
  if(!state.spatial||state.tab!=='voxel')return;
  const scale=mapScale();
  $('map-legend').innerHTML=`<span>${fmt(scale.min,3)}</span><i style="background:${state.mapMetric==='mean'?'linear-gradient(90deg,#e6f0dd,#126f6b)':'linear-gradient(90deg,#147d7a,#eeeee4,#d97461)'}"></i><span>${fmt(scale.max,3)}</span><span title="r固定−1到1；其餘採目前範圍98百分位作顯示上限，資料與檢定不變">${state.mapMetric==='r'?'':'色階截於98百分位'}</span>`;
  const configs={axial:{h:0,v:1,f:2,dirs:['R','L','A','P']},coronal:{h:0,v:2,f:1,dirs:['R','L','S','I']},sagittal:{h:1,v:2,f:0,dirs:['P','A','S','I']}};
  for(const [name,cfg] of Object.entries(configs)){
    const canvas=$(`slice-${name}`),w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)continue;
    const dpr=window.devicePixelRatio||1;canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
    const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);ctx.fillStyle='#f6f7f1';ctx.fillRect(0,0,w,h);
    const width=state.spatial.shape[cfg.h],height=state.spatial.shape[cfg.v];
    const unit=Math.min((w-34)/width,(h-30)/height),left=(w-unit*width)/2,top=(h-unit*height)/2;
    for(let u=0;u<width;u++)for(let vv=0;vv<height;vv++){
      const ijk=state.cursor.slice();ijk[cfg.h]=u;ijk[cfg.v]=vv;const index=indexAt(ijk);if(index<0)continue;
      const row=state.spatial.voxels[index];let color='#dfe4d9';
      if((state.scope===null||row[4]===state.scope)&&(!state.onlySig||(Number.isFinite(row[9])&&row[9]<.05))){
        const value=row[scale.col];let rgb;
        if(state.mapMetric==='mean')rgb=mix([230,240,221],[18,111,107],value/scale.max);
        else rgb=value<0?mix([237,237,228],[20,125,122],-value/scale.max):mix([237,237,228],[217,116,97],value/scale.max);
        color=`rgb(${rgb.join(',')})`;
      }
      ctx.fillStyle=color;ctx.fillRect(left+u*unit,top+(height-1-vv)*unit,unit+.2,unit+.2);
    }
    const cx=left+(state.cursor[cfg.h]+.5)*unit,cy=top+(height-state.cursor[cfg.v]-.5)*unit;
    ctx.strokeStyle='#243c4880';ctx.lineWidth=.8;ctx.beginPath();ctx.moveTo(left,cy);ctx.lineTo(left+width*unit,cy);ctx.moveTo(cx,top);ctx.lineTo(cx,top+height*unit);ctx.stroke();
    ctx.strokeStyle='#233b3a';ctx.lineWidth=1.2;ctx.strokeRect(cx-unit/2,cy-unit/2,unit,unit);
    ctx.font='10px sans-serif';ctx.fillStyle='#6b8070';ctx.textAlign='center';ctx.fillText(cfg.dirs[0],9,h/2);ctx.fillText(cfg.dirs[1],w-9,h/2);ctx.fillText(cfg.dirs[2],w/2,11);ctx.fillText(cfg.dirs[3],w/2,h-3);
    slices[name]={cfg,left,top,unit,width,height};
  }
}
function sliceClick(name,event){
  const geometry=slices[name];if(!geometry)return;
  const rect=event.currentTarget.getBoundingClientRect(),{cfg,left,top,unit,width,height}=geometry;
  const u=Math.floor((event.clientX-rect.left-left)/unit),vv=height-1-Math.floor((event.clientY-rect.top-top)/unit);
  if(u<0||u>=width||vv<0||vv>=height)return;
  state.cursor[cfg.h]=u;state.cursor[cfg.v]=vv;syncCoordinates();drawSlices();chooseCursor();
}
function bind(){
  charts.tract=new Scatter('tract');charts.voxel=new Scatter('voxel');
  $('group-results').addEventListener('click',e=>{
    const button=e.target.closest('[data-ecdf-export]');if(button)exportECDF(button.dataset.ecdfExport);
    const subject=e.target.closest('[data-subject-export]');if(subject)exportSubjectMean(subject.dataset.subjectExport);
  });
  $('group-results').addEventListener('change',e=>{
    if(e.target.id==='ecdf-display-mode'){
      if(!['variance','sd'].includes(e.target.value))return;
      ecdfDisplayMode=e.target.value;
      if(state.tractData){renderGroups(state.tractData);$('ecdf-display-mode').focus();}
      return;
    }
    if(e.target.id!=='ecdf-sd-multiplier')return;
    const value=Number(e.target.value);
    if(![1,2,3].includes(value))return;
    ecdfSdMultiplier=value;
    if(state.tractData){renderGroups(state.tractData);$('ecdf-sd-multiplier').focus();}
  });
  $('tract-search').addEventListener('input',sidebar);
  $('tract-select').addEventListener('change',e=>{
    if (e.target.value==='') return;
    selectScope(Number(e.target.value));
    setTab('tract');
  });
  $('tract-list').addEventListener('click',e=>{
    const button=e.target.closest('[data-label]');
    if (!button) return;
    selectScope(Number(button.dataset.label));
    setTab('tract');
  });
  $('all-mask').addEventListener('click',()=>selectScope(null));
  ['tract','voxel'].forEach(key=>{$(`tab-${key}`).addEventListener('click',()=>setTab(key));$(`export-${key}`).addEventListener('click',()=>charts[key].export());});
  ['mean','median'].forEach(metric=>$(`metric-${metric}`).addEventListener('click',()=>{
    state.metric=metric;for(const key of ['mean','median']){$(`metric-${key}`).classList.toggle('active',key===metric);$(`metric-${key}`).setAttribute('aria-pressed',key===metric);}loadTract();
  }));
  $('explore-tract-voxels').addEventListener('click',()=>setTab('voxel'));
  $('download-toggle').addEventListener('click',()=>{const hidden=$('download-menu').hidden;$('download-menu').hidden=!hidden;$('download-toggle').setAttribute('aria-expanded',hidden);});
  document.addEventListener('click',e=>{if(!e.target.closest('.topbar-right')&&!e.target.closest('#download-menu')){$('download-menu').hidden=true;$('download-toggle').setAttribute('aria-expanded','false');}});
  document.addEventListener('keydown',e=>{if(e.key==='Escape'){$('download-menu').hidden=true;$('download-toggle').setAttribute('aria-expanded','false');}});
  $('spatial-metric').addEventListener('change',e=>{state.mapMetric=e.target.value;drawSlices();});
  $('significant-only').addEventListener('change',e=>{state.onlySig=e.target.checked;state.page=0;updateScopeRows();drawSlices();});
  ['i','j','k'].forEach((axis,d)=>$(`slice-${axis}`).addEventListener('input',e=>{state.cursor[d]=Number(e.target.value);syncCoordinates();drawSlices();chooseCursor();}));
  $('go-coordinate').addEventListener('click',()=>{
    const coord=['i','j','k'].map(axis=>Number($(`coord-${axis}`).value));
    if(!coord.every((v,d)=>Number.isInteger(v)&&v>=0&&v<state.overview.meta.shape[d])){notice('請輸入範圍內的整數 voxel 地址（0 起算）。');return;}
    state.cursor=coord;syncCoordinates();drawSlices();chooseCursor();
  });
  ['axial','coronal','sagittal'].forEach(name=>{
    $(`slice-${name}`).addEventListener('click',e=>sliceClick(name,e));
    new ResizeObserver(drawSlices).observe($(`slice-${name}`));
  });
  document.querySelectorAll('[data-sort]').forEach(button=>button.addEventListener('click',()=>{const sort=button.dataset.sort;state.asc=state.sort===sort?!state.asc:true;state.sort=sort;state.page=0;updateScopeRows();}));
  $('voxel-table-body').addEventListener('click',e=>{const row=e.target.closest('[data-index]');if(row)selectVoxelRow(state.spatial.voxels[Number(row.dataset.index)]);});
  $('voxel-table-body').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){const row=e.target.closest('[data-index]');if(row){e.preventDefault();selectVoxelRow(state.spatial.voxels[Number(row.dataset.index)]);}}});
  $('table-prev').addEventListener('click',()=>{state.page--;renderTable();});$('table-next').addEventListener('click',()=>{state.page++;renderTable();});
}
async function init(){
  bind();
  try{
    state.overview=await api('/api/overview');
    const tractSelect=$('tract-select');
    const tracts=[...state.overview.tracts].sort((a,b)=>a.label-b.label);
    tractSelect.innerHTML='<option value="" disabled>請選擇 JHU label</option>'+tracts.map(t=>
      `<option value="${t.label}">${String(t.label).padStart(2,'0')} · ${esc(zh[t.label]||t.name)}</option>`).join('');
    tractSelect.disabled=tracts.length===0;
    const meta=state.overview.meta;
    $('cohort-count').textContent=num(meta.n_subjects);$('cohort-ages').textContent=`${meta.age_min}–${meta.age_max} 歲`;
    $('mask-voxel-count').textContent=num(meta.n_voxels);$('tract-total').textContent=meta.n_tracts;
    $('tract-age-range').textContent=`${meta.age_min}–${meta.age_max} 歲`;
    $('fdr-note').textContent=`Voxel 的 q 值在全部 ${num(meta.fdr_voxel_family_size)} 個位置校正；神經束的 q 值在平均值與中位數共 ${meta.fdr_tract_family_size} 個檢定一起校正。切換範圍不會重算。`;
    $('analysis-notes').innerHTML=meta.notes.map(note=>`<li>${esc(note)}</li>`).join('')+`<li>各年齡組：${Object.entries(meta.groups).map(([group,n])=>`${group} 歲 ${n} 人`).join('；')}。80 歲以上人數較少，請留意趨勢不確定性。</li>`;
    await selectScope(tracts.some(t=>t.label===6)?6:tracts[0]?.label??null);
  }catch(e){error(`無法載入分析資料：${e.message}。請先執行本機啟動程式，透過 http://127.0.0.1 開啟，勿直接雙擊 HTML。`);$('tract-loading').hidden=true;}
}
init();
