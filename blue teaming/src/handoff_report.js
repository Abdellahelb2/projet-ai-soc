const $ = selector => document.querySelector(selector);
const {report, audit, live} = JSON.parse($('#payload').textContent);
let alerts = live?.alerts || audit.filter(a => a.event_type !== 'analyst_action');
const replayFlows = report.scenarios.find(s => s.network_events).network_events;
let flows = replayFlows;
let threshold = report.detection_threshold;
const pct = n => (n * 100).toFixed(1) + '%';
const clean = s => s.replaceAll('_',' ');
const needsReview = a => a.human_decision === 'pending_human_validation';
const paths = [
  'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  'M3 17h18l-2-3V9a7 7 0 0 0-14 0v5zM10 20q2 3 4 0',
  'M2 12h5l3-8 4 16 3-8h5',
  'M3 21V3M3 21h18M8 17v-6M13 17V5M18 17V8',
  'M12 3 1 21h22zM12 9v5M12 17v1',
  'M12 2a10 10 0 1 0 .01 0M12 6v6l4 2'
];
const icon = n => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[n]}"/></svg>`;
const links = [...document.querySelectorAll('.nav a')];
links.forEach((a,i) => a.insertAdjacentHTML('afterbegin',icon(i)));
function active(){
  links.forEach(a => a.setAttribute('aria-current', a.hash === (location.hash || '#overview') ? 'page':'false'));
}
active();
window.addEventListener('hashchange',active);
$('#date').textContent = 'Replay snapshot  ·  ' + report.generated_at.slice(0,19).replace('T',' ') + ' UTC';
function renderStats(streamed=0, includeReplay=true){
const stats = [
  [live?'Events processed':'Events replayed',(includeReplay?report.scenarios.reduce((n,s)=>n+s.events,0):0)+streamed,live?streamed+' streamed':'Across three scenarios',2],
  ['Total alerts',alerts.length,'All playbooks',1],
  ['Critical / high',alerts.filter(a=>/^P[12]/.test(a.priority)).length,'P1 and P2 alerts',4],
  ['Awaiting review',alerts.filter(needsReview).length,'Human validation',5]
];
$('.stats').innerHTML = stats.map(([title,n,caption,i]) =>
  `<div class="stat">${icon(i)}<dt>${title}</dt><dd>${n}</dd><small>${caption}</small></div>`).join('');
}
renderStats();
function theme(dark){
  document.documentElement.dataset.theme = dark?'night':'light';
  $('#theme').textContent = dark?'Light mode':'Dark mode';
  const colors = dark?['#65c2ff','#b8a0ff','#ff927d','#ffca69']:['#006cb6','#6742a9','#bd3024','#955800'];
  document.querySelectorAll('.stat').forEach((el,i)=>el.style.setProperty('--accent',colors[i]));
}
theme(true);
$('#theme').onclick=()=>theme(document.documentElement.dataset.theme!=='night');

const chart = $('#plot svg');
function draw(){
  const width = chart.clientWidth;
  const x = i => 40 + (width-55)*i/Math.max(1,flows.length-1);
  const y = p => 158 - 146*p;
  const points = flows.map((f,i)=>x(i)+','+y(f.attack_probability)).join(' ');
  chart.innerHTML = `<defs><linearGradient id="fill" x2="0" y2="1"><stop stop-color="#139fff" stop-opacity=".48"/><stop offset="1" stop-color="#139fff" stop-opacity=".04"/></linearGradient></defs>` +
    [0,.25,.5,.75,1].map(p=>`<path d="M40 ${y(p)}H${width-15}" stroke="var(--line)"/><text x="0" y="${y(p)+4}">${100*p}%</text>`).join('') +
    (flows.length===0?[]:flows.length<6?[0,1]:[0,.2,.4,.6,.8,1]).map(p=>Math.max(0,Math.round(p*flows.length)-1)).map(i=>`<text x="${x(i)}" y="178" text-anchor="middle">${i+1}</text>`).join('') +
    (flows.length?`<polygon points="40,158 ${points} ${width-15},158" fill="url(#fill)"/><polyline points="${points}" fill="none" stroke="#28aaff" stroke-width="1.8"/>`:'') +
    `<path d="M40 ${y(threshold)}H${width-15}" stroke="#eea03b" stroke-dasharray="5 4"/>`;
  chart.onpointermove = e => {
    if(!flows.length) return;
    const i = Math.max(0,Math.min(flows.length-1,Math.round((e.clientX-chart.getBoundingClientRect().left-40)/(width-55)*(flows.length-1))));
    const tip = $('#tip');
    tip.hidden=false;
    tip.style.left=Math.min(width-112,x(i))+'px';
    tip.textContent='Flow '+(i+1)+' · '+pct(flows[i].attack_probability);
  };
}
new ResizeObserver(draw).observe(chart);
chart.onpointerleave=()=>$('#tip').hidden=true;

const levels=['Critical','High','Medium','Low'];
const colors=['#f34c69','#ff896d','#ffca61','#53b8ff'];
const rank=a=>Number(a.priority[1])-1;
const dot=i=>`<span class="dot" style="--dot:${colors[i]}"></span>`;
function severityChart(){
$('#legend').replaceChildren();
let end=0;
const segments=levels.map((name,i)=>{
  const n=alerts.filter(a=>rank(a)===i).length;
  const start=end;
  end+=100*n/Math.max(1,alerts.length);
  const btn=document.createElement('button');
  btn.innerHTML=dot(i)+name+'<b>'+n+'</b>';
  btn.onclick=()=>focusQueue(name,'');
  $('#legend').append(btn);

  return colors[i]+' '+start+'% '+end+'%';
});
$('#ring').style.background=alerts.length?'conic-gradient('+segments.join(',')+')':'var(--line)';
$('#ring').innerHTML='<div><b>'+alerts.length+'</b>Alerts</div>';
}
levels.forEach(name=>$('#severity').add(new Option(name,name)));
severityChart();
function focusQueue(level,state){
  $('#severity').value=level;
  $('#status').value=state;
  $('#search').value='';
  filter();
  location.hash='alerts';
}
$('#pending').onclick=()=>focusQueue('','Needs review');
function row(body,values){
  const tr=$(body).insertRow();
  values.forEach(v=>tr.insertCell().textContent=v);
  return tr;
}
function filter(){
  const openRows=new Set([...document.querySelectorAll('#queue tr[aria-expanded=true]')].map(row=>row.dataset.event));
  $('#queue').replaceChildren();
  let n=0;
  for(const a of alerts){
    const i=rank(a);
    const state=({approved_simulated_containment:'Approved',marked_false_positive:'Rejected',pending_human_validation:'Needs review',simulated_auto_triage:'Auto-triaged'})[a.human_decision] || 'Reviewed';
    const triage={escalader:'Escalate',analyser:'Analyze',ignorer:'Ignore'}[a.rl_action]||a.rl_action;
    const cells=[a.event_id,levels[i],clean(a.event_type),pct(a.risk_score),triage,state];
    if(($('#severity').value && $('#severity').value!==levels[i])||
       ($('#status').value && $('#status').value!==state)||
       ![...cells,a.playbook].join(' ').toLowerCase().includes($('#search').value.toLowerCase().trim())) continue;
    n++;
    const tr=row('#queue',cells);
    tr.cells[1].insertAdjacentHTML('afterbegin',dot(i));
    if(live){
      const cell=tr.insertCell();
      if(needsReview(a)){
        for(const choice of ['Approve','Reject']){
          const button=document.createElement('button');
          button.className='button '+choice.toLowerCase();
          button.textContent=choice;
          button.setAttribute('aria-label',choice+' '+a.event_id);
          button.onclick=e=>{
            e.stopPropagation();
            submit('/api/action',{event_id:a.event_id,decision:choice.toLowerCase()},choice==='Approve'?'Approved ':'Rejected ');
          };
          cell.append(button);
        }
      }else cell.textContent=a.reviewed_at?a.reviewed_at.slice(11,19)+' UTC':'—';
    }
    tr.dataset.event=a.event_id;
    tr.tabIndex=0;
    tr.setAttribute('aria-expanded','false');
    tr.onclick=()=>{
      const open=tr.getAttribute('aria-expanded')==='true';
      tr.setAttribute('aria-expanded',String(!open));
      if(open) return tr.nextElementSibling.remove();
      const detail=document.createElement('tr');
      const td=detail.insertCell();
      td.colSpan=live?7:6;
      td.className='details';
      td.textContent=a.playbook+' · '+a.timestamp.slice(11,19)+' UTC · '+(a.reviewed_at?clean(a.human_decision):clean(a.simulated_result));
      tr.after(detail);
    };
    if(openRows.has(a.event_id)) tr.click();
    tr.onkeydown=e=>{if(e.target===tr && ['Enter',' '].includes(e.key)){e.preventDefault();tr.click();}};
  }
  $('#count').textContent=n+' of '+alerts.length;
  if(!n) row('#queue',['No matching alerts']).cells[0].colSpan=6;
}
['#search','#severity','#status'].forEach(s=>$(s).oninput=filter);
filter();
for(const s of report.scenarios){
  const tr=row('#scenarios tbody',[clean(s.scenario_id.replace('RT-A1-','').replaceAll('-',' ').toLowerCase()),s.events,s.detected?'Detected':'Missed',s.delay_ms??'—',s.playbooks.join(', ')]);
  if(s.detected) tr.cells[2].className='good';
}
const split=report.split;
const splitLabel=split.protocol==='unsw-nb15-official'?'Official split · ':'';
$('#split').textContent=splitLabel+split.train_count+' training · '+split.validation_count+' validation · '+split.test_count+' test flows';
const names={blue_mlp:'Blue MLP',e5_detector:'E5 detector',logistic_regression:'Logistic regression',isolation_forest_triage:'Isolation Forest',all_features:'Random Forest · all features',without_ttl:'Random Forest · without TTL'};
for(const [key,m] of Object.entries({...report.test_metrics,...report.random_forest_ablation})){
  const point=report.operating_points?.[key];
  const cutoff=point?point.threshold.toFixed(4):key==='isolation_forest_triage'?'Auto':'0.50';
  row('#models tbody',[names[key]||clean(key),pct(m.precision),pct(m.recall),pct(m.f1),m.fn,m.fp,
    pct(m.false_positive_rate),cutoff,point?pct(point.validation_fpr):'—']);
}
$('#threshold').textContent=pct(report.detection_threshold);
if(report.version===2){
  $('.path').textContent='SOC workspace / UNSW-NB15 v2';
  $('#models .note').textContent='Supervised thresholds maximize validation recall at ≤ '+pct(report.validation_fpr_budget)+' false positives. Isolation Forest is triage only.';
  $('#reference').hidden=false;
  $('#seeds').textContent=report.supplied_training.seeds.length+' runs per model';
  for(const [id,metrics] of Object.entries(report.supplied_training.metrics)){
    const key=id.slice(3);
    const cells=['precision','recall','f1','fpr'].map(k=>pct(metrics[k].mean)+' ± '+pct(metrics[k].std));
    row('#reference tbody',[id.slice(0,2),key==='pytorch_mlp'?'PyTorch MLP':key==='random_forest'?'Random Forest':names[key],...cells]);
  }
}

let playing=false, timer, busy=false, current=live;
function controls(){
  const finished=current.streamed>=current.total;
  if(finished) playing=false;
  $('#play').textContent=playing?'Ⅱ Pause stream':finished?'Stream complete':'▶ Start stream';
  $('#play').classList.toggle('running',playing);
  $('#play').disabled=finished;
  $('#batch').disabled=busy||playing||finished;
  $('#detector').disabled=busy;
  $('#progress').textContent=current.streamed+' / '+current.total+' flows · 5 every 3 seconds';
  $('.mode').textContent=playing?'Streaming simulation':'SOC simulation';
  document.querySelectorAll('#queue button').forEach(b=>b.disabled=busy);
}
function renderLive(state){
  current=state;
  alerts=state.alerts;
  const useReplay=state.model==='e5';
  flows=state.recent.length?state.recent:useReplay?replayFlows:[];
  threshold=state.threshold;
  const name=state.models[state.model];
  $('#detector').value=state.model;
  $('#date').textContent='UNSW-NB15 simulation · '+name+' · Decisions are saved locally';
  $('#chart-label').textContent=name+' · '+(state.recent.length?'Latest '+flows.length+' streamed flows':useReplay?'Original replay':'Waiting for test flows');
  $('#threshold').textContent=pct(threshold);
  $('#tip').hidden=true;
  $('#audit-download').href='soar_audit.jsonl?model='+encodeURIComponent(state.model);
  if(state.comparison){
    $('#comparison').hidden=false;
    $('#comparison tbody').replaceChildren();
    for(const pair of state.comparison){
      const tr=row('#comparison tbody',[pair.event_id,pct(pair.e5),pair.e5_alert?'Alert':'—',pct(pair.random_forest),pair.random_forest_alert?'Alert':'—']);
      tr.cells[2].classList.toggle('good',pair.e5_alert);
      tr.cells[4].classList.toggle('good',pair.random_forest_alert);
    }
    if(!state.comparison.length) row('#comparison tbody',['Start the stream to compare scores.']).cells[0].colSpan=5;
  }
  renderStats(state.streamed,useReplay);
  theme(document.documentElement.dataset.theme==='night');
  severityChart();
  draw();
  filter();
  controls();
}
async function submit(path,body,message,model=current.model){
  if(busy) return;
  clearTimeout(timer);
  busy=true;
  controls();
  try{
    const options=body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{};
    const response=await fetch(path+'?model='+encodeURIComponent(model),options);
    const state=await response.json();
    if(!response.ok) throw new Error(state.error||'Request failed');
    const added=state.streamed-current.streamed;
    renderLive(state);
    $('#feedback').textContent=!body?'':body.event_id?message+body.event_id:'Received '+added+' flows';
  }catch(error){
    playing=false;
    $('#detector').value=current.model;
    $('#feedback').textContent=error.message+' · Refresh to sync';
  }finally{
    busy=false;
    controls();
    if(playing) timer=setTimeout(()=>submit('/api/stream',{count:5}),3000);
  }
}
if(live){
  $('#stream-tools').hidden=false;
  $('#decision-head').hidden=false;
  for(const [id,label] of Object.entries(live.models)) $('#detector').add(new Option(label,id));
  $('#model-control').hidden=Object.keys(live.models).length<2;
  $('#detector').onchange=()=>submit('/api/state',null,'',$('#detector').value);
  $('#instructions').textContent='Approve records simulated containment. Reject marks a false positive. Select a row to inspect the playbook.';
  $('#pending').textContent='Show pending alerts';
  $('#status').add(new Option('Approved','Approved'));
  $('#status').add(new Option('Rejected','Rejected'));
  $('#play').onclick=()=>{
    playing=!playing;
    clearTimeout(timer);
    controls();
    if(playing) submit('/api/stream',{count:5});
  };
  $('#batch').onclick=()=>submit('/api/stream',{count:10});
  renderLive(live);
}
