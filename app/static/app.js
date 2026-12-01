'use strict';
const $ = id => document.getElementById(id);
const zone = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
$('timezone').value = localStorage.getItem('s2s-zone') || zone;
$('user').value = localStorage.getItem('s2s-user') || 'me';
$('key').value = sessionStorage.getItem('s2s-key') || '';
function dateAt(offset = 0) {
  const parts = new Intl.DateTimeFormat('en-CA', {timeZone: $('timezone').value, year:'numeric',month:'2-digit',day:'2-digit'}).formatToParts(new Date());
  const v = Object.fromEntries(parts.map(p => [p.type,p.value]));
  const d = new Date(`${v.year}-${v.month}-${v.day}T12:00:00Z`); d.setUTCDate(d.getUTCDate()+offset); return d.toISOString().slice(0,10);
}
function profile() {
  localStorage.setItem('s2s-user',$('user').value); localStorage.setItem('s2s-zone',$('timezone').value); sessionStorage.setItem('s2s-key',$('key').value);
  return {source:'lifesnaps_multimodal', user_id:$('user').value, timezone:$('timezone').value, date:dateAt()};
}
function status(message,error=false) {$('status').textContent=message;$('status').classList.toggle('error',error);}
async function api(path, data, options={}) {
  const headers={Authorization:`Bearer ${$('key').value}`};
  if(data!==undefined) headers['Content-Type']='application/json';
  const response=await fetch(path,{method:data===undefined?'GET':'POST',headers,body:data===undefined?undefined:JSON.stringify(data),...options});
  const body=await response.json(); if(!response.ok) throw new Error(typeof body.detail==='string'?body.detail:JSON.stringify(body.detail)); return body;
}
function showForecast(f) {
  $('prediction').textContent=f.predicted_se.toFixed(1);$('threshold').textContent=f.threshold;
  const [lo,hi]=f.interval90;$('interval-label').textContent=`90% interval: ${lo.toFixed(1)}–${hi.toFixed(1)}%`;
  $('interval-band').style.left=`${lo}%`;$('interval-band').style.width=`${hi-lo}%`;$('interval-point').style.left=`${f.predicted_se}%`;
  $('risk').textContent=`${(100*f.prob_se_below_threshold).toFixed(0)}%`;
  $('badges').replaceChildren(...(f.modalities_used.length?f.modalities_used:['Sleep history / prior']).map(name=>{const e=document.createElement('span');e.className='badge';e.textContent=name;return e;}));
  $('cold').textContent=`${f.cold_start?'Cold start · population prior blending':'Personal history active'} · ${f.nights_logged} logged nights`;
  $('calibration').textContent=f.calibration_status==='untrained_population_prior_not_conformal'?'Untrained prior: interval and risk are assumptions, not calibrated guarantees.':'Held-out participant calibration; missing-input and cold-start guard bands. Personal coverage is not yet guaranteed.';
  const contributions=f.drivers?.contributions||{};const max=Math.max(1,...Object.values(contributions).map(Math.abs));
  $('drivers').replaceChildren(...Object.entries(contributions).map(([name,value])=>{const row=document.createElement('div');row.className='driver';const head=document.createElement('div');head.className='driver-head';const label=document.createElement('span');label.textContent=name;const number=document.createElement('span');number.textContent=`${value>=0?'+':''}${value.toFixed(2)} pp`;head.append(label,number);const track=document.createElement('div');track.className='driver-track';const bar=document.createElement('div');bar.className=`driver-fill ${value<0?'negative':''}`;bar.style.width=`${100*Math.abs(value)/max}%`;track.append(bar);row.append(head,track);return row;}));
  $('drivers-note').textContent=f.drivers?.note||'No driver breakdown available.';
}
async function monitor() {const p=profile();const m=await api(`/monitoring/${encodeURIComponent(p.user_id)}`);$('mae').textContent=m.rolling_mae===null?'—':`${m.rolling_mae.toFixed(2)} pp`;$('coverage').textContent=m.coverage90===null?'—':`${(100*m.coverage90).toFixed(0)}%`;$('drift').textContent=m.drift?'Review forecast calibration':m.n_scored?`${m.n_scored} scored nights`:'Awaiting outcomes';}
async function refresh() {try {showForecast(await api('/predict',profile()));await monitor();status('Forecast updated.');}catch(e){status(e.message,true);}}
$('refresh').onclick=refresh;
for(const id of ['stress','mood','fatigue','sim-stress','sim-steps']) $(id).addEventListener('input',()=>{$(`${id}-value`).textContent=$(id).value;});
$('evening').onsubmit=async e=>{e.preventDefault();try{const body={...profile(),observed_at:new Date().toISOString(),subjective:{stress:+$('stress').value,mood:+$('mood').value,fatigue:+$('fatigue').value,tension_share:$('tense').checked?1:0}};showForecast(await api('/log/evening',body));status('Check-in saved.');}catch(err){status(err.message,true);}};
$('wearable').onchange=async()=>{const file=$('wearable').files[0];if(!file)return;try{const p=profile();const q=new URLSearchParams({user_id:p.user_id,date:p.date,timezone:p.timezone,format:file.name.toLowerCase().endsWith('.csv')?'csv':'json'});const out=await api(`/ingest/wearable?${q}`,undefined,{method:'POST',body:file,headers:{Authorization:`Bearer ${$('key').value}`,'Content-Type':'application/octet-stream'}});await refresh();status(`Wearable data saved: ${out.accepted_samples} accepted, ${out.rejected_samples} outside the supported window/type.`);}catch(e){status(e.message,true);}};
let timer,controller,sequence=0;
function simulate(){clearTimeout(timer);controller?.abort();const current=++sequence;timer=setTimeout(async()=>{controller=new AbortController();try{const out=await api('/what-if',{...profile(),scenario:{stress:+$('sim-stress').value,steps:+$('sim-steps').value}},{signal:controller.signal});if(current!==sequence)return;$('simulation').textContent=`${out.scenario_forecast.predicted_se.toFixed(1)}% · ${out.delta_se>=0?'+':''}${out.delta_se.toFixed(2)} pp`;}catch(e){if(e.name!=='AbortError')status(e.message,true);}},250);}
$('sim-stress').addEventListener('input',simulate);$('sim-steps').addEventListener('input',simulate);
$('morning').onsubmit=async e=>{e.preventDefault();try{const p=profile();await api('/log/morning',{user_id:p.user_id,timezone:p.timezone,date:$('outcome-date').value,sleep_efficiency:+$('actual').value});await refresh();status('Outcome recorded.');}catch(err){status(err.message,true);}};
$('train').onclick=async()=>{if(!confirm('Train and activate a new LifeSnaps serving model? Research results remain unchanged.'))return;$('train').disabled=true;status('Training a participant-separated LifeSnaps model…');try{await api('/train',{source:'lifesnaps_multimodal',kind:'ridge',feature_set:'all_3_modalities'});await refresh();}catch(e){status(e.message,true);}finally{$('train').disabled=false;}};
$('outcome-date').value=dateAt(-1);refresh();
