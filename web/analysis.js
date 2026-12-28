"use strict";
let timer, started, dismiss, target;
function startWarm(download){
 clearTimeout(dismiss);
 started=performance.now();
 target=cloning?"Cloning engine":voice.name.split(" - ").pop();
 $("warm").setAttribute("aria-busy","true");
 $("warmStatus").hidden=false;
 $("warmStatus").className="working";
 function tick(){
  const s=Math.floor((performance.now()-started)/1000);
  $("warmStatus").textContent=(download?"Downloading & prewarming":"Prewarming")+" · "+target+" · "+s+"s";
 }
 tick();timer=setInterval(tick,1000);
}
function endWarm(ok,message){
 clearInterval(timer);
 $("warm").removeAttribute("aria-busy");
 $("warmStatus").className=ok?"ready":"failed";
 const elapsed=((performance.now()-started)/1000).toFixed(1);
 $("warmStatus").textContent=ok?"✓ Prewarm complete · "+target+" · "+elapsed+"s":"Prewarm failed · "+message;
 dismiss=setTimeout(()=>$("warmStatus").hidden=true,ok?6500:12000);
}
async function health(){
 $("health").textContent="Reading status…";
 try{$("health").textContent=JSON.stringify(await post("/status",{}),null,2)}
 catch(e){$("health").textContent=e.message}
}
$("refresh").onclick=health;
$("runtime").ontoggle=()=>{if($("runtime").open)health()};
let estimateTimer,revision=0;
function estimate(){
 const id=++revision;
 clearTimeout(estimateTimer);$("eta").textContent="";
 const text=$("script").value.trim();
 if(!text)return;
 estimateTimer=setTimeout(async()=>{
  try{
   const r=await post("/estimate",{text,clone:cloning,chunk_long_text:$("chunk").checked,vocoder_backend:$("preset").value});
   if(id===revision)$("eta").textContent=(cloning?r.chunks+" chunk"+(r.chunks===1?"":"s")+" ":"")+(r.seconds?"~"+r.seconds+"s warm":"");
  }catch{ /* Estimates are optional when benchmark data is unavailable. */ }
 },320);
}
for(const id of ["script","preset","chunk"])$(id).addEventListener("input",estimate);
for(const id of ["example","tts","clone"])$(id).addEventListener("click",estimate);
$("inspect").onclick=()=>{
 $("options").close();
 if(!current){note("Generate speech first to unlock spectrograms, timings and speaker analysis.");$("script").focus();return}
 $("analysis").open=true;$("analysis").scrollIntoView({block:"start"});
};
const fields={
 duration_s:["Duration"," s"],sample_rate:["Sample rate"," Hz"],rms_dbfs:["RMS"," dBFS"],
 peak_amplitude:["Peak",""],clipping_pct:["Clipping","%"],noise_floor_dbfs:["Noise floor"," dBFS"],
 dynamic_range_db:["Dynamic range"," dB"],spectral_centroid_hz:["Spectral centroid"," Hz"],
 hf_energy_pct:["Above 4 kHz","%"],silence_pct:["Silence","%"]
};
function points(){
 const out=[],refs=new Set();
 for(const item of [...records].reverse()){
  const {ref,gen}=item.analysis;
  if(ref&&!refs.has(String(ref))){
   refs.add(String(ref));out.push({kind:"ref",embed:ref});
  }
  if(gen)out.push({kind:"gen",embed:gen});
 }
 return out;
}
let lastKey="",serial=0;
async function refreshCharts(){
 const item=current;
 if(!item||!$("analysis").open){
  serial++;lastKey="";
  for(const id of ["spectrum","pipeline","space"])$(id).removeAttribute("src");
  $("charts").hidden=true;$("metrics").replaceChildren();$("similarity").textContent="";
  return;
 }
 const dark=document.body.classList.contains("dark");
 const key=[dark,item.time,...records.map(r=>r.time)].join("/");
 if(lastKey===key)return;
 lastKey=key;
 const request=++serial;
 const a=item.analysis;
 $("metrics").replaceChildren();
 for(const [k,[label,unit]] of Object.entries(fields)){
  const tile=document.createElement("div"),name=document.createElement("small");
  name.textContent=label;tile.append(name,String(a.metrics[k])+unit);$("metrics").append(tile);
 }
 $("similarity").textContent=Number.isFinite(a.cosine)?
  "Speaker cosine "+a.cosine.toFixed(3)+" · SV2TTS encoder similarity, not an accuracy score.":
  item.ref?"Speaker comparison unavailable. Try a longer spoken sample.":"Clone a voice to compare speaker embeddings.";
 $("charts").hidden=$("retry").hidden=true;
 $("chartStatus").textContent="Rendering analysis…";
 try{
  const images=await post("/charts",{wav:item.wav,ref:item.ref,dark,stages:item.meta.stages_s,rtf:item.meta.rtf,
    generated:a.gen,original:a.ref,points:points()});
  if(request!==serial)return;
  for(const id of ["spectrum","pipeline","space"]){
   $(id).hidden=!images[id];
   if(images[id])$(id).src="data:image/png;base64,"+images[id];
   else $(id).removeAttribute("src");
  }
  $("chartStatus").textContent="Select a chart to enlarge it.";
  $("charts").hidden=false;
 }catch(e){
  if(request===serial){$("chartStatus").textContent=e.message;$("retry").hidden=false;lastKey=""}
 }
}
$("analysis").ontoggle=refreshCharts;
$("theme").addEventListener("click",refreshCharts);
$("retry").onclick=refreshCharts;
const zoom=document.createElement("dialog");
zoom.id="zoom";
zoom.innerHTML='<button aria-label="Close enlarged chart">Close ×</button><div><img alt=""></div>';
document.body.append(zoom);
zoom.querySelector("button").onclick=()=>zoom.close();
zoom.onclose=()=>zoom.querySelector("img").removeAttribute("src");
for(const img of document.querySelectorAll("#charts img")){
 img.tabIndex=0;img.setAttribute("role","button");img.setAttribute("aria-label","Enlarge "+img.alt);
 img.onclick=()=>{
  const full=zoom.querySelector("img");full.src=img.src;full.alt=img.alt;zoom.showModal();
 };
 img.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();img.click()}};
}
document.addEventListener("keydown",e=>{
 if(document.querySelector("dialog[open]")||e.repeat)return;
 if(e.key==="Escape"&&!$("cancel").hidden)$("cancel").click();
 if(e.code==="Space"&&current&&e.target===document.body){
  e.preventDefault();$("play").click();
 }
});
