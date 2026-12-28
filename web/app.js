"use strict";
const $ = id => document.getElementById(id);
const paths = {
 brand:"M2 10v4 M6 6v12 M10 2v20 M14 8v8 M18 5v14 M22 10v4",
 wave:"M2 10v4 M7 6v12 M12 2v20 M17 7v10 M22 10v4",
 bolt:"M14 2 4 14h7l-1 8 10-13h-7z",menu:"M3 5h18 M3 12h18 M3 19h18",
 text:"M4 7V4h16v3 M12 4v16 M8 20h8",down:"M6 9l6 6 6-6",
 mic:"M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0z M5 11a7 7 0 0 0 14 0 M12 18v4 M9 22h6",
 upload:"M5 16v5h14v-5 M12 16V3 M6 9l6-6 6 6",download:"M5 16v5h14v-5 M12 3v13 M6 10l6 6 6-6",
 play:"M6 4v16l14-8z",pause:"M8 4v16 M16 4v16",
 spark:"M10 3Q10 12 2 13Q10 14 10 22Q11 14 19 13Q11 12 10 3 M19 2v6 M16 5h6",
 sliders:"M3 7h4m6 0h8 M10 4a3 3 0 1 0 .01 6A3 3 0 0 0 10 4 M3 17h8m6 0h4 M14 14a3 3 0 1 0 .01 6A3 3 0 0 0 14 14",
 moon:"M21 14A9.5 9.5 0 0 1 10 3 9.5 9.5 0 1 0 21 14",
 sun:"M12 7a5 5 0 1 0 .01 10A5 5 0 0 0 12 7 M12 1v2m0 18v2 M1 12h2m18 0h2 M4 4l2 2m12 12 2 2 M4 20l2-2M18 6l2-2"
};
const icon = key => '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[key]+'"/></svg>';
document.querySelectorAll('[data-i]').forEach(i=>i.innerHTML=icon(i.dataset.i));
const player=new Audio(), preview=new Audio();
let catalog, voice, cloning=false, reference="", current, records=[], ab=false, pending, recording, converting=false;
const note=(msg="",error=false)=>{ $("notice").textContent=msg;$("notice").className=error?"error":"" };
const fail=e=>note(e.message||String(e),true);
function canvas(id){
 const el=$(id), w=el.clientWidth,h=el.clientHeight,d=devicePixelRatio;
 el.width=w*d;el.height=h*d;
 const ctx=el.getContext("2d");ctx.scale(d,d);
 return {ctx,w,h};
}
function art(){
 const {ctx,w,h}=canvas("art");
 const g=ctx.createLinearGradient(0,0,w,0);
 ["#8064ff00","#957bff","#5b4df8","#ab66ff","#fb7e99","#ffac7100"].forEach((c,i)=>g.addColorStop(i/5,c));
 ctx.strokeStyle=g;ctx.lineWidth=1;ctx.globalAlpha=.54;
 for(let i=0;i<56;i++){
  ctx.beginPath();
  const t=i/55;
  for(let x=0;x<w;x++){
   const u=x/w;
   ctx.lineTo(x,h*(.51+Math.sin(Math.PI*u)**2*(.29*Math.sin(13*u+t*3)+.12*Math.sin(23*u-4*t)+.1*(t-.5))));
  }
  ctx.stroke();
 }
}
function theme(dark){
 document.body.classList.toggle("dark",dark);
 $("theme").innerHTML=icon(dark?"sun":"moon");draw();
}
$("theme").onclick=()=>theme(!document.body.classList.contains("dark"));
$("menu").onclick=()=>$("options").showModal();
document.querySelectorAll(".close").forEach(b=>b.onclick=()=>b.closest("dialog").close());
$("reset").onclick=()=>location.reload();
$("settings").onclick=()=>{
 $("advanced").hidden=!$("advanced").hidden;
 $("settings").setAttribute("aria-expanded",!$("advanced").hidden);
};
["speed","pitch","volume"].forEach((k,i)=>{
 $(k).oninput=()=>$(k).previousElementSibling.value=$(k).value+["×"," st"," dB"][i];$(k).oninput();
});
$("script").oninput=()=>$("count").textContent=$("script").value.length+" / 2,000";
const examples=["By sunrise, the last train had crossed the valley. All that remained was a faint whistle and the scent of rain.","The best way to hear a new voice is to give it a story. What will yours sound like?","Welcome back. Today we’re exploring how sound shapes the way we remember a place."];
let example=0;
$("example").onclick=()=>{
 if($("script").value&&!examples.includes($("script").value)&&!confirm("Replace your script with a sample?"))return;
 $("script").value=examples[example++%examples.length];$("script").oninput();
};
function mode(value){
 if(recording||converting||pending)return;
 cloning=value;
 $("tts").setAttribute("aria-pressed",!value);$("clone").setAttribute("aria-pressed",value);
 $("source").hidden=$("extra").hidden=!value;$("voices").hidden=value;preview.pause();note();
}
$("tts").onclick=()=>mode(false);$("clone").onclick=()=>mode(true);
function choose(v){
 voice=v;$("voice").textContent=v.name.replace(/^English \((.*?)\) - /,"$1 · ")+(v.cached?"":" ↓");
 $("pick").querySelector(".orb").style.filter="hue-rotate("+catalog.indexOf(v)*42+"deg)";
 $("speaker").hidden=true;$("speaker").replaceChildren();preview.pause();
}
function choices(){
 $("choices").replaceChildren();
 catalog.forEach((v,i)=>{
  if(!v.name.toLowerCase().includes($("search").value.toLowerCase()))return;
  const b=document.createElement("button");
  b.innerHTML='<span class="orb"></span><span><span></span><small></small></span>';
  b.firstChild.style.filter="hue-rotate("+i*42+"deg)";
  b.lastChild.firstChild.textContent=v.name;
  b.querySelector("small").textContent=(v.cached?"Installed":"Download required")+(v.validated?" · Tested":" · Experimental")+(v.multi_speaker_expected?" · Multi-speaker":"");
  b.onclick=()=>{choose(v);$("library").close();note(v.multi_speaker_expected?"Prewarm to load available speakers.":"")};
  $("choices").append(b);
 });
 if(!$("choices").children.length)$("choices").textContent="No voices found.";
}
$("search").oninput=choices;
$("pick").onclick=()=>{$("search").value="";choices();$("library").showModal();$("search").focus()};
async function post(url,body){
 const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json","X-Dhwaj":"studio"},body:JSON.stringify(body)});
 const data=await r.json();
 if(!r.ok)throw Error(typeof data.detail==="string"?data.detail:"Check the input and try again.");
 return data;
}
function lock(value){
 for(const id of ["form","tts","clone","warm","cache"])$(id).disabled=value;
}
async function run(action){
 if(pending||recording||converting||!voice)return;
 const gen=action==="generate", test=action==="preview",clear=action==="clear";
 const text=test?"Hello, this is a preview of my voice.":$("script").value.trim();
 if(gen&&!text)return note("Write a script or try a sample first.",true);
 if(gen&&cloning&&(!reference||!$("consent").checked))return note("Add a voice sample and confirm permission first.",true);
 const download=!clear&&!cloning&&!voice.cached;
 if(download&&!confirm("Download "+voice.name+"? This needs internet and may use significant disk space."))return;
 const key=crypto.randomUUID();
 if(action==="warm")startWarm(download);
 pending=key;lock(true);preview.pause();player.pause();$("sample").pause();
 $("cancel").hidden=!gen;note(download?"Downloading model…":gen?"Generating speech…":test?"Preparing preview…":clear?"Clearing…":"Prewarming model…");
 try{
  const data=await post("/run/"+(test?"generate":action)+"/"+key,{
   text,voice:voice.name,clone:cloning,download,speaker:$("speaker").value||null,
   reference:cloning&&gen?reference:"",consent:$("consent").checked,
   speed:+$("speed").value,pitch:+$("pitch").value,volume_db:+$("volume").value,
   normalize_peak:$("peak").checked,cleanup_reference:$("clean").checked,chunk_long_text:$("chunk").checked,vocoder_backend:$("preset").value
  });
  if(download){voice.cached=true;$("voice").textContent=$("voice").textContent.replace(" ↓","")}
  if(clear)return note("Embedding cache cleared.");
  if(data.speakers?.length){
   $("speaker").replaceChildren(...data.speakers.map(s=>new Option(s,s)));$("speaker").hidden=false;
  }
  if(action==="warm"){endWarm(true);return note()}
  note();
  if(test){preview.src=src(data.wav);await preview.play();return}
  records.unshift({...data,text,ref:cloning?reference:"",time:Date.now()});
  records.length=Math.min(records.length,12);show(records[0]);historyList();
  $("result").scrollIntoView({block:"nearest"});
 }catch(e){if(action==="warm")endWarm(false,e.message);fail(e)}finally{pending=null;lock(false);$("cancel").hidden=true}
}
for(const a of ["warm","generate","preview","cache"])$(a).onclick=()=>{
 if(a==="cache")$("options").close();
 if(a==="preview"&&!preview.paused)return preview.pause();
 run(a==="cache"?"clear":a);
};
preview.addEventListener("play",()=>{player.pause();$("sample").pause()});preview.onplay=()=>$("preview").innerHTML=icon("pause")+"Pause";
preview.onpause=()=>$("preview").innerHTML=icon("play")+"Preview";
$("cancel").onclick=async()=>{
 try{const r=await post("/cancel/"+pending,{});if(r.active)note("Stopping after the current stage…")}catch(e){fail(e)}
};
document.addEventListener("keydown",e=>{if((e.ctrlKey||e.metaKey)&&e.key==="Enter"&&!document.querySelector("dialog[open]"))$("generate").click()});
