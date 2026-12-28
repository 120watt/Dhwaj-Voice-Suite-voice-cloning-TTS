const src=wav=>"data:audio/wav;base64,"+wav;
const time=s=>Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0");
function pcm(buffer){
 const rate=buffer.sampleRate,n=buffer.length;
 if(n<rate||n>60*rate)throw Error("Choose 1–60 seconds of speech.");
 const view=new DataView(new ArrayBuffer(44+n*2));
 function tag(i,s){Array.from(s,(c,j)=>view.setUint8(i+j,c.charCodeAt(0)))}
 const word=(i,v)=>view.setUint16(i,v,true),long=(i,v)=>view.setUint32(i,v,true);
 tag(0,"RIFF");long(4,36+n*2);tag(8,"WAVEfmt ");long(16,16);
 word(20,1);word(22,1);long(24,rate);long(28,2*rate);word(32,2);word(34,16);
 tag(36,"data");long(40,n*2);
 const channels=Array.from({length:buffer.numberOfChannels},(_,i)=>buffer.getChannelData(i));
 for(let i=0;i<n;i++){
  let v=0;for(const c of channels)v+=c[i];
  view.setInt16(44+i*2,Math.round(32767*Math.max(-1,Math.min(1,v/channels.length))),true);
 }
 const bytes=new Uint8Array(view.buffer);let s="";
 for(let i=0;i<bytes.length;i+=16384)s+=String.fromCharCode(...bytes.subarray(i,i+16384));
 return btoa(s);
}
function discard(){
 reference="";$("ref").hidden=true;$("sample").pause();$("sample").removeAttribute("src");$("sample").load();$("consent").checked=false;
}
async function prepare(blob,mic=false){
 converting=true;lock(true);discard();note("Checking audio…");
 try{
  if(blob.size>32*1024*1024)throw Error("WAV files must be under 32 MB.");
  const bytes=await blob.arrayBuffer();
  if(!mic&&(String.fromCharCode(...new Uint8Array(bytes.slice(0,4)))!=="RIFF"||
    String.fromCharCode(...new Uint8Array(bytes.slice(8,12)))!=="WAVE"))throw Error("Upload a WAV file.");
  const ctx=new OfflineAudioContext(1,1,24000);
  const wav=pcm(await ctx.decodeAudioData(bytes));
  const info=await post("/run/check/"+crypto.randomUUID(),{reference:wav});
  reference=wav;$("sample").src=src(wav);$("ref").hidden=false;
  $("quality").textContent=info.duration_s.toFixed(1)+" s · 24 kHz mono WAV · "+info.rms_dbfs+" dBFS · "+info.clipping_pct+"% clipped. "+info.warnings.join(" ");
  note();
 }catch(e){fail(e.name==="EncodingError"?Error("Could not decode audio. Try a PCM WAV file."):e)}
 finally{converting=false;lock(false)}
}
$("upload").onclick=()=>$("file").click();
$("file").onchange=e=>{const f=e.target.files[0];if(f)prepare(f);e.target.value=""};
function idle(){
 $("record").className="";$("record").innerHTML=icon("mic")+"Record";
 $("upload").disabled=$("generate").disabled=$("warm").disabled=false;
}
idle();
const stopTracks=stream=>stream?.getTracks().forEach(t=>t.stop());
$("record").onclick=async()=>{
 if(recording){if(recording.state==="recording")recording.stop();return}
 let stream;
 converting=true;$("record").disabled=true;
 try{
  if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder)throw Error("Recording unavailable. Upload WAV instead.");
  player.pause();preview.pause();$("sample").pause();note("Waiting for microphone…");
  stream=await navigator.mediaDevices.getUserMedia({audio:true});
  const rec=new MediaRecorder(stream),parts=[];
  rec.ondataavailable=e=>{if(e.data.size)parts.push(e.data)};
  rec.start();recording=rec;discard();note();
  $("upload").disabled=$("generate").disabled=$("warm").disabled=true;
  $("record").className="live";
  const start=performance.now();
  function tick(){
   const elapsed=(performance.now()-start)/1000;
   $("record").textContent="Stop · "+time(elapsed);
   if(elapsed>=59.5&&rec.state==="recording")rec.stop();
  }
  tick();const timer=setInterval(tick,200);
  rec.onstop=()=>{
   clearInterval(timer);stopTracks(stream);recording=null;idle();
   prepare(new Blob(parts,{type:rec.mimeType}),true);
  };
  rec.onerror=()=>{clearInterval(timer);stopTracks(stream);recording=null;idle();note("Recording failed. Try uploading WAV.",true)};
 }catch(e){stopTracks(stream);idle();fail(e.name==="NotAllowedError"?Error("Microphone blocked. Allow access or upload WAV."):e)}
 finally{converting=false;$("record").disabled=false}
};
window.addEventListener("pagehide",()=>{stopTracks(recording?.stream);player.pause();preview.pause()});
let peaks=[];
function show(item,compare=false){
 current=item;queueMicrotask(refreshCharts);ab=compare;$("result").hidden=!item;player.pause();$("play").innerHTML=icon("play");player.removeAttribute("src");player.load();
 if(!item){peaks=[];$("save").removeAttribute("href");$("stats").textContent="";return}
 const wav=compare?item.ref:item.wav,m=item.meta;
 $("title").textContent=compare?"Reference audio":"Generated speech";
 $("compare").hidden=!item.ref;$("compare").textContent=compare?"Hear output":"Hear reference";
 $("save").href=src(item.wav);$("save").download="Dhwaj-"+item.time+".wav";$("save").hidden=compare;
 $("stats").textContent=[m.model+(m.speaker?" · "+m.speaker:""),(m.vocoder_backend||"Coqui TTS")+" · "+item.rate+" Hz · "+m.chunks+" chunk(s)",
  m.audio_s.toFixed(2)+" s audio · "+m.latency_s.toFixed(2)+" s generation · "+m.rtf.toFixed(2)+" RTF",
  "Model cache: "+(m.model_cache_hit?"hit":"loaded")+(item.ref?" · Embedding cache: "+(m.embedding_cache_hit?"hit":"computed"):""),
  ...Object.entries(m.stages_s).map(([k,v])=>k.replaceAll("_"," ")+" — "+v.toFixed(2)+" s"),
  ...(m.warnings||[])].join("\n");
 const raw=atob(wav), samples=new Int16Array(new Uint8Array(raw.length-44).buffer);
 const bytes=new Uint8Array(samples.buffer);
 for(let i=0;i<bytes.length;i++)bytes[i]=raw.charCodeAt(44+i);
 peaks=new Array(240).fill(0);
 for(let i=0;i<samples.length;i++){
  const j=Math.floor(i*240/samples.length);peaks[j]=Math.max(peaks[j],Math.abs(samples[i]));
 }
 player.src=src(wav);draw();
}
function draw(){
 if(!current)return;
 const {ctx,w,h}=canvas("wave"),fraction=player.currentTime/(player.duration||1),max=Math.max(1,...peaks);
 const style=getComputedStyle(document.body);
 const colors=["--muted","--accent"].map(k=>style.getPropertyValue(k));
 const n=Math.min(240,Math.floor(w/3));
 for(let i=0;i<n;i++){
  const height=3+(h-4)*peaks[Math.floor(i*240/n)]/max;
  ctx.fillStyle=colors[+(i/n<fraction)];ctx.fillRect(i*w/n,(h-height)/2,w/n-1,height);
 }
 $("clock").textContent=time(player.currentTime)+" / "+time(player.duration||0);
 $("seek").value=1000*fraction;
}
function historyList(){
 queueMicrotask(refreshCharts);
 $("history").hidden=!records.length;$("historyTitle").textContent="Session history ("+records.length+")";
 $("list").replaceChildren();
 records.forEach(item=>{
  const row=document.createElement("div");row.className="row";
  const b=document.createElement("button"),del=document.createElement("button");
  b.textContent=item.text;b.onclick=()=>show(item);del.textContent="Delete";
  del.onclick=()=>{records=records.filter(r=>r!==item);if(current===item)show(records[0]);historyList()};
  row.append(b,del);$("list").append(row);
 });
}
$("clear").onclick=()=>{records=[];show();historyList()};
$("compare").onclick=()=>show(current,!ab);
$("play").innerHTML=icon("play");
$("play").onclick=()=>player.paused?player.play().catch(fail):player.pause();
player.onplay=()=>{$("play").innerHTML=icon("pause");preview.pause();$("sample").pause()};
player.onpause=()=>$("play").innerHTML=icon("play");
player.ontimeupdate=player.onloadedmetadata=draw;
$("seek").oninput=()=>{if(player.duration)player.currentTime=player.duration*$("seek").value/1000};
$("wave").onclick=e=>{if(player.duration)player.currentTime=e.offsetX/$("wave").clientWidth*player.duration};
window.onresize=()=>{art();draw()};
window.onpageshow=e=>{if(e.persisted)location.reload()};
theme(matchMedia("(prefers-color-scheme: dark)").matches);art();
$("script").value="";$("script").oninput();discard();lock(true);
fetch("/catalog").then(r=>r.json()).then(data=>{
 catalog=data.voices.sort((a,b)=>Number(b.cached)-Number(a.cached));
 choose(catalog.find(v=>v.name===data.default));$("preset").options[1].disabled=!data.turbo;
 mode(data.clone);lock(false);
}).catch(fail);
$("remove").onclick=()=>{discard();note()};
$("sample").onplay=()=>{preview.pause();player.pause()};
