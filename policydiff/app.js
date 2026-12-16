const $=id=>document.getElementById(id), colors=['#7599ff','#45ddbe']
const icons={
 split:'M3 4h18v16H3z M12 4v16',bars:'M4 20V10m7 10V4m7 16v-6',upload:'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',down:'M12 3v13m-5-5 5 5 5-5M4 15v5h16v-5',box:'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5m-9 5v10',layers:'M2 8l10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',path:'M3 18C3 4 18 21 18 6M16 5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M1 19h4',back:'M6 5v14M18 5 8 12l10 7z',next:'M18 5v14M6 5l10 7-10 7z',play:'M6 3v18l14-9z',pause:'M6 4h4v16H6zM14 4h4v16h-4z',jump:'M3 6h4l5 12 5-12h4M12 3v7',flag:'M5 22V3h14l-3 5 3 5H5',info:'M12 3a9 9 0 1 0 .01 0M12 11v6m0-10v.4',expand:'M4 9V4h5m6 0h5v5m0 6v5h-5M9 20H4v-5'}
const icon=i=>'<svg viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="'+(['play','pause'].includes(i)?'currentColor':'none')+'"><path d="'+icons[i]+'"/></svg>'
document.querySelectorAll('[data-i]').forEach(e=>e.insertAdjacentHTML('afterbegin',icon(e.dataset.i)))
// MODEL_VIEW
let generic=false,signals,states,commands
const hopper={1:['Torso height','m'],0:['Position X','m'],6:['Forward speed','m/s'],2:['Torso angle','rad'],3:['Hip angle','rad'],4:['Knee angle','rad'],5:['Ankle angle','rad'],12:['Hip action',''],13:['Knee action',''],14:['Ankle action',''],34:['Reward','']}
for(const [i,label] of ['X','Z','Pitch','Hip','Knee','Ankle'].entries())
 hopper[36+i]=[label+' velocity (observation)',i<2?'m/s':'rad/s']
const assetUrls=typeof sources!=='undefined'&&sources?sources:{}
let demoData=demo,armData=armDemo,initialData=initial,switching=false
const hasHopper=()=>!!(demoData||assetUrls.demo),hasArm=()=>!!(armData||assetUrls.arm)
const isDemo=()=>!!(demoData&&episodes===demoData),isArm=()=>!!(armData&&episodes===armData)
async function decodeJson(buf){
 const bytes=new Uint8Array(buf)
 if(bytes.length>=2&&bytes[0]===0x1f&&bytes[1]===0x8b){
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
  return JSON.parse(await new Response(stream).text())
 }
 return JSON.parse(new TextDecoder().decode(bytes))
}
async function fetchJson(url){
 const res=await fetch(url)
 if(!res.ok)throw Error('HTTP '+res.status+' loading '+url)
 return decodeJson(await res.arrayBuffer())
}
async function loadSource(kind){
 if(kind==='demo'){if(!demoData&&assetUrls.demo)demoData=await fetchJson(assetUrls.demo);return demoData}
 if(kind==='arm'){if(!armData&&assetUrls.arm)armData=await fetchJson(assetUrls.arm);return armData}
 return null
}
function showPeaks(index){
 for(const el of document.querySelectorAll('#diffReport section'))el.hidden=el.id!=='peak-'+index
}
function inspectPeak(i,modeName,column,step){
 if(episodes!==initialData){episodes=initialData;populate(i)}else if(ep!==initialData[i])init(i)
 if($('workspace').hidden)page(false)
 $('signal').value=!generic&&column>=6&&column<=11?column+30:column
 setMode(modeName);jump(step)
 $('diffReport').open=false
 $('workspace').scrollIntoView()
}
function configure(){
 generic=!!ep.signals
 document.querySelector('h1').textContent=generic?ep.task:'Hopper'
 $('overlay').disabled=generic&&!ep.model;$('trail').disabled=generic&&!ep.model
 $('changeRobot').textContent=isArm()?'Hopper demo':'UR5e demo'
 $('changeRobot').hidden=isArm()?!hasHopper():!hasArm()
 $('trail').title=ep.model?'Toggle last body paths':'Toggle torso paths'
 document.title='PolicyDiff · '+document.querySelector('h1').textContent
 if(generic){overlay=false;mode='state'}
 focus=-1
 states=generic?ep.signals[0].map((_,i)=>i+1):[1,6,3,4,5]
 commands=generic?ep.signals[1].map((_,i)=>1+states.length+i):[12,13,14]
 signals=generic?['Reward',...ep.signals.flat()].map(s=>[s,'']):hopper
 $('signal').replaceChildren()
 for(const j of generic?[...states,...commands,0]:[1,0,6,2,3,4,5,12,13,14,34,36,37,38,39,40,41]) $('signal').add(new Option(signals[j][0],j))
}
let episodes=initialData||demoData,ep,runs,names,last,common,idx,peak,peakDelta,playing=false,overlay=false,trails=true,mode='state',full=false,focus=-1,origin,start
const workspaceParts=[...$('workspace').children]
const emptyEl=document.createElement('div')
emptyEl.id='emptyState';emptyEl.className='panel';emptyEl.hidden=true
emptyEl.style.cssText='padding:36px 24px;margin:28px 0;text-align:center'
emptyEl.innerHTML='<h2 id="emptyTitle" style="margin-bottom:8px">No recording loaded</h2><p id="emptyDesc" class="sub" style="margin:0 0 18px">Import a paired PolicyDiff JSON recording to compare policies.</p><button id="emptyImport" style="margin:auto">Import JSON</button>'
$('workspace').append(emptyEl)
$('emptyImport').onclick=()=>$('importBtn').click()
function setEmpty(empty,loadingText){
 for(const el of workspaceParts){
  if(empty)el.hidden=true
  else if(el.id!=='modelBar'&&el.id!=='heatPanel')el.hidden=false
 }
 emptyEl.hidden=!empty
 $('exportBtn').disabled=empty
 $('evals').disabled=empty
 if(empty){
  stop();ep=null;runs=null
  $('env').hidden=true;$('changeRobot').hidden=true
  $('emptyTitle').textContent=loadingText||'No recording loaded'
  $('emptyDesc').hidden=!!loadingText
  $('emptyImport').hidden=!!loadingText
  document.title='PolicyDiff'
 }
}
const frame=(k,i=idx)=>runs[k].frames[i], sec=i=>(ep.dt*i).toFixed(3), num=x=>x==null?'—':x.toFixed(3)
const sig=()=>+$('signal').value
const values=(i,j)=>{
 const a=frame(0,i),b=frame(1,i)
 if(!generic&&j>=36&&j<=41)return [a,b].map(f=>f?Math.min(10,Math.max(-10,f[j-30])):undefined)
 return [a?.[j], mode==='replay'?a?.[j+3]:b?.[j]]
}
function init(index){
 stop(); ep=episodes[index];runs=ep.runs;configure();names=runs.map(r=>r.name)
 common=Math.min(...runs.map(r=>r.frames.length))-1
 last=Math.max(...runs.map(r=>r.frames.length))-1
 idx=isDemo()?Math.min(270,common):isArm()?58:0
 modelView.prepare()
 if($('peakEpisode')&&episodes===initialData){$('peakEpisode').value=index;showPeaks(index)}
 $('seek').max=last;$('seed').value=index
 $('la').textContent=names[0];$('lb').textContent=names[1]
 $('type').textContent=[...new Set(runs.map(r=>r.source))].join(' / ')
 $('env').hidden=!isDemo()&&!isArm()
 $('source').textContent=(isDemo()?'Stable-Baselines3  ·  Hopper-v4':isArm()?'MuJoCo · Target tracking · 180 ms command delay':'Imported traces')+'  ·  '+(1/ep.dt).toFixed(1)+' Hz  ·  '+runs.map(r=>r.frames.length).join(' / ')+' steps'
 $('replay').disabled=generic||runs[0].frames.some(f=>f.slice(15,18).includes(null))
 if($('replay').disabled&&mode==='replay') mode='state'
 layout();setMode(mode)
}
function populate(index=0){
 if(!episodes||!episodes.length){setEmpty(true);return}
 setEmpty(false)
 $('regress').checked=false
 $('seed').replaceChildren(...episodes.map((e,i)=>new Option('Episode '+String(i+1).padStart(2,'0')+'   ·   Seed '+e.seed,i)))
 init(index)
}
function layout(){
 modelView.release()
 $('views').classList.toggle('stack',overlay||focus>=0)
 $('views').classList.toggle('wide',focus>=0)
 $('split').classList.toggle('on',!overlay);$('overlay').classList.toggle('on',overlay)
 $('trail').style.color=trails?colors[0]:''
 $('views').replaceChildren()
 for(const k of focus>=0?[focus]:overlay?[0]:[0,1]){
  const panel=document.createElement('div')
  panel.className='panel '+(k?'b':'a')
  panel.innerHTML='<div class="row cap"><span class="letter">'+(k?'B':'A')+'</span><h2></h2><small></small><span class="push status"></span><button class="bare" title="Toggle large view">'+icon('expand')+'</button></div><div class="scene"><canvas></canvas><div class="hud"></div></div>'
  panel.querySelector('h2').textContent=overlay?names.join(' + '):names[k]
  panel.querySelector('small').textContent=overlay?'World coordinates':isDemo()?'Hopper-v3':runs[k].source
  panel.querySelector('button').onclick=()=>{focus=focus>=0?-1:k;layout();draw()}
  panel.querySelector('canvas').id='c'+k;$('views').append(panel)
 }
}
function canvas(el){
 const {width:w,height:h}=el.getBoundingClientRect(),d=Math.min(devicePixelRatio,2)
 const c=el.getContext('2d')
 if(el.width!==Math.round(w*d)||el.height!==Math.round(h*d)){el.width=Math.round(w*d);el.height=Math.round(h*d)}
 c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h)
 return [c,w,h]
}
function line(c,x,y,X,Y,col,size=1){
 c.beginPath();c.moveTo(x,y);c.lineTo(X,Y);c.strokeStyle=col;c.lineWidth=size;c.stroke()
}
function disc(c,x,y,r,fill){
 c.fillStyle=fill;c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill()
}
function escaped(s){const e=document.createElement('span');e.textContent=s;return e.innerHTML}
let yaw=.36,pitch=.2
function validRig(r){
 const s=r.skeleton
 return !s||Array.isArray(s.parents)&&s.parents.every((p,i)=>Number.isInteger(p)&&p>=-1&&p<i)&&Array.isArray(s.poses)&&s.poses.length===r.frames.length&&s.poses.every(a=>Array.isArray(a)&&a.length===s.parents.length&&a.every(v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite)))
}
function rig(k,el){
 const [c,w,h]=canvas(el),{poses,parents}=runs[k].skeleton
 const points=poses[Math.min(idx,poses.length-1)]
 el.style.touchAction='none';el.style.cursor='grab'
 el.onpointerdown=e=>el.setPointerCapture(e.pointerId)
 el.onpointermove=e=>{
  if(el.hasPointerCapture(e.pointerId)){
   yaw+=e.movementX*.01;pitch=Math.min(1.54,Math.max(-1.54,pitch+e.movementY*.01))
   draw()
  }
 }
 const span=Math.max(.1,...points.map(v=>Math.hypot(...v.map((x,i)=>x-points[0][i]))))
 const scale=Math.min(w,h)*.43/span
 const projected=points.map(v=>{
  const [x,y,z]=v.map((x,i)=>x-points[0][i])
  const d=x*Math.sin(yaw)+y*Math.cos(yaw)
  return [w/2+scale*(x*Math.cos(yaw)-y*Math.sin(yaw)),h/2-scale*(z*Math.cos(pitch)+d*Math.sin(pitch)),d*Math.cos(pitch)-z*Math.sin(pitch)]
 })
 for(let i of projected.map((_,i)=>i).sort((a,b)=>projected[b][2]-projected[a][2])){
  const [x,y]=projected[i],p=projected[parents[i]]
  if(p)line(c,x,y,p[0],p[1],colors[k],5)
  disc(c,x,y,6,'#edefff');disc(c,x,y,3,colors[k])
 }
 el.nextElementSibling.textContent=frame(k)?'Drag to orbit · body origins':'Ended · last pose'
}
function camera(k,el){
 const [c,w,h]=canvas(el),row=frame(k),j=sig(),color=colors[k]
 el.parentElement.previousElementSibling.querySelector('.status').textContent=row?runs[k].outcome:'Ended'
 el.nextElementSibling.textContent=''
 c.fillStyle='#11161f';c.fillRect(0,0,w,h)
 c.textAlign='center';c.fillStyle=color;c.font='18px monospace'
 if(!row){c.fillText('Recording ended',w/2,h/2);return}
 if(row.at(-1)){
  const img=new Image(),at=idx,run=runs[k]
  img.onload=()=>{
   if(at!==idx||run!==runs[k])return
   const s=Math.min(w/img.width,h/img.height)
   c.drawImage(img,(w-img.width*s)/2,(h-img.height*s)/2,img.width*s,img.height*s)
  }
  img.src='data:image/jpeg;base64,'+row.at(-1)
  return
 }
 c.fillText(signals[j][0]+'   '+num(row[j]),w/2,36)
 let lo=Infinity,hi=-Infinity
 for(const r of runs)for(const f of r.frames){lo=Math.min(lo,f[j]);hi=Math.max(hi,f[j])}
 const x=i=>20+(w-40)*i/last,y=v=>h-30-(h-100)*(v-lo)/(hi-lo||1)
 c.beginPath();c.strokeStyle=color;c.lineWidth=2
 runs[k].frames.forEach((f,i)=>c.lineTo(x(i),y(f[j])));c.stroke()
 line(c,x(idx),55,x(idx),h-15,'#ddd');disc(c,x(idx),y(row[j]),5,color)
}
function scene(k){
 const el=$('c'+k);if(!el)return
 if(modelView.paint(k,el))return
 if(generic)return runs[k].skeleton?rig(k,el):camera(k,el)
 const [c,w,h]=canvas(el),keys=overlay?[0,1]:[k],at=t=>frame(t,Math.min(idx,runs[t].frames.length-1))
 const center=keys.reduce((s,t)=>s+at(t)[0],0)/keys.length
 const scale=Math.min(h*.427,w/(2.2+Math.abs(at(k)[0]-center)*2))
 const X=x=>w*.52+(x-center)*scale,Y=y=>h*.855-y*scale
 const g=c.createLinearGradient(0,0,0,h)
 ;['#131820','#1a212e','#222b39','#171e29'].forEach((v,i)=>g.addColorStop([0,.38,.68,1][i],v))
 c.fillStyle=g;c.fillRect(0,0,w,h)
 const horizon=h*.37
 for(let i=-18;i<=18;i++){
  const p=(i-(center*2%1))*scale*.5
  line(c,w*.5+p*.04,horizon,w*.5+p*1.3,h,'#99bbdd24')
 }
 for(let i=0;i<32;i++){
  const y=horizon+(h-horizon)*Math.pow(.885,i)
  line(c,0,y,w,y,'#99bbdd24')
 }
 const fog=c.createLinearGradient(0,horizon,0,h*.8)
 fog.addColorStop(0,'#1a212e');fog.addColorStop(1,'#1a212e00');c.fillStyle=fog;c.fillRect(0,horizon,w,h*.45)
 for(const t of keys){
  const f=at(t),color=colors[t],end=Math.min(idx,runs[t].frames.length-1)
  c.save();if(!frame(t))c.globalAlpha=.43
  if(trails){
   const fade=c.createLinearGradient(0,0,X(f[0]),0)
   fade.addColorStop(0,color+'00');fade.addColorStop(.55,color+'ac');fade.addColorStop(1,color)
   c.strokeStyle=fade;c.lineWidth=2;c.beginPath()
   for(let i=Math.max(0,end-350);i<=end;i++){
    const row=frame(t,i);c.lineTo(X(row[0]),Y(row[1]))
   }
   c.shadowColor=color;c.shadowBlur=7;c.stroke();c.shadowBlur=0
   for(let i=end-end%12;i>=Math.max(0,end-350);i-=12)disc(c,X(frame(t,i)[0]),Y(frame(t,i)[1]),2.6,fade)
  }
  c.save();c.translate(X(f[30]),Y(0));c.scale(1,.13)
  const shadow=c.createRadialGradient(0,0,0,0,0,scale*.58);shadow.addColorStop(0,'#03060ccb');shadow.addColorStop(1,'#03060c00');disc(c,0,0,scale*.58,shadow);c.restore()
  c.save();c.translate(X(f[0]),Y(0));c.scale(scale,-scale);c.translate(-f[0],0)
  for(let j=3;j>=0;j--){
   const p=18+j*4,[x,y,u,v]=f.slice(p,p+4),len=Math.hypot(u-x,v-y),r=[.085,.069,.054,.061][j]
   c.save();c.translate(x,y);c.rotate(Math.atan2(v-y,u-x))
   function shell(a,b,r,stops){
    const g=c.createLinearGradient(0,-r,0,r);stops.forEach((s,i)=>g.addColorStop(i/(stops.length-1),s))
    c.fillStyle=g;c.beginPath();c.roundRect(a,-r,b-a,r*2,Math.min(r,(b-a)/2,.032));c.fill()
   }
   const alloy=['#303949','#838fa3','#dce1eb','#f6f8fc','#abb7c7','#536174','#2c3548']
   const tint=['#121e36',color,color,'#e5f7ff',color,color,'#24334b']
   shell(-r*.8,len+r*.8,r,['#080d17','#44505c','#212b38','#0b1019'])
   shell(.015,len-.01,r*1.07,j===0?tint:alloy)
   if(j===0){shell(.07,len-.09,r*1.09,alloy);shell(len-.06,len+.025,r*1.02,tint)}
   else{shell(len*.24,len*.32,r*1.1,tint);shell(len*.34,len*.37,r*1.1,['#151e2a','#293141'])}
   if(j===3)line(c,-.026,r*.87,len+.025,r*.87,'#0c111a',.028)
   c.restore()
  }
  for(let j of [18,22,26]){
   const x=f[j],y=f[j+1],r=(j===18?.093:.079)
   disc(c,x,y,r,'#0b101a');disc(c,x,y,r*.86,'#67758b');disc(c,x,y,r*.74,'#17202d')
   disc(c,x,y,r*.59,color);disc(c,x,y,r*.4,'#202a38');disc(c,x,y,r*.22,'#c8d6e8')
  }
  c.restore();c.restore()
 }
 c.font='10px monospace'
 for(const [x,y,col,label] of [[25,0,'#ef8488','X'],[0,-26,'#7ba7ff','Z'],[-11,10,'#52c3a3','Y']]){
  line(c,32,h-31,32+x,h-31+y,col,1.6);c.fillStyle=col;c.fillText(label,29+x*1.38,h-28+y*1.32)
 }
 const hud=el.nextElementSibling
 hud.innerHTML=overlay?'Δx '+(frame(0)&&frame(1)?Math.abs(frame(0)[0]-frame(1)[0]).toFixed(2)+' m':'—'):'<span>x</span> '+at(k)[0].toFixed(2)+' m <span>v</span> '+at(k)[6].toFixed(2)+' m/s'
 el.parentElement.previousElementSibling.querySelector('.status').textContent=overlay?'Synchronized':!frame(k)?'Ended · last pose':runs[k].outcome+' · '+sec(runs[k].frames.length)+' s'
}
function limit(){return full?last:mode==='replay'?runs[0].frames.length-1:common}
function analyze(){
 const j=sig(),end=mode==='replay'?runs[0].frames.length-1:common
 peakDelta=-1
 for(let i=0;i<=end;i++){
  const [a,b]=values(i,j),d=Math.abs(b-a)
  if(d>peakDelta){peakDelta=d;peak=i}
 }
 $('marker').style.left=100*peak/last+'%'
 $('finding').textContent='Peak |Δ| '+num(peakDelta)+' '+signals[j][1]+' at '+sec(peak)+' s'
 $('scope').textContent=full?'Show overlap':'Full episode'
 $('scope').hidden=common===last||mode==='replay'
}
function plot(){
 const [c,w,h]=canvas($('plot')),j=sig(),end=limit()
 const x=i=>50+(w-69)*i/end
 let lo=Infinity,hi=-Infinity
 for(let i=0;i<=end;i++)for(const v of values(i,j))if(v!=null){lo=Math.min(lo,v);hi=Math.max(hi,v)}
 let pad=(hi-lo)*.06||.1;lo-=pad;hi+=pad
 const y=v=>h-28-(h-43)*(v-lo)/(hi-lo)
 c.font='11px monospace';c.fillStyle='#939dae';c.textAlign='right'
 for(let i=0;i<=4;i++){
  const v=lo+(hi-lo)*i/4
  line(c,50,y(v),w-19,y(v),'#2b303a');c.fillText(v.toFixed(2),42,y(v)+4)
 }
 c.textAlign='center'
 const ticks=w>500?6:4
 for(let i=0;i<=ticks;i++){
  const p=end*i/ticks;line(c,x(p),15,x(p),h-28,'#252931');c.fillText((ep.dt*p).toFixed(2)+'s',x(p),h-8)
 }
 for(let t=0;t<2;t++){
  c.beginPath();c.lineWidth=2;c.strokeStyle=colors[t]
  for(let i=0;i<=end;i++){
   let v=values(i,j)[t];if(v!=null)c.lineTo(x(i),y(v))
  }
  c.stroke()
 }
 c.setLineDash([3,4]);line(c,x(peak),10,x(peak),h-28,'#ffbb63');c.setLineDash([]);disc(c,x(peak),9,3,'#ffbb63')
 if(idx<=end){
  line(c,x(idx),10,x(idx),h-28,'#cdd5e4')
  values(idx,j).forEach((v,t)=>{if(v!=null){disc(c,x(idx),y(v),5,'#fff');disc(c,x(idx),y(v),3.6,colors[t])}})
 }
}
function draw(){
 if($('workspace').hidden||!ep)return
 $('time').innerHTML=sec(idx)+' <span class="sub">/ '+sec(last)+' s</span>'
 $('frame').textContent='Step '+idx
 $('seek').value=idx;$('seek').style.setProperty('--p',100*idx/last+'%')
 modelView.updateHeat();scene(0);scene(1);plot()
 const rows=mode==='state'?states:commands
 $('tbl').innerHTML='<tr><th>Signal</th><th></th><th></th><th>Δ B − A</th></tr>'+rows.map(j=>{
  const [a,b]=values(idx,j)
  return '<tr><td>'+escaped(signals[j][0])+' <small>'+signals[j][1]+'</small></td><td>'+num(a)+'</td><td>'+num(b)+'</td><td>'+(a==null||b==null?'—':(b>a?'+':'')+num(b-a))+'</td></tr>'
 }).join('')
 names.forEach((n,i)=>$('tbl').rows[0].cells[i+1].textContent=n)
}
function setMode(m){
 mode=m;full=false
 for(const id of ['state','actions','replay'])$(id).classList.toggle('on',id===m)
 for(const opt of $('signal').options)opt.disabled=m==='replay'&&![12,13,14].includes(+opt.value)
 if(m!=='state'&&!commands.includes(sig()))$('signal').value=commands[0]
 if(m==='state'&&commands.includes(sig()))$('signal').value=states[0]
 $('note').textContent=generic?'Recorded signals at matching sample indices.':m==='replay'?'Both actors on A’s observations. The chart and table show predictions. The scenes keep their original motion.':m==='state'?'Measured at the start of each step. Angles in radians.':'Executed commands on each policy’s own trajectory, normalized to [−1, 1].'
 analyze();draw()
}
function stop(){playing=false;$('play').innerHTML=icon('play')}
function seek(i){idx=Math.max(0,Math.min(last,i));if(idx>limit()&&mode!=='replay'){full=true;analyze()}draw()}
function jump(i){stop();seek(i)}
function tick(t){
 if(!playing)return
 const i=origin+Math.floor((t-start)*parseFloat($('rate').value)/(ep.dt*1000))
 if(i!==idx)seek(i)
 if(i>=last)stop();else requestAnimationFrame(tick)
}
$('play').onclick=()=>{
 if(playing)return stop()
 if(idx===last)seek(0)
 playing=true;origin=idx;start=performance.now();$('play').innerHTML=icon('pause');requestAnimationFrame(tick)
}
$('rate').onchange=()=>{origin=idx;start=performance.now()}
$('seek').oninput=e=>jump(+e.target.value)
$('peak').onclick=()=>jump(peak)
$('back').onclick=()=>jump(idx-1);$('next').onclick=()=>jump(idx+1)
$('seed').onchange=e=>{if(episodes?.length)init(+e.target.value)}
$('signal').onchange=()=>{analyze();draw()}
$('scope').onclick=()=>{full=!full;analyze();jump(Math.min(idx,limit()))}
for(const m of ['state','actions','replay'])$(m).onclick=()=>setMode(m)
for(const id of ['split','overlay'])$(id).onclick=()=>{overlay=id==='overlay';focus=-1;layout();draw()}
$('trail').onclick=()=>{trails=!trails;layout();draw()}
function onPlot(e){jump(Math.round((e.offsetX-50)/($('plot').clientWidth-69)*limit()))}
$('plot').onpointerdown=e=>{$('plot').setPointerCapture(e.pointerId);onPlot(e)}
$('plot').onpointermove=e=>{if(e.buttons===1)onPlot(e)}
onkeydown=e=>{
 if(!ep||$('modal').open||$('workspace').hidden||['SELECT','INPUT'].includes(e.target.tagName))return
 const btn={ArrowLeft:'back',ArrowRight:'next',Space:'play'}[e.code]
 if(btn){e.preventDefault();$(btn).click()}
}
function page(list){
 if(list&&(!episodes||!episodes.length))return
 stop();$('workspace').hidden=list;$('results').hidden=!list
 $('compare').classList.toggle('on',!list);$('evals').classList.toggle('on',list)
 if(!list)return draw()
 const deltas=episodes.map(e=>e.runs[1].score-e.runs[0].score)
 $('summary').textContent=episodes.length+' paired episodes · '+deltas.filter(d=>d<0).length+' lower returns for B · Mean Δ '+num(deltas.reduce((a,b)=>a+b,0)/deltas.length)+' (B − A). Higher return is assumed better.'
 $('regress').parentElement.hidden=!deltas.some(d=>d<0)
 $('runs').innerHTML='<tr><th>Seed</th><th>Policy A</th><th>Return A</th><th>Outcome A</th><th>Policy B</th><th>Return B</th><th>Outcome B</th><th>Δ return</th><th></th></tr>'
 episodes.forEach(({seed,runs},i)=>{
  if($('regress').checked&&deltas[i]>=0&&deltas.some(d=>d<0))return
  const row=$('runs').insertRow()
  for(const v of [seed,...runs.flatMap(r=>[r.name,r.score.toFixed(2),r.outcome+' · '+r.frames.length])])row.insertCell().textContent=v
  const diff=row.insertCell();diff.textContent=num(deltas[i]);diff.style.color=colors[1];if(deltas[i]<0)diff.style.color='var(--gold)'
  const btn=document.createElement('button');btn.textContent='Compare →';btn.onclick=()=>{init(i);page(false)};row.insertCell().append(btn)
 })
}
$('evals').onclick=()=>page(true);$('compare').onclick=()=>page(false)
const MAX_WARN_BYTES=200*1024*1024
const PRIVACY_NOTE='Files are processed in your browser and never uploaded.'
function modal(title,html){stop();$('heading').textContent=title;$('body').innerHTML=html;if(!$('modal').open)$('modal').showModal()}
$('details').onclick=()=>modal('Episode data',!ep?'<p>No recording loaded. Use Import to open a PolicyDiff JSON file.</p>':isDemo()?'<p>Public <a href="https://huggingface.co/sb3/sac-Hopper-v3">SAC</a> and <a href="https://huggingface.co/sb3/td3-Hopper-v3">TD3</a> Hopper-v3 actors evaluated deterministically in Gymnasium Hopper-v4 with MuJoCo 3.3.7. Both runs start from the same seed. The 3D viewer uses the recorded capsule endpoints.</p><p>The gold marker is the largest absolute difference for the selected signal across comparable steps. Same input uses the SAC observation history. A prediction alone cannot establish a different outcome.</p>':isArm()?'<p>UR5e in MuJoCo. Both position controllers follow the same sinusoidal targets. The second receives targets 180 ms later. Each reward is negative joint tracking error relative to the current target. These are scripted controllers.</p><small>'+escaped(ep.model.attribution)+'</small>':'<p>Imported recordings. Results and coordinate conventions are supplied by the file.</p>')
$('exportBtn').onclick=()=>{
 if(!ep)return
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify($('workspace').hidden?episodes:[ep])],{type:'application/json'}));a.download='policy-traces.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
function bindImportActions(){
 const choose=$('choose'),reset=$('reset')
 if(choose)choose.onclick=()=>$('file').click()
 $('reset').hidden=!hasHopper()
 $('reset').onclick=()=>{
  if(demoData){episodes=demoData;$('modal').close();populate();page(false);return}
  if(!hasHopper()||switching)return
  switching=true;$('reset').disabled=true;$('reset').textContent='Loading…'
  loadSource('demo').then(d=>{if(!d)return;episodes=d;$('modal').close();populate();page(false)},err=>{$('body').insertAdjacentHTML('beforeend','<p class="warn">'+escaped(String(err))+'</p>');if($('reset'))$('reset').textContent='Restore demo'}).finally(()=>{switching=false;if($('reset'))$('reset').disabled=false})
 }
}
$('importBtn').onclick=()=>{
 modal('Import traces','<p>Open paired simulation or hardware recordings in PolicyDiff <code>.json</code> or <code>.json.gz</code> format, or drop a file anywhere on this page. Use <code>recorder.py</code> for other robots or export a Hopper episode for a template.</p><p class="sub" id="importPrivacy">'+PRIVACY_NOTE+'</p><div class="row"><button id="choose">Choose .json / .json.gz</button><button id="reset">Restore demo</button></div>')
 bindImportActions()
}
function showImportError(msg){
 modal('Could not load recording','<p class="warn" role="alert">'+escaped(msg)+'</p><p class="sub" id="importPrivacy">'+PRIVACY_NOTE+'</p><div class="row"><button id="choose">Choose .json / .json.gz</button><button id="reset">Restore demo</button></div>')
 bindImportActions()
}
function formatSize(bytes){return (bytes/(1024*1024)).toFixed(1)+' MB'}
function confirmLarge(bytes,label){
 return new Promise(resolve=>{
  let settled=false
  const finish=ok=>{if(settled)return;settled=true;$('modal').removeEventListener('close',onClose);if($('modal').open)$('modal').close();resolve(ok)}
  const onClose=()=>{if(!$('modal').open)finish(false)}
  modal('Large recording warning','<p class="warn" role="alert"><strong>'+escaped(label)+'</strong> is '+formatSize(bytes)+' (over 200 MB). Loading very large files may slow down or freeze this browser tab.</p><p class="sub">'+PRIVACY_NOTE+'</p><div class="row"><button id="confirmLoad">Load anyway</button><button id="cancelLoad">Cancel</button></div>')
  $('modal').addEventListener('close',onClose)
  $('confirmLoad').onclick=()=>finish(true)
  $('cancelLoad').onclick=()=>finish(false)
 })
}
function validateEpisodes(data){
 const valid=(r,e)=>validRig(r)&&['name','outcome','source'].every(k=>typeof r[k]==='string'&&r[k].length>0&&r[k].length<60)&&Number.isFinite(r.score)&&Array.isArray(r.frames)&&r.frames.length>=2&&r.frames.every(row=>Array.isArray(row)&&(e.signals?row.length===e.signals.flat().length+2&&row.slice(0,-1).every(Number.isFinite)&&(row.at(-1)===null||typeof row.at(-1)==='string'):row.length===35&&row.every((x,j)=>Number.isFinite(x)&&Math.abs(x)<1e7||j>=15&&j<=17&&x===null)))
 if(!Array.isArray(data)||!data.length||!data.every(e=>(e.format===undefined||e.format===1)&&validGeometry(e)&&Number.isInteger(e.seed)&&e.dt>=.00001&&e.dt<=60&&Number.isFinite(e.dt)&&Array.isArray(e.runs)&&e.runs.length===2&&(!e.signals||typeof e.task==='string'&&Array.isArray(e.signals)&&e.signals.length===2&&e.signals.every(a=>Array.isArray(a)&&a.length&&a.every(x=>typeof x==='string'&&x.length<100)))&&e.runs.every(r=>valid(r,e))))
  throw new Error('Invalid trace. Expected two aligned runs from recorder.py or the Hopper export format.')
 return data
}
async function decodeTrace(blob){
 const head=new Uint8Array(await blob.slice(0,2).arrayBuffer())
 if(head.length===2&&head[0]===0x1f&&head[1]===0x8b){
  if(typeof DecompressionStream!=='function')throw new Error('This browser cannot decompress .json.gz files. Decompress the file locally and import the .json file.')
  try{return await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).text()}
  catch{throw new Error('Could not decompress gzip file. Check that the .json.gz archive is valid.')}
 }
 return await blob.text()
}
async function loadTraceBlob(blob,seq){
 const text=await decodeTrace(blob)
 if(seq!==loadSeq)return
 let data
 try{data=JSON.parse(text)}catch{throw new Error('Invalid trace. Expected two aligned runs from recorder.py or the Hopper export format.')}
 episodes=validateEpisodes(data)
 if($('modal').open)$('modal').close()
 populate();page(false)
}
let loadSeq=0
async function importFile(file){
 if(!file)return
 const seq=++loadSeq
 if(file.size>MAX_WARN_BYTES){
  const ok=await confirmLarge(file.size,file.name||'recording')
  if(!ok||seq!==loadSeq)return
 }
 try{
  if(seq!==loadSeq)return
  await loadTraceBlob(file,seq)
 }catch(err){
  if(seq!==loadSeq)return
  showImportError(err?.message||'Invalid trace. Expected two aligned runs from recorder.py or the Hopper export format.')
 }
}
function parseRecordingUrl(raw){
 let parsed
 try{parsed=new URL(raw)}catch{throw new Error('Invalid recording URL. Only http:// and https:// URLs are supported.')}
 if(parsed.protocol!=='https:'&&parsed.protocol!=='http:')
  throw new Error('Unsupported URL scheme ('+parsed.protocol+'). Only http:// and https:// URLs are supported.')
 return parsed
}
async function importUrl(rawUrl,skipSizeCheck=false){
 const seq=++loadSeq
 let parsed
 try{parsed=parseRecordingUrl(rawUrl.trim())}catch(err){showImportError(err.message);return}
 modal('Loading recording','<p>Fetching recording from <code>'+escaped(parsed.href)+'</code>…</p><p class="sub">'+PRIVACY_NOTE+'</p>')
 const ctrl=new AbortController()
 const onAbort=()=>{if(!$('modal').open&&seq===loadSeq){loadSeq++;ctrl.abort()}}
 $('modal').addEventListener('close',onAbort)
 let res
 try{
  res=await fetch(parsed.href,{mode:'cors',credentials:'omit',redirect:'follow',signal:ctrl.signal})
 }catch{
  $('modal').removeEventListener('close',onAbort)
  if(seq!==loadSeq)return
  const cross=parsed.origin!==location.origin
  showImportError(cross
   ?'Could not fetch '+parsed.href+'. The request was blocked or failed (the host may be missing CORS Access-Control-Allow-Origin headers, or the URL may be unreachable). Use a CORS-enabled host such as Hugging Face resolve/ or GitHub raw URLs, or download the file and import it locally.'
   :'Could not fetch '+parsed.href+'. Check that the server is reachable, or download the file and import it locally.')
  return
 }
 if(seq!==loadSeq){$('modal').removeEventListener('close',onAbort);ctrl.abort();return}
 if(!res.ok){
  $('modal').removeEventListener('close',onAbort);ctrl.abort()
  showImportError('Could not fetch '+parsed.href+': HTTP '+res.status+(res.statusText?' '+res.statusText:'')+'.')
  return
 }
 const lenHeader=res.headers.get('content-length')
 const len=lenHeader!==null&&lenHeader.trim()!==''?Number(lenHeader):NaN
 if(!skipSizeCheck&&Number.isFinite(len)&&len>MAX_WARN_BYTES){
  $('modal').removeEventListener('close',onAbort);ctrl.abort()
  const ok=await confirmLarge(len,parsed.href)
  if(!ok||seq!==loadSeq)return
  return importUrl(rawUrl,true)
 }
 let blob
 try{blob=await res.blob()}
 catch{
  $('modal').removeEventListener('close',onAbort)
  if(seq!==loadSeq)return
  showImportError('Failed while reading recording from '+parsed.href+'.')
  return
 }
 $('modal').removeEventListener('close',onAbort)
 if(seq!==loadSeq)return
 if(!skipSizeCheck&&blob.size>MAX_WARN_BYTES){
  const ok=await confirmLarge(blob.size,parsed.href)
  if(!ok||seq!==loadSeq)return
 }
 try{await loadTraceBlob(blob,seq)}
 catch(err){
  if(seq!==loadSeq)return
  showImportError(err?.message||'Invalid trace. Expected two aligned runs from recorder.py or the Hopper export format.')
 }
}
$('file').onchange=e=>{const f=e.target.files[0];e.target.value='';if(f)importFile(f)}
let dragDepth=0,dropActive=false
function setDropOverlay(active){
 dropActive=active
 $('dropOverlay').hidden=!active
 $('dropStatus').textContent=active?'Drop a .json or .json.gz recording to load':''
}
const isFileDrag=e=>!e.dataTransfer||!e.dataTransfer.types.length||[...e.dataTransfer.types].includes('Files')
document.body.addEventListener('dragenter',e=>{
 if(!isFileDrag(e))return
 e.preventDefault();dragDepth++;setDropOverlay(true)
})
document.body.addEventListener('dragover',e=>{
 if(!isFileDrag(e))return
 e.preventDefault()
 if(e.dataTransfer)e.dataTransfer.dropEffect='copy'
 if(!dropActive)setDropOverlay(true)
})
document.body.addEventListener('dragleave',e=>{
 if(!isFileDrag(e))return
 dragDepth=Math.max(0,dragDepth-1)
 if(dragDepth===0)setDropOverlay(false)
})
document.body.addEventListener('drop',e=>{
 if(!isFileDrag(e))return
 e.preventDefault();dragDepth=0;setDropOverlay(false)
 const f=e.dataTransfer?.files?.[0]
 if(f)importFile(f)
})
addEventListener('dragend',()=>{dragDepth=0;setDropOverlay(false)})
addEventListener('blur',()=>{dragDepth=0;setDropOverlay(false)})
$('changeRobot').onclick=()=>{
 if(switching)return
 const target=isArm()?'demo':'arm'
 const cached=target==='demo'?demoData:armData
 if(cached){episodes=cached;populate();page(false);return}
 if(target==='demo'?!hasHopper():!hasArm())return
 switching=true
 const btn=$('changeRobot'),prev=btn.textContent
 btn.disabled=true;btn.textContent='Loading…'
 loadSource(target).then(d=>{if(!d)return;episodes=d;populate();page(false)},err=>{modal('Failed to load demo','<p class="warn">'+escaped(String(err))+'</p>');btn.textContent=prev}).finally(()=>{switching=false;btn.disabled=false})
}
$('regress').onchange=()=>page(true);onresize=draw
async function boot(){
 if(initialData){episodes=initialData}
 else if(assetUrls.initial==='arm'){setEmpty(true,'Loading UR5e demo…');episodes=initialData=await loadSource('arm')}
 else if(assetUrls.initial){setEmpty(true,'Loading recording…');episodes=initialData=await fetchJson(assetUrls.initial)}
 else if(demoData){episodes=demoData}
 else if(assetUrls.demo){setEmpty(true,'Loading demo…');episodes=await loadSource('demo')}
 else{setEmpty(true);return}
 if(!episodes||!episodes.length){setEmpty(true);return}
 if(!episodes.every(validGeometry)){
  if(hasHopper()){alert('Invalid geometry. Showing Hopper demo.');episodes=await loadSource('demo')}
  else{alert('Invalid geometry.');episodes=null;setEmpty(true);return}
 }
 populate()
}
const initialUrl=new URLSearchParams(location.search).get('url')
boot().then(()=>{if(initialUrl?.trim())return importUrl(initialUrl)}).catch(err=>{setEmpty(true);modal('Failed to load recording','<p class="warn">'+escaped(String(err))+'</p>')})
