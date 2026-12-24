// ---------- helpers
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)];
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};
const A='#5cb4ff',B='#ffa04a',INK='#f0eef4',SOFT='#a7a3b2',LINE='#35323f',DEEP='#121117',SEG=[[0,1,.05],[0,2,.05],[2,3,.04],[4,5,.06]];
const SUP='⁰¹²³⁴⁵⁶⁷⁸⁹',num=v=>v==null||!Number.isFinite(v)?'–':Math.abs(v)>=1e7?v.toExponential(1).replace(/e\+?(\d+)/,(_,d)=>'×10'+[...d].map(c=>SUP[c]).join('')).replace('-','−'):(Math.abs(v)<.0005?0:v).toFixed(Math.abs(v)>=1000?0:Math.abs(v)>=100?1:Math.abs(v)<.1&&Math.abs(v)>=.0005?3:2).replace('-','−');
const signed=v=>(v>0?'+':'')+num(v),clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const pretty=s=>{s=s.replace(/_joint$/,'').replace(/[_/]+/g,' ').replace(/\s+/g,' ').trim();return s.charAt(0).toUpperCase()+s.slice(1)};
// An exported report carries its own notes and settings, and keeps later edits apart from the app's.
const SAVED=JSON.parse($('#saved')?.textContent||'{}'),RID='policydiff-draft:'+(SAVED.rid?SAVED.rid+':':'');
const store={get(k){try{return JSON.parse(localStorage.getItem(RID+k))}catch{return null}},set(k,v){try{localStorage.setItem(RID+k,JSON.stringify(v))}catch{}}};
const bytes=s=>{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u};
const pipe=(u,s)=>new Response(new Blob([u]).stream().pipeThrough(s));
async function parse(u){if(u[0]===31&&u[1]===139)try{u=new Uint8Array(await pipe(u,new DecompressionStream('gzip')).arrayBuffer())}catch{throw Error('This .gz file is damaged or incomplete. Export it again.')}const s=new TextDecoder().decode(u);try{return JSON.parse(s)}catch(e){if(/[:,[]\s*-?(NaN|Infinity)\b/.test(s))throw Error('This recording has NaN or infinite values. Remove or fill them, then add it again.');throw e}}
// Round to one significant digit. PolicyDiff's usual 0.1 suits a joint that moves a few radians; other ranges get 5% of their range.
const one=v=>v>0?+v.toPrecision(1):0,autoThr=r=>!(r>0)||(r>=2&&r<=7)?.1:one(r*.05);
// A controller that blows up after a fall can log values like 1e21. They stay in the data but no longer set the scale. Returns the largest size worth scaling to.
function sane(arrs){let top=0;arrs.forEach(a=>a.forEach(v=>{if(v!=null)top=Math.max(top,Math.abs(v))}));if(top<1e6)return 1/0;const v=arrs.flat().filter(x=>x!=null).map(Math.abs).sort((a,b)=>a-b),m=v[v.length>>1];return top>1e4*(m||1)?20*(m||1):1/0}

// ---------- one episode: a pair of runs behind a common time axis
const HOP=['Torso height','Position X','Pitch','Hip angle','Knee angle','Ankle angle','Forward speed','Vertical speed','Pitch velocity','Hip velocity','Knee velocity','Ankle velocity'],HU=['m','m','rad','rad','rad','rad','m/s','m/s','rad/s','rad/s','rad/s','rad/s'],HA=['Hip action','Knee action','Ankle action'];
let uid=0;
class Ep{
 constructor(raw,meta={}){this.id=++uid;this.credit=raw.model?.attribution||'';this.seed=raw.seed;this.task=raw.task||'Hopper';this.dt=raw.dt;this.model=raw.model;this.off=[0,0];this.full=false;this.thrs={};this.base=null;this.ms=100;this.cache=new Map();this.events=raw.gripperEvents||[];this.label=raw.label;this.info=raw.info;this.view=raw.view;this.push=raw.push;this.shot=raw.shot;
  if(raw.signals){const S=raw.signals[0].length;this.runs=raw.runs.map(r=>({...r,poses:r.motion?.poses||null}));const jr=new Map((raw.model?.joints||[]).map(j=>[j.name,j.unit]));
   const mk=(names,g,at)=>names.map((n,c)=>({g,name:pretty(n),raw:n,unit:meta.units?.[n]||(g===0||raw.model?.actionUnit?jr.get(n):'')||'',at:at(c)}));
   this.sigs=[...mk(raw.signals[0],0,c=>(r,i)=>r.frames[i][1+c]),...mk(raw.signals[1],1,c=>(r,i)=>r.frames[i][1+S+c])];
   const alt=raw.same_input||raw.runs[0].alt_actions;if(alt)raw.signals[1].forEach((n,c)=>this.sigs.push({g:2,name:pretty(n),raw:n,unit:'',same:i=>alt[i]?.[c]??null,own:i=>this.runs[0].frames[i][1+S+c]}));
   this.cams=this.runs.some(r=>r.frames.some(f=>typeof f.at(-1)==='string'));this.kind=this.model&&this.runs.every(r=>r.poses?.length)?'model':this.cams?'camera':'signals'}
  else{this.runs=raw.runs;this.kind='points';const P=[18,19,20,21,22,23,26,27,30,31,32,33];this.runs.forEach(r=>r.pts=r.frames.map(f=>P.map(c=>f[c])));const col=[1,0,2,3,4,5,6,7,8,9,10,11];
   this.sigs=[...HOP.map((n,j)=>({g:0,name:n,raw:n,unit:HU[j],at:(r,i)=>r.frames[i][col[j]]})),...HA.map((n,j)=>({g:1,name:n,raw:n,unit:'',at:(r,i)=>r.frames[i][12+j]})),...HA.map((n,j)=>({g:2,name:n,raw:n,unit:'',own:i=>this.runs[0].frames[i][12+j],same:i=>this.runs[0].frames[i][15+j]}))]}
  this.noReward=this.runs.some(r=>r.has_rewards===false);this.scored=!this.noReward;
  this.delta=scoreDelta(this.runs[0].score,this.runs[1].score);if(!isNum(this.delta))throw Error('This recording has scores too large to compare. Check the score values.');this.primary=this.sigs.find(s=>s.raw===meta.primary)||this.sigs[0];this.notes=this.kept()||[]}
 // Notes are filed under both runs' contents in a fixed order, so swapping the policies finds the same notes.
 get marks(){return this._marks??=this.runs.map(r=>{let h=7;r.frames.forEach(f=>f.forEach(v=>{if(isNum(v))h=(h*31+v*1e3)%1e9}));return r.name+':'+r.frames.length+':'+h.toFixed(2)})}
 get turned(){return this.marks[0]>this.marks[1]}
 get key(){return[...this.marks].sort().join('|')+'#'+this.task+'#'+this.seed+(this.dup?'#'+this.dup:'')}
 turn(N){return this.turned?N.map(n=>({...n,off:[...(n.off||[0,0])].reverse()})):N}
 kept(){const n=store.get(this.key);return n&&this.turn(n)}
 thrFor(s){return this.thrs[this.sigs.indexOf(s)]??=this.base??autoThr(Math.max(this.span(s),this.quiet(s)))}
 // A sensor that barely moves next to others of its kind is mostly noise, so its range counts as at least 5% of a typical one.
 // Signals with the same unit are compared. The upper quartile is used, so neither one huge signal nor many still joints set the scale.
 quiet(s){return(this.quiets??={})[s.g+s.unit]??=(()=>{const R=this.sigs.filter(q=>q.g===s.g&&q.unit===s.unit).map(q=>{const r=this.series(q);return r.hi>r.lo?r.hi-r.lo:0}).sort((a,b)=>a-b);return R.length?.05*R[Math.floor((R.length-1)*.75)]:0})()}
 weight(s){const r=this.series(s),w=Math.max(r.hi-r.lo,this.quiet(s));return w>0?Math.min(r.gap/w,20):0}
 span(s){const i=this.sigs.indexOf(s);let lo=1/0,hi=-1/0;(this.peers||[this]).forEach(e=>{const q=e.sigs[i];if(!q)return;const m=(e.spans??={})[i]??=(()=>{const r=e.series(q);return[r.lo,r.hi]})();lo=Math.min(lo,m[0]);hi=Math.max(hi,m[1])});return hi-lo}
 get thr(){return this.thrFor(this.primary)} set thr(v){const i=this.sigs.indexOf(this.primary);(this.peers||[this]).forEach(e=>e.thrs[i]=v)}
 get same(){return this._same??=this.runs[0].frames.length===this.runs[1].frames.length&&this.runs[0].frames.every((f,i)=>f.every((v,c)=>v===this.runs[1].frames[i][c]))}
 // When a run that fell last had its body above three quarters of its starting height.
 fall(k){const r=this.runs[k];if(!/^fell/i.test(r.outcome))return null;const s=this.sigs.find(s=>s.g===0&&/(pelvis|torso|body|base|trunk)[ _]?height/i.test(s.raw));if(!s)return null;const top=s.at(r,0)*.75;let i=r.frames.length-1;while(i>0&&s.at(r,i)<top)i--;return i<r.frames.length-1?i+1:null}
 ending(k){const r=this.runs[k],f=this.fall(k),end=((r.frames.length-1)*this.dt).toFixed(1);if(f!=null)return`${r.outcome} at about ${(f*this.dt).toFixed(1)} s`;const L=this.runs.map(q=>q.frames.length);return L[k]!==L[1-k]?`${r.outcome}, ${end} s long`:r.outcome}
 len(k){return this.runs[k].frames.length-this.off[k]}
 get shared(){return Math.min(this.len(0),this.len(1))}
 get n(){return this.full?Math.max(this.len(0),this.len(1)):this.shared}
 row(k,i){return clamp(i+this.off[k],0,this.runs[k].frames.length-1)}
 alive(k,i){return i<this.len(k)}
 val(s,k,i){if(s.g===2)return i<this.len(0)?(k?s.same:s.own)(this.row(0,i)):null;return this.alive(k,i)?s.at(this.runs[k],this.row(k,i)):null}
 series(s){const key=this.sigs.indexOf(s)+'|'+this.off+'|'+this.full;let c=this.cache.get(key);if(!c){const n=this.n,d=[0,1].map(k=>Array.from({length:n},(_,i)=>this.val(s,k,i)));const lim=sane(d);let lo=1/0,hi=-1/0,peak=0,gap=-1,show=0;d.forEach(a=>a.forEach(v=>{if(v!=null&&Math.abs(v)<=lim){lo=Math.min(lo,v);hi=Math.max(hi,v)}}));const g=d[0].map((v,i)=>{const w=d[1][i];if(v==null||w==null)return null;const q=Math.abs(v-w);if(q>gap){gap=q;peak=i}if(q<=2*lim)show=Math.max(show,q);return q});c={d,lo,hi,g,peak,gap:Math.max(0,gap),show};this.cache.set(key,c)}return c}
 divergence(s=this.primary){const thr=this.thrFor(s),g=this.series(s).g,need=Math.max(1,Math.ceil(this.ms/(this.dt*1000)-1e-9));let c=0;for(let i=0;i<g.length;i++){c=g[i]!=null&&g[i]>thr?c+1:0;if(c===need)return i+1-need}return null}
 sec(i){return (i*this.dt).toFixed(2)+' s'}
 save(){store.set(this.key,this.turn(this.notes))}
}
const isNum=v=>typeof v==='number'&&Number.isFinite(v),isObj=v=>v!==null&&typeof v==='object'&&!Array.isArray(v),nums=(v,k)=>Array.isArray(v)&&v.length>=k&&v.every(isNum);
const text=(v,d)=>typeof v==='string'&&v.trim()?v:isNum(v)?String(v):d;
// Score differences and drops follow “policydiff check”, so the page and the command reach the same answer.
const scoreDelta=(a,b)=>Math.abs(b-a)<=1e-9?0:+(b-a).toFixed(9),isDrop=(e,tol)=>e.scored&&e.delta<-tol;
function validate(eps){if(!Array.isArray(eps))eps=[eps];if(!eps.length)throw Error('This file has no episodes.');if(!eps.some(e=>Array.isArray(e?.runs)))throw Error('This isn’t a PolicyDiff recording. Convert it with “policydiff import” first.');
 eps.forEach((e,i)=>{const w=`Episode ${i+1}`,bad=t=>{throw Error(`${w} ${t}`)};if(!isObj(e)||!Array.isArray(e.runs)||!e.runs.length)bad('has no runs. Convert other log formats with “policydiff import” first.');if(e.runs.length>2)bad(`has ${e.runs.length} runs. Keep two, one from each policy.`);if(e.runs.length!==eps[0].runs.length)bad('has a different number of runs from episode 1. Give every episode one run, or every episode two.');
  e.dt=Number(e.dt);if(!(e.dt>=1e-5&&e.dt<=60))bad('needs a sample interval (dt) in seconds, from 0.00001 to 60.');
  if(e.format!==undefined&&e.format!==1)bad(`uses format ${text(e.format,'“unknown”')}, which this page can’t read. It reads format 1.`);const S=e.signals;if(S!==undefined){if(!Array.isArray(S)||S.length!==2||S.some(g=>!Array.isArray(g)||g.some(n=>typeof n!=='string'||!n)))bad('needs two lists of signal names: measurements, then commands.');if(S.some(g=>!g.length))bad('needs at least one measurement and one command. Name both in “signals”.');if(S.some(g=>new Set(g).size!==g.length))bad('lists the same signal name twice. Give each signal its own name.')}
  e.runs.forEach(r=>{if(!isObj(r)||!Array.isArray(r.frames)||r.frames.length<2)bad('needs at least two frames in each run.');
   if(S){const W=S[0].length+S[1].length+2;if(r.frames.some(f=>!Array.isArray(f)||f.length!==W||f.slice(0,-1).some(v=>!isNum(v))))bad('has a frame that doesn’t match its signal list. Each value needs to be a number.');r.frames.forEach(f=>{if(typeof f[W-1]!=='string')f[W-1]=null})}
   else if(r.frames.some(f=>!Array.isArray(f)||f.length!==35||f.some((v,c)=>!isNum(v)&&!(v===null&&c>=15&&c<18))))bad('has no signal names. Add “signals”, or convert it with “policydiff import”.');
   if('has_rewards'in r&&typeof r.has_rewards!=='boolean')bad('has a “has_rewards” that isn’t true or false. Fix or remove it.');
   r.name=text(r.name,'Unnamed');r.outcome=text(r.outcome,'Recorded');r.source=text(r.source,'Unknown');if(!isNum(r.score)){r.score=0;r.has_rewards=false}});
  e.seed??=i;if(!Number.isInteger(e.seed))bad('has a seed that isn’t a whole number. Give each episode a numbered seed.');e.task=text(e.task,'');extrasOk(e);modelOk(e,w)});
 if(eps[0].runs.length===2&&new Set(eps.map(e=>JSON.stringify([e.task,e.seed]))).size<eps.length)throw Error('This file has the same task and seed twice. Give each episode its own seed.');return eps}
// Extras only add to the display, so a broken one is left out rather than refusing the recording.
function extrasOk(e){const keep=(k,ok)=>{if(k in e&&!ok(e[k]))delete e[k]},S=e.signals,rows=v=>S&&Array.isArray(v)&&v.every(a=>a===null||Array.isArray(a)&&a.length===S[1].length&&a.every(x=>x===null||isNum(x)));
 keep('info',v=>Array.isArray(v)&&v.every(s=>typeof s==='string'));keep('label',v=>typeof v==='string');keep('same_input',rows);e.runs.forEach(r=>{if('alt_actions'in r&&!rows(r.alt_actions))delete r.alt_actions;if('motion'in r&&!isObj(r.motion))delete r.motion;if('policy'in r&&!policyOk(r.policy))delete r.policy});
 keep('gripperEvents',Array.isArray);if(e.gripperEvents)e.gripperEvents=e.gripperEvents.filter(v=>isObj(v)&&(v.run===0||v.run===1)&&Number.isInteger(v.row)&&typeof v.label==='string');
 keep('push',v=>isNum(v?.t)&&nums(v.dir,2)&&!!(v.dir[0]||v.dir[1]));keep('shot',v=>['yaw','tilt','roll','fov','d'].every(k=>isNum(v?.[k]))&&v.fov>0&&v.fov<180&&v.d>0&&nums(v.at,3));keep('view',v=>isNum(v?.yaw)&&isNum(v.tilt)&&(v.zoom===undefined||isNum(v.zoom)&&v.zoom>0)&&(v.pan===undefined||nums(v.pan,3)))}
// A 3D model the viewer can't draw is reported up front, not halfway through opening the file.
function modelOk(e,w){const m=e.model;if(!m)return;const bad=t=>{throw Error(`${w} has a 3D model that can’t be drawn: ${t}. Remove “model” from the file to use it without the replay.`)},n=m.bodies,body=b=>Number.isInteger(b)&&b>=0&&b<n;
 if(!Array.isArray(m.geoms)||!m.geoms.length||!(n>0))bad('it has no shapes');if(!Number.isInteger(n))bad('its number of bodies isn’t a whole number');if(!(n>1))bad('it has only one body, so nothing can move');if(n>1e4)bad('it has too many bodies');
 if(m.joints&&(!Array.isArray(m.joints)||m.joints.some(j=>!body(j?.body))))bad('a joint belongs to a body that isn’t there');if(m.parents&&(!Array.isArray(m.parents)||m.parents.length!==n||m.parents.some((p,i)=>i&&!(body(p)&&p<i))))bad('its list of parent bodies is broken');
 if(!isNum(m.floor))delete m.floor;if(typeof m.attribution!=='string')delete m.attribution;
 m.geoms.forEach(g=>{if(!isObj(g))bad('a shape is incomplete');if(!['mesh','box','sphere','ellipsoid','cylinder','capsule'].includes(g.kind))bad(`it has a shape of an unknown kind, “${g.kind}”`);if(!nums(g.color,3))g.color=[.7,.7,.7,1];if(g.kind==='mesh'){const q=m.meshes?.[g.mesh],V=q?.vertices?.length/3;if(!(nums(q?.vertices,9)&&Number.isInteger(V)&&Array.isArray(q.faces)&&q.faces.every(f=>Number.isInteger(f)&&f>=0&&f<V)))bad(`mesh ${g.mesh} is missing or broken`)}if(!body(g.body)||!nums(g.pos,3)||!nums(g.quat,4)||!nums(g.size,g.kind==='sphere'?1:g.kind==='box'||g.kind==='ellipsoid'?3:g.kind==='mesh'?0:2))bad('a shape is incomplete');while(g.size.length<3)g.size.push(0)});
 e.runs.forEach(r=>{const p=r.motion?.poses;if(p==null)return;if(!Array.isArray(p)||p.length!==r.frames.length||p.some(f=>!Array.isArray(f)||f.length!==n))bad('its poses don’t match the frames');if(p.some(f=>f.some(b=>!nums(b,7))))bad('a pose needs a position and a rotation, seven numbers in all')})}
function pairUp(files){if(files.length===1){if(files[0].every(e=>e.runs.length===2))return files[0];throw Error('This file holds one run per episode. Select a second file to compare it with.')}
 if(files.length!==2)throw Error('Select one paired recording or two single runs.');const[a,b]=files;if([...a,...b].some(e=>e.runs.length!==1))throw Error('Two files were selected, but one already holds a pair. Open that file by itself.');const k=e=>(e.task||'')+'#'+e.seed,one=a.length===1&&b.length===1&&a[0].seed===b[0].seed,m=new Map(b.map(e=>[one?k(a[0]):k(e),e]));if(new Set(a.map(k)).size!==a.length||m.size!==b.length)throw Error('One of the files has the same task and seed twice, so the runs can’t be paired up. Give each episode its own seed.');if(m.size!==a.length||b.length!==a.length||!a.every(e=>m.has(k(e))))throw Error('The two files don’t cover the same tasks and seeds. Record both policies on the same ones, or give matching episodes the same task and seed.');
 let note;const out=a.map(e=>{let f=m.get(k(e));if(Math.abs(e.dt-f.dt)>e.dt*.02)throw Error(`The two files use different sample intervals, ${+e.dt.toPrecision(4)} s and ${+f.dt.toPrecision(4)} s. Put them on one with “policydiff import FILE1 FILE2 --task NAME --yes -o pair.json.gz”.`);if(JSON.stringify(e.signals)!==JSON.stringify(f.signals))throw Error('The two files record different signals, or in a different order. Fix them with “policydiff import” first.');if(e.model&&f.model&&!sameModel(e.model,f.model))throw Error('The two files hold different robot models, so one robot would be drawn with the other’s body. Export both with the same model, or remove “model” from both.');if(e.dt!==f.dt){note=`The second file was sampled every ${+f.dt.toPrecision(4)} s and the first every ${+e.dt.toPrecision(4)} s, so the second uses its nearest recorded frames.`;f=retime(f,e.dt)}const q={...e,model:e.model||f.model,runs:[e.runs[0],f.runs[0]]};
  // One run in each file is a choice to compare them, and “policydiff import” names the task after the file.
  if(e.task!==f.task)q.task=e.task&&f.task?`${e.task} vs ${f.task}`:e.task||f.task;modelOk(q,'This pair');return q});out.note=note;return out}
// Logs of one robot often differ slightly in measured interval. Take the nearest recorded frame, so no values are made up.
function retime(e,dt){const r=e.runs[0],n=r.frames.length,at=Array.from({length:Math.floor((n-1)*e.dt/dt+1e-6)+1},(_,i)=>Math.min(n-1,Math.round(i*dt/e.dt))),take=o=>{const q={...o};for(const k in q)if(Array.isArray(q[k])&&q[k].length===n)q[k]=at.map(i=>q[k][i]);return q},g=e.signals?0:34;
 const q=take(r);let last=-1;q.frames=q.frames.map((f,i)=>{let sum=0;while(last<(i===at.length-1?n-1:at[i]))sum+=r.frames[++last][g];f=[...f];f[g]=sum;return f});delete q.timestamps;for(const k of['motion','skeleton'])if(isObj(r[k]))q[k]=take(r[k]);return{...e,dt,runs:[q]}}
const sameModel=(a,b)=>{const k=m=>JSON.stringify([m.bodies,m.parents,m.geoms.map(g=>[g.kind,g.body,g.pos,g.quat,g.size])]);return k(a)===k(b)}
