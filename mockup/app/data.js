// ---------- helpers
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)];
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};
const A='#5cb4ff',B='#ffa04a',INK='#f0eef4',SOFT='#a7a3b2',LINE='#35323f',DEEP='#121117',SEG=[[0,1,.05],[0,2,.05],[2,3,.04],[4,5,.06]];
const num=v=>v==null||!Number.isFinite(v)?'–':(Math.abs(v)<.0005?0:v).toFixed(Math.abs(v)>=1000?0:Math.abs(v)>=100?1:Math.abs(v)<.1&&Math.abs(v)>=.0005?3:2).replace('-','−');
const signed=v=>(v>0?'+':'')+num(v),clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const pretty=s=>{s=s.replace(/_joint$/,'').replace(/[_/]+/g,' ').replace(/\s+/g,' ').trim();return s.charAt(0).toUpperCase()+s.slice(1)};
// An exported report carries its own notes and settings, and keeps later edits apart from the app's.
const SAVED=JSON.parse($('#saved')?.textContent||'{}'),RID='policydiff-draft:'+(SAVED.rid?SAVED.rid+':':'');
const store={get(k){try{return JSON.parse(localStorage.getItem(RID+k))}catch{return null}},set(k,v){try{localStorage.setItem(RID+k,JSON.stringify(v))}catch{}}};
const bytes=s=>{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u};
const pipe=(u,s)=>new Response(new Blob([u]).stream().pipeThrough(s));
async function parse(u){if(u[0]===31&&u[1]===139)u=new Uint8Array(await pipe(u,new DecompressionStream('gzip')).arrayBuffer());const s=new TextDecoder().decode(u);try{return JSON.parse(s)}catch(e){if(/[:,[]\s*-?(NaN|Infinity)\b/.test(s))throw Error('This recording has NaN or infinite values. Remove or fill them, then add it again.');throw e}}
// Round to one significant digit. PolicyDiff's usual 0.1 suits metres and radians; much smaller or larger ranges get 5% of their range.
const one=v=>v>0?+v.toPrecision(1):0,autoThr=r=>!(r>0)||(r>=.2&&r<=25)?.1:one(r*.05);

// ---------- one episode: a pair of runs behind a common time axis
const HOP=['Torso height','Position X','Pitch','Hip angle','Knee angle','Ankle angle','Forward speed','Vertical speed','Pitch velocity','Hip velocity','Knee velocity','Ankle velocity'],HU=['m','m','rad','rad','rad','rad','m/s','m/s','rad/s','rad/s','rad/s','rad/s'],HA=['Hip action','Knee action','Ankle action'];
let uid=0;
class Ep{
 constructor(raw,meta={}){this.id=++uid;this.seed=raw.seed;this.task=raw.task||'Hopper';this.dt=raw.dt;this.model=raw.model;this.off=[0,0];this.full=false;this.thrs={};this.base=null;this.ms=100;this.cache=new Map();this.events=raw.gripperEvents||[];this.label=raw.label;this.info=raw.info;this.view=raw.view;this.push=raw.push;this.shot=raw.shot;
  if(raw.signals){const S=raw.signals[0].length;this.runs=raw.runs.map(r=>({...r,poses:r.motion?.poses||null}));const jr=new Map((raw.model?.joints||[]).map(j=>[j.name,j.unit]));
   const mk=(names,g,at)=>names.map((n,c)=>({g,name:pretty(n),raw:n,unit:meta.units?.[n]||(g===0||raw.model?.actionUnit?jr.get(n):'')||'',at:at(c)}));
   this.sigs=[...mk(raw.signals[0],0,c=>(r,i)=>r.frames[i][1+c]),...mk(raw.signals[1],1,c=>(r,i)=>r.frames[i][1+S+c])];
   const alt=raw.same_input||raw.runs[0].alt_actions;if(alt)raw.signals[1].forEach((n,c)=>this.sigs.push({g:2,name:pretty(n),raw:n,unit:'',same:i=>alt[i]?.[c]??null,own:i=>this.runs[0].frames[i][1+S+c]}));
   this.cams=this.runs.some(r=>r.frames.some(f=>typeof f.at(-1)==='string'));this.kind=this.model&&this.runs.every(r=>r.poses?.length)?'model':this.cams?'camera':'signals'}
  else{this.runs=raw.runs;this.kind='points';const P=[18,19,20,21,22,23,26,27,30,31,32,33];this.runs.forEach(r=>r.pts=r.frames.map(f=>P.map(c=>f[c])));const col=[1,0,2,3,4,5,6,7,8,9,10,11];
   this.sigs=[...HOP.map((n,j)=>({g:0,name:n,raw:n,unit:HU[j],at:(r,i)=>r.frames[i][col[j]]})),...HA.map((n,j)=>({g:1,name:n,raw:n,unit:'',at:(r,i)=>r.frames[i][12+j]})),...HA.map((n,j)=>({g:2,name:n,raw:n,unit:'',own:i=>this.runs[0].frames[i][12+j],same:i=>this.runs[0].frames[i][15+j]}))]}
  this.scored=this.runs.every(r=>r.has_rewards!==false)&&!(raw.signals&&this.runs.every(r=>r.frames.every(f=>f[0]===0)));
  this.delta=this.runs[1].score-this.runs[0].score;this.primary=this.sigs.find(s=>s.raw===meta.primary)||this.sigs[0];this.notes=store.get(this.key)||[]}
 get mark(){return this._mark??=this.runs.map(r=>r.frames.length+':'+[r.frames[0],r.frames.at(-1)].map(f=>f.filter(isNum).reduce((s,v)=>(s*31+v*1e3)%1e9,7).toFixed(2))).join('|')}
 get key(){return this.mark+'#'+this.task+'#'+this.seed+'#'+this.runs.map(r=>r.name).join('|')+(this.dup?'#'+this.dup:'')}
 thrFor(s){return this.thrs[this.sigs.indexOf(s)]??=this.base??autoThr(Math.max(this.span(s),this.quiet(s)))}
 // A sensor that barely moves next to the others in its group is mostly noise, so its range counts as at least 5% of the widest.
 quiet(s){return(this.quiets??={})[s.g]??=.05*Math.max(0,...this.sigs.filter(q=>q.g===s.g).map(q=>{const r=this.series(q);return r.hi>r.lo?r.hi-r.lo:0}))}
 weight(s){const r=this.series(s),w=Math.max(r.hi-r.lo,this.quiet(s));return w>0?r.gap/w:0}
 span(s){const i=this.sigs.indexOf(s);let lo=1/0,hi=-1/0;(this.peers||[this]).forEach(e=>{const q=e.sigs[i];if(!q)return;const m=(e.spans??={})[i]??=(()=>{const r=e.series(q);return[r.lo,r.hi]})();lo=Math.min(lo,m[0]);hi=Math.max(hi,m[1])});return hi-lo}
 get thr(){return this.thrFor(this.primary)} set thr(v){this.thrs[this.sigs.indexOf(this.primary)]=v}
 get same(){return this._same??=this.runs[0].frames.length===this.runs[1].frames.length&&this.runs[0].frames.every((f,i)=>f.every((v,c)=>v===this.runs[1].frames[i][c]))}
 // When a run that fell last had its body above three quarters of its starting height.
 fall(k){const r=this.runs[k];if(!/^fell/i.test(r.outcome))return null;const s=this.sigs.find(s=>s.g===0&&/(pelvis|torso|body|base|trunk)[ _]?height/i.test(s.raw));if(!s)return null;const top=s.at(r,0)*.75;let i=r.frames.length-1;while(i>0&&s.at(r,i)<top)i--;return i<r.frames.length-1?i+1:null}
 ending(k){const r=this.runs[k],f=this.fall(k),end=((r.frames.length-1)*this.dt).toFixed(1);if(f!=null)return`${r.outcome} at about ${(f*this.dt).toFixed(1)} s`;const L=this.runs.map(q=>q.frames.length);return L[k]<L[1-k]?(/^recorded$/i.test(r.outcome)?`${r.outcome}, ${end} s long`:`${r.outcome} at ${end} s`):r.outcome}
 len(k){return this.runs[k].frames.length-this.off[k]}
 get shared(){return Math.min(this.len(0),this.len(1))}
 get n(){return this.full?Math.max(this.len(0),this.len(1)):this.shared}
 row(k,i){return clamp(i+this.off[k],0,this.runs[k].frames.length-1)}
 alive(k,i){return i<this.len(k)}
 val(s,k,i){if(s.g===2)return i<this.len(0)?(k?s.same:s.own)(this.row(0,i)):null;return this.alive(k,i)?s.at(this.runs[k],this.row(k,i)):null}
 series(s){const key=this.sigs.indexOf(s)+'|'+this.off+'|'+this.full;let c=this.cache.get(key);if(!c){const n=this.n,d=[0,1].map(k=>Array.from({length:n},(_,i)=>this.val(s,k,i)));let lo=1/0,hi=-1/0,peak=0,gap=-1;d.forEach(a=>a.forEach(v=>{if(v!=null){lo=Math.min(lo,v);hi=Math.max(hi,v)}}));const g=d[0].map((v,i)=>{const w=d[1][i];if(v==null||w==null)return null;const q=Math.abs(v-w);if(q>gap){gap=q;peak=i}return q});c={d,lo,hi,g,peak,gap:Math.max(0,gap)};this.cache.set(key,c)}return c}
 divergence(s=this.primary){const thr=this.thrFor(s),g=this.series(s).g,need=Math.max(1,Math.ceil(this.ms/(this.dt*1000)-1e-9));let c=0;for(let i=0;i<g.length;i++){c=g[i]!=null&&g[i]>thr?c+1:0;if(c===need)return i+1-need}return null}
 sec(i){return (i*this.dt).toFixed(2)+' s'}
 save(){store.set(this.key,this.notes)}
}
const isNum=v=>typeof v==='number'&&Number.isFinite(v);
function validate(eps){if(!Array.isArray(eps))eps=[eps];if(!eps.length)throw Error('This file has no episodes.');if(!eps.some(e=>Array.isArray(e?.runs)))throw Error('This isn’t a PolicyDiff recording. Convert it with “policydiff import” first.');eps.forEach((e,i)=>{const w=`Episode ${i+1}`;e.dt=Number(e?.dt);if(!e||!Array.isArray(e.runs)||!e.runs.length)throw Error(`${w} has no runs. Convert other log formats with “policydiff import” first.`);if(!(e.dt>0))throw Error(`${w} is missing its sample interval (dt).`);
  e.runs.forEach(r=>{if(!Array.isArray(r.frames)||r.frames.length<2)throw Error(`${w} needs at least two frames in each run.`);if(e.signals){if(!Array.isArray(e.signals)||e.signals.length!==2||e.signals.some(g=>!Array.isArray(g)||g.some(n=>typeof n!=='string')))throw Error(`${w} needs two lists of signal names: measurements, then commands.`);const W=e.signals[0].length+e.signals[1].length+2;if(r.frames.some(f=>f.length!==W||f.slice(0,-1).some(v=>!isNum(v))))throw Error(`${w} has a frame that doesn’t match its signal list.`)}else if(r.frames.some(f=>f.length!==35))throw Error(`${w} has no signal names.`);r.name=String(r.name||'Unnamed');r.outcome=String(r.outcome||'Recorded');if(!isNum(r.score)){r.score=0;r.has_rewards=false}});e.seed??=i;modelOk(e,w)});return eps}
// A 3D model the viewer can't draw is reported up front, not halfway through opening the file.
function modelOk(e,w){const m=e.model;if(!m)return;const n=m.bodies,bad=t=>{throw Error(`${w} has a 3D model that can’t be drawn: ${t}. Remove “model” from the file to use it without the replay.`)};if(!Array.isArray(m.geoms)||!m.geoms.length||!(n>0))bad('it has no shapes');m.geoms.forEach(g=>{if(g.kind==='mesh'&&!(m.meshes?.[g.mesh]?.vertices&&m.meshes[g.mesh].faces))bad(`mesh ${g.mesh} is missing`);if(!(g.body>=0&&g.body<n)||!g.pos||!g.quat||!g.size)bad('a shape is incomplete')});e.runs.forEach(r=>{const p=r.motion?.poses;if(p&&(p.length!==r.frames.length||p.some(f=>!Array.isArray(f)||f.length!==n)))bad('its poses don’t match the frames')})}
function pairUp(files){if(files.length===1){if(files[0].every(e=>e.runs.length===2))return files[0];throw Error('This file holds one run per episode. Select a second file to compare it with.')}
 if(files.length!==2)throw Error('Select one paired recording or two single runs.');const[a,b]=files;if([...a,...b].some(e=>e.runs.length!==1))throw Error('Two files were selected, but one already holds a pair. Open that file by itself.');const k=e=>(e.task||'')+'#'+e.seed,m=new Map(b.map(e=>[k(e),e]));if(new Set(a.map(k)).size!==a.length||m.size!==b.length)throw Error('One of the files has the same task and seed twice, so the runs can’t be paired up. Give each episode its own seed.');if(m.size!==a.length||b.length!==a.length||!a.every(e=>m.has(k(e))))throw Error('The two files don’t cover the same tasks and seeds.');
 return a.map(e=>{const f=m.get(k(e));if(Math.abs(e.dt-f.dt)>1e-9)throw Error('The two files use different sample intervals. Resample them with “policydiff import” first.');if(JSON.stringify(e.signals)!==JSON.stringify(f.signals))throw Error('The two files record different signals, or in a different order. Fix them with “policydiff import” first.');return{...e,runs:[e.runs[0],f.runs[0]]}})}
