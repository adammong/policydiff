// ---------- the models behind the policies
// Lines up two models the way policydiff/policy_info.py does. Keep the two in step.
const FACTS={parameters:'Parameters',training_copies:'Training-only copies',precision:'Precision',inputs:'Inputs',outputs:'Outputs',activations:'Activations',file_size:'File size',training_steps:'Training steps',training_time:'Training time'};
const ACTS=['ELU','ReLU','Tanh','SiLU','GELU','LeakyReLU','Sigmoid','Softplus','Mish','Softmax','CELU','SELU'];
const isCount=v=>Number.isInteger(v)&&v>=0,sorted=o=>Array.isArray(o)?o.map(sorted):isObj(o)?Object.fromEntries(Object.keys(o).sort().map(k=>[k,sorted(o[k])])):o;
const layerKey=x=>{const{name,...q}=x;return JSON.stringify(sorted(q))};
function policyOk(p){if(!isObj(p)||!isObj(p.facts)||!Array.isArray(p.parts)||typeof p.file!=='string'||typeof p.format!=='string')return false;
 const fact=([k,f])=>{if(!isObj(f)||!['file','you'].includes(f.from)||typeof(f.unit??'')!=='string')return false;const v=f.value;return k==='precision'?isObj(v)&&Object.keys(v).length>0&&Object.values(v).every(isCount):['parameters','inputs','outputs','file_size'].includes(k)?isCount(v):typeof v==='string'||isNum(v)};
 const layers=(L,d=0)=>d<=20&&Array.isArray(L)&&L.every(x=>isObj(x)&&typeof x.op==='string'&&['in','out','parameters','count','depth'].every(k=>!(k in x)||isCount(x[k]))&&(!('layers'in x)||layers(x.layers,d+1)));
 return Object.entries(p.facts).every(fact)&&p.parts.every(q=>isObj(q)&&typeof q.id==='string'&&layers(q.layers)&&(q.inputs===undefined||Array.isArray(q.inputs)&&q.inputs.every(s=>typeof s==='string')))&&new Set(p.parts.map(q=>q.id)).size===p.parts.length}
function alignLayers(a,b){if(a.length*b.length>4e6)throw Error('These models have too many layers to line up');const A=a.map(layerKey),B=b.map(layerKey),best=Array.from({length:a.length+1},()=>new Int32Array(b.length+1)),score=(i,j)=>A[i]===B[j]?3:a[i].op===b[j].op?1:0;
 for(let i=a.length-1;i>=0;i--)for(let j=b.length-1;j>=0;j--){const s=score(i,j);best[i][j]=Math.max(best[i+1][j],best[i][j+1],s?best[i+1][j+1]+s:0)}
 const rows=[];let i=0,j=0;while(i<a.length||j<b.length){if(i<a.length&&j<b.length&&score(i,j)&&best[i][j]===best[i+1][j+1]+score(i,j))rows.push([a[i++],b[j++]]);else if(i<a.length&&(j===b.length||best[i][j]===best[i+1][j]))rows.push([a[i++],null]);else rows.push([null,b[j++]])}
 return{rows,alike:best[0][0]/(3*Math.max(a.length,b.length,1))}}
// Files that list layers by name only can hold the same layers in another order.
function anyOrder(rows){const spare=new Map,gone=new Set;rows.forEach(([x,y],n)=>{if(!x){const k=layerKey(y);spare.set(k,[...spare.get(k)||[],n])}});return rows.map(([x,y])=>{if(!y){const q=spare.get(layerKey(x));if(q?.length){const n=q.shift();gone.add(n);y=rows[n][1]}}return[x,y]}).filter((r,n)=>!gone.has(n))}
const status=(x,y,same)=>!y?'only in A':!x?'only in B':same?'same':'changed';
function compareModels(a,b){const pa=[...a.parts],pb=[...b.parts],pairs=[],take=(x,y)=>{pairs.push([x,y]);pa.splice(pa.indexOf(x),1);pb.splice(pb.indexOf(y),1)};
 for(const x of[...pa]){const y=pb.find(p=>p.id===x.id);if(y)take(x,y)}
 for(const role of[(m,p)=>p.id===m.output,(m,p)=>p.inputs?.length===1&&p.inputs[0]==='input']){const x=pa.find(p=>role(a,p)),y=pb.find(p=>role(b,p));if(x&&y&&alignLayers(x.layers,y.layers).alike>=.3)take(x,y)}
 pa.flatMap((x,i)=>pb.map((y,j)=>({s:alignLayers(x.layers,y.layers).alike,i,j,x,y}))).sort((p,q)=>q.s-p.s||p.i-q.i||p.j-q.j).forEach(({s,x,y})=>{if(s>=.5&&pa.includes(x)&&pb.includes(y))take(x,y)});
 const order=a.parts.map(x=>[x,pairs.find(p=>p[0]===x)?.[1]||null]);b.parts.forEach((y,n)=>{if(pairs.some(p=>p[1]===y))return;const prev=b.parts[n-1];order.splice(n?order.findIndex(p=>p[1]===prev)+1:0,0,[null,y])});
 const parts=order.map(([x,y])=>{const lined=alignLayers(x?.layers||[],y?.layers||[]).rows,layers=(x&&y&&!(x.inputs?.length&&y.inputs?.length)?anyOrder(lined):lined).map(([p,q])=>({a:p,b:q,status:status(p,q,p&&q&&layerKey(p)===layerKey(q))}));return{a:x,b:y,status:status(x,y,layers.every(r=>r.status==='same')),layers}});
 return{facts:factRows(a,b),parts}}
function factsOf(p){if(!p)return{};const names=new Set,walk=L=>L.forEach(x=>{if(ACTS.includes(x.op))names.add(x.op);walk(x.layers||[])});p.parts.forEach(q=>walk(q.layers));return{...(names.size?{activations:{value:[...names].join(', '),from:'file'}}:{}),...p.facts}}
function factRows(a,b){const A=factsOf(a),B=factsOf(b),own=k=>Object.hasOwn(A,k)||Object.hasOwn(B,k),keys=[...Object.keys(FACTS).filter(k=>own(k)||k==='training_steps'),...new Set([...Object.keys(A),...Object.keys(B)].filter(k=>!Object.hasOwn(FACTS,k)))];
 return keys.map(k=>{const x=Object.hasOwn(A,k)?A[k]:null,y=Object.hasOwn(B,k)?B[k]:null;return{key:k,a:x,b:y,status:x||y?status(x,y,x&&y&&factText(k,x)===factText(k,y)&&(k==='precision'||x.value===y.value)):'not provided'}})}
const whole=v=>v.toLocaleString('en-US',{maximumFractionDigits:6}),brief=v=>v>=1e9?+(v/1e9).toPrecision(3)+'B':v>=1e6?+(v/1e6).toPrecision(3)+'M':v>=1e4?Math.round(v/1e3)+'K':whole(v);
function factText(k,f){if(!f)return'Not provided';const v=f.value;if(k==='precision'){const t=Object.values(v).reduce((s,n)=>s+n,0)||1,e=Object.entries(v).sort((p,q)=>q[1]-p[1]);return e.map(([n,c])=>e.length>1?`${n} ${Math.round(c/t*100)}%`:n).join(', ')}
 if(k==='file_size'){const[s,u]=[[1e9,'GB'],[1e6,'MB'],[1e3,'KB'],[1,'bytes']].find(([s])=>v>=s||s===1);return(s===1?v:(v/s).toFixed(1))+' '+u}
 return(typeof v==='number'?whole(v):v)+(f.unit?' '+f.unit:'')}
function layerText(x){if(!x)return'';if(x.op==='Block')return`${plural(x.count??1,'block')} of ${plural(x.layers?.length||0,'layer')}`;
 return x.op+('in'in x?` ${x.in} → ${x.out??'?'}`:'out'in x?' '+x.out:Array.isArray(x.shape)?' '+(x.shape.join(' × ')||1):'')+(Array.isArray(x.kernel)?`, kernel ${x.kernel.join('×')}`:'')+('depth'in x?`, ${x.depth} deep`:'')}
const modelsOf=c=>c.raw[0].runs.map(r=>r.policy||null),hasModels=c=>modelsOf(c).some(Boolean);
// "2× as many" reads better than a large percentage.
function ratio(x,y){if(!x||x===y)return'';const r=y/x;return r>=2?`${r>=10?Math.round(r):+r.toFixed(1)} times as many`:(r>1?'+':'−')+Math.max(1,Math.round(Math.abs(r-1)*100))+'%'}
function modelLine(){const[a,b]=modelsOf(cmp),bits=[],two=(k,w)=>{const x=a?.facts[k]?.value,y=b?.facts[k]?.value;if(x==null&&y==null)return;const t=v=>v==null?'?':brief(v);bits.push(x==null||y==null?`${cmp.sides[x==null?1:0]}: ${t(x??y)} ${w}`:x===y?`${t(x)} ${w} each`:`${t(x)} vs ${t(y)} ${w}`)};two('parameters','parameters');if(a?.facts.inputs&&b?.facts.inputs)two('inputs','inputs');$('#modelsT').replaceChildren(bits[0]||'',...(bits[1]?[span('wide',' · '+bits[1])]:[]))}
function modelView(){const[a,b]=modelsOf(cmp),box=$('.body>.model'),[A,B]=cmp.sides,say={same:'Same',changed:'Changed','only in A':'Only in '+A,'only in B':'Only in '+B},both=a&&b;
 const tag=s=>span('st '+(s==='same'?'':s==='only in A'?'ca':s==='only in B'?'cb':'ch'),say[s]||'');
 const T=el('table'),H=el('tr');H.append(el('td'),...[[a,A,'ca',0],[b,B,'cb',1]].map(([m,n,c,k])=>{const h=el('th',c,n);h.scope='col';h.title=names()[k];h.append(el('small','soft',m?m.file:'No model info'));return h}),el('td'));T.append(H);
 factRows(a,b).forEach(f=>{const r=el('tr'),h=el('th','',FACTS[f.key]||cap(f.key.replace(/_/g,' ')));h.scope='row';const cell=x=>{const d=el('td',x?'':'soft',factText(f.key,x));if(x?.from==='you')d.append(el('small','soft','typed in'));return d};
  const units=f.a&&f.b&&(f.a.unit||'')!==(f.b.unit||'');r.append(h,cell(f.a),cell(f.b),el('td','soft',!f.a||!f.b?'':units?'Different units':f.status==='same'?'Same':f.key==='parameters'?ratio(f.a.value,f.b.value):''));T.append(r)});
 const out=[T,el('p','soft','Read from the model files. An exported file can leave out parts used only in training.')];
 let c=null;try{c=both?compareModels(a,b):{parts:(a||b).parts.map(p=>({a:a?p:null,b:b?p:null,status:'',layers:p.layers.map(x=>({a:a?x:null,b:b?x:null,status:''}))}))}}catch(e){out.push(el('p','',e.message+'.'))}
 if(c?.parts.length){out.push(el('h3','','Structure'));
  const fed=p=>p.inputs?.length?'Takes '+p.inputs.map(i=>i==='input'?'the input':i).join(' and '):null,num1=p=>p.layers.reduce((s,x)=>s+(x.parameters||0),0);
  const card=(p,k)=>{const d=el('span','pc '+(p?'':'gone'));if(!p){d.append(span('soft',both?'None':''));return d}d.append(el('b',k?'cb':'ca',p.id),el('small','soft',`${plural(p.layers.length,'layer')}, ${brief(num1(p))} parameters`));if(fed(p))d.append(el('small','soft',fed(p)));return d};
  c.parts.forEach(p=>{const d=el('details','part'),s=el('summary');const T=tag(p.status);if(p.status==='changed'&&num1(p.a)&&num1(p.a)===num1(p.b))T.append(el('small','soft','Same parameter count'));s.append(card(p.a,0),card(p.b,1),T);d.append(s);d.ontoggle=()=>{if(!d.open||d.children.length>1)return;const L=el('div','ly');p.layers.forEach(r=>{const cell=x=>{const c=span(x?'':'soft',x?layerText(x):p.a&&p.b?'–':'');if(x?.op==='Block'&&x.layers?.length)c.append(el('small','soft',x.layers.map(layerText).join(', ')));if(x?.name)c.append(el('small','soft',String(x.name)));return c};L.append(cell(r.a),cell(r.b),p.a&&p.b&&r.status!=='same'?tag(r.status):span(''))});d.append(L)};out.push(d)});
  const dark=[a,b].map((m,k)=>m&&!m.parts.some(p=>p.inputs?.length)?cmp.sides[k]:null).filter(Boolean);if(dark.length)out.push(el('p','soft',`${dark.join(' and ')}: the file doesn’t say how its parts connect.`));
  if(both)out.push(el('p','soft','Same means the same shape, not the same weights. Two files can also name or merge the same layers differently. A difference here doesn’t show what caused a difference in behaviour.'))}
 box.replaceChildren(...out);box.scrollTop=0}
