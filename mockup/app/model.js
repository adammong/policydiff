// ---------- the models behind the policies
// Lines up two models the way policydiff/policy_info.py does. Keep the two in step.
const FACTS={parameters:'Parameters',training_copies:'Training-only copies',precision:'Precision',inputs:'Inputs',outputs:'Outputs',activations:'Activations',not_counted:'Not counted',quantization:'Quantization',adapter:'Adapter',file_size:'File size',policy_type:'Policy type',cameras:'Image inputs',state_size:'State size',action_size:'Action size',action_chunk:'Actions predicted at once',action_steps:'Actions run per prediction',observation_steps:'Observation steps used',training_steps:'Training steps',planned_training_steps:'Training steps planned',batch_size:'Batch size',dataset:'Dataset',training_time:'Training time'};
const ACTS=['ELU','ReLU','Tanh','SiLU','GELU','LeakyReLU','Sigmoid','Softplus','Mish','Softmax','CELU','SELU'];
const isCount=v=>Number.isInteger(v)&&v>=0,sorted=o=>Array.isArray(o)?o.map(sorted):isObj(o)?Object.fromEntries(Object.keys(o).sort().map(k=>[k,sorted(o[k])])):o;
// The same checks as roles_problem in policydiff/policy_roles.py.
function rolesOk(p){if(p.roles===undefined)return true;const total=p.facts.parameters?.value;
 if(!Array.isArray(p.roles)||Object.hasOwn(p.facts,'adapter')||!p.roles.every(r=>isObj(r)&&['vision','language','world','action','unlabelled'].includes(r.role)&&['file','you'].includes(r.from)&&isCount(r.parameters)&&r.parameters>0))return false;
 return new Set(p.roles.map(r=>r.role+' '+r.from)).size===p.roles.length&&p.roles.reduce((s,r)=>s+r.parameters,0)===total}
function policyOk(p){if(!isObj(p)||!isObj(p.facts)||!Array.isArray(p.parts)||typeof p.file!=='string'||typeof p.format!=='string'||!['string','undefined'].includes(typeof p.output))return false;
 const fact=([k,f])=>{if(!isObj(f)||!['file','config','you'].includes(f.from)||!['string','undefined'].includes(typeof f.unit))return false;const v=f.value;return k==='precision'?isObj(v)&&Object.keys(v).length>0&&Object.values(v).every(isCount):['parameters','inputs','outputs','file_size'].includes(k)?isCount(v):typeof v==='string'||isNum(v)};
 const layers=(L,d=0)=>d<=20&&Array.isArray(L)&&L.every(x=>isObj(x)&&typeof x.op==='string'&&['in','out','parameters','count','depth','directions','rank'].every(k=>!(k in x)||isCount(x[k]))&&(!('layers'in x)||layers(x.layers,d+1)));
 return Object.entries(p.facts).every(fact)&&rolesOk(p)&&p.parts.every(q=>isObj(q)&&typeof q.id==='string'&&layers(q.layers)&&(q.inputs===undefined||Array.isArray(q.inputs)&&q.inputs.every(s=>typeof s==='string')))&&new Set(p.parts.map(q=>q.id)).size===p.parts.length}
const SILENT=['pytorch','safetensors','npz','msgpack','orbax'],OPPOSITES=[['in','out'],['input','output'],['down','up'],['encoder','decoder']];
// What makes two layers alike. quiet: one file can't record activations, so leave them out.
const alikePart=(x,quiet)=>{const{name,layers,...q}=x;if(x.op==='LoRA'&&name!==undefined)q.name=name;if(layers)q.layers=layers.filter(k=>!(quiet&&ACTS.includes(k.op))).map(k=>alikePart(k,quiet));return q};
const layerKey=(x,quiet)=>JSON.stringify(sorted(alikePart(x,quiet)));
const worth=(x,quiet)=>x.op==='Block'?(x.layers||[]).reduce((s,k)=>s+worth(k,quiet),0):ACTS.includes(x.op)?(quiet?0:1):x.parameters?4:1;
// One layer, or one block of a run of blocks, so that a run can be split where the other model differs.
function unitsOf(L,quiet){const total=L.reduce((s,x)=>s+(x.op==='Block'?x.count??1:0),0),out=[];
 for(const x of L){const size=x.parameters||0;if(x.op!=='Block'){out.push({x,n:1,p:size,key:layerKey(x,quiet),worth:worth(x,quiet)});continue}
  const count=x.count??1,split=count&&total<=2000?count:1,{count:c,parameters:q,...rest}=x,one={x,n:Math.floor(count/split),p:Math.floor(size/split),key:layerKey(rest,quiet),worth:worth(x,quiet)};
  out.push({...one,p:one.p+size%split});for(let i=1;i<split;i++)out.push(one)}
 return out}
// The layers a block stands for, written out, as [key, op]. Stops growing after a few hundred.
function flat(x,quiet,out){if(x.op==='Block'){for(let i=0,n=Math.min(x.count??1,500);i<n;i++){const had=out.length;for(const k of x.layers||[]){if(out.length>500)return out;flat(k,quiet,out)}if(out.length===had)break}}// empty blocks, nested with large counts, would take forever
else if(!(quiet&&ACTS.includes(x.op)))out.push([layerKey(x,quiet),x.op]);return out}
// Write layers as blocks where the other model has a block of the same layers, as with one camera against two.
function fold(layers,other,quiet){const blocks=new Map;for(const x of other)if(x.op==='Block'){const want=[];for(const k of x.layers||[])flat(k,quiet,want);const id=want.map(w=>w[0]).sort().join('\n');if(want.length>1&&want.length<=500&&!blocks.has(id))blocks.set(id,want)}
 if(layers.length>2000)return layers;
 for(const want of[...blocks.values()].slice(0,50)){const keys=want.map(w=>w[0]),ops=want.map(w=>w[1]).sort().join();
  const end=i=>{const got=[];let j=i;while(j<layers.length&&got.length<want.length)flat(layers[j++],quiet,got);if(got.length!==want.length||j-i===1&&layers[i].op==='Block')return null;
   const left=[...keys];for(const[k]of got){const at=left.indexOf(k);if(at>=0)left.splice(at,1)}
   // Nearly the same is enough for a long block: one size may differ between the two models.
   if(left.length&&(want.length<8||left.length*4>want.length||got.map(w=>w[1]).sort().join()!==ops))return null;
   while(quiet&&j<layers.length&&ACTS.includes(layers[j].op))j++;return j};
  const out=[],run=(i,j)=>layerKey({op:'',layers:layers.slice(i,j)},quiet);
  for(let i=0;i<layers.length;){const first=end(i);let j=first,runs=0,last=i;while(j!==null){runs++;last=j;j=end(last);if(j!==null&&run(last,j)!==run(i,first))j=null}
   // One copy of a few layers proves little, unless it is all there is.
   if(runs&&(runs>1||want.length>=8||i===0&&last===layers.length)){out.push({op:'Block',count:runs,layers:layers.slice(i,first),parameters:layers.slice(i,last).reduce((s,x)=>s+(x.parameters||0),0)});i=last}else out.push(layers[i++])}
  layers=out}
 return layers}
function table(a,b,quiet,seen){if(a.length*b.length>4e6)throw Error('These models have too many layers to line up');const best=Array.from({length:a.length+1},()=>new Int32Array(b.length+1));
 const score=(i,j)=>{const u=a[i],v=b[j],x=u.x,y=v.x;if(u.key===v.key)return u.worth;
  if(x.op==='Block'&&y.op==='Block'){const id=u.key+'\n'+v.key;if(!seen.has(id))seen.set(id,Math.max(table(unitsOf(x.layers||[],quiet),unitsOf(y.layers||[],quiet),quiet,seen).best[0][0],1));return seen.get(id)}
  return x.op===y.op?1:(x.op==='LoRA'||y.op==='LoRA')&&x.in===y.in&&x.out===y.out?1:0};
 for(let i=a.length-1;i>=0;i--)for(let j=b.length-1;j>=0;j--){const s=score(i,j);best[i][j]=Math.max(best[i+1][j],best[i][j+1],s?best[i+1][j+1]+s:0)}
 return{best,score}}
const before=(A,B)=>{for(let i=0;i<Math.min(A.length,B.length);i++)if(A[i].key!==B[i].key)return A[i].key<B[i].key;return A.length<B.length};
// Lines up two lists block by block. alike is from 0 to 1; both tells near-ties apart.
function alignLayers(a,b,quiet){let ua=unitsOf(fold(a,b,quiet),quiet),ub=unitsOf(fold(b,a,quiet),quiet);const swap=before(ub,ua);if(swap)[ua,ub]=[ub,ua];// one way round, so that swapping A and B mirrors the result
 const{best,score}=table(ua,ub,quiet,new Map);let rows=[],i=0,j=0;
 while(i<ua.length||j<ub.length){if(i<ua.length&&j<ub.length&&score(i,j)&&best[i][j]===best[i+1][j+1]+score(i,j))rows.push([ua[i++],ub[j++]]);else if(i<ua.length&&(j===ub.length||best[i][j]===best[i+1][j]))rows.push([ua[i++],null]);else rows.push([null,ub[j++]])}
 if(swap)rows=rows.map(([x,y])=>[y,x]);const ta=ua.reduce((s,u)=>s+u.worth,0),tb=ub.reduce((s,u)=>s+u.worth,0);
 return{rows,alike:best[0][0]/Math.max(ta,tb,1),both:2*best[0][0]/Math.max(ta+tb,1)}}
// Files that list layers by name only can hold the same layers in another order, so identical ones are paired first.
function anyOrder(rows){const spare=[new Map,new Map],moved=new Map,taken=[new Set,new Set];
 rows.forEach((row,n)=>{if(row[0]&&row[1]&&row[0].key===row[1].key)return;for(const side of[0,1]){if(!row[side])continue;const key=row[side].key,m=spare[1-side].get(key)?.shift();
  if(m===undefined){if(!spare[side].has(key))spare[side].set(key,[]);spare[side].get(key).push(n)}else{const pair=side?[rows[m][0],row[1]]:[row[0],rows[m][1]];if(!moved.has(m))moved.set(m,[]);moved.get(m).push({n,ids:pair.map(u=>u.key).sort(),pair});taken[side].add(n);taken[1-side].add(m)}}});// the pair goes where the first of the two was
 const cmp=(p,q)=>p<q?-1:p>q?1:0;
 return rows.flatMap((row,n)=>{const left=[0,1].map(k=>taken[k].has(n)?null:row[k]);return[...(moved.get(n)||[]).sort((p,q)=>p.n-q.n||cmp(p.ids[0],q.ids[0])||cmp(p.ids[1],q.ids[1])).map(e=>e.pair),...(left[0]||left[1]?[left]:[])]})}
const status=(x,y,same)=>!y?'only in A':!x?'only in B':same?'same':'changed';
// Puts neighbouring blocks that line up the same way back together, extra copies included.
// the inner layers too: blocks alike but for an activation stay apart, so that none is hidden
function runsOf(rows){const kind=r=>JSON.stringify(r.map(s=>s.length?[s[0].key,sorted(s[0].x.layers||null)]:null)),block=u=>u.x.op==='Block';
 // one-sided copies of the block that a two-sided run already holds
 const extra=(more,run)=>{const one=[0,1].filter(k=>more[k].length);return one.length===1&&run.every(s=>s.length)&&[...more,...run].every(s=>s.slice(0,1).every(block))&&kind([more[one[0]]])===kind([run[one[0]]])};
 const out=[],join=(p,q)=>[0,1].forEach(k=>{for(const u of q[k])p[k].push(u)});
 for(const[x,y]of rows){const run=[x?[x]:[],y?[y]:[]],last=out[out.length-1];if(last&&kind(last)===kind(run)&&[x,y].every(u=>!u||block(u)))join(last,run);else out.push(run)}
 const done=[];for(const run of out){const last=done[done.length-1];if(last&&(extra(run,last)||extra(last,run)))join(last,run);else done.push(run)}
 return done}
function sideOf(U){if(!U.length)return null;const x=U[0].x;if(x.op!=='Block')return x;const count=U.reduce((s,u)=>s+u.n,0),size=U.reduce((s,u)=>s+u.p,0);
 return count===(x.count??1)&&size===(x.parameters||0)?x:{...x,count,...('parameters'in x?{parameters:size}:{})}}
// Whether two layers are the same but for a size that one file doesn't give.
const alikeUnsized=(x,y)=>{if(x.op==='Block'||'parameters'in x==='parameters'in y)return false;const[a,b]=[x,y].map(({parameters,...q})=>layerKey(q));return a===b&&['in','out','shape'].some(k=>k in x)};
// How often each in and out size appears, blocks written out: of the LoRA layers, or of the others.
const shapesOf=(L,lora,times=1,out=new Map)=>{for(const x of L){if(x.op==='Block')shapesOf(x.layers||[],lora,times*(x.count??1),out);else if('in'in x&&'out'in x&&(x.op==='LoRA')===lora){const k=x.in+' '+x.out;out.set(k,(out.get(k)||0)+times)}}return out};
// Whether the file holds weights that couldn't be read, so that its layers aren't all listed.
const unreadWeights=p=>{const q=factOf(p,'quantization')?.value;return!factOf(p,'parameters')&&(!!factOf(p,'not_counted')||typeof q==='string'&&q.includes("aren't counted"))};
// Whether the adapter's side holds a LoRA for a layer the whole model holds. adapter is its side, or null.
const added=(x,y,adapter)=>{if(adapter==null)return false;const[whole,lora]=adapter?[x,y]:[y,x];return lora.op==='LoRA'&&whole.op!=='LoRA'&&whole.in===lora.in&&whole.out===lora.out};
// Whether all that differs is what an adapter adds, or leaves to the whole model.
const onlyAdds=(rows,adapter)=>adapter!=null&&rows.some(r=>r.status==='added')&&rows.every(r=>['same','not recorded','added',adapter?'only in A':'only in B'].includes(r.status));
function layerRows(a,b,quiet,ordered,silent,adapter){let lined=alignLayers(a,b,quiet).rows;if(!ordered)lined=anyOrder(lined);
 return runsOf(lined).map(([U,V])=>{const x=sideOf(U),y=sideOf(V),more={};let s;
  if(!x||!y)s=silent[y?0:1]&&ACTS.includes((x||y).op)?'not recorded':status(x,y,false);
  else if(x.op==='Block'&&y.op==='Block'){const inner=U[0].key!==V[0].key?layerRows(x.layers||[],y.layers||[],quiet,ordered,silent,adapter):[],differ=inner.some(r=>r.status!=='same'&&r.status!=='not recorded'),m=x.count??1,n=y.count??1;if(differ)more.layers=inner;if(m!==n)more.note=`${m} vs ${n} blocks`;s=differ||m!==n?'changed':'same';if(differ&&m===n&&onlyAdds(inner,adapter))s='added'}
  else s=added(x,y,adapter)?'added':status(x,y,U[0].key===V[0].key||alikeUnsized(x,y));
  return{a:x,b:y,status:s,...more}})}
// How alike two part names are, from 0 to 1, or -1 for opposites such as mlp_in and mlp_out.
function nameAlike(x,y){const words=s=>new Set(s.toLowerCase().split(/[._ ]+/).filter(Boolean)),wx=words(x),wy=words(y);
 for(const[one,two]of OPPOSITES)for(const[p,q]of[[one,two],[two,one]])if(wx.has(p)&&!wy.has(p)&&wy.has(q)&&!wx.has(q))return-1;
 const tail=s=>s.includes('.')?s.slice(s.indexOf('.')+1):'',ex=tail(x),ey=tail(y);
 if(ex&&(ex===y||ex===ey)||ey&&ey===x)return .9;// the same part under another prefix
 const shared=[...wx].filter(w=>wy.has(w)).length;return shared/Math.max(wx.size+wy.size-shared,1)}
// Whether two parts could be one that changed size: mostly the same types, taking or giving the same size.
function widened(x,y){const[a,b]=[x,y].map(p=>{const out=[];p.layers.forEach(l=>flat(l,true,out));return out}),left=b.map(w=>w[1]);for(const[,op]of a){const at=left.indexOf(op);if(at>=0)left.splice(at,1)}
 if(2*(b.length-left.length)<Math.max(a.length,b.length,1))return false;
 const sizes=p=>['in','out'].map(k=>p.layers.filter(z=>k in z).map(z=>z[k])),[xi,xo]=sizes(x),[yi,yo]=sizes(y);
 return xi.length>0&&xi[0]===yi[0]||xo.length>0&&xo[xo.length-1]===yo[yo.length-1]}
function compareModels(a,b){const pa=[...a.parts],pb=[...b.parts],pairs=[],silent=[SILENT.includes(a.format),SILENT.includes(b.format)],quiet=silent.includes(true),take=(x,y)=>{pairs.push([x,y]);pa.splice(pa.indexOf(x),1);pb.splice(pb.indexOf(y),1)};
 for(const x of[...pa]){const y=pb.find(p=>p.id===x.id);if(y)take(x,y)}
 // takes the most alike pairs first, judged by name and then by layers
 const best=(enoughName,enough)=>{const found=[];pa.forEach((x,i)=>pb.forEach((y,j)=>{const name=nameAlike(x.id,y.id);if(name<enoughName)return;const{alike,both}=alignLayers(x.layers,y.layers,quiet);if(alike>=enough)found.push({r:[...(enoughName>0?[name,both]:[both,name]),-i-j,-Math.abs(i-j)],ids:[x.id,y.id].sort(),x,y})}));
  const cmp=(p,q)=>p<q?-1:p>q?1:0;found.sort((p,q)=>{for(let k=0;k<4;k++)if(p.r[k]!==q.r[k])return q.r[k]-p.r[k];return cmp(q.ids[0],p.ids[0])||cmp(q.ids[1],p.ids[1])}).forEach(({x,y})=>{if(pa.includes(x)&&pb.includes(y))take(x,y)})};
 const lora=[a,b].map(p=>Object.hasOwn(p.facts,'adapter')),adapter=lora[0]===lora[1]?null:lora[1]?1:0;
 // An adapter's names are often cut short, so go by the one part its layers fit.
 if(adapter!=null)for(const x of[...(adapter?pb:pa)]){const need=[...shapesOf(x.layers,true)].filter(([,n])=>n);let fits=(adapter?pa:pb).filter(y=>{const have=shapesOf(y.layers,false);return need.length&&need.every(([k,n])=>(have.get(k)||0)>=n)});
  if(fits.length>1)fits=fits.filter(y=>y.id.startsWith(x.id+'.')||nameAlike(x.id,y.id)>0);if(fits.length===1)adapter?take(fits[0],x):take(x,fits[0])}
 const many=L=>L.reduce((s,p)=>s+p.layers.length,0),big=many(pa)*many(pb)>4e6;if(!big)best(.6,.25);// names that nearly match
 for(const[role,enough]of[[(m,p)=>p.id===m.output,.3],[(m,p)=>p.inputs?.length===1&&p.inputs[0]==='input',.5]]){const x=pa.find(p=>role(a,p)),y=pb.find(p=>role(b,p));if(x&&y&&nameAlike(x.id,y.id)>=0&&alignLayers(x.layers,y.layers,quiet).alike>=enough)take(x,y)}
 if(!big)best(0,.5);
 if(pa.length===1&&pb.length===1&&nameAlike(pa[0].id,pb[0].id)>=0&&widened(pa[0],pb[0]))take(pa[0],pb[0]);// nothing else could match either of them
 const order=a.parts.map(x=>[x,pairs.find(p=>p[0]===x)?.[1]||null]);b.parts.forEach((y,n)=>{if(pairs.some(p=>p[1]===y))return;const prev=b.parts[n-1];order.splice(n?order.findIndex(p=>p[1]===prev)+1:0,0,[null,y])});
 const twin=new Map(pairs.map(([x,y])=>[x.id,y.id])),notes=new Set,parts=order.map(([x,y])=>{const fed=!!(x?.inputs?.length&&y?.inputs?.length)&&[...new Set(x.inputs.map(i=>twin.get(i)??i))].sort().join('\0')!==[...new Set(y.inputs)].sort().join('\0');
  const layers=layerRows(x?.layers||[],y?.layers||[],quiet,!(x&&y)||!!(x.inputs?.length&&y.inputs?.length),silent,adapter);
  if(x&&y)for(const r of layers){const z=r.a||r.b;if(r.status.startsWith('only')&&z.op==='Embedding'&&[x,y].every(p=>p.layers.some(w=>w.op==='Linear'&&w.in===z.out&&w.out===z.in)))notes.add(`Only one file stores an Embedding of ${z.in} x ${z.out}, the size of an output layer in both. Some files save one shared weight twice; names and sizes can't tell whether this is one.`)}
  let s=status(x,y,!fed&&layers.every(r=>r.status==='same'||r.status==='not recorded'));if(s==='changed'&&!fed&&onlyAdds(layers,adapter))s='added';
  return{a:x,b:y,status:s,fed,layers}});
 const facts=factRows(a,b);if(silent[0]&&silent[1]&&!facts.some(f=>f.key==='activations'))notes.add("Neither file records activations or the order layers run in, so differences in those can't be seen.");
 const partial=unreadWeights(a)||unreadWeights(b);if(partial)notes.add('Some weights can’t be read, so a layer shown in only one file may be in both.');
 const same=regrouped(a,b,parts,quiet);if(same)notes.add('Both files hold the same layers, grouped or ordered differently, so the parts don’t line up one to one.');
 return{facts,parts,notes:[...notes],regrouped:same,partial}}
// How many layers both hold, if they are the very same but don't line up. 0 otherwise.
function regrouped(a,b,parts,quiet){if(!parts.some(p=>p.layers.some(r=>r.status!=='same'&&r.status!=='not recorded')))return 0;
 const bag=P=>{const out=new Map,add=(L,times)=>{for(const x of L){if(x.op==='Block')add(x.layers||[],times*(x.count??1));else if(!(quiet&&ACTS.includes(x.op))){const k=layerKey(x,quiet);out.set(k,(out.get(k)||0)+times)}}};P.forEach(q=>add(q.layers,1));return out};
 const more=(p,q)=>[...p].some(([k,v])=>v>(q.get(k)||0)),bags=[a,b].map(p=>bag(p.parts));
 const[m,n]=[a,b].map(sizeOf);if(more(...bags)||more(bags[1],bags[0])||m!=null&&n!=null&&m!==n)return 0;
 // Parts of one name that each hold something the other doesn't have really differ: an actor and critic that swapped sizes.
 const both=a.parts.filter(p=>b.parts.some(q=>q.id===p.id)),all=both.length===a.parts.length&&both.length===b.parts.length;
 for(const p of both){const x=bag([p]),y=bag([b.parts.find(q=>q.id===p.id)]),l=more(x,y),r=more(y,x);if(l&&r||all&&(l||r))return 0}
 return[...bags[0].values()].reduce((s,v)=>s+v,0)}
function factsOf(p){if(!p)return{};const names=new Set,walk=L=>L.forEach(x=>{if(ACTS.includes(x.op))names.add(x.op);walk(x.layers||[])});p.parts.forEach(q=>walk(q.layers));return{...(names.size?{activations:{value:[...names].join(', '),from:'file'}}:{}),...p.facts}}
function factRows(a,b){const A=factsOf(a),B=factsOf(b),own=k=>Object.hasOwn(A,k)||Object.hasOwn(B,k),keys=[...Object.keys(FACTS).filter(k=>own(k)||k==='training_steps'),...new Set([...Object.keys(A),...Object.keys(B)].filter(k=>!Object.hasOwn(FACTS,k)))],set=v=>String(v).split(', ').sort().join(', ');
 return keys.map(k=>{const x=Object.hasOwn(A,k)?A[k]:null,y=Object.hasOwn(B,k)?B[k]:null,same=x&&y&&(k==='activations'?set(x.value)===set(y.value):factText(k,x)===factText(k,y)&&(k==='precision'||x.value===y.value&&(x.unit||'')===(y.unit||'')));
  const unrecorded=k==='activations'&&(!x&&SILENT.includes(a?.format)||!y&&SILENT.includes(b?.format)),s=unrecorded?'not recorded':x||y?status(x,y,same):'not provided',lora=[A,B].map(f=>Object.hasOwn(f,'adapter'));
  const note=(k==='parameters'||k==='file_size')&&s==='changed'&&(lora[0]||lora[1])?lora[0]&&lora[1]?'both are adapters':'one is an adapter':'';
  return{key:k,a:x,b:y,status:s,...(note?{note}:{})}})}
const whole=v=>{if(v&&Math.abs(v)<1e-3){const[d,e]=v.toExponential(2).split('e');return`${+d}e${+e}`}return v.toLocaleString('en-US',{maximumFractionDigits:6})},brief=v=>v>=999.5e6?+(Math.max(v,1e9)/1e9).toPrecision(3)+'B':v>=999500?+(Math.max(v,1e6)/1e6).toPrecision(3)+'M':v>=1e4?Math.round(v/1e3)+'K':whole(v);
// Short texts for two counts, with a digit more if needed to tell them apart. null if they still look alike.
const briefs=(x,y)=>{const p=[brief(x),brief(y)];if(x===y||p[0]!==p[1])return p;const u='BM'.includes(p[0].slice(-1))?p[0].slice(-1):'K',q=[x,y].map(v=>(v/{B:1e9,M:1e6,K:1e3}[u]).toPrecision(4)+u);return q[0]!==q[1]?q:null};
const share=(c,t)=>{const p=Math.floor(c/t*100+.5);return c&&!p?'<1%':p===100&&c<t?'>99%':p+'%'};
function factText(k,f){if(!f)return'Not provided';const v=f.value;if(k==='precision'){const t=Object.values(v).reduce((s,n)=>s+n,0)||1,e=Object.entries(v).sort((p,q)=>q[1]-p[1]||(p[0]<q[0]?-1:1));return e.map(([n,c])=>e.length>1?`${n} ${share(c,t)}`:n).join(', ')}
 if(k==='file_size'){const[s,u]=[[1e9,'GB'],[1e6,'MB'],[1e3,'KB'],[1,'bytes']].find(([s])=>v>=s||s===1);return(s===1?v:(v/s).toFixed(1))+' '+u}
 return(typeof v==='number'?whole(v):v)+(f.unit?' '+f.unit:'')}
function layerText(x){if(!x)return'';if(x.op==='Block')return`${plural(x.count??1,'block')} of ${plural(x.layers?.length||0,'layer')}`;
 return x.op+('in'in x?` ${x.in} → ${x.out??'?'}`:'out'in x?' '+x.out:Array.isArray(x.shape)?' '+(x.shape.join(' × ')||1):'')+(Array.isArray(x.kernel)?`, kernel ${x.kernel.join('×')}`:'')+('rank'in x?`, rank ${x.rank}`:'')+('depth'in x?`, ${x.depth} deep`:'')+(x.directions===2?', both directions':'')}
// Layers with every block written out, so that a stack of 28 blocks doesn't read as one layer.
const deep=L=>L.reduce((s,x)=>s+(x.op==='Block'?(x.count??1)*deep(x.layers||[]):1),0);
// ---------- the summary: how big, which jobs, what the configs say
// policydiff/policy_info.py writes the same sentences. Keep the two in step.
const JOBS={vision:'Vision',language:'Language',world:'World prediction',action:'Action',unlabelled:'Not labelled in the file'};
const SETUP=['policy_type','cameras','state_size','action_size','action_chunk'];
const factOf=(p,k)=>p&&Object.hasOwn(p.facts,k)?p.facts[k]:null,sizeOf=p=>factOf(p,'parameters')?.value??null;
// Parameters per job, in the order of JOBS. null unless the entries add up to the parameter count.
function rolesOf(p){const total=sizeOf(p);if(!p||!Array.isArray(p.roles)||!total||factOf(p,'adapter'))return null;const all={},typed={};let sum=0;
 for(const r of p.roles){if(!isObj(r)||!Object.hasOwn(JOBS,r.role)||!isCount(r.parameters)||!['file','config','you'].includes(r.from))return null;all[r.role]=(all[r.role]||0)+r.parameters;sum+=r.parameters;if(r.from==='you')typed[r.role]=(typed[r.role]||0)+r.parameters}
 return sum===total?Object.keys(JOBS).filter(k=>all[k]).map(k=>({role:k,n:all[k],typed:typed[k]||0,share:all[k]/total,text:share(all[k],total)})):null}
const listed=w=>w.length<2?w.join(''):w.slice(0,-1).join(', ')+' and '+w.at(-1),jobWords=(r,typed)=>listed(r.map(k=>JOBS[k].toLowerCase()+(typed.has(k)?typed.get(k)?' (typed in)':' (partly typed in)':'')));
const some=(n,w)=>n===1?w:w+'s',amount=n=>`${brief(n)} ${some(n,'parameter')}`;
const labelled=R=>R.filter(r=>r.role!=='unlabelled').map(r=>r.role),greyOf=R=>R.find(r=>r.role==='unlabelled')?.share||0;
const firstJob=r=>Object.keys(JOBS).indexOf(r[0]);
function sizeLine(P,N){const n=P.map(sizeOf),ad=P.map(p=>!!factOf(p,'adapter'));
 if(P.length===1)return ad[0]?`${N[0]}’s file is an adapter, so it holds only part of a model.`:n[0]==null?`${N[0]}’s size isn’t known.`:`${N[0]} has ${amount(n[0])}.`;
 if(ad[0]&&ad[1])return'Both files are adapters, which hold only part of a model, so sizes aren’t compared.';
 if(ad[0]||ad[1])return`${N[ad[0]?0:1]}’s file is an adapter, which holds only part of a model, so sizes aren’t compared.`;
 if(n[0]==null&&n[1]==null)return'Neither size is known.';
 if(n[0]==null||n[1]==null){const k=n[0]==null?1:0;return`${N[k]} has ${amount(n[k])}; ${N[1-k]}’s size isn’t known.`}
 if(n[0]===n[1])return`Both have ${amount(n[0])}.`;
 const big=n[0]>n[1]?0:1,r=n[big]/n[1-big];
 if(!n[1-big])return`${N[big]} has ${amount(n[big])} and ${N[1-big]} has 0.`;
 if(r>=2)return`${N[big]} is ${times(r)} times as large.`;
 return r-1<.005?'Their sizes are under 1% apart.':`${N[big]} is ${Math.floor((r-1)*100+.5)}% larger.`}
// The parts only the larger file holds, when everything else is the same size and they are most of the gap.
function heldByOne(P,N){const n=P.map(sizeOf);if(P.length!==2||n[0]==null||n[1]==null||n[0]===n[1]||P.some(p=>factOf(p,'adapter')))return[];
 let rows;try{rows=compareModels(P[0],P[1]).parts}catch{return[]}
 const big=n[0]>n[1]?0:1,parts=P.map(p=>new Map(p.parts.map(q=>[q.id,q.layers]))),size=L=>L.every(x=>'parameters'in x||ACTS.includes(x.op))?L.reduce((s,x)=>s+(x.parameters||0),0):null;
 const extra=[];let shared=0;
 for(const[i,row]of rows.entries()){const ids=[row.a,row.b].map(q=>q?.id??null),found=ids.map((id,k)=>id===null?null:size(parts[k].get(id)));
  if(ids.some((id,k)=>id!==null&&found[k]===null))return[];
  if(!ids.includes(null)){if(found[0]!==found[1])return[];shared+=found[0]}
  else if(ids[big]===null){if(found[1-big])return[]}
  // "other" is the weights outside any part, so name them instead.
  else if(found[big]){const own=ids[big]==='other'?parts[big].get('other').filter(x=>'name'in x).map(x=>String(x.name)):[];extra.push({n:found[big],i,w:own.length?listed(own.slice(0,3)):ids[big]})}}
 const held=extra.reduce((s,e)=>s+e.n,0),gap=n[big]-n[1-big];if(!shared||!(gap/2<=held&&held<=gap*1.5))return[];
 let w=extra.sort((p,q)=>q.n-p.n||p.i-q.i).map(e=>e.w);if(w.length>3)w=[...w.slice(0,3),`${w.length-3} more`];
 return[`Most of the difference is in parts only ${N[big]} holds: ${listed(w)}.`]}
// "Only" is said of labels, since a part that isn't labelled could do any job.
// A job under 1% of a model is left to the table: it is too small to call a part of it.
function jobLines(P,N){const R=P.map(rolesOf),E=R.map(r=>r&&labelled(r)),F=R.map(r=>r&&r.filter(x=>x.role!=='unlabelled'&&x.share>=.01).map(x=>x.role)),typed=R.map(r=>new Map((r||[]).filter(x=>x.typed).map(x=>[x.role,x.typed===x.n])));
 const have=(k,r)=>`${N[k]} has ${jobWords(r,typed[k])} parts.`,none=k=>`Nothing in ${N[k]} is labelled by job.`;
 // Say so where a person's labels count but no job named above carries the mark.
 const marked=out=>{const who=N.filter((_,k)=>typed[k]?.size);return out.some(t=>t.includes('typed'))||!who.length||!out.length?out:[...out,`Some labels in ${listed(who)} were typed in.`]};
 if(P.length===1||!R[0]||!R[1]){const k=R[0]?0:1;return!R[k]?[]:marked(F[k].length?[have(k,F[k])]:E[k].length?[]:[none(k)])}
 if(!E[0].length||!E[1].length){const k=E[0].length?0:1;return marked(E[k].length?[...(F[k].length?[have(k,F[k])]:[]),none(1-k)]:['Nothing in either file is labelled by job.'])}
 const grey=R.map(greyOf),much=grey.map(g=>g>.2),greyed=R.map(r=>r.find(q=>q.role==='unlabelled')?.text||'0%'),any=new Map([...typed[0].keys(),...typed[1].keys()].map(k=>[k,!!(typed[0].get(k)&&typed[1].get(k))]));
 const both=F[0].filter(r=>F[1].includes(r)),own=[0,1].map(k=>({k,r:F[k].filter(r=>!E[1-k].includes(r))})).filter(o=>o.r.length).sort((p,q)=>firstJob(p.r)-firstJob(q.r));
 const out=both.length?[`Both have ${jobWords(both,any)} parts.`]:[],told=new Set;// models whose unlabelled share is already given
 for(const{k,r}of own){if(much[1-k]){told.add(1-k);out.push(`${N[k]} has parts labelled ${jobWords(r,typed[k])}; ${N[1-k]} may have them too, as ${greyed[1-k]} of it isn’t labelled.`)}else out.push(both.length?`Only ${N[k]} has parts labelled ${jobWords(r,typed[k])}.`:have(k,r))}
 if(much[0]&&much[1])return marked([...out,'Much of both isn’t labelled in the file, so shares aren’t compared.']);
 if(much[0]||much[1]){const k=much[0]?0:1;return marked([...out,told.has(k)?'So shares aren’t compared.':`${greyed[k]} of ${N[k]} isn’t labelled in the file, so shares aren’t compared.`])}
 // A share is only called larger if the other model's unlabelled weights couldn't close the gap.
 let best=null;for(const role of both){const v=R.map(r=>r.find(q=>q.role===role)),hi=v[0].share>v[1].share?0:1,d=v[hi].share-v[1-hi].share;if(d>=.05&&d>grey[1-hi]+1e-9&&(!best||d>best.d+1e-9))best={d,role,hi,v}}
 if(best)out.push(`${JOBS[best.role]} is a larger share of ${N[best.hi]} (${best.v[best.hi].text} vs ${best.v[1-best.hi].text}${any.size?', counting typed-in labels':''}).`);return marked(out)}
// How many cameras a list such as "top (3 x 96 x 96), wrist (3 x 96 x 96)" names, or null if it isn't one.
const cameraCount=v=>{if(typeof v!=='string')return null;const items=v.split(/(?<=\)), /);return items.every(c=>/^[^()]+ \([^()]*\)$/.test(c))?items.length:null};
const given=(f,text)=>(text??(typeof f.value==='number'?whole(f.value):f.value)+(f.unit?' '+f.unit:''))+(f.from==='you'?' (typed in)':'');
function setupLines(P){return SETUP.flatMap(k=>{const label=FACTS[k],f=P.map(p=>factOf(p,k));if(f.some(x=>!x))return[];
 if(k==='cameras'){const c=f.map(x=>cameraCount(x.value));if(f.length===1)return c[0]?[`${label}: ${given(f[0],c[0])}.`]:[];
  if(f[0].value===f[1].value)return[];if(c[0]&&c[1])return[c[0]===c[1]?`Image inputs differ, ${c[0]} each.`:`${label}: ${given(f[0],c[0])} vs ${given(f[1],c[1])}.`];return['Image inputs differ.']}
 if(f.length===2&&given({...f[0],from:''})===given({...f[1],from:''}))return[];
 return[`${label}: ${f.map(x=>given(x)).join(' vs ')}.`]}).concat(stepLine(P))}
function stepLine(P){const f=P.map(p=>factOf(p,'training_steps'));return f.length===2&&f[0]&&f[1]&&f[0].unit&&f[0].unit===f[1].unit&&f[0].value!==f[1].value?[`${FACTS.training_steps}: ${f.map(x=>given(x)).join(' vs ')}.`]:[]}
// All the parts in the order data goes through them, if the file records one single line from input to output.
function runOrder(p){const inputs=q=>JSON.stringify(q.inputs??null);
 if(p.parts.length===1)return['null','["input"]'].includes(inputs(p.parts[0]))?p.parts:null;
 if(SILENT.includes(p.format))return null;
 const left=[...p.parts],order=[];let fed='input';
 while(left.length){const found=left.filter(q=>inputs(q)===JSON.stringify([fed]));if(found.length!==1)return null;left.splice(left.indexOf(found[0]),1);order.push(found[0]);fed=found[0].id}
 return p.output===undefined||p.output===fed?order:null}
// The widths of a model that is one plain stack of linear layers, from its input to its output, such as "270 → 128 → 19".
function chain(p){const order=runOrder(p);if(!order)return null;const w=[];
 for(const x of order.flatMap(q=>q.layers)){if(ACTS.includes(x.op))continue;if(x.op!=='Linear'||!x.in||!x.out||w.length&&w.at(-1)!==x.in||SILENT.includes(p.format)&&x.in===x.out)return null;if(!w.length)w.push(x.in);w.push(x.out)}
 const[i,o]=['inputs','outputs'].map(k=>factOf(p,k)?.value);
 return w.length>1&&w.length<9&&(i==null||i===w[0])&&(o==null||o===w.at(-1))?w.map(whole).join(' → '):null}
function shapeLines(P,N){const out=[];for(const[k,label,verb]of[['inputs','Inputs','take'],['outputs','Outputs','give']]){const v=P.map(p=>factOf(p,k)?.value);if(v.some(x=>x==null))continue;
  out.push(v.length===1?`${label}: ${whole(v[0])}.`:v[0]===v[1]?`Both ${verb} ${whole(v[0])} ${some(v[0],k.slice(0,-1))}.`:`${label}: ${whole(v[0])} vs ${whole(v[1])}.`)}
 const c=P.map(chain);if(c.length===2&&c[0]&&c[1])out.push(c[0]===c[1]?`Layer widths in both: ${c[0]}.`:`Layer widths: ${c[0]} vs ${c[1]}.`);else c.forEach((w,k)=>{if(w)out.push(`Layer widths in ${N[k]}: ${w}.`)});return out}
// Up to two lines: size and jobs, then what differs in the set-up. Either policy may be missing.
function summaryText(a,b,names){const has=[a,b].map((p,k)=>p?k:null).filter(k=>k!=null),P=has.map(k=>[a,b][k]),N=has.map(k=>names[k]);if(!P.length)return[];
 const plain=P.every(p=>!labelled(rolesOf(p)||[]).length);
 return[[sizeLine(P,N),...heldByOne(P,N),...jobLines(P,N)].join(' '),[...setupLines(P),...(plain?shapeLines(P,N):[])].join(' ')].filter(Boolean)}
// How many layers, or blocks, are the same, changed or in one model only.
function layerCounts(c,names){const n={};let blocks=false;for(const p of c.parts)for(const r of p.layers){n[r.status]=(n[r.status]||0)+1;if((r.a||r.b).op==='Block')blocks=true}
 if(c.partial)return{n,line:'Layers can’t be counted side by side, because some weights can’t be read'};
 let items=[['same','same'],['changed','changed'],['added','with adapter layers added'],['only in A','only in '+names[0]],['only in B','only in '+names[1]]].filter(([k])=>n[k]).map(([k,w])=>n[k].toLocaleString('en-US')+' '+w);
 if(c.regrouped){items=[`the same ${c.regrouped.toLocaleString('en-US')} in both, grouped or ordered differently`];blocks=false}
 const u=n['not recorded'];if(u)items.push(`${u.toLocaleString('en-US')} ${some(u,'activation')} not recorded`);// only activations are ever unrecorded
 return{n,line:items.length?(blocks?'Layers and blocks: ':'Layers: ')+items.join(' · '):''}}
// One bar per model, all as wide as each other, with a thin one for total size, then the same numbers as a table that doesn't need colour.
const SHORT={vision:'Vision',language:'Language',world:'World prediction',action:'Action',unlabelled:'Not labelled'};
const typedNote=r=>!r.typed?'':r.typed===r.n?' (typed in)':' (partly typed in)';
function jobGraph(P,names,cls){const R=P.map(rolesOf);if(!R.some(Boolean))return[];
 const role=(e,r)=>{e.setAttribute('role',r);return e},n=P.map(sizeOf),short=n[0]!=null&&n[1]!=null&&briefs(...n)||n.map(v=>v==null?null:brief(v));
 // Total size is only compared between two whole models whose sizes are known.
 const sized=P.every(p=>p&&!factOf(p,'adapter'))&&n.every(v=>v>0);
 const g=el('div','jobs'),swatch=k=>{const i=el('i','sw j-'+k);i.setAttribute('aria-hidden','true');return i};
 P.forEach((p,k)=>{const row=el('div','jr');let bar;
  if(R[k]){bar=el('div','bar');bar.setAttribute('role','img');bar.setAttribute('aria-label',`${names[k]}: `+R[k].map(r=>`${JOBS[r.role]} ${r.text}${typedNote(r)}`).join(', '));
   for(const r of R[k]){const i=el('i','j-'+r.role+(r.typed?' typed':'')),t=el('span');i.style.flexGrow=r.share;i.title=`${JOBS[r.role]}: ${r.text}, ${brief(r.n)}${typedNote(r)}`;t.append(el('b','',SHORT[r.role]+' '),r.text);if(r.typed)t.append(el('em','',r.typed===r.n?' typed':' part typed'));i.append(t);bar.append(i)}}
  else bar=el('div','nobar soft',!p?'No model info':factOf(p,'adapter')?'No split by job for an adapter':'No split by job');
  row.append(el('b',cls[k],names[k]),bar,el('span','tot',short[k]??(p?'Size not known':'')));
  if(sized){const part=n[k]/Math.max(...n),size=el('div','size');size.setAttribute('aria-hidden','true');
   // Under half a percent of the width is less than two pixels on a phone, so say so instead of drawing it.
   if(part<.005)size.append(el('small','soft','Total size: too small to draw to scale'));else{const i=el('i');i.style.width=part*100+'%';size.append(i)}row.append(size)}
  g.append(row)});
 if(sized)g.append(el('p','soft scale','Thin lines compare total size, to scale.'));
 const T=role(el('div','jt'),'table'),line=(cells)=>{const r=role(el('div','jl'),'row');r.append(...cells);T.append(r)};T.setAttribute('aria-label','Share of parameters by job');
 line([role(el('span','soft','Job'),'columnheader'),...names.map((x,k)=>role(el('span',cls[k],x),'columnheader'))]);
 for(const job of Object.keys(JOBS)){if(!R.some(r=>r?.some(q=>q.role===job)))continue;const head=role(el('span'),'rowheader');head.append(swatch(job),JOBS[job]);
  line([head,...R.map(r=>{const q=r?.find(q=>q.role===job),d=role(el('span',q?'':'soft',q?`${q.text} · ${brief(q.n)}`:!r?'–':job==='unlabelled'?'All labelled':'None labelled'),'cell');if(q?.typed)d.append(el('small','soft',q.typed===q.n?'typed in':brief(q.typed)+' of it typed in'));return d})])}
 g.append(T);return[g]}
const modelsOf=c=>[0,1].map(k=>c.raw.map(e=>e.runs[k]?.policy).find(Boolean)||null),hasModels=c=>modelsOf(c).some(Boolean);
// "2× as many" reads better than a large percentage.
const times=r=>{const[s,w]=r>=999.5e6?[1e9,' billion']:r>=1e6?[1e6,' million']:[1,''];if(w)r=Math.max(r,s);return(w?+(r/s).toPrecision(2):r>=10?Math.round(r):+r.toFixed(1)).toLocaleString('en-US')+w};
function ratio(x,y,many='many',fewer='fewer'){if(!x||x===y)return'';const r=y/x,p=Math.round(Math.abs(r-1)*100);return Math.abs(r-1)<.005?'Under 1% apart':r>=2?`${times(r)} times as ${many}`:r<1&&p===100&&y?`Over 99% ${fewer}`:(r>1?'+':'−')+p+'%'}
function modelLine(){const[a,b]=modelsOf(cmp),bits=[],two=(k,w)=>{const x=a?.facts[k]?.value,y=b?.facts[k]?.value;if(x==null&&y==null)return;if(x==null||y==null)return bits.push(`${cmp.sides[x==null?1:0]}: ${brief(x??y)} ${some(x??y,w)}`);const t=briefs(x,y);bits.push(!t?`about ${brief(x)} ${w}s each`:x===y?`${t[0]} ${some(x,w)} each`:`${t[0]} vs ${t[1]} ${w}s`)};
 // An adapter holds only part of a model, so its size stands alone.
 const lora=[a,b].map(m=>!!factOf(m,'adapter'));if(lora[0]||lora[1])bits.push(lora[0]&&lora[1]?'Both files are adapters':[a,b].map((m,k)=>lora[k]?`${cmp.sides[k]}: adapter`:sizeOf(m)==null?'':`${cmp.sides[k]}: ${amount(sizeOf(m))}`).filter(Boolean).join(' · '));else two('parameters','parameter');if(a?.facts.inputs&&b?.facts.inputs)two('inputs','input');$('#modelsT').replaceChildren(bits[0]||'',...(bits[1]?[span('wide',' · '+bits[1])]:[]))}
function modelView(){const[a,b]=modelsOf(cmp),box=$('.body>.model'),[A,B]=cmp.sides,lora=[a,b].map(m=>!!factOf(m,'adapter')),say={same:'Same',changed:'Changed',added:'Added by '+(lora[0]?A:B),'only in A':'Only in '+A,'only in B':'Only in '+B},both=a&&b;
 const tag=s=>span('st '+(s==='same'?'':s==='only in A'?'ca':s==='only in B'?'cb':'ch'),say[s]||'');
 // Long names may wrap after _ - / or a dot before a letter, never inside a number.
 const brk=()=>{const w=el('wbr');w.setAttribute('aria-hidden','true');return w},wraps=(e,s)=>{e.append(...String(s).split(/(?<=[_\/-]|\.(?=[A-Za-z]))/).flatMap((p,i)=>i?[brk(),p]:[p]));return e},keep=(e,s)=>{const list=cameraCount(s)>1;s.split(list?/(?<=\)), /:', ').forEach((p,i)=>{if(i)e.append(list?el('br'):', ');const at=p.lastIndexOf(' (');if(p.length<=18)e.append(span('nw',p));else if(at>0&&p.endsWith(')')&&p.length-at<24)e.append(p.slice(0,at+1),span('nw',p.slice(at+1)));else e.append(p)});return e},role=(e,r)=>{e.setAttribute('role',r);return e};
 const T=role(el('table'),'table'),H=role(el('tr'),'row');H.append(el('td'),...[[a,A,'ca',0],[b,B,'cb',1]].map(([m,n,c,k])=>{const h=role(el('th',c,n),'columnheader');h.scope='col';h.title=names()[k];h.append(wraps(el('small','soft'),m?m.file:'No model info'));return h}),el('td'));T.append(H);
 const sum=summaryText(a,b,cmp.sides).map((t,i)=>el('p',i?'sum soft':'sum',t)),graph=jobGraph([a,b],cmp.sides,['ca','cb']);
 factRows(a,b).forEach(f=>{const r=role(el('tr'),'row'),h=role(el('th','',Object.hasOwn(FACTS,f.key)?FACTS[f.key]:cap(f.key.replace(/_/g,' '))),'rowheader');h.scope='row';const cell=x=>{const d=keep(el('td',x?'':'soft'),!x&&f.status==='not recorded'?'Not recorded':factText(f.key,x));if(x&&x.from!=='file')d.append(el('small','soft',x.from==='you'?'typed in':'from a config file'));return d};
  const units=f.a&&f.b&&(f.a.unit||'')!==(f.b.unit||''),apart=f.key==='parameters'?ratio(f.a?.value,f.b?.value):f.key==='file_size'?ratio(f.a?.value,f.b?.value,'large','smaller'):'';r.append(h,role(cell(f.a),'cell'),role(cell(f.b),'cell'),role(keep(el('td','soft'),f.note?cap(f.note):!f.a||!f.b||f.status==='not recorded'?'':units?'Different units':f.status==='same'?'Same':apart||(f.status==='changed'?'Changed':'')),'cell'));T.append(r)});
 const setup=[a,b].some(m=>m&&Object.values(m.facts).some(f=>f.from==='config'));
 const full=names(),who=el('p','who');
 // The tab may use shorter names than the title, so say which is which.
 [A,B].forEach((x,k)=>{if(!full[k].startsWith(x)){if(who.childNodes.length)who.append(' · ');who.append(span(k?'cb':'ca',x),' is ',wraps(span(''),full[k]))}});
 const out=[...(who.childNodes.length?[who]:[]),...sum,...graph,T,el('p','soft',`Read from the model files${setup?' and the config files beside them':''}. An exported file can leave out parts used only in training.`)];
 let c=null;try{c=both?compareModels(a,b):{parts:(a||b).parts.map(p=>({a:a?p:null,b:b?p:null,status:'',layers:p.layers.map(x=>({a:a?x:null,b:b?x:null,status:''}))}))}}catch(e){out.push(el('p','',e.message+'.'))}
 if(c?.parts.length){out.push(el('h3','','Structure'));
  const fed=p=>p.inputs?.length?'Takes '+p.inputs.map(i=>i==='input'?'the input':i).join(' and '):null,num1=p=>p.layers.some(x=>!('parameters'in x)&&!ACTS.includes(x.op))?null:p.layers.reduce((s,x)=>s+(x.parameters||0),0);
  const unread=[a,b].map(m=>!!m&&unreadWeights(m)),measure=(p,k,n,s)=>`${plural(deep(p.layers),'layer')}${unread[k]?' found':''}, ${n&&!unread[k]?`${n} ${n==='1'?'parameter':'parameters'}${s==='added'&&lora[k]?' added':''}`:'size not known'}`;
  const card=(p,k,n,s)=>{const d=el('span','pc '+(p?'':'gone'));if(!p){d.append(span('soft',both?'None':''));return d}d.append(wraps(el('b',k?'cb':'ca'),p.id),el('small','soft',measure(p,k,n,s)));if(fed(p))d.append(el('small','soft',fed(p)));return d};
  const counts=p=>{const v=[p.a,p.b].map(q=>q&&num1(q));return v[0]!=null&&v[1]!=null?briefs(...v)||v.map(whole):v.map(n=>n!=null&&brief(n))};
  const list=el('div'),count=both?layerCounts(c,cmp.sides):{n:{},line:''},quiet=r=>r.status==='same'||r.status==='not recorded';
  const hideable=(count.n.same||0)+(count.n['not recorded']||0),differs=c.parts.some(p=>p.status!=='same');
  // A long list starts with what differs; a short one shows everything.
  let only=cmp.only??(hideable>0&&differs&&c.parts.reduce((s,p)=>s+p.layers.length,0)>40);
  const hidden=el('p','hid');hidden.setAttribute('role','status');let box1=null;
  // Parts stay open when the tab is left and opened again.
  const open=cmp.open??=new Set,keyOf=p=>JSON.stringify([p.a?.id,p.b?.id]);
  const filter=()=>{list.replaceChildren(...c.parts.filter(p=>!(only&&p.status==='same')).map(p=>{const q=part(p);if(open.has(keyOf(p))){q.open=true;q.ontoggle()}return q}));
   // Layers inside a part that is hidden whole aren't counted again.
   const parts=c.parts.filter(p=>p.status==='same').length,left=c.parts.filter(p=>p.status!=='same').flatMap(p=>p.layers).filter(quiet),rows=left.length,blocky=left.some(r=>(r.a||r.b).op==='Block')?rows===1?'layer or block':'layers or blocks':rows===1?'layer':'layers';
   const bits=[parts?`${plural(parts,'part')} that ${parts===1?'is':'are'} the same`:'',rows?`${rows.toLocaleString('en-US')} ${blocky}${parts?' in the other parts':''} that ${rows===1?'is':'are'} the same${left.some(r=>r.status==='not recorded')?' or not recorded':''}`:''].filter(Boolean);
   hidden.replaceChildren();if(only&&bits.length){const b=el('button','link','Show all');b.type='button';b.onclick=()=>{box1.checked=false;box1.onchange();box1.focus()};hidden.append(`Hidden: ${bits.join(' and ')}. `,b)}else if(only)hidden.append('Nothing is hidden.')};
  const part=p=>{const d=el('details','part'),s=el('summary');const T=tag(p.status);if(p.fed)T.append(el('small','soft','Different inputs'));else if(p.status==='changed'&&num1(p.a)&&num1(p.a)===num1(p.b))T.append(el('small','soft','Same parameter count'));const n=counts(p);s.append(card(p.a,0,n[0],p.status),card(p.b,1,n[1],p.status),T);d.append(s);
   s.setAttribute('aria-label',[...[p.a,p.b].map((q,k)=>q?`${[A,B][k]}: ${q.id}, ${measure(q,k,n[k],p.status)}${fed(q)?', '+fed(q).toLowerCase():''}`:both?`${[A,B][k]}: none`:''),T.innerText||[...T.childNodes].map(x=>x.textContent).join(', ')].filter(Boolean).join('. '));
   d.ontoggle=()=>{open[d.open?'add':'delete'](keyOf(p));if(!d.open||d.children.length>1)return;const L=el('div','ly'),row=(role,...cells)=>{const d=el('div','lr');d.setAttribute('role','row');cells.forEach(c=>c.setAttribute('role',role));d.append(...cells);L.append(d)};L.setAttribute('role','table');L.setAttribute('aria-label','Layers');row('columnheader',span('sr',A),span('sr',B),span('sr','Difference'));const show=(layers,deep)=>layers.filter(r=>!(only&&quiet(r))).forEach(r=>{const skip=r.status==='not recorded',cell=x=>{const c=span(x?'':'soft',x?layerText(x):skip?'not recorded':p.a&&p.b?'–':'');if(deep)c.style.paddingLeft=deep*14+'px';if(x?.op==='Block'&&x.layers?.length)c.append(el('small','soft',x.layers.map(layerText).join(', ')));if(x?.name)c.append(wraps(el('small','soft'),{W:'weight',w:'weight',b:'bias'}[String(x.name)]||x.name));return c};let note=span('');if(p.a&&p.b&&r.status!=='same'&&!skip){note=tag(r.status);if(r.note)note.append(el('small','soft',cap(r.note)))}row('cell',cell(r.a),cell(r.b),note);
   // A changed block lists its own layers under it.
   if(r.layers)show(r.layers.filter(k=>k.status!=='same'),deep+1)});show(p.layers,0);d.append(L);if(L.children.length===1)L.append(el('p','soft none1','All its layers are the same, so they’re hidden.'))};return d};
  if(count.line){const bar=el('div','cnt'),label=el('label');box1=el('input');box1.type='checkbox';box1.checked=only;box1.onchange=()=>{only=cmp.only=box1.checked;filter()};label.append(box1,'Changed only');bar.append(span('',count.line));if(hideable||c.parts.some(p=>p.status==='same'))bar.append(label);else only=false;out.push(bar,hidden)}else only=false;
  filter();out.push(list);
  out.push(...(c.notes||[]).map(n=>el('p','soft',n)));
  const dark=[a,b].map((m,k)=>m&&!m.parts.some(p=>p.inputs?.length)?cmp.sides[k]:null).filter(Boolean);if(dark.length)out.push(el('p','soft',`${dark.join(' and ')}: the file doesn’t say how its parts connect.`));
  if(both)out.push(el('p','soft','Same means the same shape, not the same weights. Two files can also name or merge the same layers differently. A difference here doesn’t show what caused a difference in behaviour.'))}
 // In the text, not floating, so that it never covers anything.
 const head=out.find(e=>e.tagName==='H3');if(head){const more=el('button','link below','Structure below ↓'),line=el('p','jump');more.type='button';more.onclick=()=>{box.scrollTop+=head.getBoundingClientRect().top-box.getBoundingClientRect().top-8;box.focus({preventScroll:true})};line.append(more);out.splice(out.indexOf(sum.at(-1))+1,0,line)}
 box.replaceChildren(...out);box.scrollTop=0}
