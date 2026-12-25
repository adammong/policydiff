// How the model comparison is shown: numbers, names, words and narrow screens.
import { writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
export default async (a, p) => {
  const ok = (n, v, x) => console.log(v ? 'ok  ' : 'BAD ', n, x === undefined ? '' : JSON.stringify(x));
  const files = async (...f) => { const { result: { root } } = await a.send('DOM.getDocument'); const { result: { nodeId } } = await a.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' }); await a.send('DOM.setFileInputFiles', { nodeId, files: f.map((x) => resolve(x)) }); await a.sleep(800); };
  const write = (n, x) => { const f = join(a.out, n); writeFileSync(f, JSON.stringify(x)); return f; };
  const lin = (i, o) => ({ op: 'Linear', in: i, out: o, parameters: i * o + o });
  const fact = (value, more) => ({ value, from: 'file', ...more });
  const model = (n, parameters, parts, facts = {}) => ({ file: n + '.pt', format: 'pytorch', facts: { parameters: fact(parameters), ...facts }, parts });
  const run = (name, policy) => ({ name, source: 'T', outcome: 'Recorded', has_rewards: false, score: 0, frames: Array.from({ length: 40 }, (_, i) => [0, i, i / 2, null]), policy });
  const pair = (x, y, names = ['A', 'B']) => [{ format: 1, task: 'T', seed: 0, dt: 0.05, signals: [['x'], ['u']], runs: [run(names[0], x), run(names[1], y)] }];
  let n = 0;
  const open = async (x, y, names, tab = true) => { await a.go(p); await files(write(`t19-${n++}.json`, pair(x, y, names))); if (tab) { await a.ev("setLens('model')"); await a.sleep(300); } };
  const cells = () => a.ev("return Object.fromEntries($$('.model tr').slice(1).map(r=>[r.children[0].innerText,[...r.children].slice(1).map(c=>c.innerText)]))");

  await a.size(1440, 900);
  const part = (w, extra = []) => [{ id: 'net', layers: [{ op: 'Weights', name: 'W', shape: [w], parameters: w }, { op: 'Weights', name: 'b', shape: [4], parameters: 4 }, ...extra] }];
  await open(model('a', 1062100, part(1062096), { precision: fact({ bfloat16: 100000, float32: 1000, float16: 4 }), file_size: fact(15100000000) }),
    model('b', 1059600, part(1059596), { precision: fact({ float16: 1000, float32: 1 }), file_size: fact(15100000100) }), ['A', 'B'], false);
  ok('two different counts never read the same', (await a.ev("return $('#modelsT').innerText")) === '1.062M vs 1.060M parameters');
  ok('Compare models shows while another tab is open', await a.ev("return !$('#modelsB').hidden"));
  await a.ev("$('#modelsB').click()"); await a.sleep(300);
  ok('and hides on the Model tab', await a.ev("return $('#modelsB').hidden"));
  await a.ev("setLens('signals')"); ok('and comes back', await a.ev("return !$('#modelsB').hidden")); await a.ev("setLens('model')");
  ok('part counts differ too', JSON.stringify(await a.ev("return $$('.pc small').map(e=>e.innerText)")) === '["2 layers, 1.062M parameters","2 layers, 1.060M parameters"]');
  let c = await cells();
  ok('small and near-whole shares are not rounded away', c.Precision[0] === 'bfloat16 99%, float32 1%, float16 <1%' && c.Precision[1] === 'float16 >99%, float32 <1%' && c.Precision[2] === 'Changed', c.Precision);
  ok('file sizes that look alike say how close they are', c['File size'][2] === 'Under 1% apart', c['File size']);
  await a.ev("$('.part').open=true"); await a.sleep(200);
  ok('W and b are spelled out', JSON.stringify(await a.ev("return $$('.ly small').map(e=>e.innerText)")) === '["weight","weight","bias","bias"]');

  await open(model('a', 18000001, []), model('b', 18000002, []), undefined, false);
  ok('counts too close for short text are “about”', (await a.ev("return $('#modelsT').innerText")) === 'about 18M parameters each');
  await open(model('a', 100, [], { file_size: fact(1000) }), model('b', 1115567600, [], { file_size: fact(5000), training_steps: fact(5, { unit: 'epochs' }) }));
  c = await cells(); ok('large ratios are readable', c.Parameters[2] === '11 million times as many' && c['File size'][2] === '5 times as large', [c.Parameters[2], c['File size'][2]]);
  await open(model('a', 1000000, []), model('b', 10, [])); c = await cells(); ok('a file with parameters is never −100%', c.Parameters[2] === 'Over 99% fewer', c.Parameters);

  const tiny = model('a', 8, []);
  for (const [names, want] of [[['GR00T-N1.5', 'GR00T-N1.7'], ['GR00T-N1.5', 'GR00T-N1.7']], [['Walker (5 min)', 'Walker (30 min)'], ['Walker (5 min)', 'Walker (30 min)']], [['warehouse-picker-v1', 'warehouse-picker-v2'], ['v1', 'v2']], [['BaselineLongNamePolicyOne', 'CandidateLongNamePolicyTwo'], ['Current', 'New']], [['Same', 'Same'], ['Current', 'New']]]) {
    await open(tiny, tiny, names); const got = await a.ev("return $$('.model th[scope=col]').map(e=>e.firstChild.textContent)"); ok('column names for ' + names.join(' / '), JSON.stringify(got) === JSON.stringify(want), got); }

  const block = (w, count) => ({ op: 'Block', count, layers: [lin(8, w), { op: 'GELU' }], parameters: count * (8 * w + w) });
  const file = { ...model('a', 100, [{ id: 'net', layers: [block(8, 2), { op: 'ELU' }] }], { adapter: fact('LoRA, rank 4') }), format: 'onnx' };
  const weightsOnly = { ...model('b', 90, [{ id: 'net', layers: [{ op: 'Block', count: 3, layers: [lin(8, 16)], parameters: 432 }] }]), format: 'safetensors' };
  await open(file, weightsOnly); c = await cells(); await a.ev("$('.part').open=true"); await a.sleep(200);
  const rows = await a.ev("return $$('.lr').slice(1).map(r=>[...r.children].map(c=>c.innerText.split(String.fromCharCode(10)).join(' ')))");
  ok('not recorded and notes are shown', c.Activations[1] === 'Not recorded' && c.Activations[2] === '' && c.Parameters[2] === 'One is an adapter', [c.Activations, c.Parameters]);
  ok('a changed block lists its layers under it', rows.some((r) => /Changed ?2 vs 3 blocks/.test(r[2])) && rows.some((r) => r[0] === 'Linear 8 → 8' && r[1] === 'Linear 8 → 16') && rows.some((r) => r[1] === 'not recorded' && r[2] === ''), rows);

  await a.ev("$('#expBtn').click()");
  ok('the model info box sits above both downloads', await a.ev("return !!($('#incL').compareDocumentPosition($('#dlg h3'))&4)&&/report and in the downloaded recording/.test($('#incL').innerText)"));
  await a.ev("$('#dlg').close()");

  // Phones: nothing breaks inside a number or short word, and arrows stay with their names.
  const long = 'multi_camera_vision_language_action_perception_backbone_temporal';
  const big = (k) => model('nvidia__GR00T-N1.5-3B', 2724163520123 + k, [{ id: long, layers: [lin(8, 8 + k)] }], { precision: fact({ bfloat16: 99, float32: 1 }), training_steps: fact(200000000, { unit: 'environment steps' }), file_size: fact(5400000000 + k) });
  const broken = () => a.ev(`const out=[],w=document.createTreeWalker($('.model'),NodeFilter.SHOW_TEXT);for(let t;t=w.nextNode();)if(!t.parentNode.closest('.sr'))for(const m of t.data.matchAll(/[\\p{L}\\d.,%<>]{1,17}(?![\\p{L}\\d.,%<>])/gu)){if(m.index&&/[\\p{L}\\d.,]/u.test(t.data[m.index-1]))continue;const r=document.createRange();r.setStart(t,m.index);r.setEnd(t,m.index+m[0].length);if(new Set([...r.getClientRects()].filter(q=>q.width).map(q=>Math.round(q.top))).size>1)out.push(m[0])}return out`);
  for (const [w, h] of [[390, 844], [320, 640]]) {
    await a.size(w, h, true); await open(big(0), big(1), ['GR00T-N1.5', 'GR00T-N1.7']); await a.ev("$$('.part').forEach(d=>d.open=true)"); await a.sleep(300);
    const b = await broken(); ok(`${w}px: no broken numbers or words`, !b.length, b);
    const v = await a.ev("return [document.documentElement.scrollWidth,$('.model').scrollWidth-$('.model').clientWidth]"); ok(`${w}px: no sideways scrolling`, v[0] <= w && v[1] <= 0, v);
    const top = await a.ev("const b=$('.pc b'),r=document.createRange();r.setStart(b.firstChild,0);r.setEnd(b.firstChild,1);return r.getBoundingClientRect().top-b.getBoundingClientRect().top"); ok(`${w}px: the name starts beside its arrow`, top < 8, top);
    ok(`${w}px: the table keeps its roles`, await a.ev("return $('.model table').getAttribute('role')==='table'&&$$('.model tr').every(r=>r.getAttribute('role')==='row')"));
    await a.shot(`t19-${w}`, false);
  }

  await a.size(1024, 768);
  const facts = Object.fromEntries(Array.from({ length: 12 }, (_, i) => ['note_' + i, { value: 'x', from: 'you' }]));
  const many = model('a', 40, [{ id: 'net', layers: [lin(4, 8)] }], facts);
  await open(many, many);
  const seen = () => a.ev("const b=$('.model .below'),q=$('.model').getBoundingClientRect(),h=$('.model h3').getBoundingClientRect(),r=b.getBoundingClientRect();return {cue:r.top>=q.top&&r.bottom<=q.bottom&&getComputedStyle(b).position==='static',head:h.top<q.bottom-20&&h.top>=q.top-1}");
  let v = await seen(); ok('1024x768: a button in view, covering nothing, leads to the structure', v.cue && !v.head, v); await a.shot('t19-fold', false);
  await a.ev("$('.model .below').focus()"); await a.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' }); await a.sleep(400);
  v = await seen(); ok('and Enter goes there', v.head && await a.ev("return document.activeElement===$('.model')"), v);

  const stack = { op: 'Block', count: 28, layers: [lin(4, 4), lin(4, 4)], parameters: 1120 }, packed = { op: 'Block', count: 28, layers: [{ op: 'Linear' }] };
  await open(model('a', 1120, [{ id: 'net', layers: [stack] }]), model('b', 1, [{ id: 'net', layers: [packed] }]));
  v = await a.ev("return $$('.pc small').map(e=>e.innerText)"); ok('a stack counts every layer, and an unknown size says so', v.join('|') === '56 layers, 1,120 parameters|28 layers, size not known', v);

  const cut = { file: 'b.pt', format: 'pytorch', facts: { not_counted: fact("some stored weights can't be read") }, parts: [{ id: 'net', layers: [{ op: 'ELU' }] }] };
  await open(model('a', 40, [{ id: 'net', layers: [lin(4, 8), { op: 'ELU' }] }]), cut);
  v = await a.ev("return [$$('.pc small').map(e=>e.innerText)[1],$('.model').innerText]");
  ok('a file with unread weights gives no size and no layer counts', v[0] === '1 layer found, size not known' && v[1].includes('Layers can’t be counted side by side') && v[1].includes('may be in both'), v[0]);
};
