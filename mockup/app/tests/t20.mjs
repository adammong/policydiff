// The summary at the top of the Model tab: sentences, the graph by job, counts and the "Changed only" filter.
import { existsSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { resolve, join } from 'node:path';
export default async (a, p) => {
  const ok = (n, v, x) => console.log(v ? 'ok  ' : 'BAD ', n, x === undefined ? '' : JSON.stringify(x));
  const files = async (...f) => { const { result: { root } } = await a.send('DOM.getDocument'); const { result: { nodeId } } = await a.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' }); await a.send('DOM.setFileInputFiles', { nodeId, files: f.map((x) => resolve(x)) }); await a.sleep(800); };
  const write = (n, x) => { const f = join(a.out, n); writeFileSync(f, JSON.stringify(x)); return f; };
  const key = async (k, code, vk, text) => { await a.send('Input.dispatchKeyEvent', { type: 'keyDown', key: k, code, windowsVirtualKeyCode: vk, text }); await a.send('Input.dispatchKeyEvent', { type: 'keyUp', key: k, code, windowsVirtualKeyCode: vk }); await a.sleep(250); };
  const lin = (i, o) => ({ op: 'Linear', in: i, out: o, parameters: i * o + o });
  const model = (name, jobs, parts = [{ id: 'net', layers: [lin(4, 8)] }], facts = {}) => ({ file: name + '.onnx', format: 'onnx', parts,
    facts: { parameters: { value: Object.values(jobs).reduce((s, n) => s + n, 0), from: 'file' }, ...facts }, roles: Object.entries(jobs).map(([role, parameters]) => ({ role, parameters, from: 'file' })) });
  const run = (name, policy) => ({ name, source: 'T', outcome: 'Recorded', has_rewards: false, score: 0, frames: Array.from({ length: 40 }, (_, i) => [0, i, i / 2, null]), ...(policy ? { policy } : {}) });
  let n = 0;
  const open = async (x, y, names = ['A', 'B']) => { await a.go(p); await files(write(`t20-${n++}.json`, [{ format: 1, task: 'Summary', seed: 0, dt: 0.05, signals: [['x'], ['u']], runs: [run(names[0], x), run(names[1], y)] }])); await a.ev("setLens('model')"); await a.sleep(300); };
  const sums = () => a.ev("return $$('.model .sum').map(e=>e.innerText)");
  const conf = (value) => ({ value, from: 'config' });

  const cams = (k) => Array.from({ length: k }, (_, i) => `camera${i} (3 x 256 x 256)`).join(', ');
  const small = model('small', { vision: 86, language: 252, action: 100, unlabelled: 12 }, undefined, { action_size: conf(7), cameras: conf(cams(2)) });
  const big = model('big', { vision: 400, language: 2500, action: 700, world: 1 }, undefined, { action_size: conf(6), cameras: conf(cams(3)) });
  big.roles = [...big.roles.filter((r) => r.role !== 'action'), { role: 'action', parameters: 600, from: 'file' }, { role: 'action', parameters: 100, from: 'you' }];
  await a.size(1440, 900); await open(small, big);
  ok('two lines say what differs', JSON.stringify(await sums()) === JSON.stringify(['B is 8 times as large. Both have vision, language and action (partly typed in) parts. Language is a larger share of B (69% vs 56%, counting typed-in labels).', 'Image inputs: 2 vs 3. Action size: 7 vs 6.']), await sums());
  const bars = await a.ev("return $$('.jr .bar').map(b=>({w:b.offsetWidth,label:b.getAttribute('aria-label'),s:[...b.children].map(i=>[i.offsetWidth,i.firstChild.offsetWidth>0])}))");
  ok('both bars are equally wide', bars.length === 2 && bars[0].w === bars[1].w, bars.map((b) => b.w));
  ok('a tiny job stays visible, without a label that doesn’t fit', bars[1].s[2][0] >= 4 && !bars[1].s[2][1] && bars[1].s[1][1], bars[1].s);
  ok('each bar reads out its jobs', bars[1].label === 'B: Vision 11%, Language 69%, World prediction <1%, Action 19% (partly typed in)', bars[1].label);
  const table = await a.ev("return $$('.jt [role=row]').map(r=>[...r.children].map(c=>c.innerText.split(String.fromCharCode(10)).join(' ')))");
  ok('a table gives every share without colour', table.length === 6 && table.some((r) => r[0] === 'World prediction' && r[1] === 'None labelled' && r[2] === '<1% · 1') && table.some((r) => r[0] === 'Action' && /100 of it typed in$/.test(r[2])), table);
  ok('policy colours stay with the names, not the jobs', await a.ev("const c=$$('.bar i').map(i=>getComputedStyle(i).backgroundColor);return !c.includes('rgb(92, 180, 255)')&&!c.includes('rgb(255, 160, 74)')&&new Set(c).size===5"));
  ok('camera lists take a line each and say where they came from', await a.ev("const d=$$('.model tr').find(r=>r.firstChild.innerText==='Image inputs').children[2];return d.querySelectorAll('br').length===2&&/from a config file/.test(d.innerText)"));
  ok('no filter when nothing is the same or listed', await a.ev("return $('.cnt span').innerText==='Layers: 1 same'"));

  const thin = await a.ev("return $$('.size i').map(i=>i.offsetWidth)"); ok('a thin bar shows how much larger one is', thin.length === 2 && Math.abs(thin[1] / thin[0] - 8) < .3, thin);
  ok('job names are on the wide segments', await a.ev("return /Language/.test($$('.jr .bar')[1].children[1].innerText)"));
  await open(model('tiny', { vision: 100, action: 91 }), model('huge', { vision: 2e9, language: 5e9 })); ok('a size too small to draw is said in words', /too small/i.test(await a.ev("return $('.jobs').innerText")), await a.ev("return $('.jobs').innerText"));

  await open(small, null); ok('one model alone', (await sums())[0] === 'A has 450 parameters. A has vision, language and action parts.' && await a.ev("return /No model info/.test($$('.jr')[1].innerText)&&!$('.cnt')"), await sums());
  const lora = { ...model('lora', { unlabelled: 50 }, undefined, { adapter: conf('LoRA, rank 4') }) }; delete lora.roles;
  await open(lora, small); ok('an adapter has no bar and no size comparison', /^A’s file is an adapter/.test((await sums())[0]) && await a.ev("return $$('.jr .bar').length===1&&/adapter/.test($('.nobar').innerText)"), await sums());
  await open(model('g', { unlabelled: 900 }), model('h', { unlabelled: 900 })); ok('all grey says so', (await sums())[0] === 'Both have 900 parameters. Nothing in either file is labelled by job.', await sums());
  const bare = (i, o) => ({ file: 'c.onnx', format: 'onnx', facts: { parameters: { value: i * 8 + 8 + 8 * o + o, from: 'file' }, inputs: { value: i, from: 'file' } }, parts: [{ id: 'actor', layers: [lin(i, 8), { op: 'ELU' }, lin(8, o)] }] });
  await open(bare(270, 19), bare(45, 12)); ok('small policies give widths and have no graph', (await sums())[1] === 'Inputs: 270 vs 45. Layer widths: 270 → 8 → 19 vs 45 → 8 → 12.' && await a.ev("return !$('.jobs')"), await sums());

  // A long list starts with only what differs.
  const parts = (w) => Array.from({ length: 50 }, (_, i) => ({ id: 'block_' + i, layers: [lin(8, 8), lin(8, i === 3 ? w : 8)] }));
  await open(model('x', { unlabelled: 10 }, parts(8)), model('y', { unlabelled: 10 }, parts(9)));
  const state = () => a.ev("return {parts:$$('.part').length,on:$('.cnt input')?.checked,hid:$('.hid').innerText,line:$('.cnt span').innerText}");
  let v = await state(); ok('long lists hide what is the same, and say so', v.parts === 1 && v.on && v.line === 'Layers: 99 same · 1 changed' && v.hid === 'Hidden: 49 parts that are the same and 1 layer in the other parts that is the same. Show all', v);
  await a.ev("$('.part').open=true"); await a.sleep(200); ok('and inside a part too', (await a.ev("return $$('.part .lr').length")) === 2);
  await a.ev("$('.hid button').focus()"); await key('Enter', 'Enter', 13, '\r'); v = await state(); ok('Show all brings them back and keeps the part open', v.parts === 50 && !v.on && !v.hid && await a.ev("return $$('.part')[3].open&&$$('.part')[3].querySelectorAll('.lr').length===3"), v);
  await key(' ', 'Space', 32, ' '); v = await state(); ok('Space turns the filter back on', v.on && v.parts === 1 && await a.ev('return !playing'), v);
  await a.ev("setLens('signals');setLens('model')"); await a.sleep(200); ok('the choice is kept', (await state()).on);
  const sizes = await a.ev("return $$('.size i').map(i=>i.offsetWidth)"); ok('equal sizes need no size bars, or equal ones', !sizes.length || sizes[0] === sizes[1], sizes);
  await open(model('x', { unlabelled: 10 }, parts(8).slice(0, 4)), model('y', { unlabelled: 10 }, parts(9).slice(0, 4))); v = await state(); ok('short lists show everything', v.parts === 4 && v.on === false && !v.hid, v);

  await open(small, big);
  const save = async (keep, name) => { await a.ev("$('#expBtn').click()"); if (!keep) await a.ev("$('#inc').checked=false"); const f = join(a.out, 'summary-report.html'); rmSync(f, { force: true }); await a.ev("$('#dl').click()"); for (let i = 0; i < 80 && !existsSync(f); i++) await a.sleep(200); await a.sleep(1500); const g = join(a.out, name); writeFileSync(g, readFileSync(f)); rmSync(f); await a.ev("$('#dlg').close()"); return g; };
  const withF = await save(true, 'with.html'), without = await save(false, 'without.html');
  await a.go(withF); await a.sleep(900); ok('a report keeps the graph', await a.ev("return $$('.jr .bar').length===2&&$$('.model .sum').length===2"));
  await a.go(without); await a.sleep(900); ok('unticking the box leaves it out', await a.ev("return !$('.jobs')&&!JSON.stringify(cmp.raw).includes('language')"));

  const long = 'warehouse_bimanual_picking_policy_with_three_cameras_'.repeat(2);
  for (const [w, h] of [[390, 844], [320, 640]]) {
    await a.size(w, h, true); await open(model(long, { vision: 1, language: 1e9, unlabelled: 3 }, undefined, { cameras: conf(cams(6)), dataset: conf('org/' + long) }), big, [long, long + 'b']);
    const q = await a.ev("const m=$('.model');return [document.documentElement.scrollWidth,m.scrollWidth-m.clientWidth,Math.round($('.jr .bar').offsetWidth/m.clientWidth*100)]");
    ok(`${w}px: no sideways scrolling and a full-width bar`, q[0] <= w && q[1] <= 0 && q[2] > 85, q); await a.shot(`t20-${w}`, false);
  }
};
