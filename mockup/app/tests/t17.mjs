// Two files opened together, drops that overtake each other, and headlines that must not say too much.
import { writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
export default async (a, p) => {
  const ok = (n, v, x) => console.log(v ? 'ok  ' : 'BAD ', n, x === undefined ? '' : JSON.stringify(x));
  const files = async (...f) => { const { result: { root } } = await a.send('DOM.getDocument'); const { result: { nodeId } } = await a.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' }); await a.send('DOM.setFileInputFiles', { nodeId, files: f.map((x) => resolve(x)) }); await a.sleep(800); };
  const write = (n, x) => { const f = join(a.out, n); writeFileSync(f, typeof x === 'string' ? x : JSON.stringify(x)); return f; };
  const run = (name, extra = {}, n = 100) => ({ name, source: 'T', outcome: 'Recorded', has_rewards: false, score: 0, frames: Array.from({ length: n }, (_, i) => [1, i, i / 2, null]), ...extra });
  const ep = (runs, extra = {}) => ({ format: 1, task: 'T', seed: 0, dt: 0.01, signals: [['x'], ['u']], runs, ...extra });
  const text = (s) => a.ev(`return $('${s}').innerText`), open = () => a.ev('return !!cmp'), said = () => a.ev("return $('#slotErr').innerText");
  const two = async (x, y) => { await a.go(p); await files(write('one.json', [x]), write('two.json', [y])); };

  await two(ep([run('A')], { task: 'bag one' }), ep([run('B')], { task: 'bag two' }));
  ok('single runs with different task names open together', await open(), await text('#crumb'));
  await two(ep([run('A')]), ep([run('B')], { seed: 3 })); ok('different seeds are refused with advice', !(await open()) && /same task and seed/.test(await said()), await said());
  await two(ep([run('A')]), ep([run('B', {}, 101)], { dt: 0.0099 }));
  const v = await a.ev('const r=cmp.raw[0].runs[1];return {open:!!cmp,n:r.frames.length,last:r.frames.at(-1),sum:r.frames.reduce((s,f)=>s+f[0],0),about:$("#about").innerText}');
  ok('nearly equal intervals use the nearest frames and keep every reward', v.open && v.n === 100 && v.last[1] === 100 && v.sum === 101 && /nearest recorded/.test(v.about), v);
  await two(ep([run('A')]), ep([run('B')], { dt: 0.02 })); ok('different intervals name the command', !(await open()) && /--task NAME --yes/.test(await said()), await said());

  const model = { bodies: 5, geoms: [{ kind: 'box', body: 4, pos: [0, 0, 0], quat: [1, 0, 0, 0], size: [0.1, 0.1, 0.1] }], meshes: {}, joints: [] }, pose = (b, n = 100) => ({ motion: { poses: Array.from({ length: n }, () => Array.from({ length: b }, () => [0, 0, 0, 1, 0, 0, 0])) } });
  for (const [n, m] of [['fewer bodies', pose(3)], ['fewer frames', pose(5, 10)]]) { await two(ep([run('A', pose(5))], { model }), ep([run('B', m)])); ok('poses that don’t fit the other file’s robot: ' + n, !(await open()) && /can’t be drawn/.test(await said()), await said()); }

  // Hold the first file back so that the second one overtakes it.
  await a.go(p);
  const race = (after) => a.ev(`const f=n=>new File([JSON.stringify([${JSON.stringify(ep([run('X')]))}].map(e=>({...e,runs:[{...e.runs[0],name:n}]})))],n+'.json'),slow=f('slow'),b=slow.arrayBuffer.bind(slow);slow.arrayBuffer=async()=>{await new Promise(r=>setTimeout(r,300));return b()};slots=[null,null];paintSlots();const w=openFiles([slow],0);${after};await w;return slots.map(s=>s?.name)`);
  let r = await race("await openFiles([f('quick')],0)"); ok('the last file dropped on a box stays', r[0] === 'quick.json', r);
  r = await race("$('#clearSlots').click()"); ok('Clear also cancels a file that is still loading', !r[0], r);
  r = await race("await openFiles([f('quick')],1)"); ok('files for both boxes can load at once', await a.ev('return location.hash.startsWith("#opened")'), r);

  const same = (x, y) => files(write('same.json', [ep([run('A', x), run('B', y)])]));
  await a.go(p); await same({ outcome: 'Success' }, { outcome: 'Fell' }); ok('equal signals don’t hide a fall', /fell[\s\S]*signals are identical/.test(await text('#happened')), await text('#happened'));
  await a.go(p); await same({ has_rewards: true, score: 5 }, { has_rewards: true, score: 1 }); ok('equal signals don’t hide a score', /signals are identical, but the scores differ/.test(await text('#happened')), await text('#happened'));
  await a.go(p); await same({}, {}); ok('identical runs say so', /are identical/.test(await text('#happened')), await text('#happened'));
  const s = { has_rewards: true, score: 3 }; await a.go(p); await files(write('part.json', [ep([run('policy-old', s), run('policy-new', s)]), ep([run('policy-old'), run('policy-new')], { seed: 1 })]));
  ok('equal scores name the seed they cover', /Seed 0’s scores are equal/.test(await text('#verdict')), await text('#verdict')); ok('short names that start alike keep their own', await a.ev("return cmp.sides.join()==='policy-old,policy-new'"));
  await a.ev("$('#newBtn').click()"); await a.sleep(300); ok('New comparison moves the focus to the first box', await a.ev("return document.activeElement===$('.slot')"));

  await a.go(p); await files(write('new.json', [ep([run('A'), run('B')], { format: 2 })])); ok('a newer format is refused', !(await open()) && /format 2/.test(await said()), await said());
  await a.go(p); await files(write('log.pdrec.jsonl', '{"type":"header"}\n{"type":"frame"}\n')); ok('streaming files name the right command', /policydiff convert/.test(await said()), await said());
  await a.go(p, '#so101'); await a.sleep(1500); ok('so101 points to its camera recordings', !/from the replay/.test(await text('#happened')), await text('#happened'));
};
