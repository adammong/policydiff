// The score check agrees with “policydiff check”, and broken files are refused or tidied without a crash.
// Each scored file is kept in the output folder, with what the page said in page.json.
import { writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
export default async (a, p) => {
  const ok = (n, v, x) => console.log(v ? 'ok  ' : 'BAD ', n, x === undefined ? '' : JSON.stringify(x));
  const files = async (...f) => { await a.ev('aim=null'); const { result: { root } } = await a.send('DOM.getDocument'); const { result: { nodeId } } = await a.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' }); await a.send('DOM.setFileInputFiles', { nodeId, files: f.map((x) => resolve(x)) }); await a.sleep(800); };
  const write = (n, x) => { const f = join(a.out, n + '.json'); writeFileSync(f, typeof x === 'string' ? x : JSON.stringify(x)); return f; };
  const run = (name, v = 1, extra = {}) => ({ name, source: 'T', outcome: 'Recorded', has_rewards: true, score: v * 40, frames: Array.from({ length: 40 }, (_, i) => [v, Math.sin(i / 5) * (1 + v / 9), 0.1, null]), ...extra });
  const ep = (seed, runs, extra = {}) => ({ format: 1, task: 'T', seed, dt: 0.05, signals: [['x'], ['u']], runs, ...extra });
  const pair = (seed, x, y, extra = {}, r = {}) => ep(seed, [run('A', x, r), run('B', y, r)], extra);
  const scored = (seed, x, y) => ep(seed, [run('A', 0, { score: x }), run('B', 0, { score: y })]);
  const no = { has_rewards: false }, unsaid = { has_rewards: undefined };

  await a.size(1440, 800); await a.send('Page.bringToFront');
  const page = {};
  const verdicts = [
    ['sparse', [pair(0, 1, 0), pair(1, 0, 0)], 'fail'],
    ['all-zero-said', [pair(0, 0, 0)], 'pass'],
    ['unscored', [pair(0, 0, 0, {}, no)], 'none'],
    ['all-zero-unsaid', [pair(0, 0, 0, {}, unsaid), pair(1, 0, 0, {}, unsaid)], 'none'],
    ['unsaid-one-zero-episode', [pair(0, 1, 0, {}, unsaid), pair(1, 0, 0, {}, unsaid)], 'fail'],
    ['part-with-drop', [pair(0, 1, 0), pair(1, 1, 1, {}, no)], 'fail'],
    ['part-no-drop', [pair(0, 1, 1), pair(1, 1, 0, {}, no)], 'part'],
    ['one-run-unscored', [ep(0, [run('A', 1), run('B', 0, no)])], 'none'],
    ['rounding', [scored(0, 1.1, 0.8)], 'pass', 0.3],
    ['tiny-drop', [scored(0, 1, 1 - 4e-9)], 'fail', 0],
    ['noise-drop', [scored(0, 0.3, 0.1 + 0.2 - 1e-12)], 'pass', 0],
  ];
  for (const [n, x, want, tol] of verdicts) {
    try {
      await a.go(p); await files(write(n, x)); if (tol != null) await a.ev(`$('#tol').value='${tol}';$('#tol').oninput({target:$('#tol')})`);
      const got = await a.ev("$('#expBtn').click();const r={state:check(cmp).state,tol:cmp.tol,shown:!$('.verdict').hidden,verdict:$('.verdict').hidden?'':$('#verdict').innerText,happened:$('#happened').innerText,red:$$('.chip .d .no').length,home:cmp.holder.innerText.replace(/\\n+/g,' | '),export:$('#ciT').textContent,command:$('#ci').textContent};$('#dlg').close();return r");
      page[n] = got; ok('verdict: ' + n, got.state === want, [got.state, got.verdict || got.happened]);
    } catch (e) { ok('verdict: ' + n, false, e.message.slice(0, 120)); }
  }
  writeFileSync(join(a.out, 'page.json'), JSON.stringify(page, null, 1));
  ok('a 0 vs 0 episode keeps the drop on screen', page.sparse?.shown && page.sparse.red === 1);
  ok('guessed rewards are explained, not called exit 2', /without testing/.test(page['all-zero-unsaid']?.export) && !/exit code 2/.test(page['all-zero-unsaid']?.export));
  ok('a partly scored file says why it stops', /exit code 2/.test(page['part-no-drop']?.export) && /no score/.test(page['part-no-drop']?.verdict));
  ok('a score difference of exactly the limit is not red', page.rounding?.red === 0);
  await a.go(p); await files(write('spaced', [pair(0, 1, 1, {}, { ...no, outcome: 'Fell' })])); ok('sentences are spaced', await a.ev("return !/\\.[A-Z]/.test($('#happened').textContent)&&/no score to check/.test($('#happened').textContent)"), await a.ev("return $('#happened').textContent"));
  await a.go(p, '#so101'); await a.sleep(1200); ok('the SO-101 example has no score, like the command', await a.ev("$('#expBtn').click();const t=$('#ciT').textContent;$('#dlg').close();return $('.verdict').hidden&&/exit code 2/.test(t)"), await a.ev("return $('#ciT').textContent"));

  const good = write('good', [pair(0, 1, 1)]);
  const model = (extra = {}, g = {}) => ({ bodies: 2, geoms: [{ kind: 'box', body: 1, pos: [0, 0, 0], quat: [1, 0, 0, 0], size: [0.1, 0.1, 0.1], color: [1, 1, 1, 1], ...g }], meshes: {}, joints: [], ...extra });
  const poses = { motion: { poses: Array.from({ length: 40 }, () => [[0, 0, 0.5, 1, 0, 0, 0], [0, 0, 0.5, 1, 0, 0, 0]]) } };
  const drawn = (m, r = poses) => [ep(0, [run('A', 1, r), run('B', 1, r)], { model: m })];
  const frames = (f) => [ep(0, [run('A', 1, { frames: f }), run('B', 1, { frames: f })])];
  const rows = (n, v = 0.1) => Array.from({ length: n }, () => [v, v, v, null]);
  const legacy = (v) => [{ task: 'Hopper', seed: 0, dt: 0.05, runs: [0, 1].map((k) => ({ name: 'r' + k, outcome: 'x', score: 1, frames: Array.from({ length: 10 }, () => Array.from({ length: 35 }, (_, c) => (c === 5 ? v : 0.1))) })) }];
  const long = 'A very long policy name '.repeat(20) + 'x'.repeat(200);
  const broken = {
    'no signals at all': [ep(0, [run('A', 1, { frames: [[0, null], [0, null]] }), run('B', 1, { frames: [[0, null], [0, null]] })], { signals: [[], []] })],
    'no commands': [ep(0, [run('A', 1, { frames: [[0, 1, null], [0, 1, null]] }), run('B', 1, { frames: [[0, 1, null], [0, 1, null]] })], { signals: [['x'], []] })],
    'signals null': [pair(0, 1, 1, { signals: null })], 'number as signal name': [pair(0, 1, 1, { signals: [[1], ['u']] })], 'duplicate signal names': [ep(0, [run('A', 1, { frames: rows(9).map(() => [0, 0, 0, 0, null]) }), run('B', 1, { frames: rows(9).map(() => [0, 0, 0, 0, null]) })], { signals: [['x', 'x'], ['u']] })],
    'dt Infinity': [pair(0, 1, 1, { dt: 'Infinity' })], 'dt huge': [pair(0, 1, 1, { dt: 1e300 })], 'dt missing': [pair(0, 1, 1, { dt: undefined })],
    'fractional body': drawn(model({}, { body: 0.5 })), 'fractional bodies': drawn(model({ bodies: 2.5 })), 'model is text': drawn('x'), 'null shape': drawn(model({ geoms: [null] })), 'null joint': drawn(model({ joints: [null] })),
    'mesh without faces': drawn(model({ meshes: { m: { vertices: [0, 0, 0, 1, 0, 0, 0, 1, 0], faces: 'x' } } }, { kind: 'mesh', mesh: 'm' })), 'poses are text': drawn(model(), { motion: { poses: 'x'.repeat(40) } }),
    'string in legacy frame': legacy('a'), 'null in legacy frame': legacy(null), 'frame is null': frames([null, null]), 'frame is text': frames(['abcd', 'abcd']), 'string in a frame': frames(rows(9, 'a')), 'null in a frame': frames(rows(9, null)), 'uneven frames': frames([[0, 0, 0, null], [0, 0, null]]),
    'NaN in a frame': JSON.stringify([pair(0, 1, 1)]).replace('[1,0,0.1,null]', '[NaN,0,0.1,null]'), 'infinite in a frame': JSON.stringify([pair(0, 1, 1)]).replace('[1,0,0.1,null]', '[1e999,0,0.1,null]'),
    'zero frames': frames([]), 'one frame': frames(rows(1)), 'null run': [ep(0, [null, null])], 'runs not an array': [ep(0, { a: 1 })], 'three runs': [ep(0, [run('A'), run('B'), run('C')])], 'no runs': [ep(0, [])],
    'mixed run counts': [pair(0, 1, 1), ep(1, [run('A')])], 'null episode': [pair(0, 1, 1), null], 'empty array': [], 'empty object': {}, 'just null': 'null', 'just text': '"abc"', 'not JSON': 'abc',
    'seed is text': [pair('a', 1, 1)], 'repeated seed': [pair(0, 1, 1), pair(0, 1, 0)], 'has_rewards is text': [pair(0, 1, 1, {}, { has_rewards: 'no' })], 'scores too far apart': [ep(0, [run('A', 1, { score: 1e308 }), run('B', 1, { score: -1e308 })])],
  };
  for (const [n, x] of Object.entries(broken)) {
    const was = a.logs.length;
    try {
      await a.go(p); await files(write('broken', x)); const [open, msg] = await a.ev("return [!!cmp,$('#slotErr').innerText]"); await files(good);
      ok('refused: ' + n, !open && msg.length > 20 && msg.length < 260 && a.logs.length === was && await a.ev("return !!cmp&&!$('#err').innerText"), [msg, ...a.logs.slice(was).map((s) => s.slice(0, 100))]);
    } catch (e) { ok('refused: ' + n, false, e.message.slice(0, 120)); }
  }

  const odd = {
    'info is text': [pair(0, 1, 1, { info: 'text' })], 'info holds objects': [pair(0, 1, 1, { info: [{}] })], 'events not a list': [pair(0, 1, 1, { gripperEvents: 5 })], 'broken events': [pair(0, 1, 1, { gripperEvents: [null, { run: 0 }, { run: 7, row: 'x', label: 3 }] })],
    'empty push': [pair(0, 1, 1, { push: {} })], 'push in 3D': [{ ...drawn(model())[0], push: {} }], 'broken shot and view': [{ ...drawn(model())[0], shot: 'x', view: { yaw: 'a' }, camera: 5 }], 'broken floor': drawn(model({ floor: 'x', attribution: 5 }, { color: 'red' })),
    'task is a number': [pair(0, 1, 1, { task: 12345 })], 'label is an object': [pair(0, 1, 1, { label: {} })], 'names not text': [pair(0, 1, 1, {}, { name: { a: 1 }, outcome: 7 })], 'broken alt actions': [ep(0, [run('A', 1, { alt_actions: 'x', motion: 5 }), run('B')], { same_input: {} })],
    'very long names': [ep(0, [run(long, 1, { outcome: long }), run(long + 'b', 0)], { task: long })], 'huge numbers': frames([[1, 1e308, -1e308, null], [1, -1e308, 1e308, null]]), 'huge scores': [ep(0, [run('A', 1, { score: 1e308 }), run('B', 1, { score: 1e308 })]), ep(1, [run('A', 1, { score: 1e308 }), run('B', 1, { score: 1e308 })])],
    'two frames': frames(rows(2)), 'one object, not a list': pair(0, 1, 1),
  };
  for (const [n, x] of Object.entries(odd)) {
    const was = a.logs.length;
    try {
      await a.go(p); await files(write('odd', x)); const msg = await a.ev("return $('#slotErr').innerText||$('#err').innerText");
      const used = await a.ev("if(!cmp)return false;for(const b of $$('.lens>button').filter(b=>!b.hidden)){b.click();await new Promise(r=>setTimeout(r,60))}seek(ep.n-1);$('#swap').hidden||$('#swap').click();$('#expBtn').click();$('#dlg').close();const h=await report();return h.length>1000&&document.documentElement.scrollWidth<=innerWidth");
      ok('opens: ' + n, used && !msg && a.logs.length === was, [msg, ...a.logs.slice(was).map((s) => s.slice(0, 100))]);
      if (n === 'very long names') { await a.shot('long-names', false); await a.size(390, 844, true); await a.sleep(400); ok('long names fit a phone', await a.ev('return document.documentElement.scrollWidth<=390'), await a.ev('return document.documentElement.scrollWidth')); await a.shot('long-names-phone', false); await a.ev('location.hash=""'); await a.sleep(400); await a.shot('long-names-home', false); await a.size(1440, 800); }
    } catch (e) { ok('opens: ' + n, false, e.message.slice(0, 120)); }
  }
  const was = a.logs.length; await a.go(p); await files(write('single', [ep(0, [run('A')])])); ok('one run waits for the other', await a.ev("return !cmp&&!!slots[0]&&!$('#slotErr').innerText") && a.logs.length === was);
};
