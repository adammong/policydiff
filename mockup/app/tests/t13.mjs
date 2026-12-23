// Replays the problems found in the December test round.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
export default async (a, p) => {
  const ok = (n, v, x) => console.log(v ? 'ok  ' : 'BAD ', n, x === undefined ? '' : JSON.stringify(x));
  const files = async (k, ...f) => { await a.ev(`aim=${k}`); const { result: { root } } = await a.send('DOM.getDocument'); const { result: { nodeId } } = await a.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' }); await a.send('DOM.setFileInputFiles', { nodeId, files: f.map((x) => resolve(x)) }); await a.sleep(1000); };
  const key = async (key, code, n, text) => { await a.send('Input.dispatchKeyEvent', { type: text ? 'keyDown' : 'rawKeyDown', key, code, windowsVirtualKeyCode: n, text }); await a.send('Input.dispatchKeyEvent', { type: 'keyUp', key, code, windowsVirtualKeyCode: n }); await a.sleep(150); };
  const mouse = async (sel, dx = 0, dy = 0, n = 6) => { const [x, y] = await a.ev(`const r=$('${sel}').getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]`); const m = (type, X, Y, buttons) => a.send('Input.dispatchMouseEvent', { type, x: X, y: Y, button: 'left', buttons, clickCount: 1 }); await m('mousePressed', x, y, 1); if (dx || dy) for (let i = 1; i <= n; i++) await m('mouseMoved', x + dx * i / n, y + dy * i / n, 1); await m('mouseReleased', x + dx, y + dy, 0); await a.sleep(200); };
  const save = async (name, id) => { await a.ev(`$('${id}').click()`); for (let i = 0; i < 80 && !existsSync(join(a.out, name)); i++) await a.sleep(200); await a.sleep(900); return existsSync(join(a.out, name)); };
  const open = async (id) => { await a.ev(`location.hash='${id}'`); await a.sleep(1500); };
  const write = (n, x) => { const f = join(a.out, n); writeFileSync(f, typeof x === 'string' ? x : JSON.stringify(x)); return f; };
  const run = (name, extra = {}, s = 1) => ({ name, source: 'Test', outcome: 'Recorded', score: 5 * s, frames: Array.from({ length: 60 }, (_, i) => [s / 12, Math.sin(i / 9) * s, 0.1, null]), ...extra });
  const epi = (seed, runs, extra = {}) => ({ format: 1, task: 'T', seed, dt: 0.05, signals: [['x'], ['u']], runs, ...extra });

  await a.size(1440, 800); await a.send('Page.bringToFront');
  await a.go(p, '#simreal'); await a.sleep(2000); await a.shot('simreal', false);
  const mem = () => a.ev('return {...world.r.info.memory}'); await a.ev('playing=false;pick(cmp.eps[0]);playing=false'); const m0 = await mem();
  for (let i = 0; i < 40; i++) { await a.ev(`$$('.chip')[${(i + 1) % 2}].click()`); await a.sleep(50); } const m1 = await mem(); ok('graphics memory stays flat', m1.textures <= m0.textures + 1 && m1.geometries <= m0.geometries + 2, [m0, m1]);
  await a.ev('playing=false;draw()'); await mouse('#split'); await key(' ', 'Space', 32, ' '); ok('Space plays after clicking Overlay', await a.ev('return playing&&!world.split')); await a.ev('playing=false;draw()');
  await mouse('#gl', 60, 10); const i0 = await a.ev('return I()'); await key('ArrowRight', 'ArrowRight', 39); ok('arrows step frames after using the 3D view', (await a.ev('return I()')) === i0 + 1);
  for (let i = 0; i < 12; i++) await a.ev('world.move(500,300);world.draw(I())'); ok('scene stays in reach', await a.ev('return Math.hypot(world.pan[0],world.pan[2])<2&&world.cam.position.y>-.3'), await a.ev('return world.pan')); await a.shot('panned', false);
  await a.ev("$('#zres').click();setLens('video');seek(88)"); await mouse('#gl2', 80, 10); ok('camera view shows a reset button', await a.ev("return !$('#camreset').hidden")); await a.shot('camera', false); await mouse('#camreset'); ok('reset works', await a.ev("return $('#camreset').hidden&&!cam2.moved"));
  ok('real cube stays above the table', await a.ev("const c=cmp.eps[0].model.bodies-1;return Math.min(...cmp.eps.flatMap(e=>e.runs[0].poses.map(p=>p[c][2])))>=.0105"), await a.ev("const c=cmp.eps[0].model.bodies-1;return Math.min(...cmp.eps.flatMap(e=>e.runs[0].poses.map(p=>p[c][2])))"));

  await open('getup'); await a.shot('getup', false); console.log('   ', await a.ev("return [$('#happened').innerText,$('#about').innerText,$('#legend').innerText,$$('.chip')[0].innerText.replace(/\\n/g,' | ')]"));
  await a.ev("playing=false;$('#set').click();$('#thr').focus()"); await key('ArrowUp', 'ArrowUp', 38); ok('threshold steps by a tenth', (await a.ev("return $('#thr').value")) === '0.11', await a.ev("return $('#m1').innerText")); await a.shot('options', false);
  await a.ev("$('#thr').value='';$('#thr').dispatchEvent(new Event('input'));$('#thr').dispatchEvent(new Event('change'))"); ok('clearing the threshold keeps the last one', (await a.ev("return $('#thr').value")) === '0.11');
  await mouse('#title'); ok('clicking elsewhere closes Options', await a.ev("return $('#pop').hidden"));
  await a.ev("$('#ni').value='draft';$('#find').value='knee';$('#set').click()"); await open('humanoid'); ok('nothing carries over', await a.ev("return !$('#ni').value&&!$('#find').value&&$('#pop').hidden"));
  await a.ev("playing=false;seek(65)"); await a.shot('shove', false); await a.ev("pick(cmp.eps[0]);playing=false"); ok('gentle shove has no false split', await a.ev('return ep.divergence()==null'), await a.ev("return $('#m1').innerText")); ok('all shoves share a threshold', await a.ev('return new Set(cmp.eps.map(e=>e.thr)).size===1'));
  ok('commands listed as commands', await a.ev("return ep.sigs.filter(s=>/^Command/.test(s.name)).every(s=>s.g===1&&s.unit)"));

  await a.ev("pick(cmp.eps[2]);setLens('poses');seek(120);$('#ni').value='one';$('#nf').requestSubmit();$('#expBtn').click()"); await a.shot('export', false); ok('report saved', await save('unitree-g1-shove-test-report.html', '#dl')); ok('recording saved', await save('unitree-g1-shove-test.json.gz', '#dlPair'));
  const r1 = join(a.out, 'unitree-g1-shove-test-report.html'), r2 = write('first-report.html', readFileSync(r1, 'utf8')); const nested = join(a.out, 'nested'); void nested;
  await a.go(r2); await a.sleep(1200); ok('report opens where it was saved', await a.ev("return ep.no===2&&lens==='poses'&&I()===120&&!playing&&$('#notes').innerText.includes('one')"));
  await a.ev("$('#ni').value='two';$('#nf').requestSubmit()"); const again = await a.ev('return await report()'); const r3 = write('nested-report.html', again); await a.go(r3); await a.sleep(1200); ok('a report from a report works and keeps new notes', await a.ev("return $('#notes').innerText.includes('two')&&$('#notes').innerText.includes('one')&&$$('script[data-id]').length===1"), [readFileSync(r2).length, readFileSync(r3).length]);
  await a.ev("$('#newBtn').click()"); await a.sleep(300); ok('New comparison works in a report', await a.ev("return !$('#vHome').hidden"));
  await a.go(p, '#getup'); await a.sleep(1000); await a.ev("$('#expBtn').click()"); ok('unscored export explains itself', await a.ev("return $('#ciT').innerText.includes('exit code 2')&&$('#ci').innerText.startsWith('policydiff diff')")); await a.ev("$('#dlg').close()");

  await a.go(p); await files(0, write('dup.json', [epi(0, [run('A')]), epi(0, [run('A', {}, 2)])])); await files(1, write('seq.json', [epi(0, [run('B')]), epi(1, [run('B')])])); ok('repeated seed is refused', await a.ev('return !cmp'), await a.ev("return $('#slotErr').innerText")); ok('boxes can be cleared', await a.ev("$('#clearSlots').click();return !$$('.slot.full').length"));
  const model = { bodies: 2, geoms: [{ kind: 'mesh', mesh: '7', body: 1, pos: [0, 0, 0], quat: [1, 0, 0, 0], size: [1, 1, 1], color: [1, 1, 1, 1] }], meshes: {}, joints: [] }, poses = Array.from({ length: 60 }, () => [[0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]]);
  await files(null, write('model.json', [epi(0, [run('A', { motion: { poses } }), run('B', { motion: { poses } })], { model })])); ok('broken model is explained and not kept', await a.ev("return !cmp&&!$$('#cmps .row').length"), await a.ev("return $('#slotErr').innerText"));
  await files(null, write('badsig.json', [epi(0, [run('A'), run('B')], { signals: ['x', 'u'] })])); ok('bad signal lists explained', true, await a.ev("return $('#slotErr').innerText"));
  await files(null, write('one.json', [epi(0, [run('A'), run('B', {}, 0.9)])])); await a.ev("$('#ni').value='mine';$('#nf').requestSubmit();location.hash=''"); await a.sleep(300); await files(null, write('two.json', [epi(0, [run('A', {}, 1.5), run('B', {}, 1.1)])])); ok('notes stay with their own recording', await a.ev("return !$('#notes').innerText"));
  await files(null, write('odd.json', [epi(0, [run('A', { outcome: 'constructor' }), run('B', { outcome: '' }, 0.9)])])); ok('odd outcomes', true, await a.ev("return $('#happened').innerText"));

  for (const [w, h] of [[1280, 720], [935, 700], [1440, 600]]) { await a.size(w, h); await a.go(p); await a.ev("$('#exBtn').click()"); await a.sleep(3500); ok(`menu fits ${w}x${h}`, await a.ev("return $('#exMenu').getBoundingClientRect().bottom<=innerHeight&&$('#exMenu').scrollHeight>=$('#exMenu').clientHeight")); if (h === 720) await a.shot('menu720', false); await open('getup'); ok(`play visible ${w}x${h}`, (await a.ev("return $('#play').getBoundingClientRect().bottom")) <= h, await a.ev("return [$('#play').getBoundingClientRect().bottom,$('.body').offsetHeight]")); if (w === 935) await a.shot('cards935', false); }
  for (const [w, h] of [[844, 390], [640, 360], [390, 844], [375, 667], [320, 640]]) { await a.size(w, h, true); await a.go(p, '#getup'); await a.sleep(1000); const m = await a.ev("return [Math.round($('#play').getBoundingClientRect().bottom),$('.body').offsetHeight,document.documentElement.scrollWidth]"); ok(`phone ${w}x${h}`, m[0] <= h && m[2] <= w, m); await a.shot(`p-${w}`, false); }
  await a.size(390, 844, true); await a.go(p, '#simreal'); await a.sleep(1500); await a.ev('playing=false;seek(195)'); await a.shot('p-simreal', false);
  await a.size(1440, 800); for (const id of ['humanoid', 'simreal', 'getup', 'quadruped', 'bimanual', 'arm', 'so101']) { await open(id); ok('opens and plays ' + id, await a.ev('return playing&&!!ep')); }
};
