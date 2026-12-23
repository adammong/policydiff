// Replays the problems found in the second December test round.
import { existsSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { gzipSync } from 'node:zlib';
export default async (a, p) => {
  const ok = (n, v, x) => console.log(v ? 'ok  ' : 'BAD ', n, x === undefined ? '' : JSON.stringify(x));
  const files = async (k, ...f) => { await a.ev(`aim=${k}`); const { result: { root } } = await a.send('DOM.getDocument'); const { result: { nodeId } } = await a.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' }); await a.send('DOM.setFileInputFiles', { nodeId, files: f.map((x) => resolve(x)) }); await a.sleep(1000); };
  const key = async (key, code, n, text) => { await a.send('Input.dispatchKeyEvent', { type: text ? 'keyDown' : 'rawKeyDown', key, code, windowsVirtualKeyCode: n, text }); await a.send('Input.dispatchKeyEvent', { type: 'keyUp', key, code, windowsVirtualKeyCode: n }); await a.sleep(200); };
  const click = async (sel) => { const [x, y] = await a.ev(`const r=$('${sel}').getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]`); for (const type of ['mousePressed', 'mouseReleased']) await a.send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: type === 'mousePressed' ? 1 : 0, clickCount: 1 }); await a.sleep(250); };
  const write = (n, x) => { const f = join(a.out, n); writeFileSync(f, Buffer.isBuffer(x) ? x : JSON.stringify(x)); return f; };
  const run = (name, s = 1, extra = {}) => ({ name, source: 'Test', outcome: 'Recorded', score: 5, frames: Array.from({ length: 60 }, (_, i) => [0.1, Math.round(4000 * i / 59), 0.8 * s * Math.sin(i / 9), 0.4 + 0.2 * s * Math.sin(i / 9), 0.1, null]), ...extra });
  const epi = (runs, extra = {}) => [{ format: 1, task: 'T', seed: 0, dt: 0.05, signals: [['encoder', 'elbow', 'height'], ['u']], runs, ...extra }];
  const err = () => a.ev("return $('#slotErr').innerText");

  await a.size(1440, 800); await a.send('Page.bringToFront');
  await a.go(p); await click('#exBtn'); await a.sleep(300); ok('menu opens with pictures and unpacks nothing', await a.ev("return $$('#exMenu .row').length===tags.size&&$$('#exMenu .row img').every(i=>i.naturalWidth>0)&&!Object.keys(ready).length")); await a.shot('menu', false);
  await key('Escape', 'Escape', 27); ok('Escape leaves nothing focused after a click', await a.ev('return document.activeElement===document.body'));
  for (const id of ['arm', 'bimanual', 'quadruped', 'humanoid']) { await a.ev(`location.hash='${id}'`); await a.sleep(1500); } ok('only three examples stay in memory', await a.ev('return Object.keys(ready).length===3'), await a.ev('return Object.keys(ready)'));

  await a.ev('playing=false;pick(cmp.eps[2]);playing=false'); ok('blown-up commands do not set the scale', await a.ev('return ep.sigs.filter(s=>s.g===1).every(s=>ep.thrFor(s)<5)'), await a.ev('const s=ep.sigs.filter(s=>s.g===1);return [Math.max(...s.map(q=>ep.thrFor(q))),num(1.02e21)]'));
  await a.ev("setLens('signals');$('#grp').value=1;list();seek(110)"); await a.shot('shove-commands', false); await a.ev("setLens('space')");
  console.log('   ', await a.ev("return [$('#verdict').innerText,$('#happened').innerText]"));
  await a.ev('seek(66);world.split=false;draw()'); ok('overlay shows a shove arrow for each robot', await a.ev('return world.arrows.filter(o=>o.visible).length===2')); await a.shot('overlay-shove', false);
  await a.ev('world.split=true;draw()'); await click('#expBtn'); await key('Escape', 'Escape', 27); await key(' ', 'Space', 32, ' '); ok('Space plays after Export is closed', await a.ev("return playing&&!$('#dlg').open")); await a.ev('playing=false;draw()');
  await a.ev("$('#expBtn').click();$('#gha').open=true"); await a.shot('export', false); await a.ev("$('#dlg').close()");
  await a.ev("ep.primary=ep.sigs[0];$('#thr').value='.33';$('#thr').oninput({target:$('#thr')})"); ok('a custom threshold applies to every shove', await a.ev('return cmp.eps.every(e=>e.thrFor(e.sigs[0])===.33)'));

  await a.ev('seek(80);world.yaw=1.1;world.tilt=.5;world.zoom=.7;world.pan=[.1,.05,.1];world.split=false;draw()'); const cam = await a.ev('return JSON.stringify(world.cam0)'); await a.ev("$('#expBtn').click();$('#dl').click()"); const rep = join(a.out, 'unitree-g1-shove-test-report.html'); for (let i = 0; i < 80 && !existsSync(rep); i++) await a.sleep(200); await a.sleep(1000);
  await a.go(rep); await a.sleep(1000); ok('a report opens with the same view', await a.ev(`return JSON.stringify(world.cam0)==='${cam}'&&!world.split&&I()===80`), await a.ev('return world.cam0'));

  await a.go(p, '#so101'); await a.sleep(1000); await a.ev("$('#align').click();ep.full=true;fresh();draw()"); ok('alignment and full run are saved in reports', await a.ev("const d=new DOMParser().parseFromString(await report(),'text/html'),e=Object.values(JSON.parse(d.querySelector('script#saved').textContent).eps)[0];return e.full&&e.off.some(Boolean)"));
  await a.go(p, '#shelf'); await a.sleep(1500); await a.ev('playing=false;for(let i=0;i<20;i++)world.move(300,200);draw()'); await a.shot('shelf-pan', false); ok('the robot stays on screen when panned', await a.ev('const c=world.cam,v=new T.Vector3();return [...scene(ep).robot].some(b=>{v.setFromMatrixPosition(world.rigs[1].bodies[b].matrixWorld).project(c);return Math.abs(v.x)<1&&Math.abs(v.y)<1})'));
  await a.ev("world.reset();for(let i=0;i<30;i++)$('#zin').click()"); await a.sleep(200); await a.shot('shelf-zoom', false); ok('zoom stops outside the robot', await a.ev('return world.dist>=.2'), await a.ev('return world.dist')); console.log('   ', await a.ev("return [$('#about').innerText,$$('.chip')[0].innerText,$('#creditT').textContent]"));

  await a.go(p); await files(null, write('mixed.json', epi([run('A'), run('B', -1)]))); ok('one large signal does not hide the rest', await a.ev('return ep.divergence(ep.sigs[1])!=null&&ep.divergence(ep.sigs[2])!=null'), await a.ev('return ep.sigs.map(s=>ep.thrFor(s))'));
  const f = write('swap.json', epi([run('A'), run('B', 0.5)])); await a.go(p); await files(null, f); await a.ev("$('#ni').value='first';$('#nf').requestSubmit();$('#swap').click();$('#ni').value='second';$('#nf').requestSubmit()"); await a.go(p); await files(null, f); ok('notes survive Swap and reload', /first[\s\S]*second/.test(await a.ev("return $('#notes').innerText"))); await a.ev("$('#swap').click()"); ok('and Swap again', /first[\s\S]*second/.test(await a.ev("return $('#notes').innerText")));
  const mid = epi([run('A'), run('B', 0.5)]); mid[0].runs[0].frames[30][2] += 0.3; await a.go(p); await files(null, write('mid.json', mid)); ok('a file that differs only in the middle has its own notes', !(await a.ev("return $('#notes').innerText")));

  const model = (n, extra = {}) => ({ bodies: n, geoms: [{ kind: 'box', body: n - 1, pos: [0, 0, 0], quat: [1, 0, 0, 0], size: [0.1, 0.1, 0.1], color: [1, 1, 1, 1] }], meshes: {}, joints: [], ...extra }), pose = (n, w = 7) => ({ motion: { poses: Array.from({ length: 60 }, () => Array.from({ length: n }, () => [0, 0, 0.5, 1, 0, 0, 0].slice(0, w))) } });
  await a.go(p); await files(0, write('m3.json', epi([run('A', 1, pose(3))], { model: model(3) }))); await files(1, write('m5.json', epi([run('B', 1, pose(5))], { model: model(5) }))); ok('two different robots are refused', !(await a.ev('return !!cmp')), await err());
  const bad = { 'one body': [model(1), pose(1)], 'joint on a missing body': [model(3, { joints: [{ name: 'j', body: 9 }] }), pose(3)], 'short poses': [model(3), pose(3, 3)], 'unknown shape': [model(3, { geoms: [{ kind: 'torus', body: 1, pos: [0, 0, 0], quat: [1, 0, 0, 0], size: [1, 1, 1] }] }), pose(3)] };
  for (const [n, [m, q]] of Object.entries(bad)) { await a.go(p); await files(null, write('bad.json', epi([run('A', 1, q), run('B', 1, q)], { model: m }))); ok('refused: ' + n, /can’t be drawn/.test(await err()), await err()); }
  await a.go(p); const z = gzipSync(JSON.stringify(epi([run('A'), run('B')]))); await files(null, write('cut.json.gz', z.subarray(0, z.length >> 1))); ok('damaged .gz is explained', /damaged/.test(await err()), await err());

  for (const [w, h, m] of [[390, 844, true], [360, 740, true], [320, 640, true], [750, 342, true], [568, 320, true], [863, 360, true], [1024, 600, false], [1280, 600, false], [1280, 481, false], [768, 600, false], [1440, 800, false]]) for (const id of ['humanoid', 'simreal', 'so101', 'shelf']) {
    await a.size(w, h, m); await a.go(p, '#' + id); await a.sleep(900); const v = await a.ev("const r=$('#read');return {play:Math.round($('#play').getBoundingClientRect().bottom),stage:$('.body').offsetHeight,signal:$('#sig').offsetWidth,readout:r.scrollWidth<=r.clientWidth+1,wide:document.documentElement.scrollWidth}");
    ok(`${w}x${h} ${id}`, v.play <= h && v.signal >= 90 && v.readout && v.wide <= w && v.stage >= 90, v); if (['humanoid', 'so101'].includes(id)) await a.shot(`s-${w}-${id}`, false);
  }
};
