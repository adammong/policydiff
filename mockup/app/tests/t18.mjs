// The Model tab. CASES=file from model_cases.py also checks that the page and the Python command agree.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
export default async (a, p) => {
  const ok = (n, v, x) => console.log(v ? 'ok  ' : 'BAD ', n, x === undefined ? '' : JSON.stringify(x));
  const files = async (...f) => { const { result: { root } } = await a.send('DOM.getDocument'); const { result: { nodeId } } = await a.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' }); await a.send('DOM.setFileInputFiles', { nodeId, files: f.map((x) => resolve(x)) }); await a.sleep(800); };
  const write = (n, x) => { const f = join(a.out, n); writeFileSync(f, JSON.stringify(x)); return f; };
  const click = async (sel) => { const [x, y] = await a.ev(`const e=${sel.startsWith('(') ? sel : `$('${sel}')`};e.scrollIntoView({block:'nearest'});const r=e.getBoundingClientRect();return [r.x+r.width/2,r.y+Math.min(r.height/2,20)]`); for (const type of ['mousePressed', 'mouseReleased']) await a.send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: type === 'mousePressed' ? 1 : 0, clickCount: 1 }); await a.sleep(300); };
  const text = (s) => a.ev(`return $('${s}').innerText`);
  const lin = (i, o) => ({ op: 'Linear', in: i, out: o, parameters: i * o + o });
  const model = (n, parts, facts = {}) => ({ file: n + '.pt', format: 'pytorch', facts: { parameters: { value: 100, from: 'file' }, ...facts }, parts });
  const run = (name, policy) => ({ name, source: 'T', outcome: 'Recorded', has_rewards: false, score: 0, frames: Array.from({ length: 40 }, (_, i) => [0, i, i / 2, null]), ...(policy === undefined ? {} : { policy }) });
  const pair = (x, y) => [{ format: 1, task: 'T', seed: 0, dt: 0.05, signals: [['x'], ['u']], runs: [run('A', x), run('B', y)] }];

  if (process.env.CASES) {
    const cases = JSON.parse(readFileSync(process.env.CASES, 'utf8')); let bad = 0; await a.go(p);
    for (let i = 0; i < cases.length; i += 50) bad += await a.ev(`const C=${JSON.stringify(cases.slice(i, i + 50))};return C.filter(c=>{const r=compareModels(c.a,c.b);return !policyOk(c.a)||JSON.stringify([r.facts.map(f=>[f.key,f.status]),r.facts.map(f=>factText(f.key,f.a)),r.parts.map(q=>[q.a?.id??null,q.b?.id??null,q.status,q.layers.map(l=>l.status)])])!==JSON.stringify([c.facts,c.text,c.parts])}).length`);
    ok(`page and command agree on ${cases.length} random pairs`, !bad, bad);
  }

  await a.size(1440, 900); await a.go(p, '#quadruped'); await a.sleep(1200); await a.send('Page.bringToFront');
  ok('the line under the score sums up both models', (await text('#modelsT')) === '243K vs 189K parameters · 270 vs 45 inputs', await text('#modelsT'));
  await click('#modelsB'); ok('Compare models opens the tab and pauses', await a.ev("return lens==='model'&&!playing&&document.activeElement===$('#t-model')&&!$('.model').hidden"));
  const rows = await a.ev("return $$('.model tr').map(r=>[...r.children].map(c=>c.innerText))"); ok('stats', rows.some((r) => r.join('|') === 'Parameters|243,231|189,324|−22%') && rows.some((r) => r.join('|') === 'Training steps|Not provided|Not provided|'), rows.slice(1));
  ok('parts', JSON.stringify(await a.ev("return $$('.part .st').map(e=>e.innerText)")) === '["Only in HIMLoco","Changed"]');
  await click("($$('.part summary')[1])"); const ly = await a.ev("return $$('.part')[1].querySelector('.ly').innerText.split('\\n')"); ok('a click shows the layers and marks the changed one', ly.join('|').startsWith('Linear 64 → 512|Linear 45 → 512|Changed|ELU|ELU'), ly.slice(0, 5));
  await a.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9 }); await a.ev("$$('.part summary')[0].focus()"); await a.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' }); await a.sleep(200); ok('Enter opens a part', await a.ev("return $$('.part')[0].open"));
  await click('#t-signals'); ok('other tabs bring the timeline back', await a.ev("return $('.time').offsetHeight>0&&$('.model').hidden")); await click('#t-model'); await click("($$('.chip')[1])"); ok('the tab stays open for another seed', await a.ev("return lens==='model'&&$$('.model tr').length>5"));

  const save = async (keep) => { await a.ev("$('#expBtn').click()"); if (!keep) await click('#inc'); await click('#dl'); const f = join(a.out, 'unitree-go2-obstacle-course-report.html'); for (let i = 0; i < 80 && !existsSync(f); i++) await a.sleep(200); await a.sleep(1500); const g = join(a.out, keep ? 'with.html' : 'without.html'); writeFileSync(g, readFileSync(f)); writeFileSync(f, ''); await a.ev("$('#dlg').close()"); return g; };
  const withF = await save(true); (await import('node:fs')).rmSync(join(a.out, 'unitree-go2-obstacle-course-report.html')); const without = await save(false);
  await a.go(withF); await a.sleep(900); ok('a report keeps the model info and the open tab', await a.ev("return hasModels(cmp)&&lens==='model'&&$$('.part').length===2"));
  await a.go(without); await a.sleep(900); ok('unticking the box leaves it out', await a.ev("return !hasModels(cmp)&&$('#models').hidden&&$('#t-model').hidden&&lens!=='model'&&!JSON.stringify(cmp.raw).includes('estimator')"));

  const M = model('one', [{ id: 'net', layers: [lin(4, 8), { op: 'Block', count: 3, layers: [lin(8, 8), { op: 'GELU' }], parameters: 216 }] }], { training_steps: { value: 2000, unit: 'iterations', from: 'you' }, robot_hours: { value: 3, from: 'you' } });
  await a.go(p); await files(write('one.json', pair(M))); ok('info for one model still shows', (await text('#modelsT')) === 'A: 100 parameters', await text('#modelsT')); await click('#modelsB'); await click('.part summary'); const t = await text('.model');
  ok('typed-in facts, blocks and the missing side are clear', /2,000 iterations\s+typed in/.test(t) && /Robot hours/.test(t) && /3 blocks of 2 layers/.test(t) && /No model info/.test(t) && !/None|undefined|NaN/.test(t), t.slice(0, 200)); await a.shot('one-sided', false);
  await a.go(p); await files(write('two.json', pair(M, model('two', M.parts, { training_steps: { value: 2000, unit: 'epochs', from: 'file' } })))); await click('#modelsB'); ok('different units are not compared', /Different units/.test(await text('.model')) && /Same/.test(await a.ev("return $('.part .st').innerText")));
  await a.ev("$('#swap').click()"); await a.sleep(300); ok('Swap swaps the models', await a.ev("return modelsOf(cmp)[0].file==='two.pt'"));
  for (const [n, bad] of [['text', 'x'], ['no parts', { file: 'a', format: 'b', facts: {} }], ['bad layer', model('x', [{ id: 'n', layers: [5] }])], ['bad fact', model('x', [], { parameters: { value: 'many', from: 'file' } })], ['repeated part', model('x', [{ id: 'n', layers: [] }, { id: 'n', layers: [] }])]]) { await a.go(p); await files(write('bad.json', pair(bad, M))); ok('broken model info is left out: ' + n, await a.ev('return !!cmp&&!modelsOf(cmp)[0]&&!!modelsOf(cmp)[1]')); }
  await a.go(p); await files(write('html.json', pair(model('<img src=x onerror=boom()>', [{ id: '<b>x</b>', layers: [{ op: '<i>op</i>' }] }]), M))); await click('#modelsB'); ok('names are shown as text', await a.ev("return !$('.model img')&&$('.model').innerText.includes('<b>x</b>')"));
  const long = 'layer_'.repeat(30); await a.go(p); await files(write('big.json', pair(model(long, Array.from({ length: 40 }, (_, i) => ({ id: long + i, layers: Array.from({ length: 60 }, (_, j) => lin(j + 1, i + 1)) }))), model(long, Array.from({ length: 40 }, (_, i) => ({ id: long + i, layers: Array.from({ length: 60 }, (_, j) => lin(j + 2, i + 1)) })))))); const t0 = Date.now(); await click('#modelsB'); ok('2,400 layers open quickly', Date.now() - t0 < 2500, Date.now() - t0);
  await a.go(p, '#arm'); await a.sleep(800); ok('examples without model info look as before', await a.ev("return $('#models').hidden&&$('#t-model').hidden")); await a.ev("$('#expBtn').click()"); ok('and Export has no model option', await a.ev("return $('#incL').hidden"));

  for (const [w, h, m] of [[390, 844, true], [320, 640, true], [844, 390, true], [768, 1024, false], [1280, 600, false]]) for (const id of ['quadruped', 'humanoid']) { await a.size(w, h, m); await a.go(p, '#' + id); await a.sleep(900); await a.ev("$('#modelsB').click();$$('.part').forEach(d=>d.open=true)"); await a.sleep(300); const v = await a.ev("const q=$('.model');return {page:document.documentElement.scrollWidth,tab:q.scrollWidth-q.clientWidth,height:q.offsetHeight}"); ok(`${w}x${h} ${id}`, v.page <= w && v.tab <= 0 && v.height > 80, v); await a.shot(`${w}-${id}`, false); }
};
