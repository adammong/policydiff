export default async (a, p) => {
  const ok = (n, v, x) => console.log(v ? 'ok  ' : 'BAD ', n, x === undefined ? '' : JSON.stringify(x));
  const info = "return [$('#title').innerText,$('#happened').innerText,$('#verdict').innerText,$('#tol').value,$$('.chip').map(e=>e.innerText.replace(/\\n/g,' | ')),ep.label,playing,$('#m1').innerText,$('.marks').getBoundingClientRect().bottom]";
  await a.size(1440, 800); await a.go(p); await a.ev("$('#exBtn').click()"); await a.sleep(8000); await a.shot('menu', false);
  for (const [id, ts] of [['humanoid', [72, 80, 95, 150]], ['getup', [0, 25, 50, 120]]]) {
    await a.ev(`location.hash='${id}'`); await a.sleep(1800); console.log(id, await a.ev(info));
    for (const t of ts) { await a.ev(`playing=false;seek(${t})`); await a.sleep(200); await a.shot(id + t, false); }
    await a.ev("setLens('poses')"); await a.shot(id + '-poses', false);
  }
  for (const id of ['simreal', 'quadruped', 'bimanual', 'arm', 'so101']) { await a.ev(`location.hash='${id}'`); await a.sleep(1300); ok(id, await a.ev('return playing&&!!ep'), await a.ev('return lens')); }
  await a.size(390, 800, true);
  for (const id of ['humanoid', 'getup']) { await a.go(p, '#' + id); await a.sleep(1300); await a.shot('m-' + id, false); ok('phone fits', await a.ev('return document.documentElement.scrollWidth<=390')); }
};
