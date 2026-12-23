export default async (a, p) => {
  const ok = (n, v, x) => console.log(v ? 'ok  ' : 'BAD ', n, x === undefined ? '' : JSON.stringify(x));
  const view = () => a.ev('return [world.yaw,world.tilt,world.zoom,...world.pan].map(v=>+v.toFixed(3))');
  const mouse = (type, x, y, o = {}) => a.send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: 1, clickCount: 1, ...o });
  const drag = async (dx, dy, o = {}) => { await mouse('mousePressed', 400, 450, o); for (let i = 1; i < 6; i++) await mouse('mouseMoved', 400 + dx * i / 5, 450 + dy * i / 5, o); await mouse('mouseReleased', 400 + dx, 450 + dy, { ...o, buttons: 0 }); await a.sleep(150); };
  await a.size(1440, 800); await a.go(p); await a.ev("$('#exBtn').click()"); await a.sleep(7000); await a.shot('menu', false); await a.ev("$$('#exMenu .row')[0].click()"); await a.sleep(2000);
  console.log(await a.ev("return [lens,playing,$('#happened').innerText,$$('.chip').map(e=>e.innerText),$('#m1').innerText,$('#m2').innerText,$('.marks').getBoundingClientRect().bottom]"));
  await a.ev('playing=false;seek(195)'); await a.shot('start', false); const v0 = await view();
  await a.send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: 400, y: 450, deltaX: 0, deltaY: -120 }); await a.sleep(200); ok('wheel ignored before clicking the scene', JSON.stringify(await view()) === JSON.stringify(v0));
  await drag(160, 60); const v1 = await view(); ok('drag rotates', v1[0] !== v0[0] && v1[1] !== v0[1] && v1[3] === v0[3], [v0, v1]); await a.shot('rotated', false);
  await drag(80, 40, { modifiers: 8 }); const v2 = await view(); ok('shift-drag moves', v2[0] === v1[0] && v2[3] !== v1[3], v2);
  await drag(-60, 0, { button: 'right', buttons: 2 }); const v3 = await view(); ok('right-drag moves', v3[0] === v2[0] && v3[3] !== v2[3], v3);
  for (let i = 0; i < 4; i++) await a.send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: 400, y: 450, deltaX: 0, deltaY: -60 }); await a.sleep(300); ok('wheel zooms', (await view())[2] < v3[2], await view()); await a.shot('zoomed', false);
  await a.ev("$('#zres').click()"); ok('reset', JSON.stringify(await view()) === JSON.stringify(v0));
  await a.ev("$('#split').click()"); await a.shot('overlay', false); await a.ev("$('#split').click()");
  await a.ev("setLens('video')"); await a.sleep(200); await a.shot('camera', false); await a.ev("setLens('poses')"); await a.shot('poses', false); await a.ev("setLens('space')");
  for (const [i, t] of [[1, 215], [2, 300]]) { await a.ev(`pick(cmp.eps[${i}]);playing=false;seek(${t})`); await a.sleep(300); await a.shot('trial' + i, false); }
  console.log('draws/s', await a.ev('let n=0,s=performance.now();while(performance.now()-s<1000){t=n%300;draw();n++}return n'));
  for (const id of ['humanoid', 'quadruped', 'bimanual', 'arm', 'so101']) { await a.ev(`location.hash='${id}'`); await a.sleep(1300); ok(id, await a.ev('return playing'), await a.ev('return lens')); if (id === 'humanoid') await a.shot(id, false); }
  await a.size(390, 800, true); await a.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 2 }); await a.go(p, '#simreal'); await a.sleep(1800); await a.ev('playing=false;seek(195)'); await a.shot('phone', false);
  const w0 = await view(), T = (type, pts) => a.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map(([x, y], id) => ({ x, y, id })) }), y = await a.ev("const r=$('#gl').getBoundingClientRect();return r.top+r.height*.5");
  await T('touchStart', [[150, y], [200, y]]); for (let i = 1; i < 6; i++) { await T('touchMove', [[150 - i * 8, y], [200 + i * 8, y]]); await a.sleep(20); } await T('touchEnd', []); await a.sleep(200);
  ok('pinch zooms', (await view())[2] < w0[2], [w0, await view()]); ok('phone fits', await a.ev('return document.documentElement.scrollWidth<=390'));
};
