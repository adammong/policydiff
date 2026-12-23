// Record a walkthrough as numbered frames plus a cursor and caption track. demo_encode.py turns them into a video.
// DEMO=folder with pair.json.gz, rl_lab.json.gz, sonic.json.gz and terminal.json
import { writeFileSync, readFileSync, mkdirSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';

export default async (a, page) => {
  const D = resolve(process.env.DEMO), out = join(a.out, 'frames'), track = [];
  mkdirSync(out, { recursive: true });
  // The page runs on a clock that moves only when a frame is taken.
  await a.send('Page.addScriptToEvaluateOnNewDocument', { source: 'window.__q=[];window.__now=0;window.requestAnimationFrame=f=>__q.push(f);window.__step=ms=>{__now+=ms;const q=__q;__q=[];q.forEach(f=>f(__now))}' });
  await a.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 810, deviceScaleFactor: 4 / 3, mobile: false });
  await a.send('Page.bringToFront');
  let n = 0, cx = 760, cy = 640, caption = '', click = 0, drag = null, hide = false;
  const frame = async () => {
    await a.ev('window.__step&&__step(1000/30)');
    const r = await a.send('Page.captureScreenshot', { format: 'jpeg', quality: 92 });
    writeFileSync(join(out, String(n++).padStart(5, '0') + '.jpg'), Buffer.from(r.result.data, 'base64'));
    track.push({ x: cx, y: cy, click: click > 0 ? click-- : 0, drag, caption, hide });
  };
  const wait = async (s) => { for (let i = 0; i < Math.round(s * 30); i++) await frame(); };
  const mouse = (type, x, y, buttons = 0) => a.send('Input.dispatchMouseEvent', { type, x, y, buttons, button: type === 'mouseMoved' && !buttons ? 'none' : 'left', clickCount: type === 'mouseMoved' ? 0 : 1 });
  const glide = async (x, y, s = 0.7, each = (px, py) => mouse('mouseMoved', px, py)) => { const x0 = cx, y0 = cy, k = Math.round(s * 30); for (let i = 1; i <= k; i++) { const u = i / k, e = u * u * (3 - 2 * u); cx = x0 + (x - x0) * e; cy = y0 + (y - y0) * e; await each(cx, cy); await frame(); } };
  const at = (sel, fx = 0.5, fy = 0.5) => a.ev(`const r=(${sel.startsWith('(') ? sel : `$('${sel}')`}).getBoundingClientRect();return [r.x+r.width*${fx},r.y+r.height*${fy}]`);
  const press = async () => { click = 8; await mouse('mousePressed', cx, cy, 1); await mouse('mouseReleased', cx, cy); await wait(0.25); };
  const tap = async (sel, s, fx, fy) => { const [x, y] = await at(sel, fx, fy); await glide(x, y, s); await press(); };
  const drop = async (file, sel) => {
    const [x, y] = await at(sel), data = { items: [], files: [join(D, file)], dragOperationsMask: 1 }, ev = (type, px, py) => a.send('Input.dispatchDragEvent', { type, x: px, y: py, data });
    cx = 1330; cy = 800; drag = file; await wait(0.3); await ev('dragEnter', cx, cy); await glide(x, y, 1.1, (px, py) => ev('dragOver', px, py)); await wait(0.25); await ev('drop', x, y); drag = null; click = 8; await a.sleep(1500); await wait(0.5);
  };
  // Headless Chrome doesn't draw open menus, so a menu choice shows as a click and then the new value.
  const choose = async (sel, text) => { const [x, y] = await at(sel); await glide(x, y, 0.6); click = 8; await wait(0.2); await a.ev(`const s=$('${sel}'),o=[...s.options].find(o=>o.text==='${text}');s.value=o.value;s.dispatchEvent(new Event('change',{bubbles:true}))`); await wait(0.4); };
  const type = async (s) => { for (const ch of s) { await a.send('Input.insertText', { text: ch }); await frame(); await frame(); } };

  // ---- the command line, replaying output captured from a real run
  const T = JSON.parse(readFileSync(join(D, 'terminal.json'), 'utf8')), esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
  const term = join(resolve(a.out), 'terminal.html');
  writeFileSync(term, `<!doctype html><meta charset="utf-8"><style>body{margin:0;background:#121117;color:#f0eef4;font:21px/1.65 ui-monospace,Menlo,monospace;padding:56px 70px}pre{white-space:pre-wrap;margin:0;font:inherit}b{color:#8fd8a4;font-weight:400}i{color:#a7a3b2;font-style:normal}</style><pre id="p"></pre>`);
  await a.send('Page.navigate', { url: pathToFileURL(term).href }); await a.sleep(500); hide = true;
  const say = (h) => a.ev(`document.getElementById('p').innerHTML=${JSON.stringify(h)}`);
  caption = 'Start with a real robot’s ROS bag and a simulation saved as CSV'; let done = '';
  await say('<b>$</b> ▌'); await wait(0.8);
  for (let i = 2; i <= T.command.length + 1; i += 2) { await say(done + '<b>$</b> ' + esc(T.command.slice(0, i)) + '▌'); await frame(); }
  await wait(0.5); done = '<b>$</b> ' + esc(T.command) + '\n\n';
  caption = 'policydiff import finds the commands in the bag and lines up the two files';
  for (const l of T.output) { done += '<i>' + esc(l) + '</i>\n'; await say(done); await wait(0.3); }
  await wait(2.6);

  // ---- a bag against a CSV
  await a.go(page); hide = false; caption = 'Drop the result on the page'; await wait(0.9);
  await drop('pair.json.gz', '.slot.sa');
  caption = 'Signals with the biggest gaps come first. Here it’s the right gripper'; await wait(2.2);
  await tap('#m2', 0.8); caption = 'At the biggest gap, the real gripper is 0.36 rad (about 20°) from the simulated one'; await wait(1);
  { const [x, y] = await at("($$('#slist .sg')[1].querySelector('canvas'))", 0.33); await glide(x, y, 0.8); await wait(1.6); }
  await choose('#grp', 'Commands'); caption = 'The commands match, so the difference comes from the robot. The simulation has no bottle to grip'; await wait(3.2);

  // ---- two policies, one file each
  await tap('#newBtn', 0.7); await a.sleep(300); caption = 'To compare two policies, add one file for each'; await wait(0.8);
  await drop('rl_lab.json.gz', '.slot.sa'); await drop('sonic.json.gz', '.slot.sb');
  caption = 'You see what happened first, then the score for each run'; await wait(2.6);
  await tap("($$('.chip')[2])", 0.8); caption = 'Pick a run. In this one, both robots get a 2.5 m/s shove'; await wait(0.8);
  await choose('#sig', 'Pelvis height'); { const [x, y] = await at('#gap', 0.24); await glide(x, y, 0.5); await press(); }
  await tap('#play', 0.7); caption = 'RL Lab falls and SONIC recovers'; await wait(3.4); await tap('#play', 0.4);
  await tap('#m1', 0.6); caption = '“Split” jumps to the moment they start to differ'; await wait(1.6);
  await tap('#split', 0.7); caption = 'Overlay puts both robots in one scene. Drag to turn it'; await wait(0.8);
  { const [x, y] = await at('#gl', 0.4, 0.6); await glide(x, y, 0.5); await mouse('mousePressed', cx, cy, 1); await glide(x + 230, y - 20, 1.6, (px, py) => mouse('mouseMoved', px, py, 1)); await mouse('mouseReleased', cx, cy); }
  await tap('#play', 0.6); await wait(1.5); await tap('#play', 0.3);
  await tap('#t-signals', 0.7); caption = 'Signals shows every joint side by side'; await wait(2.2);
  await tap('#t-space', 0.6); caption = 'Leave a note at this moment'; for (let i = 1; i <= 15; i++) { await a.ev(`scrollTo(0,${i * 8})`); await frame(); } await tap('#ni', 0.6); await type('RL Lab never gets its feet back under it'); await tap('#nf .btn', 0.5); await wait(0.9);
  for (let i = 14; i >= 0; i--) { await a.ev(`scrollTo(0,${i * 8})`); await frame(); } await tap('#expBtn', 0.8); caption = 'Export saves a report that opens in any browser, with your notes and view'; await wait(1.2); await tap('#dl', 0.6); await wait(2.4);
  writeFileSync(join(a.out, 'track.json'), JSON.stringify(track)); console.log(n, 'frames', (n / 30).toFixed(1), 's', await a.ev("return [$('#title').innerText,$('#notes').innerText,$('#err').innerText]"));
};
