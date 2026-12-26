// The page behind `policydiff rank`: a ranking, the scenes where the ticked policies differ
// most, and a replay of up to four of them together.
(() => {
  const T = window.THREE;
  const $ = (id) => document.getElementById(id);
  const data = JSON.parse($('data').textContent);
  const COLORS = ['#8cbfff', '#ffaa79', '#8ee0a4', '#d9a8ff'];
  const LISTED = 6;
  const success = data.metric === 'success';
  const byName = new Map(data.policies.map((p) => [p.policy, p]));

  // Picked policies keep their color while others come and go.
  const picks = [null, null, null, null];
  let scene = 0,
    listed = LISTED,
    sort = null,
    onlyTask = null,
    showing = 'different',
    time = 0,
    playing = false,
    speed = 1,
    layout = 'overlay',
    signal = null,
    loaded = [],
    loading = 0;

  const chosen = () =>
    picks.flatMap((name, slot) =>
      name === null ? [] : [{ name, slot, color: COLORS[slot], run: runAt(name, scene) }],
    );
  // A policy that never ran a scene has no run there (--missing fail).
  const runAt = (name, i) => data.runs[data.grid[name][i]] ?? null;
  const seconds = (v) => v.toFixed(1) + ' s';
  const el = (tag, props = {}, ...kids) => {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...kids);
    return node;
  };
  // Long checkpoint names wrap at their separators, not inside a number.
  const wrap = (name) => name.split(/(?<=[_\-./])/).flatMap((part) => [part, el('wbr')]);
  const tint = (node, color) => {
    node.style.setProperty('--c', color);
    return node;
  };

  // --- Ranking ---------------------------------------------------------------------------

  // The nudge keeps 57.5% from rounding down when it is stored as 57.4999….
  const percent = (v) => Math.round(100 * v + 1e-9) + '%';
  function show(value, unit) {
    if (value === null || value === undefined) return '–';
    if (unit === '×') return value.toFixed(2) + '×';
    if (unit === '%') return percent(value / 100);
    const size = Math.abs(value);
    const text = size >= 100 ? Math.round(value).toLocaleString('en-US') : String(size < 1 ? +value.toFixed(2) : +value.toPrecision(3));
    return (unit ? text + ' ' + unit : text).replace('-', '−');
  }
  const score = (v) => (success ? percent(v) : show(v, ''));

  const contenders = data.policies.filter((p) => p.could_be_best);
  const groupNames = Object.keys(data.policies[0].groups);
  const columns = [
    {
      key: 'value',
      label: success ? 'Success' : 'Reward',
      better: 'high',
      note: success ? 'Share of the scenes this policy solved' : 'Average total reward',
      best: contenders.length === 1 ? contenders[0].policy : null,
      get: (p) => p.value,
      text: (p) => score(p.value),
    },
    ...(groupNames.length > 1 && groupNames.length <= 6
      ? groupNames.map((g) => ({
          key: 'group:' + g,
          label: g,
          better: 'high',
          note: g + ' only',
          get: (p) => p.groups[g],
          text: (p) => score(p.groups[g]),
        }))
      : []),
    ...data.columns.map((c) => ({
      ...c,
      get: (p) => p.columns[c.key],
      text: (p) => show(p.columns[c.key], c.unit),
    })),
  ];
  const low = Math.min(0, ...data.policies.map((p) => p.low ?? p.value));
  const high = success ? 1 : Math.max(...data.policies.map((p) => p.high ?? p.value));

  function range(p) {
    const x = (v) => 4 + (92 * (v - low)) / (high - low || 1);
    const title = p.low === null ? '' : `95% range: ${score(p.low)} to ${score(p.high)}`;
    return `<svg class="range" viewBox="0 0 100 14"><title>${title}</title><path d="M4 7H96" stroke="#35363a"/>${
      p.low === null ? '' : `<path d="M${x(p.low)} 7H${x(p.high)}" stroke="#8b8e98" stroke-width="2"/>`
    }<circle cx="${x(p.value)}" cy="7" r="3.5" fill="currentColor"/></svg>`;
  }

  function drawTable() {
    const table = $('table');
    const focus = document.activeElement?.closest?.('tr')?.dataset.policy;
    const head = el('tr', {}, el('th', { scope: 'col' }, el('button', { textContent: 'Policy', disabled: true })));
    columns.forEach((c, i) => {
      const th = el('th', { scope: 'col', title: c.note });
      const button = el('button', { textContent: c.label });
      button.onclick = () => {
        const first = c.better === 'low' ? 1 : -1;
        sort = sort?.key === c.key && sort.sign === first ? { key: c.key, sign: -first } : { key: c.key, sign: first };
        drawTable();
      };
      if (sort?.key === c.key) th.ariaSort = sort.sign > 0 ? 'ascending' : 'descending';
      th.append(button);
      head.append(th);
      if (!i) head.append(el('th', { scope: 'col', title: '95% range for the true value' }, el('button', { textContent: '95% range', disabled: true })));
    });
    const body = el('tbody');
    const full = picks.every((p) => p !== null);
    const ordered = (list) => {
      if (!sort) return list;
      const { get } = columns.find((c) => c.key === sort.key);
      const rank = (p) => (typeof get(p) === 'number' ? sort.sign * get(p) : Infinity);
      return [...list].sort((a, b) => rank(a) - rank(b));
    };
    const row = (p) => {
      const slot = picks.indexOf(p.policy);
      const tr = el('tr', { className: (p.could_be_best ? '' : 'out ') + (slot >= 0 ? 'on' : '') });
      tr.dataset.policy = p.policy;
      const box = el('input', { type: 'checkbox', checked: slot >= 0, disabled: slot < 0 && full });
      box.onchange = () => pick(p.policy);
      if (slot >= 0) tint(box, COLORS[slot]);
      tr.append(el('td', {}, el('label', {}, box, el('span', {}, ...wrap(p.policy)))));
      columns.forEach((c, i) => {
        const td = el('td', { title: c.note });
        const best = c.best === p.policy;
        td.append(best ? el('b', { textContent: c.text(p) }) : c.text(p));
        tr.append(td);
        if (!i) tr.append(el('td', { innerHTML: range(p) }));
      });
      tr.onclick = (e) => {
        if (!e.target.closest('label')) pick(p.policy);
      };
      return tr;
    };
    body.append(...ordered(contenders).map(row));
    const rest = data.policies.filter((p) => !p.could_be_best);
    if (rest.length) {
      const cut = el('tr', { className: 'cut' });
      cut.append(el('td', { colSpan: columns.length + 2, textContent: `Clearly worse than ${data.policies[0].policy}` }));
      body.append(cut, ...ordered(rest).map(row));
    }
    table.replaceChildren(el('thead', {}, head), body);
    $('limit').textContent = full ? 'Four can play together. Untick one to pick another.' : 'Tick up to four to play them together.';
    $('ranking').classList.toggle('cropped', table.scrollWidth > table.parentElement.clientWidth + 1);
    if (focus) table.querySelector(`tr[data-policy="${CSS.escape(focus)}"] input`)?.focus();
  }

  function pick(name) {
    const at = picks.indexOf(name);
    if (at >= 0) picks[at] = null;
    else {
      const free = picks.indexOf(null);
      if (free < 0) return drawTable();
      picks[free] = name;
    }
    listed = LISTED;
    drawTable();
    drawTasks();
    drawScenes();
    load(false);
  }

  // --- Tasks -----------------------------------------------------------------------------

  const tasks = [...new Set(data.scenes.map((s) => s.task))].map((name) => ({
    name,
    scenes: data.scenes.flatMap((s, i) => (s.task === name ? [i] : [])),
  }));

  // One row per task: where each ticked policy is strong or weak. Clicking filters the scenes.
  function drawTasks() {
    const picked = chosen();
    $('tasks').hidden = tasks.length < 2 || !picked.length;
    if ($('tasks').hidden) return;
    const rows = tasks.map((t) => {
      const values = picked.map((p) => {
        const results = byName.get(p.name).results;
        return t.scenes.reduce((sum, i) => sum + results[i], 0) / t.scenes.length;
      });
      return { ...t, values, spread: Math.max(...values) - Math.min(...values) };
    });
    rows.sort((a, b) => b.spread - a.spread);
    const head = el('tr', {}, el('th', { scope: 'col', textContent: `Task, by how much these differ` }));
    head.append(...picked.map((p) => tint(el('th', { scope: 'col', className: 'name', textContent: p.name }), p.color)));
    head.append(el('th', { scope: 'col', textContent: 'Scenes' }));
    const body = rows.map((t) => {
      const button = el('button', { textContent: t.name || '(no task)', title: 'Show only this task below' });
      button.ariaPressed = String(onlyTask === t.name);
      button.onclick = () => {
        onlyTask = onlyTask === t.name ? null : t.name;
        listed = LISTED;
        drawTasks();
        drawScenes();
      };
      return el('tr', {}, el('td', {}, button), ...t.values.map((v) => el('td', { textContent: score(v) })), el('td', { textContent: t.scenes.length }));
    });
    $('tasks').firstElementChild.replaceChildren(el('thead', {}, head), el('tbody', {}, ...body));
  }

  // --- Scenes worth watching -------------------------------------------------------------

  const watchable = (i) => {
    const runs = chosen().flatMap(({ name }) => data.grid[name][i] ?? []);
    return runs.length > 0 && (!data.saved || runs.every((run) => run in data.saved.runs));
  };
  const allScores = data.runs.map((r) => r.score);
  const scoreSpan = Math.max(...allScores) - Math.min(...allScores) || 1;

  // How much the ticked policies differ on a scene, and why. The text mixes words with
  // policies, which are drawn as names in their own color.
  function difference(i) {
    const all = chosen().map((c) => ({ ...c, run: runAt(c.name, i) }));
    const runs = all.filter((r) => r.run);
    const by = (test) => runs.filter((r) => test(r.run));
    const ok = by((r) => r.success === true);
    const bad = by((r) => r.success === false);
    const absent = all.filter((r) => !r.run);
    const list = (items) => items.flatMap((r, n) => (n ? [', ', r] : [r]));
    if (absent.length) return { size: 40, text: [...list(absent), ' did not run this scene'] };
    if (runs.length === 1) {
      const { run } = runs[0];
      if (run.success === false) return { size: 3, text: ['Fails' + (run.ended_early ? ` at ${seconds(run.seconds)}` : '')] };
      if (run.ended_early) return { size: 2, text: [`Ends early at ${seconds(run.seconds)}`] };
      return { size: -run.score / scoreSpan, text: [success ? 'Succeeds' : `Reward ${show(run.score, '')}`] };
    }
    const early = by((r) => r.ended_early);
    const longest = Math.max(...runs.map((r) => r.run.seconds));
    const order = [...runs].sort((a, b) => b.run.score - a.run.score);
    const gap = (order[0].run.score - order.at(-1).run.score) / scoreSpan;
    if (ok.length && bad.length)
      return {
        size: 30 + Math.min(ok.length, bad.length) + gap,
        text: [...list(ok), ok.length > 1 ? ' succeed, ' : ' succeeds, ', ...list(bad), bad.length > 1 ? ' fail' : ' fails'],
      };
    if (early.length && early.length < runs.length) {
      const first = Math.min(...early.map((r) => r.run.seconds));
      return {
        size: 20 + (longest - first) / longest,
        text: early.flatMap((r, n) => [n ? ', ' : '', r, ` ends early at ${seconds(r.run.seconds)}`]),
      };
    }
    const timed = by((r) => r.success_seconds !== null).sort((a, b) => a.run.success_seconds - b.run.success_seconds);
    if (timed.length > 1) {
      const late = timed.at(-1).run.success_seconds - timed[0].run.success_seconds;
      if (late > 0) return { size: 10 + late / longest, text: [timed.at(-1), ` takes ${seconds(late)} longer than `, timed[0]] };
    }
    if (bad.length === runs.length) return { size: 1 + gap, text: ['All fail'] };
    if (gap > 0)
      return { size: 2 + gap, text: ['Reward: ', order[0], ` ${show(order[0].run.score, '')}, `, order.at(-1), ` ${show(order.at(-1).run.score, '')}`] };
    return { size: 0, text: ['Same result'] };
  }

  function sceneName(i) {
    const { task, seed } = data.scenes[i];
    return tasks.length > 1 ? `${task} · seed ${seed}` : `Seed ${seed}`;
  }

  function drawScenes() {
    const picked = chosen();
    const failing = picked.find((p) => p.name === showing);
    if (!failing) showing = 'different';
    const fails = (i) => {
      const run = runAt(failing.name, i);
      return !run || run.success === false || run.ended_early;
    };
    const order = data.scenes
      .flatMap((s, i) => (onlyTask !== null && s.task !== onlyTask ? [] : [{ i, ...difference(i) }]))
      .filter((s) => !failing || fails(s.i))
      .sort((a, b) => b.size - a.size || a.i - b.i);
    const open = order.filter((s) => watchable(s.i));
    const choices = [['different', picked.length > 1 ? 'Scenes, most different first' : 'Scenes, worst first']];
    if (data.runs.some((r) => r.success === false || r.ended_early)) choices.push(...picked.map((p) => [p.name, `Scenes where ${p.name} fails or ends early`]));
    $('showing').replaceChildren(...choices.map(([value, text]) => new Option(text, value, false, value === showing)));
    $('count').textContent = `${data.saved ? `${open.length} of ${order.length} scenes are in this file` : `${order.length} scene${order.length === 1 ? '' : 's'}`}${onlyTask === null ? '' : ` · ${onlyTask || '(no task)'}`}`;

    // One strip per policy, with every scene in order.
    const values = data.policies.flatMap((p) => p.results);
    const lo = Math.min(...values),
      hi = Math.max(...values);
    $('strips').hidden = data.scenes.length > 200;
    $('strips').replaceChildren(
      ...($('strips').hidden ? [] : picked).map(({ name, color }) => {
        const strip = tint(el('div', { className: 'strip' }), color);
        byName.get(name).results.forEach((v, i) => {
          const cell = el('button', { className: i === scene ? 'now' : '', tabIndex: -1, disabled: !watchable(i) });
          cell.title = `${name}, ${sceneName(i)}: ${success ? (v === 1 ? 'success' : v === 0 ? 'failure' : score(v)) : 'reward ' + show(v, '')}`;
          cell.style.setProperty('--fill', (100 * (v - lo)) / (hi - lo || 1) + '%');
          cell.onclick = () => go(i);
          strip.append(cell);
        });
        return strip;
      }),
    );
    $('scenes').replaceChildren(
      ...(picked.length ? open.slice(0, listed) : []).map(({ i, text }) => {
        const why = el('span');
        why.append(...text.map((part) => (part.name ? tint(el('span', { className: 'name', textContent: part.name }), part.color) : part)));
        const button = el('button', {}, el('span', { textContent: sceneName(i) }), why);
        button.ariaPressed = String(i === scene);
        button.onclick = () => go(i);
        return el('li', {}, button);
      }),
    );
    $('more').hidden = !picked.length || open.length <= listed;
    $('more').textContent = `Show ${Math.min(100, open.length - listed)} more`;
    return open;
  }

  function go(i, play = true) {
    scene = i;
    drawScenes();
    load(play ? 'play' : 'still');
    // On a narrow screen the replay sits above the list, out of sight.
    if (play && matchMedia('(max-width: 1080px)').matches) $('watch').scrollIntoView();
  }

  // --- Loading runs ----------------------------------------------------------------------

  const cache = new Map();
  async function fetchJson(kind, key) {
    if (data.saved) {
      const bytes = Uint8Array.from(atob(data.saved[kind + 's'][key]), (c) => c.charCodeAt(0));
      return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json();
    }
    const answer = await fetch(`/${kind}/${key}`);
    if (!answer.ok) throw Error(await answer.text());
    return answer.json();
  }
  function get(kind, key) {
    const id = kind + key;
    if (!cache.has(id)) {
      const job = fetchJson(kind, key);
      job.catch(() => cache.delete(id));
      cache.set(id, job);
      const runs = [...cache.keys()].filter((k) => k.startsWith('run'));
      if (runs.length > 16) cache.delete(runs[0]);
    }
    return cache.get(id);
  }

  async function load(jump) {
    const mine = ++loading;
    const ticked = chosen();
    const picked = ticked.filter((p) => p.run);
    $('scene').textContent = ticked.length ? sceneName(scene) : 'Replay';
    const both = !data.saved && picked.length === 2;
    $('pair').hidden = !both;
    if (both) $('pair').href = `/pair/${picked.map((p) => data.grid[p.name][scene]).join('/')}`;
    if (!ticked.length) {
      loaded = [];
      return prepare('Tick up to four policies to watch them on the same scene.');
    }
    if (!watchable(scene)) {
      onlyTask = null;
      showing = 'different';
      drawTasks();
      const open = drawScenes();
      if (!open.length) {
        loaded = [];
        return prepare('This saved page does not include runs for these policies. Use policydiff rank --open to watch any run.');
      }
      scene = open[0].i;
      return go(scene, false);
    }
    try {
      const next = await Promise.all(
        picked.map(async (p) => {
          const run = await get('run', data.grid[p.name][scene]);
          return { ...p, ...run, model: run.model && (await get('model', run.model)) };
        }),
      );
      if (mine !== loading) return;
      loaded = next;
      prepare(null, jump);
    } catch (e) {
      if (mine !== loading) return;
      loaded = [];
      prepare(`Could not open this run. ${e.message}`);
    }
  }

  // --- Moments and signals ---------------------------------------------------------------

  const rowAt = (r, t) => Math.max(0, Math.min(r.frames.length - 1, Math.floor(t / r.dt + 1e-6)));
  const lengthOf = (r) => (r.frames.length - 1) * r.dt;
  const total = () => Math.max(0.001, ...loaded.map(lengthOf));

  // First time any two runs stay apart by 10% of a state signal's range for 0.2 s, which is
  // the rule `policydiff scan` uses.
  function firstSplit() {
    let best = null;
    const names = loaded[0]?.signals?.[0] ?? [];
    if (loaded.length < 2 || loaded.some((r) => r.dt !== loaded[0].dt || String(r.signals?.[0]) !== String(names))) return null;
    const { dt } = loaded[0];
    const length = Math.min(...loaded.map((r) => r.frames.length));
    const need = Math.max(1, Math.ceil(0.2 / dt - 1e-9));
    names.forEach((name, c) => {
      const spread = [];
      let lo = Infinity,
        hi = -Infinity;
      for (let k = 0; k < length; k++) {
        const row = loaded.map((r) => r.frames[k][c + 1]);
        const a = Math.min(...row),
          b = Math.max(...row);
        spread.push(b - a);
        lo = Math.min(lo, a);
        hi = Math.max(hi, b);
      }
      let held = 0;
      for (let k = 0; k < length && hi > lo; k++) {
        held = spread[k] > 0.1 * (hi - lo) ? held + 1 : 0;
        if (held === need) {
          const at = (k + 1 - need) * dt;
          if (!best || at < best.at) best = { at, name };
          break;
        }
      }
    });
    return best;
  }

  let moments = [];
  function findMoments() {
    moments = [];
    const split = firstSplit();
    if (split) moments.push({ at: split.at, text: 'Paths split' });
    for (const r of loaded) {
      if (r.run.success_seconds !== null) moments.push({ at: r.run.success_seconds, text: 'Success', run: r });
      else if (r.run.ended_early) moments.push({ at: lengthOf(r), text: 'Ends early', run: r });
      else if (r.run.success) moments.push({ at: lengthOf(r), text: 'Ends in success', run: r });
      else if (r.run.success === false) moments.push({ at: lengthOf(r), text: 'Fails', run: r });
    }
    moments.sort((a, b) => a.at - b.at);
    $('moments').replaceChildren(
      ...moments.map((m) => {
        const button = el('button', { title: m.run ? m.run.name : 'First lasting difference in a state signal' });
        if (m.run) button.append(tint(el('i'), m.run.color));
        button.append(`${m.text} ${seconds(m.at)}`);
        button.onclick = () => seek(Math.max(0, m.at - 1), true);
        return button;
      }),
    );
    return split;
  }

  function signalNames() {
    const names = [];
    for (const r of loaded) for (const n of [...(r.signals?.[0] ?? []), ...(r.signals?.[1] ?? []), 'Reward']) if (!names.includes(n)) names.push(n);
    return names;
  }
  function column(r, name) {
    if (name === 'Reward') return 0;
    return [...(r.signals?.[0] ?? []), ...(r.signals?.[1] ?? [])].indexOf(name) + 1 || -1;
  }

  function drawPlot() {
    const canvas = $('plot');
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      ratio = Math.min(2, devicePixelRatio);
    if (!w) return;
    if (canvas.width !== Math.round(w * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!loaded.length) return;
    const lines = loaded
      .map((r) => ({ r, c: column(r, signal) }))
      .filter((l) => l.c >= 0)
      .map((l) => ({ ...l, values: l.r.frames.map((f) => f[l.c]) }));
    const all = lines.flatMap((l) => l.values);
    let lo = Infinity,
      hi = -Infinity;
    for (const v of all) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    if (!(hi > lo)) {
      lo -= 1;
      hi += 1;
    }
    const X = (t) => (t / total()) * w;
    const Y = (v) => h - 6 - ((v - lo) / (hi - lo)) * (h - 16);
    ctx.fillStyle = '#1f2124';
    ctx.fillRect(0, 0, w, h);
    ctx.lineWidth = 1.5;
    for (const { r, values } of lines) {
      ctx.strokeStyle = r.color;
      ctx.beginPath();
      values.forEach((v, k) => ctx[k ? 'lineTo' : 'moveTo'](X(k * r.dt), Y(v)));
      ctx.stroke();
    }
    ctx.fillStyle = '#a5a6ae';
    ctx.font = '11px -apple-system, Arial, sans-serif';
    ctx.fillText(show(hi, ''), 5, 13);
    ctx.fillText(show(lo, ''), 5, h - 5);
    ctx.fillStyle = '#fff';
    ctx.fillRect(Math.min(w - 1.5, X(time)), 0, 1.5, h);
  }

  // --- 3D --------------------------------------------------------------------------------

  let stage = null,
    yaw = 0,
    tilt = 0,
    zoom = 1;

  function geometry(model, g) {
    const [x, y, z] = g.size;
    if (g.kind === 'mesh') {
      const src = model.meshes[g.mesh];
      const shape = new T.BufferGeometry();
      shape.setAttribute('position', new T.Float32BufferAttribute(src.vertices, 3));
      shape.setIndex(src.faces);
      shape.computeVertexNormals();
      return shape;
    }
    if (g.kind === 'box') return new T.BoxGeometry(2 * x, 2 * y, 2 * z);
    if (g.kind === 'sphere') return new T.SphereGeometry(x, 24, 16);
    if (g.kind === 'ellipsoid') return new T.SphereGeometry(1, 24, 16).scale(x, y, z);
    if (g.kind === 'cylinder') return new T.CylinderGeometry(x, x, 2 * y, 28).rotateX(Math.PI / 2);
    return new T.CapsuleGeometry(x, 2 * y, 8, 20).rotateX(Math.PI / 2);
  }

  // Bodies with a joint, and everything attached to them, except free-standing objects:
  // those hang off the world through joints of their own and share no ancestor with the arm.
  function robotBodies(model) {
    const { parents = [], joints = [] } = model;
    const root = (b) => {
      while (parents[b] > 0) b = parents[b];
      return b;
    };
    if (parents.length !== model.bodies || !joints.length) return () => true;
    const count = new Map();
    for (const j of joints) count.set(root(j.body), (count.get(root(j.body)) ?? 0) + 1);
    const most = Math.max(...count.values());
    // Several arms can share a scene, so keep every tree that is about as jointed.
    const kept = new Set([...count].filter(([, n]) => n >= Math.max(1, most / 2)).map(([b]) => b));
    return (b) => kept.has(root(b));
  }

  function makeStage() {
    let renderer;
    try {
      renderer = new T.WebGLRenderer({ canvas: $('view'), antialias: true });
    } catch {
      return null;
    }
    renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    renderer.setScissorTest(true);
    const root = new T.Scene();
    root.background = new T.Color(0x252c33);
    root.fog = new T.Fog(0x252c33, 10, 40);
    root.add(new T.HemisphereLight(0xe1eeff, 0x788193, 2.2));
    for (const [x, y, z, s] of [
      [2.4, -2, 5, 2.6],
      [-2, 4, 2, 1.6],
    ]) {
      const sun = new T.DirectionalLight(0xffffff, s);
      sun.position.set(x, y, z);
      root.add(sun);
    }
    const tile = el('canvas', { width: 128, height: 128 });
    const ctx = tile.getContext('2d');
    ctx.fillStyle = '#343c45';
    ctx.fillRect(0, 0, 128, 128);
    ctx.fillStyle = '#414b56';
    ctx.fillRect(0, 0, 64, 64);
    ctx.fillRect(64, 64, 64, 64);
    const map = new T.CanvasTexture(tile);
    map.wrapS = map.wrapT = T.RepeatWrapping;
    map.repeat.set(200, 200);
    map.anisotropy = 8;
    map.colorSpace = T.SRGBColorSpace;
    // One tile of the pattern is 1 m, so squares are half a metre.
    const floor = new T.Mesh(new T.PlaneGeometry(200, 200), new T.MeshBasicMaterial({ map }));
    root.add(floor);
    const camera = new T.PerspectiveCamera(35, 1, 0.02, 200);
    camera.up.set(0, 0, 1);
    return { renderer, root, floor, camera, rigs: [] };
  }

  function rig(run, order) {
    const group = new T.Group();
    const bodies = Array.from({ length: run.model.bodies }, () => new T.Group());
    group.add(...bodies);
    const isRobot = robotBodies(run.model);
    const first = run.poses[0];
    const still = bodies.map(
      (_, b) => !isRobot(b) && run.poses.every((p) => p[b].every((v, k) => Math.abs(v - first[b][k]) < 1e-4)),
    );
    const parts = run.model.geoms.map((g) => {
      const base = new T.Color().setRGB(...g.color.slice(0, 3), T.SRGBColorSpace);
      // The offset stops surfaces of overlaid robots from flickering through each other.
      const material = new T.MeshStandardMaterial({ roughness: 0.55, metalness: 0.1, polygonOffset: true, polygonOffsetFactor: -order, polygonOffsetUnits: -4 * order });
      const mesh = new T.Mesh(geometry(run.model, g), material);
      mesh.position.fromArray(g.pos);
      mesh.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]).normalize();
      bodies[g.body].add(mesh);
      return { mesh, material, base, body: g.body, alpha: g.color[3] ?? 1, still: still[g.body] };
    });
    const start = first[1] ?? first[0];
    const mobile = run.poses.some((p) => Math.hypot(p[1][0] - start[0], p[1][1] - start[1]) > 0.8);
    return { run, group, bodies, parts, mobile, label: el('span', { textContent: run.name }) };
  }

  function coincide(a, b) {
    if (!a || !b) return false;
    const turn = Math.abs(a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6]);
    return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 0.003 && 1 - turn < 1e-5;
  }

  function pose(r, row) {
    r.run.poses[row].forEach((p, b) => {
      r.bodies[b].position.fromArray(p);
      r.bodies[b].quaternion.set(p[4], p[5], p[6], p[3]).normalize();
    });
    r.group.updateMatrixWorld(true);
  }

  function buildRigs() {
    stage ??= makeStage();
    if (!stage) return false;
    for (const r of stage.rigs) {
      stage.root.remove(r.group);
      for (const p of r.parts) {
        p.mesh.geometry.dispose();
        p.material.dispose();
      }
    }
    stage.rigs = loaded.filter((r) => r.model && r.poses).map(rig);
    stage.root.add(...stage.rigs.map((r) => r.group));
    $('labels').replaceChildren(...stage.rigs.map((r) => tint(r.label, r.run.color)));
    stage.mobile = stage.rigs.some((r) => r.mobile);
    // Frame everything that moves, over the whole run.
    const box = new T.Box3(),
      v = new T.Vector3();
    for (const r of stage.rigs)
      for (let k = 0; k < r.run.poses.length; k += Math.max(1, Math.floor(r.run.poses.length / 20)))
        for (const p of r.parts) {
          if (p.still) continue;
          const pose = r.run.poses[k][p.body];
          v.copy(p.mesh.position).applyQuaternion(new T.Quaternion(pose[4], pose[5], pose[6], pose[3]));
          v.add(new T.Vector3().fromArray(pose));
          if (r.mobile) v.sub(new T.Vector3(r.run.poses[k][1][0], r.run.poses[k][1][1], 0));
          box.expandByPoint(v);
        }
    stage.center = box.getCenter(new T.Vector3());
    let lowest = 0;
    for (const r of stage.rigs) {
      pose(r, 0);
      lowest = Math.min(lowest, new T.Box3().setFromObject(r.group).min.z);
    }
    // Recordings leave the floor out. Tables and pedestals can put an arm's base below zero.
    stage.ground = lowest - 0.002;
    stage.radius = Math.max(0.15, box.getSize(new T.Vector3()).length() / 2) * 1.15;
    return true;
  }

  function resetCamera() {
    yaw = stage?.mobile ? 0.35 : 0.75;
    tilt = stage?.mobile ? 0.2 : 0.5;
    zoom = 1;
  }

  function draw3d() {
    const { renderer, root, floor, camera, rigs, radius } = stage;
    const canvas = $('view');
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    const size = renderer.getSize(new T.Vector2());
    if (size.x !== w || size.y !== h) renderer.setSize(w, h, false);
    const together = layout !== 'side';
    const poses = (r) => r.run.poses[rowAt(r.run, time)];
    const base = rigs.map((r) => r.run.poses[rowAt(r.run, time)][1]);
    rigs.forEach((r, i) => {
      pose(r, rowAt(r.run, time));
      const spot = layout === 'spot' && r.mobile;
      r.group.position.set(spot ? -base[i][0] : 0, spot ? -base[i][1] : 0, 0);
      const ended = time > lengthOf(r.run) + r.run.dt / 2;
      const many = together && rigs.length > 1;
      const same = many && r.bodies.map((_, b) => rigs.every((other) => coincide(poses(rigs[0])[b], poses(other)[b])));
      for (const p of r.parts) {
        // Draw scenery, and parts where every policy agrees, once and in their own color.
        const shared = p.still || (same && layout === 'overlay' && same[p.body]);
        p.mesh.visible = !(together && i && shared);
        p.material.color.copy(p.base);
        if (!shared) p.material.color.lerp(new T.Color(r.run.color), 0.75);
        const opacity = p.alpha * (shared ? 1 : ended ? 0.3 : many ? 0.62 : 1);
        if (p.material.opacity !== opacity) {
          p.material.transparent = opacity < 0.99;
          p.material.opacity = opacity;
          p.material.needsUpdate = true;
        }
      }
      r.group.updateMatrixWorld(true);
    });

    const cols = together ? 1 : rigs.length > 2 ? 2 : rigs.length;
    const rows = together ? 1 : Math.ceil(rigs.length / cols);
    const placed = [];
    const target = new T.Vector3(),
      at = new T.Vector3();
    for (let k = 0; k < (together ? 1 : rigs.length); k++) {
      const vw = w / cols,
        vh = h / rows,
        x = (k % cols) * vw,
        y = Math.floor(k / cols) * vh;
      let reach = radius;
      target.copy(stage.center);
      if (stage.mobile && layout !== 'spot') {
        const seen = together ? base : [base[k]];
        const xs = seen.map((p) => p[0]),
          ys = seen.map((p) => p[1]);
        target.x += (Math.min(...xs) + Math.max(...xs)) / 2;
        target.y += (Math.min(...ys) + Math.max(...ys)) / 2;
        reach += Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) / 2;
      }
      camera.aspect = vw / vh;
      const half = Math.atan(Math.tan((35 * Math.PI) / 360) * Math.min(1, camera.aspect));
      const distance = reach / Math.sin(half) / zoom;
      root.fog.near = distance * 1.5;
      root.fog.far = distance * 6 + 10;
      camera.near = distance / 100;
      camera.far = distance * 20 + 50;
      camera.position.set(
        target.x + distance * Math.sin(yaw) * Math.cos(tilt),
        target.y - distance * Math.cos(yaw) * Math.cos(tilt),
        target.z + distance * Math.sin(tilt),
      );
      camera.lookAt(target);
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld();
      floor.position.set(Math.round(target.x), Math.round(target.y), stage.ground);
      rigs.forEach((r, i) => (r.group.visible = together || i === k));
      renderer.setViewport(x, h - y - vh, vw, vh);
      renderer.setScissor(x, h - y - vh, vw, vh);
      renderer.render(root, camera);
      rigs.forEach((r, i) => {
        if (!together && i !== k) return;
        r.label.className = 'corner';
        if (together && layout === 'overlay' && r.mobile) {
          r.label.className = '';
          at.fromArray(base[i]);
          at.z += radius * 0.55;
          at.project(camera);
          const spot = { x: Math.min(w - 50, Math.max(50, ((at.x + 1) / 2) * w)), y: Math.min(h - 6, Math.max(20, ((1 - at.y) / 2) * h)) };
          while (placed.some((q) => Math.abs(q.x - spot.x) < 95 && Math.abs(q.y - spot.y) < 16)) spot.y += 16;
          placed.push(spot);
          r.label.style.left = spot.x + 'px';
          r.label.style.top = spot.y + 'px';
        } else {
          r.label.style.left = x + 'px';
          r.label.style.top = y + (together ? 18 * i : 0) + 'px';
        }
      });
    }
  }

  const view = $('view');
  let drag = null;
  view.onpointerdown = (e) => {
    view.setPointerCapture(e.pointerId);
    drag = [e.clientX, e.clientY];
  };
  view.onlostpointercapture = () => (drag = null);
  view.onpointermove = (e) => {
    if (!drag) return;
    yaw -= (e.clientX - drag[0]) * 0.01;
    tilt = Math.max(-0.1, Math.min(1.5, tilt + (e.clientY - drag[1]) * 0.01));
    drag = [e.clientX, e.clientY];
    draw();
  };
  view.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      zoom = Math.max(0.3, Math.min(8, zoom * Math.exp(-e.deltaY * 0.001)));
      draw();
    },
    { passive: false },
  );
  view.ondblclick = () => {
    resetCamera();
    draw();
  };

  // --- Replay ----------------------------------------------------------------------------

  let mode = 'none';
  function prepare(message, jump) {
    const has3d = loaded.length > 0 && loaded.every((r) => r.model && r.poses);
    const hasCamera = loaded.length > 0 && loaded.some((r) => r.frames.some((f) => typeof f.at(-1) === 'string'));
    const options = [];
    if (has3d && buildRigs()) {
      options.push(['overlay', stage.mobile ? 'Race' : 'Overlay']);
      if (stage.mobile) options.push(['spot', 'Same spot']);
      if (loaded.length > 1) options.push(['side', 'Side by side']);
      if (jump === undefined || !stage.framed) resetCamera();
      stage.framed = true;
    }
    if (hasCamera) options.push(['camera', 'Camera']);
    if (!options.some(([key]) => key === layout)) layout = options[0]?.[0] ?? 'overlay';
    mode = !options.length ? 'none' : layout === 'camera' ? 'camera' : '3d';
    $('layout').replaceChildren(
      ...(options.length > 1 ? options : []).map(([key, text]) => {
        const button = el('button', { textContent: text });
        button.ariaPressed = String(key === layout);
        button.onclick = () => {
          layout = key;
          prepare(null, false);
        };
        return button;
      }),
    );
    if (mode === 'camera') {
      const wide = loaded.length > 1 ? 2 : 1;
      $('cameras').style.gridTemplate = `repeat(${Math.ceil(loaded.length / wide)}, minmax(0, 1fr)) / repeat(${wide}, minmax(0, 1fr))`;
      $('cameras').replaceChildren(
        ...loaded.map((r) => tint(el('figure', {}, el('img', { alt: `${r.name} camera` }), el('figcaption', {}, ...wrap(r.name))), r.color)),
      );
    }
    $('view').style.visibility = $('labels').style.visibility = mode === '3d' ? '' : 'hidden';
    $('cameras').hidden = mode !== 'camera';
    const missing = 'These recordings have no 3D model or camera frames, so only the signals below can be shown.';
    $('message').hidden = !message && mode !== 'none';
    $('message').textContent = message ?? missing;
    for (const id of ['controls', 'plot']) $(id).hidden = !loaded.length;
    const split = findMoments();
    const names = signalNames();
    if (!names.includes(signal)) signal = split?.name ?? names[0];
    $('signal').replaceChildren(...names.map((n) => new Option(n, n, false, n === signal)));
    // The page opens on a still where the policies have come apart, not all in one spot.
    if (jump === 'still') time = moments.find((m) => m.run)?.at ?? total() / 2;
    else if (jump) time = split && split.at > 1 ? split.at - 0.5 : 0;
    time = Math.min(time, total());
    if (!loaded.length) setPlaying(false);
    else if (jump === 'play') setPlaying(!matchMedia('(prefers-reduced-motion: reduce)').matches);
    draw();
  }

  function draw() {
    $('clock').textContent = loaded.length ? `${time.toFixed(2)} / ${total().toFixed(1)} s` : '';
    $('plot').ariaValueNow = time.toFixed(2);
    $('plot').ariaValueMin = 0;
    $('plot').ariaValueMax = total().toFixed(2);
    drawPlot();
    if (mode === '3d') draw3d();
    if (mode === 'camera')
      loaded.forEach((r, i) => {
        const frame = r.frames[rowAt(r, time)].at(-1);
        const img = $('cameras').children[i].firstChild;
        if (typeof frame === 'string' && img.dataset.row !== String(rowAt(r, time))) {
          img.src = 'data:image/jpeg;base64,' + frame;
          img.dataset.row = rowAt(r, time);
        }
      });
  }

  function seek(t, play) {
    time = Math.max(0, Math.min(total(), t));
    if (play !== undefined) setPlaying(play);
    draw();
  }

  let last = 0;
  function tick(now) {
    if (!playing) return;
    time += ((now - last) / 1000) * speed;
    last = now;
    if (time >= total()) {
      time = total();
      setPlaying(false);
    }
    draw();
    requestAnimationFrame(tick);
  }
  function setPlaying(on) {
    const start = on && !playing;
    playing = on;
    $('play').ariaLabel = on ? 'Pause' : 'Play';
    $('play').innerHTML = `<svg viewBox="0 0 12 12"><path d="${on ? 'M1 1h3.5v10H1zM7.5 1H11v10H7.5z' : 'M2 0l10 6-10 6z'}"/></svg>`;
    if (!start) return;
    if (time >= total()) time = 0;
    last = performance.now();
    requestAnimationFrame(tick);
  }
  $('play').onclick = () => setPlaying(!playing);
  const speeds = [
    [0.25, '¼×'],
    [1, '1×'],
    [2, '2×'],
  ];
  function drawSpeed() {
    $('speed').replaceChildren(
      ...speeds.map(([value, text]) => {
        const button = el('button', { textContent: text });
        button.ariaPressed = String(value === speed);
        button.onclick = () => {
          speed = value;
          drawSpeed();
        };
        return button;
      }),
    );
  }
  $('signal').onchange = (e) => {
    signal = e.target.value;
    draw();
  };
  $('more').onclick = () => {
    listed += 100;
    drawScenes();
  };
  const plot = $('plot');
  const scrub = (e) => seek((e.offsetX / plot.clientWidth) * total(), false);
  plot.onpointerdown = (e) => {
    plot.setPointerCapture(e.pointerId);
    scrub(e);
  };
  plot.onpointermove = (e) => plot.hasPointerCapture(e.pointerId) && scrub(e);
  document.addEventListener('keydown', (e) => {
    if (e.target.closest?.('select') || e.metaKey || e.ctrlKey || e.altKey || !loaded.length) return;
    if (e.key === ' ' && e.target.closest?.('input, button, a')) return;
    const step = loaded[0].dt * (e.shiftKey ? 10 : 1);
    if (e.key === ' ') setPlaying(!playing);
    else if (e.key === 'ArrowRight') seek(time + step, false);
    else if (e.key === 'ArrowLeft') seek(time - step, false);
    else return;
    e.preventDefault();
  });
  new ResizeObserver(draw).observe($('stage'));
  new ResizeObserver(drawTable).observe($('ranking'));
  $('showing').onchange = (e) => {
    showing = e.target.value;
    listed = LISTED;
    drawScenes();
  };

  // --- Start -----------------------------------------------------------------------------

  const n = data.scenes.length;
  $('summary').textContent = `${data.policies.length} policies on the same ${n} scene${n === 1 ? '' : 's'}`;
  const tied = data.policies.filter((p) => p.value === data.policies[0].value).length;
  const [leader, second] = data.policies;
  $('verdict').textContent =
    contenders.length === 1
      ? `${leader.policy} is clearly the best of these on these scenes.`
      : `Any of the ${contenders.length === data.policies.length ? '' : 'top '}${contenders.length} could still be the best. ` +
        (tied > 1
          ? `${tied} tie for the top score, so use the other columns and the replay to choose.`
          : data.scenes_needed
            ? `Separating ${leader.policy} from ${second.policy} would take at least ${data.scenes_needed.toLocaleString('en-US')} scenes in total, as a rough guess.`
            : 'Run those on more scenes to separate them.');
  $('notes').replaceChildren(...data.notes.map((t) => el('li', { textContent: t })));
  const meanings = [
    ...columns.slice(0, 1),
    { label: '95% range', note: 'Where the true value probably lies, given this many scenes. It is not the spread between scenes' },
    ...columns.slice(1),
    { label: 'The dashed line', note: `Policies below it lost to ${leader.policy} by more than luck explains, comparing the two scene by scene. Sorting never moves a policy across it` },
    { label: 'Bold', note: 'Better than every other policy above the line, by more than luck' },
  ];
  $('meanings').replaceChildren(...meanings.flatMap((m) => [el('dt', { textContent: m.label }), el('dd', { textContent: m.note + '.' })]));
  // Start with the front-runners, or the best two when only one is left.
  data.policies.slice(0, Math.max(2, Math.min(4, contenders.length))).forEach((p, i) => (picks[i] = p.policy));
  setPlaying(false);
  drawSpeed();
  drawTable();
  drawTasks();
  const first = drawScenes()[0];
  go(first ? first.i : 0, false);
})();
