// One persistent WebGL context per viewport. Layout changes reuse the contexts.
const modelView = (() => {
  const $ = (id) => document.getElementById(id),
    T = window.THREE,
    pool = [],
    active = [];
  let azimuth,
    elevation,
    zoom,
    model,
    joints = [],
    scale = {},
    series = [],
    heat = true,
    fit,
    robotBodies = new Set(),
    staticEnvBodies = new Set(),
    dynamicEnvBodies = new Set(),
    mobile = false;
  const stops = ['#314c84', '#309eac', '#f1ca60', '#ff843b', '#ef414c'];
  function shade(fraction) {
    let u = Math.min(3.99999, Math.max(0, fraction * 4)),
      i = Math.floor(u);
    return new T.Color(stops[i]).lerp(new T.Color(stops[i + 1]), u - i);
  }
  function reset() {
    azimuth = model ? -0.54 : 0.28;
    elevation = model ? 0.32 : 0.17;
    zoom = 1;
  }
  function prepare(keepView = false) {
    model = ep.model;
    joints = model
      ? model.joints
      : generic
        ? []
        : ['Hip', 'Knee', 'Ankle'].map((name, i) => ({
            name,
            column: i + 3,
            body: i + 1,
            unit: 'rad',
          }));
    if (!keepView) {
      reset();
      $('heatMode').replaceChildren(new Option('Joint position', 'pose'));
      if (!generic || model?.actionUnit)
        $('heatMode').add(new Option('Executed action', 'control'));
      if (
        !generic &&
        runs[0].frames.every((f) => f.slice(15, 18).every(Number.isFinite))
      )
        $('heatMode').add(new Option('Same input', 'replay'));
    }
    const metric = $('heatMode').value;
    if (metric !== 'pose')
      joints = joints.map((j, i) => ({
        ...j,
        unit: model ? model.actionUnit : 'norm',
        column: model ? commands[ep.signals[1].indexOf(j.name)] : 12 + i,
      }));
    scale = {};
    series = joints.map((j) => {
      const arr = [];
      for (let i = 0; i <= common; i++) {
        const [a, b] =
          metric === 'replay'
            ? [frame(0, i)[j.column], frame(0, i)[j.column + 3]]
            : runs.map((r, t) => {
                const row = pos(t, i);
                return (
                  model && metric === 'pose' ? r.motion.qpos[row] : r.frames[row]
                )[j.column];
              });
        arr.push(Math.abs(a - b));
      }
      const max = arr.reduce((a, b) => Math.max(a, b), 0);
      scale[j.unit] = Math.max(scale[j.unit] || 0, max);
      return { arr, max, peak: arr.indexOf(max) };
    });
    if (model && (!keepView || !fit)) {
      robotBodies = new Set();
      staticEnvBodies = new Set();
      dynamicEnvBodies = new Set();
      const children = Array.from({ length: model.bodies }, () => []);
      for (let i = 1; i < model.bodies; i++) children[model.parents[i]].push(i);
      if (model.joints.length) {
        for (const j of model.joints) {
          let b = j.body;
          while (b > 0 && !robotBodies.has(b)) {
            robotBodies.add(b);
            b = model.parents[b];
          }
        }
        const queue = [...robotBodies];
        while (queue.length) {
          const b = queue.pop();
          for (const c of children[b])
            if (!robotBodies.has(c)) {
              robotBodies.add(c);
              queue.push(c);
            }
        }
      } else {
        for (let b = 1; b < model.bodies; b++) robotBodies.add(b);
      }
      const refPose = runs[0].motion.poses[0];
      for (let b = 1; b < model.bodies; b++) {
        if (robotBodies.has(b)) continue;
        let moved = false;
        for (const r of runs) {
          for (const pose of r.motion.poses) {
            for (let c = 0; c < 7; c++) {
              if (Math.abs(pose[b][c] - refPose[b][c]) >= 1e-4) {
                moved = true;
                break;
              }
            }
            if (moved) break;
          }
          if (moved) break;
        }
        if (moved) dynamicEnvBodies.add(b);
        else staticEnvBodies.add(b);
      }
      let maxDisp = 0;
      const start = refPose[1];
      for (const r of runs)
        for (const pose of r.motion.poses)
          maxDisp = Math.max(
            maxDisp,
            Math.hypot(pose[1][0] - start[0], pose[1][1] - start[1]),
          );
      mobile = maxDisp > 1.5;

      const bounds = new T.Box3(),
        v = new T.Vector3();
      for (const r of runs)
        for (const pose of r.motion.poses)
          for (let b = 1; b < pose.length; b++)
            bounds.expandByPoint(v.fromArray(pose[b]));
      const center = bounds.getCenter(new T.Vector3());
      let radius = 0.01;
      for (const r of runs)
        for (const pose of r.motion.poses)
          for (const geom of model.geoms) {
            let p = pose[geom.body];
            v.fromArray(geom.pos)
              .applyQuaternion(quat(p, 3))
              .add(new T.Vector3().fromArray(p));
            radius = Math.max(
              radius,
              v.distanceTo(center) + Math.hypot(...geom.size),
            );
          }
      fit = { center, radius };
    }
    $('modelBar').hidden = generic && !model;
    $('heatToggle').disabled = !joints.length;
    $('heatList').replaceChildren();
    $('heatLegend').textContent = Object.entries(scale)
      .map(([unit, v]) => '0 – ' + Number(v.toPrecision(3)) + ' ' + unit)
      .join('  /  ');
    for (const [n, j] of joints.entries()) {
      const row = document.createElement('div');
      row.className = 'heatRow';
      row.innerHTML =
        '<span></span><div class="heatTrack"><canvas></canvas><i></i></div><output></output><button></button>';
      row.children[0].textContent = j.name
        .replace(/_joint$/, '')
        .replaceAll('_', ' ');
      const { arr, max, peak } = series[n],
        el = row.querySelector('canvas');
      el.width = Math.min(arr.length, 2000);
      el.height = 1;
      const ctx = el.getContext('2d');
      for (let x = 0; x < el.width; x++) {
        const start = Math.floor((x * arr.length) / el.width),
          end = Math.floor(((x + 1) * arr.length) / el.width);
        let v = 0;
        for (let i = start; i < end; i++) v = Math.max(v, arr[i]);
        ctx.fillStyle = '#' + shade(v / (scale[j.unit] || 1)).getHexString();
        ctx.fillRect(x, 0, 1, 1);
      }
      function navigate(i) {
        const column =
          model && metric === 'pose'
            ? ep.signals[0].indexOf(j.name) + 1
            : j.column;
        const target =
          metric === 'pose'
            ? 'state'
            : metric === 'control'
              ? 'actions'
              : 'replay';
        if (column && (sig() !== column || mode !== target)) {
          $('signal').value = column;
          setMode(target);
        }
        jump(i);
      }
      series[n].navigate = navigate;
      const toIndex = (e) =>
        Math.min(
          common,
          Math.max(0, Math.floor((e.offsetX / el.clientWidth) * arr.length)),
        );
      el.onpointerdown = (e) => {
        el.setPointerCapture(e.pointerId);
        navigate(toIndex(e));
      };
      el.onpointermove = (e) => {
        const i = toIndex(e);
        el.title =
          (warp
            ? 'A ' + sec(i) + ' s · B ' + (ep.dt * pos(1, i)).toFixed(3) + ' s'
            : sec(i) + ' s') +
          ' · ' +
          num(arr[i]) +
          ' ' +
          j.unit;
        if (el.hasPointerCapture(e.pointerId)) navigate(i);
      };
      const button = row.lastElementChild;
      button.textContent = 'Peak ' + (warp ? 'step ' + peak : sec(peak) + ' s');
      button.title =
        j.name +
        ' · ' +
        num(max) +
        ' ' +
        j.unit +
        (warp
          ? ' · A ' + sec(peak) + ' s · B ' + (ep.dt * pos(1, peak)).toFixed(3) + ' s'
          : '');
      button.onclick = () => navigate(peak);
      $('heatList').append(row);
    }
    updateHeat();
  }
  function updateHeat() {
    $('heatToggle').setAttribute(
      'aria-pressed',
      String(heat && !!joints.length),
    );
    $('heatPanel').hidden = !heat || !joints.length;
    if (!heat || !joints.length) return;
    $('heatStatus').textContent =
      idx > common
        ? 'Outside shared interval'
        : warp
          ? 'Step 0 – ' + common
          : '0 – ' + sec(common) + ' s';
    for (let i = 0; i < series.length; i++) {
      const row = $('heatList').children[i],
        v = series[i].arr[idx];
      const cursor = row.querySelector('i');
      cursor.style.left = (100 * idx) / Math.max(1, common) + '%';
      cursor.hidden = v == null;
      row.querySelector('output').textContent =
        v == null ? '—' : num(v) + ' ' + joints[i].unit;
    }
  }
  const quat = (p, i = 0) =>
    new T.Quaternion(p[i + 1], p[i + 2], p[i + 3], p[i]).normalize();
  function geometry(g) {
    const [x, y, z] = g.size;
    switch (g.kind) {
      case 'box':
        return new T.BoxGeometry(2 * x, 2 * y, 2 * z);
      case 'sphere':
        return new T.SphereGeometry(x, 32, 20);
      case 'ellipsoid':
        return new T.SphereGeometry(1, 32, 20).scale(x, y, z);
      case 'cylinder':
        return new T.CylinderGeometry(x, x, y * 2, 40).rotateX(Math.PI / 2);
      case 'capsule':
        return new T.CapsuleGeometry(x, y * 2, 10, 32).rotateX(Math.PI / 2);
      case 'mesh': {
        const src = model.meshes[g.mesh],
          geo = new T.BufferGeometry();
        geo.setAttribute(
          'position',
          new T.Float32BufferAttribute(src.vertices, 3),
        );
        geo.setIndex(src.faces);
        geo.computeVertexNormals();
        return geo;
      }
    }
  }
  function release() {
    for (const view of active)
      if (view) {
        view.root.traverse((obj) => {
          obj.geometry?.dispose();
          obj.material?.map?.dispose();
          obj.material?.dispose();
        });
        view.renderer.renderLists.dispose();
      }
    active.length = 0;
  }
  function create(k, el) {
    let renderer = pool[k];
    if (!renderer) {
      const context = el.getContext('webgl2', { antialias: true, alpha: true });
      if (!context) {
        $('camHint').textContent = 'WebGL unavailable · fallback view';
        return null;
      }
      renderer = pool[k] = new T.WebGLRenderer({
        canvas: el,
        context,
        antialias: true,
        alpha: true,
      });
    } else {
      el.replaceWith(renderer.domElement);
      el = renderer.domElement;
    }
    el.id = 'c' + k;
    el.style.touchAction = 'none';
    el.style.cursor = 'grab';
    let start;
    el.onpointerdown = (e) => {
      el.setPointerCapture(e.pointerId);
      el.style.cursor = 'grabbing';
      start = [e.clientX, e.clientY];
    };
    el.onclick = (e) => {
      if (!start || Math.hypot(e.clientX - start[0], e.clientY - start[1]) > 4)
        return;
      const ray = new T.Raycaster();
      ray.setFromCamera(
        {
          x: (2 * e.offsetX) / el.clientWidth - 1,
          y: 1 - (2 * e.offsetY) / el.clientHeight,
        },
        camera,
      );
      const parts = robots.flatMap((r) => r.parts);
      const hit = ray.intersectObjects(
        parts.map((p) => p.obj),
        false,
      )[0];
      if (!hit) return;
      let body = parts.find((p) => p.obj === hit.object).body;
      while (body > 0) {
        const n = pickJoint(joints, series, body, Math.min(idx, common));
        if (n >= 0) {
          if (!heat) {
            heat = true;
            updateHeat();
          }
          series[n].navigate(Math.min(idx, common));
          const row = $('heatList').children[n];
          row.scrollIntoView({ block: 'nearest' });
          row.animate(
            [{ background: '#5875ac88' }, { background: 'transparent' }],
            900,
          );
          return;
        }
        body = model ? model.parents[body] : 0;
      }
    };
    el.onpointerup = () => (el.style.cursor = 'grab');
    el.onpointermove = (e) => {
      if (!el.hasPointerCapture(e.pointerId)) return;
      azimuth -= e.movementX * 0.009;
      elevation = Math.max(
        -1.5,
        Math.min(1.5, elevation + e.movementY * 0.009),
      );
      draw();
    };
    el.onwheel = (e) => {
      e.preventDefault();
      zoom = Math.min(6, Math.max(0.35, zoom * Math.exp(-e.deltaY * 0.001)));
      draw();
    };
    el.ondblclick = () => {
      reset();
      draw();
    };
    const root = new T.Scene(),
      camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.001, 100);
    camera.up.set(0, 0, 1);
    const hemi = new T.HemisphereLight(0xe6f4ff, 0x8b98be, 1.6);
    hemi.position.set(0, 0, 1);
    root.add(hemi);
    for (const [x, y, z, s] of [
      [-3, -4, 6, 2.45],
      [4, 2, 2, 1.8],
      [1, 3, 5, 1.2],
    ]) {
      const sun = new T.DirectionalLight(0xffffff, s);
      sun.position.set(x, y, z);
      root.add(sun);
    }
    const grid = new T.GridHelper(60, 120, 0x556580, 0x576781);
    grid.rotation.x = Math.PI / 2;
    grid.material.transparent = true;
    grid.material.opacity = 0.21;
    root.add(grid);
    const robots = [];
    for (const t of overlay ? [0, 1] : [k]) {
      const parts = [],
        tint = new T.Color(colors[t]);
      function add(geo, body, base, alpha = 1) {
        const mat = new T.MeshStandardMaterial({
          roughness: 0.48,
          metalness: 0.22,
          side: T.DoubleSide,
          transparent: true,
        });
        const obj = new T.Mesh(geo, mat);
        root.add(obj);
        parts.push({ obj, body, base, alpha });
        return obj;
      }
      const groups = [];
      if (model) {
        for (let i = 0; i < model.bodies; i++) {
          groups.push(new T.Group());
          root.add(groups[i]);
        }
        for (const g of model.geoms) {
          const obj = add(
            geometry(g),
            g.body,
            new T.Color().setRGB(...g.color.slice(0, 3), T.SRGBColorSpace),
            g.color[3],
          );
          groups[g.body].add(obj);
          obj.position.fromArray(g.pos);
          obj.quaternion.copy(quat(g.quat));
        }
      } else {
        // Capsule endpoints and radii from the Hopper-v4 model.
        const row = frame(t, 0);
        for (let i = 0; i < 4; i++) {
          const j = 18 + 4 * i,
            r = [0.05, 0.05, 0.04, 0.06][i],
            len = Math.hypot(row[j + 2] - row[j], row[j + 3] - row[j + 1]);
          const obj = add(
            new T.CapsuleGeometry(r, len, 10, 32),
            i,
            i ? new T.Color('#c0cede') : tint,
          );
          groups.push(obj);
        }
      }
      const pts = runs[t].frames.map((f, i) =>
        model
          ? new T.Vector3().fromArray(
              mobile
                ? runs[t].motion.poses[i][1]
                : runs[t].motion.poses[i].at(-1),
            )
          : new T.Vector3(f[0], 0, f[1]),
      );
      const path = new T.Line(
        new T.BufferGeometry().setFromPoints(pts),
        new T.LineBasicMaterial({
          color: tint,
          transparent: true,
          opacity: 0.82,
        }),
      );
      root.add(path);
      const stamp = document.createElement('canvas');
      stamp.width = stamp.height = 96;
      const ctx = stamp.getContext('2d'),
        blur = ctx.createRadialGradient(48, 48, 1, 48, 48, 48);
      blur.addColorStop(0, '#000000cc');
      blur.addColorStop(1, '#00000000');
      ctx.fillStyle = blur;
      ctx.fillRect(0, 0, 96, 96);
      const shadow = new T.Mesh(
        new T.PlaneGeometry(1, 1),
        new T.MeshBasicMaterial({
          map: new T.CanvasTexture(stamp),
          transparent: true,
          depthWrite: false,
        }),
      );
      shadow.renderOrder = -1;
      root.add(shadow);
      robots.push({ t, parts, groups, path, tint, shadow });
    }
    return { root, camera, grid, renderer, el, robots };
  }
  function paint(k, el) {
    if (generic && !model) return false;
    const view = (active[k] ??= create(k, el));
    if (!view) return false;
    const { root, camera, grid, renderer, robots } = view;
    el = view.el;
    const w = el.clientWidth,
      h = el.clientHeight;
    if (!w || !h) return true;
    const ratio = Math.min(devicePixelRatio, 1.75);
    if (
      el.width !== Math.floor(w * ratio) ||
      el.height !== Math.floor(h * ratio)
    ) {
      renderer.setPixelRatio(ratio);
      renderer.setSize(w, h, false);
    }
    const rowIndex = (t) => Math.min(pos(t, idx), runs[t].frames.length - 1);
    const at = (t) => runs[t].frames[rowIndex(t)];
    const mid = robots.reduce((v, r) => v + at(r.t)[0], 0) / robots.length;
    let center, radius;
    if (model && mobile) {
      const pts = robots.map((r) => runs[r.t].motion.poses[rowIndex(r.t)][1]);
      center = new T.Vector3(
        pts.reduce((s, p) => s + p[0], 0) / pts.length,
        pts.reduce((s, p) => s + p[1], 0) / pts.length,
        Math.max(
          0.35,
          Math.min(0.95, pts.reduce((s, p) => s + p[2], 0) / pts.length),
        ),
      );
      const halfSep =
        pts.length === 2
          ? Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]) / 2
          : 0;
      radius = overlay ? Math.max(2.8, halfSep + 1.8) : 2.8;
    } else {
      center = model ? fit.center : new T.Vector3(mid, 0, 0.83);
      radius = model
        ? fit.radius
        : Math.max(1.14, ((Math.abs(mid - at(k)[0]) + 0.8) * h) / w);
    }
    const extent = (radius * Math.max(1, h / w)) / zoom;
    camera.left = -(camera.right = (extent * w) / h);
    camera.bottom = -(camera.top = extent);
    camera.far = radius * 30;
    camera.near = 0.001 * radius;
    camera.position
      .set(
        Math.sin(azimuth) * Math.cos(elevation),
        -Math.cos(azimuth) * Math.cos(elevation),
        Math.sin(elevation),
      )
      .multiplyScalar(radius * 8)
      .add(center);
    camera.lookAt(center);
    camera.updateProjectionMatrix();
    grid.scale.setScalar(radius * 0.54);
    grid.position.x = Math.round(center.x / (radius * 0.27)) * radius * 0.27;
    if (model && mobile)
      grid.position.y = Math.round(center.y / (radius * 0.27)) * radius * 0.27;
    const differences = new Map();
    if (heat && idx <= common)
      joints.forEach((j, i) => {
        const value = series[i].arr[idx] / (scale[j.unit] || 1);
        differences.set(j.body, Math.max(differences.get(j.body) || 0, value));
      });
    for (const { t, parts, groups, path, tint, shadow } of robots) {
      const step = rowIndex(t),
        row = at(t);
      if (model) {
        const pose = runs[t].motion.poses[step];
        groups.forEach((obj, i) => {
          obj.position.fromArray(pose[i]);
          obj.quaternion.copy(quat(pose[i], 3));
        });
      } else
        groups.forEach((obj, i) => {
          const j = 18 + 4 * i,
            dx = row[j + 2] - row[j],
            dz = row[j + 3] - row[j + 1];
          obj.position.set(row[j] + dx / 2, 0, row[j + 1] + dz / 2);
          obj.quaternion.setFromUnitVectors(
            new T.Vector3(0, 1, 0),
            new T.Vector3(dx, 0, dz).normalize(),
          );
        });
      const base = model ? groups[1].position : groups[3].position;
      shadow.position.set(base.x, base.y, 0.001);
      shadow.scale.setScalar(model ? radius * 0.64 : 0.86);
      path.visible = trails;
      path.geometry.setDrawRange(
        Math.max(0, step - 130),
        Math.min(131, step + 1),
      );
      const pose0 = model ? runs[0].motion.poses[rowIndex(0)] : null;
      const pose1 = model ? runs[1].motion.poses[rowIndex(1)] : null;
      for (const { obj, body, base, alpha } of parts) {
        if (overlay && t === 1 && model && staticEnvBodies.has(body)) {
          obj.visible = false;
          continue;
        }
        if (overlay && t === 1 && model && dynamicEnvBodies.has(body)) {
          const p0 = pose0[body],
            p1 = pose1[body];
          const posDiff = Math.hypot(
            p0[0] - p1[0],
            p0[1] - p1[1],
            p0[2] - p1[2],
          );
          const dot = Math.abs(
            p0[3] * p1[3] + p0[4] * p1[4] + p0[5] * p1[5] + p0[6] * p1[6],
          );
          if (posDiff <= 0.02 && 1 - dot <= 0.01) {
            obj.visible = false;
            continue;
          }
        }
        obj.visible = true;
        const mat = obj.material;
        let b = body;
        while (model && b > 0 && !differences.has(b)) b = model.parents[b];
        const level = differences.get(b);
        mat.color.copy(base);
        if (level !== undefined) mat.color.copy(shade(level));
        else if (overlay && (!model || robotBodies.has(body)))
          mat.color.lerp(tint, 0.6);
        mat.opacity =
          alpha * (!frame(t) ? 0.23 : overlay && t === 1 ? 0.48 : 1);
        mat.depthWrite = mat.opacity >= 0.99;
        obj.renderOrder = overlay && t === 1 ? 2 : 1;
      }
    }
    renderer.render(root, camera);
    el.nextElementSibling.textContent = overlay
      ? 'A solid · B translucent'
      : model
        ? 'Step ' + rowIndex(k)
        : 'x ' +
          at(k)[0].toFixed(2) +
          ' m   ·   ' +
          at(k)[6].toFixed(2) +
          ' m/s';
    el.parentElement.previousElementSibling.querySelector(
      '.status',
    ).textContent = overlay
      ? 'World coordinates'
      : !frame(k)
        ? 'Ended · last pose'
        : warp?.wait?.[k][idx]
          ? 'Waiting at ' + warp.wait[k][idx]
          : runs[k].outcome +
            ' · recording ' +
            (ep.dt * runs[k].frames.length).toFixed(3) +
            ' s';
    return true;
  }
  $('heatMode').onchange = () => {
    prepare(true);
    draw();
  };
  $('heatToggle').onclick = () => {
    heat = !heat;
    draw();
  };
  $('resetView').onclick = () => {
    reset();
    draw();
  };
  return { prepare, paint, release, updateHeat };
})();

function pickJoint(joints, series, body, at) {
  let best = -1,
    bestPeak = -Infinity,
    bestNow = -Infinity;
  for (let i = 0; i < joints.length; i++) {
    if (joints[i].body !== body) continue;
    const s = series[i],
      peak = Number.isFinite(s?.max) ? s.max : 0,
      now =
        s && at >= 0 && at < s.arr.length && Number.isFinite(s.arr[at])
          ? s.arr[at]
          : 0;
    if (peak > bestPeak || (peak === bestPeak && now > bestNow)) {
      best = i;
      bestPeak = peak;
      bestNow = now;
    }
  }
  return best;
}

function validGeometry(e) {
  // Malformed geometry must never throw out of here: boot() relies on a
  // false return to fall back to the Hopper demo.
  try {
    return validGeometryUnsafe(e);
  } catch {
    return false;
  }
}

function validGeometryUnsafe(e) {
  const obj = (x) => !!x && typeof x === 'object' && !Array.isArray(x);
  if (!obj(e)) return false;
  const m = e.model;
  if (!m) return true;
  if (!obj(m)) return false;
  const meshes = m.meshes;
  if (!obj(meshes)) return false;
  if (!Array.isArray(e.runs)) return false;
  const vec = (a, n) =>
    Array.isArray(a) && a.length === n && a.every(Number.isFinite);
  const body = (b) => Number.isInteger(b) && b >= 1 && b < m.bodies;
  const actions = Array.isArray(e.signals) ? e.signals[1] : undefined;
  return (
    !!e.signals &&
    Number.isInteger(m.bodies) &&
    m.bodies > 1 &&
    vec(m.parents, m.bodies) &&
    m.parents.every(
      (p, i) => Number.isInteger(p) && p >= 0 && (i === 0 ? p === 0 : p < i),
    ) &&
    Array.isArray(m.geoms) &&
    m.geoms.length &&
    m.geoms.every(
      (g) =>
        obj(g) &&
        body(g.body) &&
        vec(g.pos, 3) &&
        vec(g.quat, 4) &&
        vec(g.size, 3) &&
        vec(g.color, 4) &&
        (['box', 'sphere', 'capsule', 'cylinder', 'ellipsoid'].includes(
          g.kind,
        ) ||
          (g.kind === 'mesh' && Object.hasOwn(meshes, g.mesh))),
    ) &&
    Object.values(meshes).every(
      (g) =>
        obj(g) &&
        Array.isArray(g.vertices) &&
        g.vertices.length % 3 === 0 &&
        vec(g.vertices, g.vertices.length) &&
        Array.isArray(g.faces) &&
        g.faces.length % 3 === 0 &&
        g.faces.every(
          (i) => Number.isInteger(i) && i >= 0 && 3 * i < g.vertices.length,
        ),
    ) &&
    Array.isArray(m.joints) &&
    m.joints.every(
      (j) =>
        obj(j) &&
        body(j.body) &&
        typeof j.name === 'string' &&
        ['rad', 'm'].includes(j.unit) &&
        Number.isInteger(j.column) &&
        j.column >= 0 &&
        (!m.actionUnit ||
          (Array.isArray(actions) && actions.includes(j.name))),
    ) &&
    e.runs.every(
      (r) =>
        obj(r) &&
        obj(r.motion) &&
        Array.isArray(r.frames) &&
        Array.isArray(r.motion.poses) &&
        r.motion.poses.length === r.frames.length &&
        r.motion.poses.every(
          (p) => Array.isArray(p) && p.length === m.bodies && p.every((b) => vec(b, 7)),
        ) &&
        Array.isArray(r.motion.qpos) &&
        r.motion.qpos.length === r.frames.length &&
        r.motion.qpos.every(
          (q) =>
            Array.isArray(q) &&
            q.every(Number.isFinite) &&
            m.joints.every((j) => j.column < q.length),
        ),
    )
  );
}
