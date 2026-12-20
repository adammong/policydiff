import { useLayoutEffect, useRef, useState } from "react";
import * as T from "three";
import type { DemoModel, Episode, Frame } from "./data";

type Pose = {
  frames: Frame[];
  episode?: Episode;
  model?: DemoModel;
  poses: (number[][] | undefined)[];
  ended?: boolean[];
  overlay: boolean;
  reset: number;
};

type PartInfo = {
  mesh: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>;
  body: number;
  baseColor: T.Color;
  tintedColor: T.Color;
  ghostColor: T.Color;
  baseOpacity: number;
  isRobot: boolean;
  isStaticEnv: boolean;
  isDynamicEnv: boolean;
};

type SceneInfo = {
  robotBodies: Set<number>;
  staticEnvBodies: Set<number>;
  dynamicEnvBodies: Set<number>;
  mobile: boolean;
  nominalHeight: number;
};

function transform(
  obj: T.Object3D,
  position: number[],
  rotation = position,
  offset = 3,
) {
  obj.position.fromArray(position);
  const [w, x, y, z] = rotation.slice(offset);
  obj.quaternion.set(x, y, z, w).normalize();
}

function classifyScene(model?: DemoModel, episode?: Episode): SceneInfo {
  const empty: SceneInfo = {
    robotBodies: new Set(),
    staticEnvBodies: new Set(),
    dynamicEnvBodies: new Set(),
    mobile: false,
    nominalHeight: 0.65,
  };
  if (!model) return empty;
  const robotBodies = new Set<number>();
  const parents = model.parents;
  const joints = model.joints;
  if (parents?.length === model.bodies && joints?.length) {
    const children: number[][] = Array.from({ length: model.bodies }, () => []);
    for (let i = 1; i < model.bodies; i++) children[parents[i]].push(i);
    for (const j of joints) {
      let b = j.body;
      while (b > 0 && !robotBodies.has(b)) {
        robotBodies.add(b);
        b = parents[b];
      }
    }
    const queue = [...robotBodies];
    while (queue.length) {
      const b = queue.pop()!;
      for (const c of children[b]) {
        if (!robotBodies.has(c)) {
          robotBodies.add(c);
          queue.push(c);
        }
      }
    }
  } else {
    for (let b = 1; b < model.bodies; b++) robotBodies.add(b);
  }

  const staticEnvBodies = new Set<number>();
  const dynamicEnvBodies = new Set<number>();
  const allRunsPoses = (episode?.runs ?? [])
    .map((r) => r.motion?.poses)
    .filter((p): p is number[][][] => Boolean(p?.length));

  if (allRunsPoses.length) {
    const refPose = allRunsPoses[0][0];
    for (let b = 1; b < model.bodies; b++) {
      if (robotBodies.has(b)) continue;
      const base = refPose[b];
      let moved = false;
      for (const runPoses of allRunsPoses) {
        for (let fi = 0; fi < runPoses.length; fi++) {
          const p = runPoses[fi][b];
          if (!p) continue;
          for (let c = 0; c < 7; c++) {
            if (Math.abs(p[c] - base[c]) >= 1e-4) {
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
  }

  let mobile = false;
  let nominalHeight = 0.65;
  if (allRunsPoses.length && allRunsPoses[0][0]?.[1]) {
    const start = allRunsPoses[0][0][1];
    nominalHeight = start[2];
    let maxDisp = 0;
    for (const runPoses of allRunsPoses) {
      for (let fi = 0; fi < runPoses.length; fi++) {
        const p = runPoses[fi][1];
        if (!p) continue;
        const d = Math.hypot(p[0] - start[0], p[1] - start[1]);
        if (d > maxDisp) maxDisp = d;
      }
    }
    mobile = maxDisp > 0.8;
  }
  return {
    robotBodies,
    staticEnvBodies,
    dynamicEnvBodies,
    mobile,
    nominalHeight,
  };
}

function buildGeometry(
  model: DemoModel,
  g: DemoModel["geoms"][number],
): T.BufferGeometry {
  if (g.kind === "mesh") {
    const mesh = model.meshes[g.mesh];
    const geometry = new T.BufferGeometry();
    geometry.setAttribute(
      "position",
      new T.Float32BufferAttribute(mesh.vertices, 3),
    );
    geometry.setIndex(mesh.faces);
    geometry.computeVertexNormals();
    return geometry;
  }
  const [x, y, z] = g.size;
  switch (g.kind) {
    case "box":
      return new T.BoxGeometry(2 * x, 2 * y, 2 * z);
    case "sphere":
      return new T.SphereGeometry(x, 24, 16);
    case "ellipsoid":
      return new T.SphereGeometry(1, 24, 16).scale(x, y, z);
    case "cylinder":
      return new T.CylinderGeometry(x, x, 2 * y, 28).rotateX(Math.PI / 2);
    case "capsule":
      return new T.CapsuleGeometry(x, 2 * y, 8, 24).rotateX(Math.PI / 2);
  }
}

function articulatedRig(model: DemoModel, tint: number, info: SceneInfo) {
  const root = new T.Group();
  // MuJoCo's vertical axis is Z. The replay stage uses Y.
  root.rotation.x = -Math.PI / 2;
  const bodies = Array.from({ length: model.bodies }, () => new T.Group());
  root.add(...bodies);
  const tintColor = new T.Color(tint);
  const parts: PartInfo[] = model.geoms.map((g) => {
    const geometry = buildGeometry(model, g);
    const [r, gc, b, a = 1] = g.color;
    const isRobot = info.robotBodies.has(g.body);
    const isStaticEnv = info.staticEnvBodies.has(g.body);
    const isDynamicEnv = info.dynamicEnvBodies.has(g.body);
    const baseColor = new T.Color().setRGB(r, gc, b, T.SRGBColorSpace);
    const tintedColor = isRobot
      ? baseColor.clone().lerp(tintColor, 0.16)
      : baseColor.clone();
    const ghostColor = baseColor.clone().lerp(tintColor, 0.35);
    const baseOpacity = a;
    const transparent = baseOpacity < 0.99;
    const material = new T.MeshStandardMaterial({
      color: tintedColor.clone(),
      roughness: isRobot ? 0.5 : 0.68,
      metalness: isRobot ? 0.18 : 0.08,
      transparent,
      opacity: baseOpacity,
      depthWrite: !transparent,
    });
    const mesh = new T.Mesh(geometry, material);
    transform(mesh, g.pos, g.quat, 0);
    mesh.castShadow = !transparent;
    mesh.receiveShadow = true;
    bodies[g.body].add(mesh);
    return {
      mesh,
      body: g.body,
      baseColor,
      tintedColor,
      ghostColor,
      baseOpacity,
      isRobot,
      isStaticEnv,
      isDynamicEnv,
    };
  });
  return { root, bodies, parts };
}

function bodyDiverged(a?: number[], b?: number[]) {
  if (!a || !b) return true;
  const posDiff = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  if (posDiff > 0.02) return true;
  const dot = Math.abs(
    a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6],
  );
  return 1 - dot > 0.01;
}

function createStage(
  canvas: HTMLCanvasElement,
  model?: DemoModel,
  episode?: Episode,
) {
  const scene = canvas.parentElement!;
  const info = classifyScene(model, episode);
  const renderer = new T.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  const stage = new T.Scene(),
    camera = new T.PerspectiveCamera(35, 1, 0.02, 140);
  stage.background = new T.Color(0x252c33);
  stage.fog = new T.FogExp2(
    0x252c33,
    info.mobile ? 0.025 : model ? 0.06 : 0.135,
  );
  stage.add(new T.HemisphereLight(0xe1eeff, 0x788193, 2.1));
  const key = new T.DirectionalLight(0xfff7eb, 3.15);
  key.position.set(2.4, info.mobile ? 8 : 5, info.mobile ? 3.5 : 2);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  const shadowExtent = info.mobile ? 8 : 3;
  Object.assign(key.shadow.camera, {
    left: -shadowExtent,
    right: shadowExtent,
    top: shadowExtent,
    bottom: -shadowExtent,
    near: info.mobile ? 0.5 : 0.1,
    far: info.mobile ? 26 : 12,
  });
  key.shadow.bias = -0.0003;
  key.shadow.normalBias = 0.006;
  stage.add(key);
  stage.add(key.target);
  const back = new T.DirectionalLight(0xb9dcff, 3.5);
  back.position.set(-2, 2, -4);
  stage.add(back);
  stage.add(back.target);
  const tex = document.createElement("canvas");
  tex.width = tex.height = 512;
  const ctx = tex.getContext("2d")!;
  for (let j = 0; j < 4; j++)
    for (let k = 0; k < 4; k++) {
      ctx.fillStyle = (j + k) % 2 ? "#404851" : "#353d46";
      ctx.fillRect(j * 128, k * 128, 128, 128);
      ctx.fillStyle = "#69717a";
      ctx.fillRect(j * 128 - 4, k * 128, 9, 1);
      ctx.fillRect(j * 128, k * 128 - 4, 1, 9);
    }
  const map = new T.CanvasTexture(tex);
  map.wrapS = map.wrapT = T.RepeatWrapping;
  map.repeat.set(70, 70);
  map.anisotropy = 8;
  map.colorSpace = T.SRGBColorSpace;
  const floor = new T.Mesh(
    new T.PlaneGeometry(140, 140),
    new T.MeshStandardMaterial({ map, roughness: 1 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  stage.add(floor);
  const colors = [0x80b6fb, 0xf4996a];
  const robots = model
    ? colors.map((color) => articulatedRig(model, color, info))
    : [];
  robots.forEach((robot) => stage.add(robot.root));
  const rigs = model
    ? []
    : colors.map((color) => {
        const mat = new T.MeshStandardMaterial({
          color,
          metalness: 0.11,
          roughness: 0.34,
        });
        return [0.05, 0.05, 0.04, 0.06].map((r, j) => {
          const mesh = new T.Mesh(
            new T.CapsuleGeometry(r, [0.4, 0.45, 0.5, 0.39][j], 12, 32),
            mat,
          );
          mesh.castShadow = mesh.receiveShadow = true;
          stage.add(mesh);
          return mesh;
        });
      });

  const defaultYaw = info.mobile ? -0.92 : model ? -0.45 : 0.42;
  const defaultTilt = info.mobile ? 0.56 : model ? 0.36 : 0.26;
  const defaultDist = info.mobile
    ? info.nominalHeight > 0.55
      ? 5.2
      : 4.1
    : model
      ? 2.65
      : 3.7;
  const minDist = info.mobile ? 1.4 : model ? 1.2 : 1.7;
  const maxDist = info.mobile ? 22 : model ? 12 : 8;

  let yaw = defaultYaw,
    tilt = defaultTilt,
    distance = defaultDist,
    drag: number[] | null = null;
  let pose: Pose | undefined;

  function renderWorld() {
    let w = scene.clientWidth,
      h = scene.clientHeight;
    if (!w || !h || !pose) return;
    if (canvas.clientWidth !== w || canvas.clientHeight !== h)
      renderer.setSize(w, h);
    const { frames: fs, overlay } = pose;
    const pose0 = pose.poses[0];
    const pose1 = pose.poses[1];
    robots.forEach(({ bodies, parts }, k) => {
      const positions = pose!.poses[k]!;
      bodies.forEach((body, i) => transform(body, positions[i]));
      parts.forEach((part) => {
        const { mesh, body, baseOpacity, tintedColor, ghostColor } = part;
        const { material } = mesh;
        let visible = true;
        let ghost = false;
        let targetColor = tintedColor;
        if (overlay && k === 1) {
          if (part.isStaticEnv) {
            visible = false;
          } else if (part.isDynamicEnv) {
            if (bodyDiverged(pose0?.[body], pose1?.[body])) {
              ghost = true;
              targetColor = ghostColor;
            } else {
              visible = false;
            }
          } else {
            ghost = true;
          }
        }
        mesh.visible = visible;
        const targetOpacity = ghost ? baseOpacity * 0.52 : baseOpacity;
        const transparent = targetOpacity < 0.99;
        if (
          material.transparent !== transparent ||
          material.opacity !== targetOpacity
        ) {
          material.transparent = transparent;
          material.opacity = targetOpacity;
          material.depthWrite = !transparent;
          material.needsUpdate = true;
        }
        if (!material.color.equals(targetColor)) {
          material.color.copy(targetColor);
        }
      });
    });
    renderer.setScissorTest(true);
    let count = overlay ? 1 : 2;
    for (let j = 0; j < count; j++) {
      let origin = model
        ? 0
        : overlay
          ? (fs[0][0] + fs[1][0]) / 2
          : fs[j][0] - 0.2;
      map.offset.x = origin / 2;
      camera.aspect = w / count / h;

      let tx = 0,
        ty = 0.78,
        tz = 0,
        dist = distance;
      if (info.mobile && pose0 && pose1) {
        const p0 = pose0[1];
        const p1 = pose1[1];
        let mx: number, my: number, mz: number;
        if (overlay) {
          mx = (p0[0] + p1[0]) / 2;
          my = (p0[1] + p1[1]) / 2;
          mz = (p0[2] + p1[2]) / 2;
          const sep = Math.hypot(p0[0] - p1[0], p0[1] - p1[1]);
          dist = Math.max(distance, sep * 0.85 + 2.6);
        } else {
          const p = j === 0 ? p0 : p1;
          mx = p[0];
          my = p[1];
          mz = p[2];
        }
        tx = mx;
        ty = Math.max(0.35, Math.min(0.95, mz));
        tz = -my;
        dist *= Math.max(1, 1 / camera.aspect);
        key.position.set(tx + 2.4, 8, tz + 3.5);
        key.target.position.set(tx, 0, tz);
        key.target.updateMatrixWorld();
        back.position.set(tx - 3, 3.5, tz - 5);
        back.target.position.set(tx, 0, tz);
        back.target.updateMatrixWorld();
      } else if (model) {
        ty = 0.43;
        dist = distance * Math.max(1, 1 / camera.aspect);
      } else {
        dist =
          distance *
          (overlay
            ? Math.max(1.1, Math.abs(fs[0][0] - fs[1][0]) * 0.5 + 0.65)
            : 1);
      }
      camera.updateProjectionMatrix();
      camera.position.set(
        tx + dist * Math.sin(yaw) * Math.cos(tilt),
        ty + dist * Math.sin(tilt),
        tz + dist * Math.cos(yaw) * Math.cos(tilt),
      );
      camera.lookAt(tx, ty, tz);
      robots.forEach(({ root }, k) => (root.visible = overlay || j === k));
      rigs.forEach((rig, k) => {
        const mat = rig[0].material as T.MeshStandardMaterial;
        const isEnded = Boolean(pose!.ended?.[k]);
        if (mat.transparent !== isEnded) {
          mat.transparent = isEnded;
          mat.opacity = isEnded ? 0.35 : 1;
          mat.needsUpdate = true;
        }
        rig.forEach((mesh, l) => {
          mesh.visible = overlay || j === k;
          let [x, y, u, v] = fs[k].slice(18 + l * 4, 22 + l * 4);
          mesh.position.set((x + u) / 2 - origin, (y + v) / 2, 0);
          mesh.rotation.z = Math.atan2(x - u, v - y);
        });
      });
      renderer.setViewport((j * w) / count, 0, w / count, h);
      renderer.setScissor((j * w) / count, 0, w / count, h);
      renderer.render(stage, camera);
    }
  }
  canvas.onpointerdown = (e) => {
    drag = [e.clientX, e.clientY];
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onlostpointercapture = () => (drag = null);
  canvas.onpointermove = (e) => {
    if (!drag) return;
    yaw -= (e.clientX - drag[0]) * 0.01;
    tilt = Math.max(0.03, Math.min(1.45, tilt + (e.clientY - drag[1]) * 0.01));
    drag = [e.clientX, e.clientY];
    renderWorld();
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    distance = Math.min(
      maxDist,
      Math.max(minDist, distance * Math.exp(e.deltaY * 0.001)),
    );
    renderWorld();
  };
  const observer = new ResizeObserver(renderWorld);
  observer.observe(scene);
  return {
    draw(next: Pose) {
      if (next.reset !== pose?.reset) {
        yaw = defaultYaw;
        tilt = defaultTilt;
        distance = defaultDist;
      }
      pose = next;
      renderWorld();
    },
    dispose() {
      observer.disconnect();
      canvas.onpointerdown =
        canvas.onpointermove =
        canvas.onlostpointercapture =
        canvas.onwheel =
          null;
      [
        ...rigs.flat(),
        ...robots.flatMap((robot) => robot.parts.map((p) => p.mesh)),
      ].forEach((m) => {
        m.geometry.dispose();
        m.material.dispose();
      });
      floor.geometry.dispose();
      floor.material.dispose();
      map.dispose();
      key.shadow.dispose();
      renderer.dispose();
    },
  };
}

export function Replay3D(pose: Pose) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const stage = useRef<ReturnType<typeof createStage> | null>(null);
  const [error, setError] = useState(false);
  useLayoutEffect(() => {
    try {
      stage.current = createStage(canvas.current!, pose.model, pose.episode);
    } catch (e) {
      console.error(e);
      setError(true);
    }
    return () => stage.current?.dispose();
  }, [pose.model, pose.episode]);
  useLayoutEffect(() => stage.current?.draw(pose), [pose]);
  if (error)
    return (
      <div className="absolute inset-0 grid place-items-center">
        3D replay requires WebGL 2. Signals remain available.
      </div>
    );
  return (
    <canvas
      className="absolute inset-0 touch-none cursor-grab active:cursor-grabbing"
      ref={canvas}
      aria-label="3D replay. Drag to rotate, scroll to zoom."
    />
  );
}
