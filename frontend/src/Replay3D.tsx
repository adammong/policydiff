import { useLayoutEffect, useRef, useState } from "react";
import * as T from "three";
import type { Frame, DemoModel } from "./data";

type Pose = {
  frames: Frame[];
  model?: DemoModel;
  humanoid: boolean;
  poses: (number[][] | undefined)[];
  ended?: boolean[];
  overlay: boolean;
  reset: number;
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

function articulatedRig(model: DemoModel, tint: number) {
  const root = new T.Group();
  // MuJoCo's vertical axis is Z. The replay stage uses Y.
  root.rotation.x = -Math.PI / 2;
  const bodies = Array.from({ length: model.bodies }, () => new T.Group());
  root.add(...bodies);
  const parts = model.geoms.map((g) => {
    let geometry: T.BufferGeometry;
    if (g.kind === "box") {
      const [x, y, z] = g.size;
      geometry = new T.BoxGeometry(2 * x, 2 * y, 2 * z);
    } else {
      const mesh = model.meshes[g.mesh];
      geometry = new T.BufferGeometry();
      geometry.setAttribute(
        "position",
        new T.Float32BufferAttribute(mesh.vertices, 3),
      );
      geometry.setIndex(mesh.faces);
      geometry.computeVertexNormals();
    }
    const [r, gc, b] = g.color;
    const color = new T.Color()
      .setRGB(r, gc, b, T.SRGBColorSpace)
      .lerp(new T.Color(tint), 0.15);
    const part = new T.Mesh(
      geometry,
      new T.MeshStandardMaterial({ color, roughness: 0.52, metalness: 0.18 }),
    );
    transform(part, g.pos, g.quat, 0);
    part.castShadow = part.receiveShadow = true;
    bodies[g.body].add(part);
    return part;
  });
  return { root, bodies, parts };
}
function createStage(canvas: HTMLCanvasElement, model?: DemoModel) {
  const scene = canvas.parentElement!;
  const renderer = new T.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  const stage = new T.Scene(),
    camera = new T.PerspectiveCamera(35, 1, 0.02, 80);
  stage.background = new T.Color(0x252c33);
  stage.fog = new T.FogExp2(0x252c33, 0.135);
  stage.add(new T.HemisphereLight(0xe1eeff, 0x788193, 2.1));
  const key = new T.DirectionalLight(0xfff7eb, 3.15);
  key.position.set(2.4, 5, 2);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  Object.assign(key.shadow.camera, {
    left: -3,
    right: 3,
    top: 3,
    bottom: -3,
    near: 0.1,
    far: 12,
  });
  key.shadow.bias = -0.0003;
  key.shadow.normalBias = 0.006;
  stage.add(key);
  const back = new T.DirectionalLight(0xb9dcff, 3.5);
  back.position.set(-2, 2, -4);
  stage.add(back);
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
  map.repeat.set(40, 40);
  map.anisotropy = 8;
  map.colorSpace = T.SRGBColorSpace;
  const floor = new T.Mesh(
    new T.PlaneGeometry(80, 80),
    new T.MeshStandardMaterial({ map, roughness: 1 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  stage.add(floor);
  const colors = [0x80b6fb, 0xf4996a];
  const robots = model
    ? colors.map((color) => articulatedRig(model, color))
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
  let yaw = 0.42,
    tilt = 0.26,
    distance = 3.7,
    drag: number[] | null = null;
  let pose: Pose | undefined;
  function renderWorld() {
    let w = scene.clientWidth,
      h = scene.clientHeight;
    if (!w || !h || !pose) return;
    if (canvas.clientWidth !== w || canvas.clientHeight !== h)
      renderer.setSize(w, h);
    const { frames: fs, overlay } = pose;
    robots.forEach(({ bodies, parts }, k) => {
      const positions = pose!.poses[k]!;
      bodies.forEach((body, i) => transform(body, positions[i]));
      const ghost = overlay && k === 1;
      parts.forEach(({ material }) => {
        if (material.transparent !== ghost) {
          material.transparent = ghost;
          material.opacity = ghost ? 0.5 : 1;
          material.depthWrite = !ghost;
          material.needsUpdate = true;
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
      let dist =
        distance *
        (overlay
          ? Math.max(1.1, Math.abs(fs[0][0] - fs[1][0]) * 0.5 + 0.65)
          : 1);
      camera.aspect = w / count / h;
      if (model) dist = distance * Math.max(1, 1 / camera.aspect);
      camera.updateProjectionMatrix();
      camera.position.set(
        dist * Math.sin(yaw) * Math.cos(tilt),
        0.78 + dist * Math.sin(tilt),
        dist * Math.cos(yaw) * Math.cos(tilt),
      );
      const center = pose.humanoid ? 0.61 : model ? 0.43 : 0.78;
      camera.position.y += center - 0.78;
      camera.lookAt(0, center, 0);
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
      8,
      Math.max(1.7, distance * Math.exp(e.deltaY * 0.001)),
    );
    renderWorld();
  };
  const observer = new ResizeObserver(renderWorld);
  observer.observe(scene);
  return {
    draw(next: Pose) {
      if (next.reset !== pose?.reset) {
        yaw = model ? -0.45 : 0.42;
        tilt = 0.26;
        distance = next.humanoid ? 3.2 : model ? 2.65 : 3.7;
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
      [...rigs.flat(), ...robots.flatMap((robot) => robot.parts)].forEach(
        (m) => {
          m.geometry.dispose();
          m.material.dispose();
        },
      );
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
      stage.current = createStage(canvas.current!, pose.model);
    } catch (e) {
      console.error(e);
      setError(true);
    }
    return () => stage.current?.dispose();
  }, [pose.model]);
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
