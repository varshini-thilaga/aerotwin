import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { colorAt } from "./Colormap";
import { nearestNode } from "./pick";
import type { BladeData } from "../types";

interface Props {
  mesh: Pick<BladeData, "nodes" | "triangles" | "boundary_edges">;
  values: ArrayLike<number>;        // [nn] per-vertex scalar (supports Float32Array)
  range: [number, number];
  extruded: boolean;
  onPick?: (node: number) => void;   // called with the nearest node when the blade is clicked
  selected?: number | null;          // node to mark with a ring
  sensors?: { x: number; y: number; color?: number }[];  // sensor positions in metres (optional colour), drawn as markers
  recommendedSensors?: { x: number; y: number }[];       // recommended sensor placements, drawn as violet diamonds
  showBoundaries?: boolean;          // draw boundary edges as lines
  flags?: { x: number; y: number }[];    // hotspot positions in metres, drawn as orange rings
  anomalyRegions?: { x: number; y: number }[];  // localized anomaly highlight halos
  mask?: boolean[];                  // true = low-reliability node faded toward neutral gray
}

const MM = 1000;                    // metres -> scene units (mm)
const DEPTH_MM = 12;                // extrusion depth, visualisation only

const NO_SENSORS: { x: number; y: number; color?: number }[] = [];

function disposeObject(obj: THREE.Object3D) {
  obj.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mat = m.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
    else mat?.dispose();
  });
}

interface Scene3D {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  mesh?: THREE.Mesh;
  marker?: THREE.Mesh;
  sensorGroup?: THREE.Group;
  recommendedGroup?: THREE.Group;
  flagGroup?: THREE.Group;
  anomalyGroup?: THREE.Group;
  boundaryLines?: THREE.LineSegments;
  frontIndexCount: number;
  nn: number;
}

/** Builds one geometry: front face, back face, side walls. Colours live in a separate attribute. */
function buildGeometry(m: Props["mesh"]) {
  const nn = m.nodes.length;
  const pos = new Float32Array(nn * 2 * 3);
  m.nodes.forEach(([x, y], i) => {
    pos.set([x * MM, y * MM, 0], i * 3);
    pos.set([x * MM, y * MM, DEPTH_MM], (nn + i) * 3);
  });
  const front: number[] = [];
  const rest: number[] = [];
  for (const [a, b, c] of m.triangles) {
    front.push(a, b, c);
    rest.push(nn + a, nn + c, nn + b);
  }
  for (const [a, b] of m.boundary_edges) {
    rest.push(a, b, nn + b, a, nn + b, nn + a);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(nn * 2 * 3), 3));
  g.setIndex([...front, ...rest]);
  return { geometry: g, frontIndexCount: front.length, totalIndexCount: front.length + rest.length };
}

function paint(
  geometry: THREE.BufferGeometry,
  values: ArrayLike<number>,
  range: [number, number],
  mask?: boolean[],
) {
  const nn = values.length;
  const attr = geometry.getAttribute("color") as THREE.BufferAttribute;
  // Blend masked (low-reliability) nodes strongly toward neutral gray so unreliable zones visibly fade
  const fade = 0.78;
  const bg = 0.86;
  for (let i = 0; i < nn; i++) {
    let [r, g, b] = colorAt(values[i]!, range[0], range[1]);
    if (mask?.[i]) {
      r = r * (1 - fade) + bg * fade;
      g = g * (1 - fade) + bg * fade;
      b = b * (1 - fade) + bg * fade;
    }
    attr.setXYZ(i, r, g, b);
    attr.setXYZ(nn + i, r, g, b);
  }
  attr.needsUpdate = true;
}

export default function BladeViewer({
  mesh,
  values,
  range,
  extruded,
  onPick,
  selected = null,
  sensors = NO_SENSORS,
  recommendedSensors = NO_SENSORS,
  showBoundaries = false,
  flags = NO_SENSORS,
  anomalyRegions = NO_SENSORS,
  mask,
}: Props) {
  const host = useRef<HTMLDivElement>(null);
  const s = useRef<Scene3D | null>(null);
  const totalIdx = useRef(0);
  const onPickRef = useRef(onPick);
  onPickRef.current = onPick;
  const meshRef = useRef(mesh);
  meshRef.current = mesh;

  // create renderer once
  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf3f4f6);
    const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 1000);
    camera.position.set(25, 0, 110);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(25, 0, 0);
    controls.update();
    s.current = { renderer, scene, camera, controls, frontIndexCount: 0, nn: 0 };

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = el;
      renderer.setSize(w, h);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    resize();
    let raf = 0;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      controls.update();
      renderer.render(scene, camera);
    };
    loop();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      s.current?.mesh?.geometry.dispose();
      renderer.dispose();
      el.removeChild(renderer.domElement);
      s.current = null;
    };
  }, []);

  // rebuild geometry when the mesh changes
  useEffect(() => {
    const st = s.current;
    if (!st) return;
    if (st.mesh) {
      st.scene.remove(st.mesh);
      st.mesh.geometry.dispose();
    }
    const { geometry, frontIndexCount, totalIndexCount } = buildGeometry(mesh);
    const obj = new THREE.Mesh(
      geometry,
      new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }),
    );
    st.scene.add(obj);
    st.mesh = obj;
    st.frontIndexCount = frontIndexCount;
    st.nn = mesh.nodes.length;
    totalIdx.current = totalIndexCount;
  }, [mesh]);

  // recolour when the field, range, or reliability mask changes
  useEffect(() => {
    const st = s.current;
    if (st?.mesh && values.length === st.nn) paint(st.mesh.geometry, values, range, mask);
  }, [mesh, values, range, mask]);

  // extrusion toggle
  useEffect(() => {
    const st = s.current;
    if (!st?.mesh) return;
    st.mesh.geometry.setDrawRange(0, extruded ? totalIdx.current : st.frontIndexCount);
  }, [mesh, extruded]);

  // click to pick the nearest node (ignore drags used for orbiting)
  useEffect(() => {
    const st = s.current;
    if (!st) return;
    const canvas = st.renderer.domElement;
    const ray = new THREE.Raycaster();
    let down: { x: number; y: number } | null = null;
    const onDown = (e: PointerEvent) => { down = { x: e.clientX, y: e.clientY }; };
    const onUp = (e: PointerEvent) => {
      if (!down || !st.mesh || !onPickRef.current) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      down = null;
      if (moved > 4) return;
      const r = canvas.getBoundingClientRect();
      const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ndc, st.camera);
      const hit = ray.intersectObject(st.mesh)[0];
      if (!hit) return;
      const i = nearestNode(meshRef.current.nodes, hit.point.x / MM, hit.point.y / MM);
      if (i >= 0) onPickRef.current(i);
    };
    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointerup", onUp);
    return () => {
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointerup", onUp);
    };
  }, []);

  // ring marking the selected node
  useEffect(() => {
    const st = s.current;
    if (!st) return;
    if (st.marker) {
      st.scene.remove(st.marker);
      st.marker.geometry.dispose();
      (st.marker.material as THREE.Material).dispose();
      st.marker = undefined;
    }
    if (selected == null || !mesh.nodes[selected]) return;
    const [x, y] = mesh.nodes[selected]!;
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.7, 1.2, 28),
      new THREE.MeshBasicMaterial({ color: 0x111827, side: THREE.DoubleSide }),
    );
    ring.position.set(x * MM, y * MM, 0.2);
    st.scene.add(ring);
    st.marker = ring;
  }, [mesh, selected]);

  // sensor markers
  useEffect(() => {
    const st = s.current;
    if (!st) return;
    if (st.sensorGroup) {
      st.scene.remove(st.sensorGroup);
      disposeObject(st.sensorGroup);
      st.sensorGroup = undefined;
    }
    if (sensors.length === 0) return;
    const group = new THREE.Group();
    for (const { x, y, color } of sensors) {
      const rim = new THREE.Mesh(new THREE.CircleGeometry(1.5, 24), new THREE.MeshBasicMaterial({ color: 0x111827 }));
      const disc = new THREE.Mesh(new THREE.CircleGeometry(1.1, 24), new THREE.MeshBasicMaterial({ color: color ?? 0x14a37f }));
      rim.position.set(x * MM, y * MM, 0.3);
      disc.position.set(x * MM, y * MM, 0.35);
      group.add(rim, disc);
    }
    st.scene.add(group);
    st.sensorGroup = group;
  }, [sensors]);

  // hotspot flags
  useEffect(() => {
    const st = s.current;
    if (!st) return;
    if (st.flagGroup) {
      st.scene.remove(st.flagGroup);
      disposeObject(st.flagGroup);
      st.flagGroup = undefined;
    }
    if (flags.length === 0) return;
    const group = new THREE.Group();
    for (const { x, y } of flags) {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(1.6, 2.3, 28),
        new THREE.MeshBasicMaterial({ color: 0xf08a24, side: THREE.DoubleSide }),
      );
      const edge = new THREE.Mesh(
        new THREE.RingGeometry(2.3, 2.7, 28),
        new THREE.MeshBasicMaterial({ color: 0x111827, side: THREE.DoubleSide }),
      );
      ring.position.set(x * MM, y * MM, 0.4);
      edge.position.set(x * MM, y * MM, 0.39);
      group.add(ring, edge);
    }
    st.scene.add(group);
    st.flagGroup = group;
  }, [flags]);

  // recommended sensor placements (violet diamonds)
  useEffect(() => {
    const st = s.current;
    if (!st) return;
    if (st.recommendedGroup) {
      st.scene.remove(st.recommendedGroup);
      disposeObject(st.recommendedGroup);
      st.recommendedGroup = undefined;
    }
    if (recommendedSensors.length === 0) return;
    const group = new THREE.Group();
    for (const { x, y } of recommendedSensors) {
      const rim = new THREE.Mesh(
        new THREE.CircleGeometry(1.9, 4),
        new THREE.MeshBasicMaterial({ color: 0x111827, side: THREE.DoubleSide }),
      );
      const fill = new THREE.Mesh(
        new THREE.CircleGeometry(1.4, 4),
        new THREE.MeshBasicMaterial({ color: 0x7c3aed, side: THREE.DoubleSide }),
      );
      rim.position.set(x * MM, y * MM, 0.42);
      fill.position.set(x * MM, y * MM, 0.45);
      group.add(rim, fill);
    }
    st.scene.add(group);
    st.recommendedGroup = group;
  }, [recommendedSensors]);

  // localized anomaly region highlights (translucent red halo)
  useEffect(() => {
    const st = s.current;
    if (!st) return;
    if (st.anomalyGroup) {
      st.scene.remove(st.anomalyGroup);
      disposeObject(st.anomalyGroup);
      st.anomalyGroup = undefined;
    }
    if (anomalyRegions.length === 0) return;
    const group = new THREE.Group();
    for (const { x, y } of anomalyRegions) {
      const halo = new THREE.Mesh(
        new THREE.CircleGeometry(4.2, 32),
        new THREE.MeshBasicMaterial({ color: 0xd64541, transparent: true, opacity: 0.25, side: THREE.DoubleSide }),
      );
      const border = new THREE.Mesh(
        new THREE.RingGeometry(4.0, 4.4, 32),
        new THREE.MeshBasicMaterial({ color: 0xd64541, transparent: true, opacity: 0.85, side: THREE.DoubleSide }),
      );
      halo.position.set(x * MM, y * MM, 0.22);
      border.position.set(x * MM, y * MM, 0.24);
      group.add(halo, border);
    }
    st.scene.add(group);
    st.anomalyGroup = group;
  }, [anomalyRegions]);

  // boundary edge lines
  useEffect(() => {
    const st = s.current;
    if (!st) return;
    if (st.boundaryLines) {
      st.scene.remove(st.boundaryLines);
      disposeObject(st.boundaryLines);
      st.boundaryLines = undefined;
    }
    if (!showBoundaries) return;
    const pts = new Float32Array(mesh.boundary_edges.length * 6);
    mesh.boundary_edges.forEach(([a, b], k) => {
      const [ax, ay] = mesh.nodes[a]!;
      const [bx, by] = mesh.nodes[b]!;
      pts.set([ax * MM, ay * MM, 0.1, bx * MM, by * MM, 0.1], k * 6);
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pts, 3));
    const lines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x111827 }));
    st.scene.add(lines);
    st.boundaryLines = lines;
  }, [mesh, showBoundaries]);

  return <div ref={host} className="viewer" aria-label="Blade section viewer" />;
}
