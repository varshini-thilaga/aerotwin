import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { colorAt } from "./Colormap";
import type { BladeData } from "../types";

interface Props {
  mesh: Pick<BladeData, "nodes" | "triangles" | "boundary_edges">;
  values: number[];                 // [nn] per-vertex scalar
  range: [number, number];
  extruded: boolean;
}

const MM = 1000;                    // metres -> scene units (mm)
const DEPTH_MM = 12;                // extrusion depth, visualisation only

interface Scene3D {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  mesh?: THREE.Mesh;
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

function paint(geometry: THREE.BufferGeometry, values: number[], range: [number, number]) {
  const nn = values.length;
  const attr = geometry.getAttribute("color") as THREE.BufferAttribute;
  for (let i = 0; i < nn; i++) {
    const [r, g, b] = colorAt(values[i]!, range[0], range[1]);
    attr.setXYZ(i, r, g, b);
    attr.setXYZ(nn + i, r, g, b);
  }
  attr.needsUpdate = true;
}

export default function BladeViewer({ mesh, values, range, extruded }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const s = useRef<Scene3D | null>(null);
  const totalIdx = useRef(0);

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

  // recolour when the field or range changes
  useEffect(() => {
    const st = s.current;
    if (st?.mesh && values.length === st.nn) paint(st.mesh.geometry, values, range);
  }, [mesh, values, range]);

  // extrusion toggle
  useEffect(() => {
    const st = s.current;
    if (!st?.mesh) return;
    st.mesh.geometry.setDrawRange(0, extruded ? totalIdx.current : st.frontIndexCount);
  }, [mesh, extruded]);

  return <div ref={host} className="viewer" aria-label="Blade section viewer" />;
}
