/**
 * The hero: a glowing stack of layer "slices" — one ring of column
 * particles per transformer layer, arranged in a soft brain-like taper.
 * Probes fire an expanding shockwave; edited columns flare hot ∝ ||ΔW||;
 * reverted edits cool back to slate; committed edits stay warm.
 *
 * Particles are THREE.Points with a tiny shader (per-point color+size),
 * so a whole model is a handful of draw calls.
 */

import { useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Bloom, EffectComposer } from "@react-three/postprocessing";
import { OrbitControls } from "./OrbitControls";
import * as THREE from "three";
import type { RunState } from "../store";

const ACCENT = new THREE.Color("#4be3c3");
const BASE = new THREE.Color("#22314f");
const HOT = new THREE.Color("#ffd166");
const COMMIT = new THREE.Color("#7ef0d6");

/** golden-angle spiral position for particle slot s of S on disc radius r. */
function spiral(s: number, S: number, r: number): [number, number] {
  const a = s * 2.399963229728653;
  const rad = r * Math.sqrt((s + 0.5) / S) * 0.96;
  return [Math.cos(a) * rad, Math.sin(a) * rad];
}

/** deterministic per-layer lateral drift — makes the stack feel organic. */
function layerOffset(i: number, n: number): [number, number] {
  const t = n <= 1 ? 0 : i / (n - 1);
  return [Math.sin(t * 4.7) * 0.34, Math.cos(t * 3.1) * 0.26];
}

/** brain-ish radius profile: tapered at both poles of the stack. */
function layerRadius(i: number, n: number): number {
  const t = n <= 1 ? 0.5 : i / (n - 1);
  return 1.55 * (0.66 + 0.34 * Math.sin(Math.PI * (0.06 + 0.88 * t)));
}

const PARTICLE_VS = `
attribute float aSize;
attribute vec3 aColor;
varying vec3 vColor;
void main() {
  vColor = aColor;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_PointSize = aSize * (13.0 / -mv.z);
  gl_Position = projectionMatrix * mv;
}`;

const PARTICLE_FS = `
varying vec3 vColor;
void main() {
  vec2 c = gl_PointCoord - 0.5;
  float d = length(c);
  float a = smoothstep(0.5, 0.08, d);
  gl_FragColor = vec4(vColor * a, 1.0);
}`;

interface LayerProps {
  state: RunState;
  layer: number;
  nLayers: number;
  y: number;
  radius: number;
  gap: number;
  maxNorm: number;
  inFeatures: number;
}

const SLOTS = 190;

function LayerParticles({ state, layer, nLayers, y, radius, maxNorm, inFeatures }: LayerProps) {
  const geom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const pos = new Float32Array(SLOTS * 3);
    const col = new Float32Array(SLOTS * 3);
    const siz = new Float32Array(SLOTS);
    for (let s = 0; s < SLOTS; s++) {
      const [x, z] = spiral(s, SLOTS, radius);
      pos[s * 3] = x;
      pos[s * 3 + 1] = 0;
      pos[s * 3 + 2] = z;
      BASE.toArray(col, s * 3);
      siz[s] = 5.2;
    }
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
    g.setAttribute("aSize", new THREE.BufferAttribute(siz, 1));
    return g;
  }, [radius]);

  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: PARTICLE_VS,
        fragmentShader: PARTICLE_FS,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    []
  );

  // targets/strength per slot — strengths ease toward targets each frame
  const target = useMemo(() => new Float32Array(SLOTS), []);
  const strength = useMemo(() => new Float32Array(SLOTS), []);
  const committed = useMemo(() => new Float32Array(SLOTS), []);
  const tmp = useMemo(() => new THREE.Color(), []);

  // recompute targets whenever the store changes
  const lastV = useRef(-1);
  const recompute = () => {
    target.fill(0);
    committed.fill(0);
    const denom = Math.max(inFeatures, 1);
    for (const [key, c] of state.cols) {
      const li = key.indexOf(":");
      const l = Number(key.slice(0, li));
      if (l !== layer) continue;
      const j = Number(key.slice(li + 1));
      const slot = Math.min(SLOTS - 1, Math.round((j / denom) * (SLOTS - 1)));
      const s = c.live ? Math.min(1, c.norm / maxNorm) : 0;
      if (s > target[slot]) target[slot] = s;
      if (c.committed) committed[slot] = 1;
      // soften: light the two neighbours a little
      for (const dlt of [-1, 1]) {
        const k = slot + dlt;
        if (k >= 0 && k < SLOTS && s * 0.35 > target[k]) target[k] = s * 0.35;
      }
    }
  };
  if (lastV.current !== state.v) {
    recompute();
    lastV.current = state.v;
  }

  useFrame(({ clock }) => {
    const colAttr = geom.getAttribute("aColor") as THREE.BufferAttribute;
    const sizAttr = geom.getAttribute("aSize") as THREE.BufferAttribute;
    const t = clock.elapsedTime;
    for (let s = 0; s < SLOTS; s++) {
      const goal = committed[s] ? Math.max(target[s], 0.6) : target[s];
      strength[s] += (goal - strength[s]) * 0.09;
      const st = strength[s];
      // idle shimmer + edited flare
      const shimmer = 0.5 + 0.5 * Math.sin(t * 1.4 + s * 0.7 + layer * 1.3);
      tmp.copy(BASE).lerp(ACCENT, 0.25 + 0.45 * shimmer * (1 - st) + 0.25 * st);
      if (st > 0.01) tmp.lerp(committed[s] ? COMMIT : HOT, Math.min(1, st * 1.15));
      tmp.toArray(colAttr.array as Float32Array, s * 3);
      sizAttr.array[s] = 5.2 * (0.55 + 0.5 * shimmer + st * 2.1);
    }
    colAttr.needsUpdate = true;
    sizAttr.needsUpdate = true;
  });

  // rendered inside the LayerDisc group, which already sits at [ox,y,oz]
  return <points geometry={geom} material={mat} />;
}

function LayerDisc(props: LayerProps) {
  const { state, layer, nLayers, y, radius } = props;
  const ring = useRef<THREE.Mesh>(null!);
  const disc = useRef<THREE.Mesh>(null!);
  const wave = useRef<THREE.Mesh>(null!);
  const pulseAt = useRef(-10);
  const lastSeq = useRef(-1);
  const [ox, oz] = layerOffset(layer, nLayers);

  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    const seq = state.layerPulse.get(layer) ?? -1;
    if (seq > lastSeq.current) {
      lastSeq.current = seq;
      pulseAt.current = t;
    }
    const dt = t - pulseAt.current;
    const p = Math.max(0, 1 - dt / 1.6); // pulse fades over 1.6s
    // base ring: gentle breathing + pulse boost
    const m = ring.current.material as THREE.MeshBasicMaterial;
    m.opacity = 0.24 + 0.06 * Math.sin(t * 1.2 + layer) + 0.5 * p;
    const d = disc.current.material as THREE.MeshBasicMaterial;
    d.opacity = 0.06 + 0.16 * p;
    // shockwave expands then dies
    const w = wave.current;
    if (p > 0) {
      w.visible = true;
      const sc = 1 + (1 - p) * 0.9;
      w.scale.set(sc, sc, sc);
      (w.material as THREE.MeshBasicMaterial).opacity = 0.55 * p;
    } else {
      w.visible = false;
    }
  });

  return (
    <group position={[ox, y, oz]}>
      <mesh ref={disc} rotation-x={-Math.PI / 2}>
        <circleGeometry args={[radius, 48]} />
        <meshBasicMaterial
          color={ACCENT}
          transparent
          opacity={0.05}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <mesh ref={ring} rotation-x={-Math.PI / 2}>
        <ringGeometry args={[radius - 0.045, radius + 0.045, 64]} />
        <meshBasicMaterial
          color={ACCENT}
          transparent
          opacity={0.2}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <mesh ref={wave} rotation-x={-Math.PI / 2} visible={false}>
        <ringGeometry args={[radius - 0.1, radius + 0.1, 64]} />
        <meshBasicMaterial
          color="#aef7e4"
          transparent
          opacity={0}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <LayerParticles {...props} />
    </group>
  );
}

function Axons({ n, y0, gap }: { n: number; y0: number; gap: number }) {
  const mat = useRef<THREE.LineBasicMaterial>(null!);
  const geom = useMemo(() => {
    const pts: number[] = [];
    for (let i = 0; i < n - 1; i++) {
      const [x1, z1] = layerOffset(i, n);
      const [x2, z2] = layerOffset(i + 1, n);
      const y1 = y0 + i * gap;
      const y2 = y0 + (i + 1) * gap;
      // a couple of curved links between adjacent slices
      for (const bend of [-0.5, 0.5]) {
        const mx = (x1 + x2) / 2 + bend * 0.4;
        const mz = (z1 + z2) / 2 - bend * 0.3;
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(x1, y1, z1),
          new THREE.Vector3(mx, (y1 + y2) / 2, mz),
          new THREE.Vector3(x2, y2, z2)
        );
        for (const v of curve.getPoints(16)) pts.push(v.x, v.y, v.z);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pts), 3));
    return g;
  }, [n, y0, gap]);

  useFrame(({ clock }) => {
    if (mat.current)
      mat.current.opacity = 0.10 + 0.06 * Math.sin(clock.elapsedTime * 0.8);
  });

  return (
    <lineSegments geometry={geom}>
      <lineBasicMaterial
        ref={mat}
        color={ACCENT}
        transparent
        opacity={0.12}
        blending={THREE.AdditiveBlending}
        depthWrite={false}
      />
    </lineSegments>
  );
}

function CoreBeam({ height }: { height: number }) {
  const mat = useRef<THREE.MeshBasicMaterial>(null!);
  useFrame(({ clock }) => {
    mat.current.opacity = 0.10 + 0.05 * Math.sin(clock.elapsedTime * 1.1);
  });
  return (
    <mesh position={[0, 0, 0]}>
      <cylinderGeometry args={[0.012, 0.012, height, 8]} />
      <meshBasicMaterial
        ref={mat}
        color={ACCENT}
        transparent
        opacity={0.12}
        blending={THREE.AdditiveBlending}
        depthWrite={false}
      />
    </mesh>
  );
}

function BrainModel({ state }: { state: RunState }) {
  const n = Math.max(1, state.model?.num_layers ?? 8);
  const group = useRef<THREE.Group>(null!);
  const gap = n > 20 ? 0.42 : 0.62;
  const height = (n - 1) * gap;
  const inFeatures = Math.max(
    8,
    ...Object.values(state.model?.tensors ?? {}).map((s) => s[1] ?? 64)
  );
  const maxNorm = Math.max(1e-6, ...state.colMax.values());

  useFrame(({ clock }) => {
    group.current.position.y = Math.sin(clock.elapsedTime * 0.5) * 0.06;
    group.current.rotation.y = Math.sin(clock.elapsedTime * 0.11) * 0.12;
  });

  return (
    <group ref={group} position={[0, -height / 2, 0]}>
      <CoreBeam height={height + 2.4} />
      {Array.from({ length: n }, (_, i) => (
        <LayerDisc
          key={i}
          state={state}
          layer={i}
          nLayers={n}
          y={i * gap}
          radius={layerRadius(i, n)}
          gap={gap}
          maxNorm={maxNorm}
          inFeatures={inFeatures}
        />
      ))}
      <Axons n={n} y0={0} gap={gap} />
    </group>
  );
}

export function BrainScene({ state }: { state: RunState }) {
  return (
    <Canvas
      camera={{ position: [0, 1.3, 6.8], fov: 46 }}
      dpr={[1, 2]}
      gl={{ antialias: true, alpha: false }}
    >
      <color attach="background" args={["#05070b"]} />
      <fog attach="fog" args={["#05070b", 9, 22]} />
      <ambientLight intensity={0.4} />
      <BrainModel state={state} />
      <OrbitControls
        autoRotate
        autoRotateSpeed={0.55}
        enableDamping
        dampingFactor={0.06}
        minDistance={3.4}
        maxDistance={16}
        maxPolarAngle={Math.PI * 0.72}
      />
      <EffectComposer>
        <Bloom
          intensity={0.55}
          luminanceThreshold={0.32}
          luminanceSmoothing={0.3}
          mipmapBlur
        />
      </EffectComposer>
    </Canvas>
  );
}
