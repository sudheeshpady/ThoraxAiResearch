"use client";

import React, { useRef, Suspense, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, useGLTF } from '@react-three/drei';
import * as THREE from 'three';

interface Hotspot {
  pathology: string;
  probability: number;
  center_3d: [number, number, number];
  radius: number;
  lobe: string;
  color: string;
}

interface Heatmap3DProps {
  frontalHeatmap: string;
  lateralHeatmap: string;
  hotspots: Hotspot[];
  selectedPathology?: string | null;
}

// --- GLB Lung Model Loader ---
function LungModel({ onLoaded }: { onLoaded?: () => void }) {
  const groupRef = useRef<THREE.Group>(null);
  const loadedRef = useRef(false);

  const gltf = useGLTF('/models/case240_manual_set1.glb');

  React.useEffect(() => {
    if (gltf.scene && !loadedRef.current) {
      loadedRef.current = true;
      gltf.scene.traverse((child) => {
        if ((child as THREE.Mesh).isMesh) {
          const mesh = child as THREE.Mesh;
          mesh.material = new THREE.MeshLambertMaterial({
            color: '#7dd3fc',
            emissive: '#0ea5e9',
            emissiveIntensity: 0.6,
            transparent: true,
            opacity: 0.55,
            side: THREE.DoubleSide,
            depthWrite: false,
          });
        }
      });
      onLoaded?.();
    }
  }, [gltf.scene, onLoaded]);

  useFrame((state) => {
    if (groupRef.current) {
      const t = state.clock.getElapsedTime();
      const s = 1 + Math.sin(t * 1.3) * 0.008;
      groupRef.current.scale.set(0.2 * s, 0.2 * s, 0.2 * s);
    }
  });

  return (
    <group ref={groupRef} position={[0, 1.0, -0.4]} scale={0.2}>
      <primitive object={gltf.scene.clone()} />
    </group>
  );
}

// Preload the model so it starts downloading immediately
useGLTF.preload('/models/case240_manual_set1.glb');

export default function Thorax3DViewer({ frontalHeatmap, lateralHeatmap, hotspots, selectedPathology }: Heatmap3DProps) {
  const [loaded, setLoaded] = useState(false);

  return (
    <div className="w-full h-[750px] bg-black/90 rounded-[4rem] overflow-hidden relative border border-sky-500/20 shadow-[0_0_50px_rgba(14,165,233,0.1)] group">

      <Canvas
        dpr={[1, 1.5]}
        camera={{ position: [0, 1.0, 0.4], fov: 50, near: 0.01, far: 10 }}
        gl={{ antialias: true }}
      >
        <color attach="background" args={['#0f172a']} />

        <hemisphereLight args={[0xa5a5a5, 0x898989, 3]} />
        <directionalLight position={[1, 1, 1]} intensity={3} />

        <Suspense fallback={null}>
          <LungModel onLoaded={() => setLoaded(true)} />
        </Suspense>

        <OrbitControls
          target={[0, 1.0, -0.4]}
          enablePan={true}
          minDistance={0.5}
          maxDistance={8}
        />
      </Canvas>

      {/* Loading indicator */}
      {!loaded && (
        <div className="absolute inset-0 flex flex-col items-center justify-center z-20">
          <div className="w-12 h-12 border-4 border-cyan-500/20 border-t-cyan-400 rounded-full animate-[spin_1.5s_linear_infinite] mb-4"></div>
          <span className="text-cyan-400 text-xs uppercase tracking-[0.3em] font-medium">Loading Model</span>
        </div>
      )}

      <div className="absolute bottom-10 left-10 right-10 z-10 pointer-events-none">
        <div className="bg-slate-900/80 backdrop-blur-xl px-8 py-3 rounded-full border border-slate-700 inline-block shadow-xl">
           <span className="text-[11px] uppercase text-slate-400 font-bold tracking-widest font-mono">
             3D Lung Model — WebXR Compatible
           </span>
        </div>
      </div>
    </div>
  );
}
