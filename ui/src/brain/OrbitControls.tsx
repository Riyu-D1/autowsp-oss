/** Minimal react-three-fiber wrapper around three-stdlib's OrbitControls. */

import { useEffect, useMemo } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { OrbitControls as OrbitControlsImpl } from "three-stdlib";

export interface OrbitControlsProps {
  autoRotate?: boolean;
  autoRotateSpeed?: number;
  enableDamping?: boolean;
  dampingFactor?: number;
  minDistance?: number;
  maxDistance?: number;
  maxPolarAngle?: number;
}

export function OrbitControls({
  autoRotate = false,
  autoRotateSpeed = 0.5,
  enableDamping = true,
  dampingFactor = 0.06,
  minDistance = 3,
  maxDistance = 18,
  maxPolarAngle = Math.PI,
}: OrbitControlsProps) {
  const camera = useThree((s) => s.camera);
  const gl = useThree((s) => s.gl);
  const controls = useMemo(
    () => new OrbitControlsImpl(camera, gl.domElement),
    [camera, gl],
  );

  useEffect(() => {
    controls.autoRotate = autoRotate;
    controls.autoRotateSpeed = autoRotateSpeed;
    controls.enableDamping = enableDamping;
    controls.dampingFactor = dampingFactor;
    controls.minDistance = minDistance;
    controls.maxDistance = maxDistance;
    controls.maxPolarAngle = maxPolarAngle;
    controls.update();
  }, [
    controls,
    autoRotate,
    autoRotateSpeed,
    enableDamping,
    dampingFactor,
    minDistance,
    maxDistance,
    maxPolarAngle,
  ]);

  useEffect(() => () => controls.dispose(), [controls]);
  useFrame(() => controls.update());
  return null;
}
