import { useEffect, useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { PointCloud } from "@ahoge/density";

interface Props {
  cloud: PointCloud;
  /** Centre and size of the sampled box, in world units. */
  center: [number, number, number];
  extent: number;
  pointSize: number;
}

/** Glowing points on black, coloured from faint blue to bright warm white by density. */
export function PointCloudView({ cloud, center, extent, pointSize }: Props) {
  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(cloud.positions, 3));
    const colors = new Float32Array(cloud.count * 3);
    let max = 1e-6;
    for (const v of cloud.values) max = Math.max(max, v);
    const cold = new THREE.Color("#4a6cff");
    const hot = new THREE.Color("#ffe2b8");
    const c = new THREE.Color();
    for (let i = 0; i < cloud.count; i++) {
      const t = Math.sqrt(cloud.values[i]! / max);
      c.copy(cold).lerp(hot, t).multiplyScalar(0.35 + 0.65 * t);
      colors.set([c.r, c.g, c.b], i * 3);
    }
    g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return g;
  }, [cloud]);

  useEffect(() => () => geometry.dispose(), [geometry]);

  return (
    <Canvas camera={{ position: [center[0] + extent * 0.9, center[1] + extent * 0.5, center[2] + extent * 1.1], fov: 50, near: 0.1, far: extent * 20 }}>
      <color attach="background" args={["#05060a"]} />
      <points geometry={geometry}>
        <pointsMaterial
          size={pointSize}
          sizeAttenuation
          vertexColors
          transparent
          opacity={0.85}
          depthWrite={false}
          blending={THREE.AdditiveBlending}
        />
      </points>
      <OrbitControls target={center} enableDamping />
    </Canvas>
  );
}
