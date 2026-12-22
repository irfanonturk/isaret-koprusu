import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { handPoints } from "./avatarPoses";
import { isLoweredOpenHand, previewPhase, sampleMotion } from "./avatarMotion";
import { applySpatialCues, recommendedDisplayAngle } from "./avatarSpatial";
import { recordedHandGeometry, recordedPalmIndices } from "./avatarHand";
import type { MotionClip } from "./types";

type Props = {
  playing: boolean;
  motion: string;
  playId: number;
  speed: number;
  onDone: () => void;
  view?: "upper" | "hands";
  showJoints?: boolean;
  angle?: "auto" | "front" | "side";
  clip?: MotionClip;
  seek?: number;
  onProgress?: (phase: number) => void;
};
type V = [number, number, number];

function displayMotion(clip: MotionClip, phase: number) {
  return applySpatialCues(clip, sampleMotion(clip, phase));
}

// Original procedural geometry and motion sketches. No third-party character/animation asset.
export function Avatar(props: Props) {
  const mount = useRef<HTMLDivElement>(null),
    current = useRef(props),
    [unavailable, setUnavailable] = useState(false);
  current.current = props;
  useEffect(() => {
    const container = mount.current;
    if (!container) return;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setUnavailable(true);
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 20);
    camera.position.set(0, 1.5, 3.8);
    camera.lookAt(0, 1.5, 0);
    const cameraTarget = new THREE.Vector3(0, 1.5, 0);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x69778b, 1.6));
    const light = new THREE.DirectionalLight(0xfff1e7, 2.8);
    light.position.set(-2, 4, 3);
    scene.add(light);
    const rim = new THREE.DirectionalLight(0xb4c9ff, 1.8);
    rim.position.set(2, 2, -2);
    scene.add(rim);
    const skin = new THREE.MeshStandardMaterial({
        color: 0xd8a88d,
        roughness: 0.58,
      }),
      shirt = new THREE.MeshStandardMaterial({
        color: 0x6f65bc,
        roughness: 0.8,
      }),
      dark = new THREE.MeshStandardMaterial({
        color: 0x302b40,
        roughness: 0.9,
      }),
      eyes = new THREE.MeshStandardMaterial({ color: 0x292637 }),
      white = new THREE.MeshStandardMaterial({ color: 0xf8efee });
    const jointMaterial = new THREE.MeshStandardMaterial({
      color: 0x206e82,
      roughness: 0.6,
    });
    const nailMaterial = new THREE.MeshStandardMaterial({
      color: 0xe9bfa9,
      roughness: 0.45,
    });
    function sphere(
      radius: number,
      material: THREE.Material,
      pos: V,
      scale: V = [1, 1, 1],
    ) {
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(radius, 24, 16),
        material,
      );
      mesh.position.set(...pos);
      mesh.scale.set(...scale);
      scene.add(mesh);
      return mesh;
    }
    function segment(
      radius: number,
      material: THREE.Material,
      tipRadius = radius,
    ) {
      const mesh = new THREE.Mesh(
        new THREE.CylinderGeometry(tipRadius, radius, 1, 12),
        material,
      );
      scene.add(mesh);
      return mesh;
    }
    function line(mesh: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3) {
      mesh.position.copy(a).add(b).multiplyScalar(0.5);
      const direction = b.clone().sub(a);
      mesh.scale.y = direction.length();
      mesh.quaternion.setFromUnitVectors(
        new THREE.Vector3(0, 1, 0),
        direction.normalize(),
      );
    }
    sphere(0.4, shirt, [0, 1.13, 0], [0.93, 1.24, 0.58]);
    sphere(0.16, shirt, [-0.27, 1.4, 0], [1.1, 0.9, 1]);
    sphere(0.16, shirt, [0.27, 1.4, 0], [1.1, 0.9, 1]);
    sphere(0.09, skin, [0, 1.63, 0], [0.8, 1.1, 0.8]);
    sphere(0.24, skin, [0, 1.94, 0], [0.84, 1.15, 0.85]);
    sphere(0.246, dark, [0, 2.04, -0.028], [0.86, 0.86, 0.83]);
    sphere(0.05, skin, [0, 1.93, 0.19], [0.5, 0.7, 0.6]);
    sphere(0.025, white, [-0.072, 1.986, 0.185], [1, 0.7, 0.45]);
    sphere(0.025, white, [0.072, 1.986, 0.185], [1, 0.7, 0.45]);
    sphere(0.013, eyes, [-0.072, 1.986, 0.199]);
    sphere(0.013, eyes, [0.072, 1.986, 0.199]);
    sphere(0.036, dark, [0, 1.83, 0.183], [1, 0.15, 0.3]);
    const ground = new THREE.Mesh(
      new THREE.CircleGeometry(0.68, 64),
      new THREE.MeshStandardMaterial({
        color: 0xbab2dc,
        transparent: true,
        opacity: 0.35,
      }),
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.set(0, 0.65, 0);
    scene.add(ground);
    function hand() {
      const surface = new THREE.BufferGeometry();
      surface.setAttribute(
        "position",
        new THREE.BufferAttribute(new Float32Array(16 * 3), 3),
      );
      surface.setIndex(recordedPalmIndices);
      const sourcePalm = new THREE.Mesh(surface, skin);
      sourcePalm.visible = false;
      scene.add(sourcePalm);
      return {
        sourcePalm,
        palm: sphere(0.08, skin, [0, 0, 0], [0.88, 1.06, 0.36]),
        joints: Array.from({ length: 21 }, () =>
          sphere(0.013, skin, [0, 0, 0]),
        ),
        bones: Array.from({ length: 20 }, () => segment(0.012, skin)),
        markers: Array.from({ length: 21 }, () =>
          sphere(0.006, jointMaterial, [0, 0, 0]),
        ),
        nails: Array.from({ length: 5 }, () =>
          sphere(0.012, nailMaterial, [0, 0, 0], [0.65, 0.55, 0.16]),
        ),
      };
    }
    const limbs = [
      {
        upper: segment(0.073, shirt),
        lower: segment(0.045, skin, 0.023),
        elbow: sphere(0.051, skin, [0, 0, 0]),
        hand: hand(),
      },
      {
        upper: segment(0.073, shirt),
        lower: segment(0.045, skin, 0.023),
        elbow: sphere(0.051, skin, [0, 0, 0]),
        hand: hand(),
      },
    ];
    function drawHand(
      h: ReturnType<typeof hand>,
      wrist: THREE.Vector3,
      side: number,
      bend: number,
      rotation: number,
      motion: string,
      phase: number,
    ) {
      h.sourcePalm.visible = false;
      h.palm.visible = true;
      h.palm.scale.set(0.88, 1.06, 0.36);
      h.joints.forEach((joint) => joint.scale.setScalar(1));
      h.bones.forEach((bone) => {
        bone.visible = true;
        bone.scale.x = 1;
        bone.scale.z = 1;
      });
      h.nails.forEach((nail) => nail.scale.set(0.65, 0.55, 0.16));
      let q = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(-0.2, side * 0.12, rotation),
      );
      if (motion === "self")
        q = new THREE.Quaternion()
          .setFromAxisAngle(new THREE.Vector3(0, 0, 1), (side * Math.PI) / 2)
          .multiply(
            new THREE.Quaternion().setFromAxisAngle(
              new THREE.Vector3(0, 1, 0),
              Math.PI,
            ),
          );
      if (motion === "you")
        q.setFromEuler(new THREE.Euler(Math.PI / 2 + 0.08, side * 0.15, 0));
      if (motion === "wave") q.setFromEuler(new THREE.Euler(-0.1, 0, -0.62));
      if (motion === "book")
        q.setFromEuler(
          new THREE.Euler(
            0.05,
            -side * 1.05,
            side * (0.08 + 0.12 * Math.sin(phase * Math.PI * 4)),
          ),
        );
      if (motion === "yes")
        q.setFromEuler(new THREE.Euler(-Math.PI / 2, 0, Math.PI));
      if (motion === "sorry")
        q.setFromEuler(
          new THREE.Euler(0, side < 0 ? Math.PI / 2 : -Math.PI / 2, 0),
        );
      if (motion === "help")
        q.setFromRotationMatrix(
          new THREE.Matrix4().makeBasis(
            new THREE.Vector3(0, 0, 1),
            new THREE.Vector3(1, 0, 0),
            new THREE.Vector3(0, 1, 0),
          ),
        );
      if (motion === "thanks")
        q.slerp(
          new THREE.Quaternion().setFromEuler(
            new THREE.Euler(-Math.PI / 2, 0, Math.PI),
          ),
          Math.max(0, Math.min(1, (phase - 0.3) / 0.45)),
        );
      if (!motion) q.setFromEuler(new THREE.Euler(0, side * 0.6, Math.PI));
      const local = handPoints(motion, side, bend, phase).map(
        (p) => new THREE.Vector3(...p),
      );
      const world = local.map((p) => p.applyQuaternion(q).add(wrist));
      h.palm.position
        .copy(wrist)
        .add(new THREE.Vector3(0, 0.052, 0.006).applyQuaternion(q));
      h.palm.quaternion.copy(q);
      world.forEach((p, i) => h.joints[i].position.copy(p));
      world.forEach((position, i) => {
        h.markers[i].position
          .copy(position)
          .add(new THREE.Vector3(0, 0, 0.014).applyQuaternion(q));
        h.markers[i].visible = !!current.current.showJoints;
      });
      for (let f = 0; f < 5; f++) {
        h.nails[f].position
          .copy(world[4 + f * 4])
          .add(new THREE.Vector3(0, 0, -0.012).applyQuaternion(q));
        h.nails[f].quaternion.copy(q);
      }
      let b = 0;
      for (let f = 0; f < 5; f++) {
        for (let j = 0; j < 4; j++) {
          const index = 1 + f * 4 + j;
          line(h.bones[b++], world[j === 0 ? 0 : index - 1], world[index]);
        }
      }
    }
    function drawRecordedHand(h: ReturnType<typeof hand>, values: V[]) {
      const geometry = recordedHandGeometry(values);
      const world = geometry.points;
      const radiusScale = geometry.fingerRadius / 0.012;
      h.palm.visible = false;
      h.sourcePalm.visible = true;
      const position = h.sourcePalm.geometry.getAttribute(
        "position",
      ) as THREE.BufferAttribute;
      position.array.set(geometry.palmSurface);
      position.needsUpdate = true;
      h.sourcePalm.geometry.computeVertexNormals();
      h.sourcePalm.geometry.computeBoundingSphere();
      h.palm.quaternion.copy(geometry.orientation);
      world.forEach((p, i) => {
        h.joints[i].position.copy(p);
        h.joints[i].scale.setScalar((geometry.fingerRadius * 1.07) / 0.013);
        h.markers[i].position.copy(p).add(new THREE.Vector3(0, 0, 0.014));
        h.markers[i].visible = !!current.current.showJoints;
      });
      for (let f = 0; f < 5; f++) {
        h.nails[f].scale.set(0.65 * radiusScale, 0.55 * radiusScale, 0.16);
        h.nails[f].position
          .copy(world[4 + f * 4])
          .addScaledVector(geometry.normal, geometry.fingerRadius);
        h.nails[f].quaternion.copy(h.palm.quaternion);
        for (let j = 0; j < 4; j++) {
          const index = 1 + f * 4 + j;
          // Metacarpals lie inside the palm, not five visible spokes from the wrist.
          h.bones[f * 4 + j].visible = j > 0;
          h.bones[f * 4 + j].scale.x = radiusScale;
          h.bones[f * 4 + j].scale.z = radiusScale;
          line(h.bones[f * 4 + j], world[j ? index - 1 : 0], world[index]);
        }
      }
    }
    let animation = 0,
      lastPlay = 0,
      start = 0,
      done = true;
    let heldPhase = 0;
    let lastMotion = "";
    let measuredClip: MotionClip | undefined;
    let motionEnvelope: THREE.Box3 | null = null;
    let lastReport = 0;
    let lastRender = 0;
    let cameraControl = "";
    function render(t: number) {
      animation = requestAnimationFrame(render);
      const p = current.current;
      const blend =
        1 - Math.exp(-Math.min(100, Math.max(1, t - lastRender)) / 110);
      lastRender = t;
      const control = `${p.motion}|${p.clip?.id || ""}|${p.view}|${p.angle}`;
      const cameraChanged = control !== cameraControl;
      cameraControl = control;
      if (lastMotion !== p.motion) {
        lastMotion = p.motion;
        heldPhase = p.motion.startsWith("tid_") ? 0.5 : 0;
      }
      const sourceReady =
        !p.motion.startsWith("tid_") || p.clip?.id === p.motion.slice(4);
      if (p.playId !== lastPlay && sourceReady) {
        lastPlay = p.playId;
        start = t;
        done = false;
      }
      const progress = lastPlay
        ? Math.min(1, ((t - start) * p.speed) / 3200)
        : 0;
      if (!p.playing) done = true;
      const active = p.playing && !done && progress < 1 && sourceReady;
      if (active) heldPhase = progress;
      if (!done && progress >= 1 && sourceReady) {
        heldPhase = p.clip ? previewPhase(p.clip) : 1;
        done = true;
        p.onDone();
      }
      if (!p.playing && p.seek !== undefined)
        heldPhase = Math.max(0, Math.min(1, p.seek));
      const phase = heldPhase;
      if (t - lastReport >= 100) {
        p.onProgress?.(phase);
        lastReport = t;
      }
      container!.dataset.phase = phase.toFixed(4);
      const recorded =
        p.clip && p.motion === `tid_${p.clip.id}`
          ? displayMotion(p.clip, phase)
          : null;
      if (p.clip !== measuredClip) {
        measuredClip = p.clip;
        motionEnvelope = null;
        if (p.clip) {
          const points = [
            new THREE.Vector3(-0.42, 0.65, 0),
            new THREE.Vector3(0.42, 2.25, 0.2),
          ];
          for (let step = 0; step < p.clip.points.length; step++) {
            for (const limb of displayMotion(
              p.clip,
              step / (p.clip.points.length - 1),
            )) {
              for (const point of [
                ...(limb.hand ?? []),
                limb.wrist,
                limb.elbow,
              ])
                points.push(new THREE.Vector3(...point));
            }
          }
          motionEnvelope = new THREE.Box3().setFromPoints(points);
        }
      }
      const pulse = Math.sin((phase * Math.PI) / 2);
      const wave = Math.sin(phase * Math.PI * 5);
      let left: V = [-0.33, 1.01, 0.18],
        right: V = [0.33, 1.01, 0.18],
        bend = 0.12,
        rotation = 0;
      const posing = Boolean(p.motion);
      if (posing) {
        switch (p.motion) {
          case "wave":
            right = [0.32, 1.83, 0.2];
            bend = 0;
            break;
          case "bye":
            right = [0.46, 1.72, 0.17];
            rotation = wave * 0.3;
            break;
          case "self":
            right = [0.05, 1.39, 0.27 + 0.025 * pulse];
            bend = 1;
            break;
          case "you":
            right = [0.12, 1.43, 0.34 + 0.16 * pulse];
            bend = 0.8;
            break;
          case "thanks":
            right = [0.02, 1.49 - 0.12 * pulse, 0.24 + 0.32 * pulse];
            break;
          case "help":
            left = [-0.025, 1.62, 0.28];
            right = [0.06, 1.11 + 0.02 * pulse, 0.3];
            bend = 0;
            break;
          case "yes":
            right = [0.32, 1.3 - 0.1 * pulse, 0.3];
            left = [-0.32, 1.3 - 0.1 * pulse, 0.3];
            bend = 0;
            break;
          case "no":
            right = [-0.2 + 0.4 * phase, 1.48, 0.32];
            bend = 0;
            break;
          case "good":
            right = [0.2, 1.39 + 0.055 * wave, 0.32];
            bend = 0;
            break;
          case "sorry":
            right = [0.018, 1.37, 0.35];
            left = [-0.018, 1.37, 0.35];
            bend = 0;
            break;
        }
      }
      const envelope = active
        ? Math.max(0, Math.min(1, progress / 0.14))
        : posing
          ? 1
          : 0;
      const ease = envelope * envelope * (3 - 2 * envelope);
      left = left.map(
        (v, i) => [-0.33, 1.01, 0.18][i] * (1 - ease) + v * ease,
      ) as V;
      right = right.map(
        (v, i) => [0.33, 1.01, 0.18][i] * (1 - ease) + v * ease,
      ) as V;
      const displayed = [right, left].map(
        (position) => [-position[0], position[1], position[2]] as V,
      );
      displayed.forEach((position, i) => {
        const side = i === 0 ? -1 : 1;
        const shoulder = new THREE.Vector3(side * 0.28, 1.43, 0);
        const wrist = new THREE.Vector3(
          ...(recorded ? recorded[i].wrist : position),
        );
        const elbow = new THREE.Vector3(
          side * (0.43 - Math.max(0, wrist.y - 1.2) * 0.13),
          (1.43 + wrist.y) / 2 - 0.13,
          0.12,
        );
        if (recorded) elbow.set(...recorded[i].elbow);
        if (p.motion === "help" && i === 1) elbow.set(0.25, 1.11, 0.22);
        const limb = limbs[i];
        line(limb.upper, shoulder, elbow);
        line(limb.lower, elbow, wrist);
        limb.elbow.position.copy(elbow);
        // Source motions keep their measured finger trajectories. Do not mix
        // MEB poses into AUTSL records; the separate source viewer shows XY.
        if (recorded?.[i].hand && isLoweredOpenHand(recorded[i].hand!)) {
          drawHand(limb.hand, wrist, side, 0.22, 0, "", phase);
        } else if (recorded?.[i].hand) {
          drawRecordedHand(limb.hand, recorded[i].hand!);
        } else
          drawHand(
            limb.hand,
            wrist,
            side,
            i === 0 ? bend : 0.12,
            i === 0 ? rotation : 0,
            recorded
              ? ""
              : posing && i === 0
                ? p.motion
                : p.motion === "help"
                  ? "help_support"
                  : ["yes", "sorry"].includes(p.motion)
                    ? p.motion
                    : "",
            phase,
          );
      });
      const close = p.view === "hands";
      const raised = recorded?.filter((limb) => limb.wrist[1] > 1.05);
      const visiblePoints = (raised?.length ? raised : recorded)?.flatMap(
        (limb) => limb.hand ?? [limb.wrist],
      );
      const bounds = visiblePoints
        ? new THREE.Box3().setFromPoints(
            visiblePoints.map((point) => new THREE.Vector3(...point)),
          )
        : null;
      const target = close
        ? bounds
          ? bounds.getCenter(new THREE.Vector3())
          : new THREE.Vector3(
              recorded
                ? (recorded[0].wrist[0] + recorded[1].wrist[0]) / 2
                : p.motion === "help"
                  ? -(left[0] + right[0]) / 2
                  : -right[0],
              recorded
                ? (recorded[0].wrist[1] + recorded[1].wrist[1]) / 2 + 0.08
                : p.motion === "help"
                  ? (left[1] + right[1]) / 2 + 0.09
                  : right[1] + 0.09,
              Math.max(left[2], right[2]),
            )
        : recorded && motionEnvelope
          ? new THREE.Vector3(
              0,
              motionEnvelope.getCenter(new THREE.Vector3()).y,
              0.1,
            )
          : new THREE.Vector3(0, 1.5, 0);
      if (cameraChanged) cameraTarget.copy(target);
      else cameraTarget.lerp(target, blend);
      const cameraPosition = cameraTarget
        .clone()
        .add(new THREE.Vector3(0, close ? 0.02 : 0, 0));
      const angle =
        p.angle === "front"
          ? 0
          : p.angle === "side"
            ? -Math.PI * 0.39
            : p.clip
              ? recommendedDisplayAngle(p.clip)
              : p.motion === "you"
                ? -Math.PI * 0.24
                : p.motion === "good"
                  ? -Math.PI * 0.11
                  : 0;
      container!.dataset.cameraAngle = angle.toFixed(4);
      const size = bounds?.getSize(new THREE.Vector3());
      const envelopeSize = recorded
        ? motionEnvelope?.getSize(new THREE.Vector3())
        : null;
      const envelopeWidth = motionEnvelope
        ? 2 *
          Math.max(
            Math.abs(motionEnvelope.min.x),
            Math.abs(motionEnvelope.max.x),
          )
        : 0;
      const distance = close
        ? Math.max(
            1.55,
            size
              ? (Math.max(size.y, size.x / camera.aspect) * 1.2) /
                  (2 * Math.tan((35 * Math.PI) / 360))
              : 0,
          )
        : Math.max(
            3.8,
            envelopeSize
              ? (Math.max(envelopeSize.y, envelopeWidth / camera.aspect) *
                  1.15) /
                  (2 * Math.tan((35 * Math.PI) / 360))
              : 0,
          );
      cameraPosition.x += Math.sin(angle) * distance;
      cameraPosition.z += Math.cos(angle) * distance;
      if (cameraChanged) camera.position.copy(cameraPosition);
      else camera.position.lerp(cameraPosition, blend);
      camera.lookAt(cameraTarget);
      renderer.render(scene, camera);
    }
    const resize = () => {
      const w = container.clientWidth,
        h = container.clientHeight;
      renderer.setSize(w, h, false);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    resize();
    animation = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(animation);
      observer.disconnect();
      scene.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          o.geometry.dispose();
          const materials = Array.isArray(o.material)
            ? o.material
            : [o.material];
          materials.forEach((m) => m.dispose());
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, []);
  return (
    <div
      ref={mount}
      className="avatar-canvas"
      data-motion={props.motion}
      data-source={props.clip?.id ?? ""}
      data-depth={props.clip ? "estimated" : "authored"}
      role="img"
      aria-label="Hareket taslaklarını gösteren özgün üç boyutlu karakter"
    >
      {unavailable && (
        <div className="avatar-fallback">
          Bu tarayıcı 3B görünümü açamadı. Donanım hızlandırmayı destekleyen bir
          tarayıcı deneyin.
        </div>
      )}
    </div>
  );
}
