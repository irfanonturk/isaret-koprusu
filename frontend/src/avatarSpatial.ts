import { Quaternion, Vector3 } from "three";
import {
  recommendedAngle,
  previewPhase,
  sampleMotion,
  type RecordedLimb,
  type AvatarPoint,
} from "./avatarMotion";
import type { MotionClip } from "./types";

const stableBenHands = new WeakMap<
  MotionClip,
  { limb: number; relative: AvatarPoint[] }
>();

function stabilizeBen(clip: MotionClip, limbs: [RecordedLimb, RecordedLimb]) {
  let stable = stableBenHands.get(clip);
  if (!stable) {
    const reference = sampleMotion(clip, previewPhase(clip));
    const limb = reference[0].wrist[1] > reference[1].wrist[1] ? 0 : 1;
    const pose = reference[limb];
    if (!pose.hand) return limbs;
    stable = {
      limb,
      relative: pose.hand.map(
        (point) => point.map((v, axis) => v - pose.wrist[axis]) as AvatarPoint,
      ),
    };
    stableBenHands.set(clip, stable);
  }
  const result = [...limbs] as [RecordedLimb, RecordedLimb];
  const limb = limbs[stable.limb];
  result[stable.limb] = {
    ...limb,
    hand: stable.relative.map(
      (point) => point.map((v, axis) => v + limb.wrist[axis]) as AvatarPoint,
    ),
  };
  return result;
}

// Front surface of our procedural character. Source XY is retained; translate
// the whole hand in Z so a flat source track cannot disappear inside the mesh.
// This is collision clearance for display, never recovered anatomical depth.
function bodySurface(x: number, y: number): number {
  let front = 0;
  for (const [cx, cy, rx, ry, rz] of [
    [0, 1.13, 0.372, 0.496, 0.232],
    [-0.27, 1.4, 0.176, 0.144, 0.16],
    [0.27, 1.4, 0.176, 0.144, 0.16],
    [0, 1.63, 0.072, 0.099, 0.072],
    [0, 1.94, 0.202, 0.276, 0.204],
  ]) {
    const section = 1 - ((x - cx) / rx) ** 2 - ((y - cy) / ry) ** 2;
    if (section > 0) front = Math.max(front, rz * Math.sqrt(section));
  }
  return front;
}

function clearBody(
  limbs: [RecordedLimb, RecordedLimb],
): [RecordedLimb, RecordedLimb] {
  return limbs.map((limb) => {
    const elbow = [...limb.elbow] as [number, number, number];
    elbow[2] = Math.max(elbow[2], bodySurface(elbow[0], elbow[1]) + 0.04);
    const points = limb.hand ?? [limb.wrist];
    const lift = Math.max(
      0,
      ...points.map(
        (point) => bodySurface(point[0], point[1]) + 0.035 - point[2],
      ),
    );
    const move = (p: [number, number, number]): [number, number, number] => [
      p[0],
      p[1],
      p[2] + lift,
    ];
    return {
      elbow,
      wrist: move(limb.wrist),
      hand: limb.hand?.map(move) ?? null,
    };
  }) as [RecordedLimb, RecordedLimb];
}

// Display constraints, not recovered depth. Ben uses one source key-pose hand
// translated along its recorded wrist path; unstable estimated palm twists are
// not animated. Sen's pointing direction is authored from MEB printed528/PDF543.
export function applySpatialCues(
  clip: MotionClip,
  limbs: [RecordedLimb, RecordedLimb],
): [RecordedLimb, RecordedLimb] {
  limbs = clearBody(limbs);
  if (clip.id === "ben") return clearBody(stabilizeBen(clip, limbs));
  if (clip.id !== "sen") return limbs;
  const active = limbs[0].wrist[1] > limbs[1].wrist[1] ? 0 : 1;
  const limb = limbs[active];
  if (!limb.hand) return limbs;
  const amount = Math.max(0, Math.min(1, (limb.wrist[1] - 1.05) / 0.28));
  if (!amount) return limbs;
  const wrist = [...limb.wrist] as [number, number, number];
  let points = limb.hand.map((point) => [...point] as [number, number, number]);
  const direction = new Vector3(...points[8])
    .sub(new Vector3(...points[5]))
    .normalize();
  const target = new Vector3(0, 0, 1);
  const rotation = new Quaternion().slerp(
    new Quaternion().setFromUnitVectors(direction, target),
    amount,
  );
  const oldWrist = new Vector3(...wrist);
  const relative = points.map((point) =>
    new Vector3(...point).sub(oldWrist).applyQuaternion(rotation),
  );
  const desiredDepth = 0.55;
  wrist[2] += (desiredDepth - wrist[2]) * amount;
  points = relative.map(
    (point) =>
      point.add(new Vector3(...wrist)).toArray() as [number, number, number],
  );
  const result = [...limbs] as [RecordedLimb, RecordedLimb];
  result[active] = { ...limb, wrist, hand: points };
  return clearBody(result);
}

export function recommendedDisplayAngle(clip: MotionClip): number {
  return ["ben", "sen"].includes(clip.id)
    ? -Math.PI * 0.23
    : recommendedAngle(clip);
}
