import { Matrix4, Quaternion, Ray, Vector3 } from "three";
import { fitHandToAvatar, type AvatarPoint } from "./avatarMotion";

export const recordedPalmIndices = Array.from({ length: 7 }, (_, i) => {
  const next = (i + 1) % 7;
  return [
    14,
    i,
    next,
    15,
    next + 7,
    i + 7,
    i,
    i + 7,
    next + 7,
    i,
    next + 7,
    next,
  ];
}).flat();

export function palmCrossings(
  points: Vector3[],
  surface: Float32Array,
  finger?: number,
): number {
  const vertices = Array.from({ length: 16 }, (_, i) =>
    new Vector3().fromArray(surface, i * 3),
  );
  let count = 0;
  for (const f of finger === undefined ? [0, 1, 2, 3, 4] : [finger])
    for (const joint of [3 + f * 4, 4 + f * 4]) {
      const start = points[joint - 1],
        end = points[joint];
      const length = start.distanceTo(end);
      if (length < 0.002) continue;
      const ray = new Ray(start, end.clone().sub(start).normalize());
      for (let i = 0; i < recordedPalmIndices.length; i += 3) {
        const hit = ray.intersectTriangle(
          vertices[recordedPalmIndices[i]],
          vertices[recordedPalmIndices[i + 1]],
          vertices[recordedPalmIndices[i + 2]],
          false,
          new Vector3(),
        );
        if (
          hit &&
          hit.distanceTo(start) > 0.001 &&
          hit.distanceTo(start) < length - 0.001
        ) {
          count++;
          break;
        }
      }
    }
  return count;
}

// Fit mesh volume to the tracked palm. A fixed minimum palm used to swallow
// curled fingers, particularly when the hand was viewed toward the chest.
// Bounded display-only knuckle rotations resolve palm penetration. Finger bone
// lengths and internal bends remain fixed; source assets are never changed.
export function recordedHandGeometry(values: AvatarPoint[]) {
  const points = fitHandToAvatar(values).map((p) => new Vector3(...p));
  const wrist = points[0];
  const knuckles = [5, 9, 13, 17];
  const middle = knuckles
    .reduce((sum, index) => sum.add(points[index]), new Vector3())
    .multiplyScalar(0.25);
  const length = wrist.distanceTo(middle);
  const width = points[5].distanceTo(points[17]);
  const lengths = [2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]
    .map((index) => points[index].distanceTo(points[index - 1]))
    .filter((value) => value > 0.001)
    .sort((a, b) => a - b);
  const median = lengths[Math.floor(lengths.length / 2)] ?? 0.025;
  const fingerRadius = Math.max(
    0.0035,
    Math.min(0.011, width * 0.09, median * 0.28),
  );
  const y = middle.clone().sub(wrist).normalize();
  const x = points[5].clone().sub(points[17]);
  const normal = x.clone().cross(y).normalize();
  const orientation = new Quaternion();
  if (normal.lengthSq() > 1e-8 && length > 1e-6) {
    x.crossVectors(y, normal).normalize();
    orientation.setFromRotationMatrix(new Matrix4().makeBasis(x, y, normal));
  }
  // A tapered surface through the actual wrist/knuckle outline, rather than
  // an oval volume extending into the spaces between bent fingers.
  const across = x.clone().normalize();
  const outline = [
    wrist.clone().addScaledVector(across, width * 0.23),
    points[1].clone(),
    ...knuckles.map((index) => points[index].clone()),
    wrist.clone().addScaledVector(across, -width * 0.23),
  ];
  const center = outline
    .reduce((sum, p) => sum.add(p), new Vector3())
    .multiplyScalar(1 / outline.length);
  const thickness = Math.max(0.004, Math.min(0.012, fingerRadius * 1.1));
  const front = outline.map((p) =>
    p.clone().addScaledVector(normal, thickness),
  );
  const back = outline.map((p) =>
    p.clone().addScaledVector(normal, -thickness),
  );
  const frontCenter = center.clone().addScaledVector(normal, thickness);
  const backCenter = center.clone().addScaledVector(normal, -thickness);
  const palmSurface = new Float32Array(
    [...front, ...back, frontCenter, backCenter].flatMap((p) => p.toArray()),
  );
  let correctedFingers = 0;
  for (let f = 0; f < 5; f++) {
    const crossings = palmCrossings(points, palmSurface, f);
    if (!crossings) continue;
    const anchor = 1 + f * 4;
    const pivot = points[anchor];
    const axis = normal
      .clone()
      .cross(points[anchor + 1].clone().sub(pivot))
      .normalize();
    if (axis.lengthSq() < 1e-8) continue;
    let best = points,
      bestCrossings = crossings;
    search: for (let angle = 0.08; angle <= 0.96; angle += 0.08) {
      for (const sign of [1, -1]) {
        const rotation = new Quaternion().setFromAxisAngle(axis, angle * sign);
        const candidate = points.map((p) => p.clone());
        for (let i = anchor + 1; i <= 4 + f * 4; i++)
          candidate[i].sub(pivot).applyQuaternion(rotation).add(pivot);
        const value = palmCrossings(candidate, palmSurface, f);
        if (value < bestCrossings) {
          best = candidate;
          bestCrossings = value;
        }
        if (!value) break search;
      }
    }
    if (best !== points) {
      for (let i = anchor + 1; i <= 4 + f * 4; i++) points[i].copy(best[i]);
      correctedFingers++;
    }
  }
  return {
    points,
    orientation,
    normal,
    fingerRadius,
    palmSurface,
    correctedFingers,
  };
}
