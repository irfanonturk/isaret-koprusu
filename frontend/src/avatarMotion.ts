import type { MotionClip } from "./types";

export type AvatarPoint = [number, number, number];
export type RecordedLimb = {
  elbow: AvatarPoint;
  wrist: AvatarPoint;
  hand: AvatarPoint[] | null;
};

const parents = [
  0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19,
];
const canonicalBones = [
  0, 0.04, 0.027, 0.025, 0.021, 0.11, 0.05, 0.034, 0.026, 0.115, 0.056, 0.039,
  0.028, 0.108, 0.052, 0.036, 0.026, 0.095, 0.042, 0.029, 0.023,
];
type LimbCalibration = { upper: number; lower: number; bones: number[] };
const calibrationCache = new WeakMap<MotionClip, LimbCalibration[]>();
const angleCache = new WeakMap<MotionClip, number>();
const clamp = (value: number, low: number, high: number) =>
  Math.max(low, Math.min(high, value));
const distance = (a: number[], b: number[]) =>
  Math.hypot(a[0] - b[0], a[1] - b[1]);
function projected(clip: MotionClip, point: number[]): AvatarPoint {
  return [
    point[0] * 0.56,
    1.43 - point[1] * (point[1] < 0 ? 0.5 / clip.nose_height : 0.56),
    0,
  ];
}
function quantile(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor((sorted.length - 1) * 0.95)];
}
function calibrate(clip: MotionClip): LimbCalibration[] {
  const saved = calibrationCache.get(clip);
  if (saved) return saved;
  const limbs = (
    [
      [1, 3, 25, -0.28],
      [0, 2, 4, 0.28],
    ] as const
  ).map(([elbow, wrist, start, side]) => {
    const frames = clip.points.map((frame) =>
      frame.map((point) => projected(clip, point)),
    );
    const palm = quantile(
      frames.map((frame) => distance(frame[start], frame[start + 9])),
    );
    const scale = clamp(palm / 0.115, 0.65, 1.25);
    return {
      upper: clamp(
        quantile(frames.map((frame) => distance([side, 1.43], frame[elbow]))),
        0.28,
        0.46,
      ),
      lower: clamp(
        quantile(frames.map((frame) => distance(frame[elbow], frame[wrist]))),
        0.28,
        0.46,
      ),
      bones: parents.map((parent, index) =>
        index
          ? clamp(
              Math.max(
                quantile(
                  frames.map((frame) =>
                    distance(frame[start + index], frame[start + parent]),
                  ),
                ),
                canonicalBones[index] * scale * 0.7,
              ),
              0.006,
              canonicalBones[index] * 1.5,
            )
          : 0,
      ),
    };
  });
  calibrationCache.set(clip, limbs);
  return limbs;
}

// Hold a visible source pose after playback, instead of the shared resting pose.
export function previewPhase(clip: MotionClip): number {
  const rest = [2, 3].map((index) =>
    clip.points[0][index].map(
      (v, axis) => (v + clip.points.at(-1)![index][axis]) / 2,
    ),
  );
  let best = 0.5,
    score = -Infinity;
  for (let i = 8; i < clip.points.length - 8; i++) {
    const phase = i / (clip.points.length - 1);
    const value =
      [2, 3].reduce(
        (sum, index, hand) => sum + distance(clip.points[i][index], rest[hand]),
        0,
      ) -
      0.15 * Math.abs(phase - 0.5);
    if (value > score) {
      best = phase;
      score = value;
    }
  }
  return best;
}

// Keep source directions/contact topology, but fit oversized projected hands to
// the character's established hand proportions instead of stretching the mesh.
export function fitHandToAvatar(points: AvatarPoint[]): AvatarPoint[] {
  const wrist = points[0];
  const reach = Math.max(
    ...points.map((p) =>
      Math.hypot(p[0] - wrist[0], p[1] - wrist[1], p[2] - wrist[2]),
    ),
  );
  const scale = reach > 0.245 ? 0.245 / reach : 1;
  return points.map(
    (p) =>
      p.map(
        (value, axis) => wrist[axis] + (value - wrist[axis]) * scale,
      ) as AvatarPoint,
  );
}

export function isLoweredOpenHand(points: AvatarPoint[]): boolean {
  return (
    points[0][1] < 1.05 &&
    points[9][1] < points[0][1] - 0.025 &&
    points[12][1] < points[9][1] - 0.045
  );
}

// XY remains source-derived. Depth is an anatomical display estimate based on
// foreshortening relative to the clip's projected bone lengths, not measured Z.
export function sampleMotion(
  clip: MotionClip,
  phase: number,
): [RecordedLimb, RecordedLimb] {
  const at = Math.max(0, Math.min(1, phase)) * (clip.points.length - 1);
  const a = clip.points[Math.floor(at)];
  const b = clip.points[Math.min(Math.floor(at) + 1, clip.points.length - 1)];
  const fraction = at - Math.floor(at);
  function point(index: number): AvatarPoint {
    const x = a[index][0] + (b[index][0] - a[index][0]) * fraction;
    const y = a[index][1] + (b[index][1] - a[index][1]) * fraction;
    return projected(clip, [x, y]);
  }
  return (
    [
      [1, 3, 25, 1], // Actor's right: body14/16 and hand54:75.
      [0, 2, 4, 0], // Actor's left: body13/15 and hand33:54.
    ] as const
  ).map(([elbow, wrist, start, hand], limb) => {
    const calibration = calibrate(clip)[limb];
    const shoulder = [limb === 0 ? -0.28 : 0.28, 1.43];
    const elbowPoint = point(elbow);
    const wristPoint = point(clip.has_hands[hand] ? start : wrist);
    const upperProjection = distance(shoulder, elbowPoint);
    const lowerProjection = distance(elbowPoint, wristPoint);
    elbowPoint[2] =
      0.035 +
      Math.min(
        0.22,
        Math.sqrt(Math.max(0, calibration.upper ** 2 - upperProjection ** 2)) *
          0.8,
      );
    wristPoint[2] = Math.min(
      0.64,
      elbowPoint[2] +
        0.035 +
        Math.sqrt(Math.max(0, calibration.lower ** 2 - lowerProjection ** 2)) *
          0.9,
    );
    const points = clip.has_hands[hand]
      ? Array.from({ length: 21 }, (_, i) => point(start + i))
      : null;
    if (points) {
      points[0][2] = wristPoint[2];
      for (let joint = 1; joint < points.length; joint++) {
        const parent = parents[joint];
        const projection = distance(points[joint], points[parent]);
        const lift = Math.sqrt(
          Math.max(0, calibration.bones[joint] ** 2 - projection ** 2),
        );
        points[joint][2] =
          points[parent][2] +
          Math.min(parent === 0 ? 0.035 : 0.045, lift * 0.75);
      }
    }
    return {
      elbow: elbowPoint,
      wrist: wristPoint,
      hand: points,
    };
  }) as [RecordedLimb, RecordedLimb];
}

// A stable angle is chosen for the whole clip; the camera never flips mid-sign.
export function recommendedAngle(clip: MotionClip): number {
  const saved = angleCache.get(clip);
  if (saved !== undefined) return saved;
  const samples = [0.25, previewPhase(clip), 0.75].flatMap((phase) =>
    sampleMotion(clip, phase),
  );
  let best = 0,
    score = -Infinity;
  for (const angle of [
    0,
    -0.12 * Math.PI,
    0.12 * Math.PI,
    -0.23 * Math.PI,
    0.23 * Math.PI,
  ]) {
    let visible = 0,
      count = 0;
    const projectedLength = (a: AvatarPoint, b: AvatarPoint) =>
      Math.hypot(
        Math.cos(angle) * (a[0] - b[0]) - Math.sin(angle) * (a[2] - b[2]),
        a[1] - b[1],
      );
    for (const limb of samples) {
      visible += 2 * projectedLength(limb.elbow, limb.wrist);
      count += 2;
      if (limb.hand)
        for (let i = 1; i < 21; i++) {
          visible += projectedLength(limb.hand[parents[i]], limb.hand[i]);
          count++;
        }
    }
    const value = visible / count - 0.003 * Math.abs(angle);
    if (value > score) {
      best = angle;
      score = value;
    }
  }
  angleCache.set(clip, best);
  return best;
}
