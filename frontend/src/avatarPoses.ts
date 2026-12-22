import type { RecordedLimb } from "./avatarMotion";

export type HandPoint = [number, number, number];

// MEB 2015 reference: BEN p.84 (open palm to chest), SEN p.528
// (index toward the addressee), İYİ p.296 (joined fingertips, wrist motion).
// These geometric controls are not a linguistic validation of the whole avatar.
export function handPoints(
  motion: string,
  side: number,
  bend: number,
  phase = 0,
): HandPoint[] {
  const points: HandPoint[] = [[0, 0, 0]];
  let curls = [bend * 0.7, bend, bend, bend, bend];
  if (
    ["self", "yes", "sorry", "help", "wave", "bye", "thanks"].includes(motion)
  )
    curls = [0, 0, 0, 0, 0];
  if (motion === "you" || motion === "no") curls = [0.8, 0.02, 1.45, 1.5, 1.5];
  // MEB KITAP, printed349/PDF364: bent index fingers, remaining fingers closed.
  if (motion === "book") curls = [0.8, 0.85, 1.45, 1.5, 1.5];
  for (let finger = 0; finger < 5; finger++) {
    let y = finger === 0 ? 0.025 : [0.087, 0.098, 0.092, 0.076][finger - 1];
    let z = 0.012;
    for (let joint = 0; joint < 4; joint++) {
      let x =
        finger === 0
          ? side * (-0.04 - (joint + 1) * 0.014 * Math.cos(curls[0]))
          : side * [-0.048, -0.016, 0.018, 0.05][finger - 1];
      const lengths =
        finger === 0
          ? [0.018, 0.024, 0.02, 0.015]
          : [
              [0, 0.044, 0.03, 0.023],
              [0, 0.05, 0.035, 0.025],
              [0, 0.046, 0.032, 0.023],
              [0, 0.036, 0.025, 0.02],
            ][finger - 1];
      const angle = curls[finger] * Math.max(0, joint) * 0.66;
      y += lengths[joint] * Math.cos(angle);
      z += lengths[joint] * Math.sin(angle);
      if (["wave", "sorry", "yes"].includes(motion)) x *= 0.75;
      if (motion === "thanks" && finger < 2) {
        const open: HandPoint = [x, y, z];
        [x, y, z] =
          finger === 0
            ? [
                [side * -0.04, 0.03, 0.01],
                [side * -0.06, 0.07, 0.035],
                [side * -0.035, 0.125, 0.035],
                [0, 0.16, 0.015],
              ][joint]
            : [
                [side * -0.048, 0.087, 0.012],
                [side * -0.045, 0.12, 0.035],
                [side * -0.03, 0.15, 0.03],
                [0, 0.16, 0.015],
              ][joint];
        const opening = Math.max(0, Math.min(1, (phase - 0.3) / 0.45));
        x += (open[0] - x) * opening;
        y += (open[1] - y) * opening;
        z += (open[2] - z) * opening;
      }
      if (motion === "good") {
        if (finger === 0) {
          [x, y, z] = [
            [side * -0.035, 0.03, 0.01],
            [side * -0.055, 0.075, 0.035],
            [side * -0.025, 0.13, 0.035],
            [0, 0.174, 0.012],
          ][joint];
        } else {
          const baseX = side * [-0.048, -0.016, 0.018, 0.05][finger - 1];
          x = baseX * [1, 0.8, 0.35, 0.08][joint];
          y = [0.087, 0.13, 0.162, 0.175][joint];
          z = [0.012, 0.052, 0.04, 0.012][joint];
        }
      }
      if (
        (["you", "no", "book"].includes(motion) && finger > 1) ||
        (motion === "help_support" && finger > 0)
      ) {
        x = side * [-0.048, -0.016, 0.018, 0.05][finger - 1];
        y = [0.08, 0.105, 0.095, 0.068][joint];
        z = [0.01, 0.03, 0.046, 0.03][joint];
      }
      if (
        ["you", "no", "book", "help_support"].includes(motion) &&
        finger === 0
      ) {
        [x, y, z] = [
          [side * -0.04, 0.025, 0.01],
          [side * -0.068, 0.055, 0.02],
          [side * -0.045, 0.075, 0.035],
          [side * -0.012, 0.08, 0.035],
        ][joint];
      }
      points.push([x * 1.13, y * 1.13, z * 1.13]);
    }
  }
  return points;
}

// Source-authored display controls; not recovered AUTSL depth or expert validation.
export function bookArmPose(phase: number): [RecordedLimb, RecordedLimb] {
  const movement = 0.025 * Math.sin(phase * Math.PI * 4);
  return [
    {
      wrist: [-0.19, 1.42 + movement, 0.32] as HandPoint,
      elbow: [-0.35, 1.15, 0.12] as HandPoint,
      hand: null,
    },
    {
      wrist: [0.19, 1.42 - movement, 0.32] as HandPoint,
      elbow: [0.35, 1.15, 0.12] as HandPoint,
      hand: null,
    },
  ];
}
