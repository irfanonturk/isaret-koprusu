import type { Tracking } from "./types";

type Hand = Tracking["hands"][number];
type OverlayHand = Hand & { overlayId: number; colorIndex: number };
export type OverlayTracking = Omit<Tracking, "hands"> & {
  hands: OverlayHand[];
};
export const MAX_OVERLAY_AGE_MS = 220;

const distance = (a: Hand, b: Hand) =>
  a.landmarks.reduce(
    (sum, point, i) =>
      sum +
      Math.hypot(point[0] - b.landmarks[i][0], point[1] - b.landmarks[i][1]),
    0,
  ) / 21;

// Display state only. Raw packets, anatomical labels and recognition inputs
// are never rewritten. Spatial association prevents label flips from blending
// one physical hand into the other.
export class HandOverlay {
  private targets: OverlayHand[] = [];
  private painted: OverlayHand[] = [];
  private capturedAt = -Infinity;
  private nextId = 0;
  private elapsed = 0;

  clear() {
    this.targets = [];
    this.painted = [];
    this.capturedAt = -Infinity;
  }

  update(data: Tracking, capturedAt: number) {
    const hands = data.hands
      .filter(
        (hand) =>
          hand.landmarks.length === 21 &&
          hand.landmarks.flat().every(Number.isFinite),
      )
      .slice(0, 2);
    const pairs = hands.flatMap((hand, incoming) =>
      this.targets.map((old, previous) => ({
        incoming,
        previous,
        cost: distance(hand, old),
      })),
    );
    pairs.sort((a, b) => a.cost - b.cost);
    const matches = new Map<number, OverlayHand>();
    const used = new Set<number>();
    for (const pair of pairs) {
      if (
        pair.cost > 0.18 ||
        matches.has(pair.incoming) ||
        used.has(pair.previous)
      )
        continue;
      matches.set(pair.incoming, this.targets[pair.previous]);
      used.add(pair.previous);
    }
    const colors = new Set(
      [...matches.values()].map((hand) => hand.colorIndex),
    );
    this.targets = hands.map((hand, i) => {
      const matched = matches.get(i);
      let color = matched?.colorIndex ?? (hand.side === "Left" ? 0 : 1);
      if (!matched && colors.has(color)) color = color === 0 ? 1 : 0;
      colors.add(color);
      return {
        ...hand,
        overlayId: matched?.overlayId ?? this.nextId++,
        colorIndex: color,
      };
    });
    this.capturedAt = capturedAt;
    this.elapsed = data.elapsed_ms;
    if (!hands.length) this.painted = [];
    return this.targets;
  }

  sample(now: number): OverlayTracking {
    if (now - this.capturedAt > MAX_OVERLAY_AGE_MS) {
      this.clear();
      return { hands: [], elapsed_ms: this.elapsed };
    }
    // Every skeleton belongs to exactly one processed image. Blending point
    // positions from different images can combine opposite hands when crossing.
    this.painted = this.targets;
    return { hands: this.painted, elapsed_ms: this.elapsed };
  }
}
