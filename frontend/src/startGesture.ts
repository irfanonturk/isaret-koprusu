type Point = [number, number, number];
type Hand = { overlayId: number; landmarks: Point[] };
export const REMOTE_MAX_FRAME_AGE_MS = 500;
const distance = (a: Point, b: Point) =>
  Math.hypot(...a.map((v, i) => v - b[i]));

export function triggerPose(points: Point[]): "open" | "fist" | "other" {
  if (points.length !== 21 || !points.flat().every(Number.isFinite))
    return "other";
  const palm = distance(points[0], points[9]);
  if (palm < 0.03) return "other";
  let open = 0,
    closed = 0;
  for (const base of [5, 9, 13, 17]) {
    const mcp = points[base],
      pip = points[base + 1],
      tip = points[base + 3];
    const a = pip.map((v, i) => v - mcp[i]),
      b = tip.map((v, i) => v - pip[i]);
    const cosine =
      a.reduce((sum, v, i) => sum + v * b[i], 0) /
      (Math.hypot(...a) * Math.hypot(...b) || 1);
    if (
      cosine > 0.65 &&
      distance(tip, points[0]) > distance(pip, points[0]) * 1.12
    )
      open++;
    if (
      distance(tip, points[0]) < distance(pip, points[0]) * 0.92 &&
      distance(tip, mcp) < palm * 0.7
    )
      closed++;
  }
  return open >= 3 && closed === 0
    ? "open"
    : closed >= 3 && open === 0
      ? "fist"
      : "other";
}

// Explicitly enabled camera control, not a TİD vocabulary prediction. Require
// a held open palm then a held fist from the same continuously tracked hand.
export class StartGesture {
  private handId: number | undefined;
  private openEvidence: number[] = [];
  private fistEvidence: number[] = [];
  private lastWrist: Point | undefined;
  private lastSeen = -Infinity;
  private armedAt: number | undefined;
  private blockedUntil = 0;
  get armed() {
    return this.armedAt !== undefined;
  }
  reset(now: number) {
    this.handId = undefined;
    this.openEvidence = [];
    this.fistEvidence = [];
    this.lastWrist = undefined;
    this.lastSeen = -Infinity;
    this.armedAt = undefined;
    this.blockedUntil = now + 800;
  }
  update(hands: Hand[], now: number, blocked: boolean): boolean {
    if (blocked) {
      this.reset(now);
      return false;
    }
    if (now < this.blockedUntil) return false;
    if (this.armedAt !== undefined && now - this.armedAt > 3500) {
      this.reset(now);
      return false;
    }
    let hand =
      this.handId === undefined
        ? hands.find((h) => triggerPose(h.landmarks) === "open")
        : hands.find((h) => h.overlayId === this.handId);
    if (
      !hand &&
      this.lastWrist &&
      now - this.lastSeen <= 400 &&
      hands.length === 1 &&
      distance(hands[0].landmarks[0], this.lastWrist) < 0.12
    )
      hand = hands[0];
    if (!hand) {
      if (this.handId !== undefined && now - this.lastSeen > 400)
        this.reset(now);
      return false;
    }
    this.handId = hand.overlayId;
    this.lastWrist = hand.landmarks[0];
    this.lastSeen = now;
    this.openEvidence = this.openEvidence.filter((time) => now - time <= 450);
    this.fistEvidence = this.fistEvidence.filter((time) => now - time <= 350);
    const pose = triggerPose(hand.landmarks);
    if (!this.armed) {
      if (pose === "open") this.openEvidence.push(now);
      if (pose === "fist") this.openEvidence = [];
      if (this.openEvidence.length >= 3 && now - this.openEvidence[0] >= 200)
        this.armedAt = now;
      return false;
    }
    if (pose === "fist") this.fistEvidence.push(now);
    if (pose === "open") this.fistEvidence = [];
    if (this.fistEvidence.length < 2 || now - this.fistEvidence[0] < 100)
      return false;
    this.reset(now);
    return true;
  }
}
