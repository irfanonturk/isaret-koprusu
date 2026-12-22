import { test, expect } from "@playwright/test";
import { HandOverlay, MAX_OVERLAY_AGE_MS } from "../src/handOverlay";
import type { Tracking } from "../src/types";

function hand(side: string, x: number): Tracking["hands"][number] {
  return {
    side,
    landmarks: Array.from({ length: 21 }, (_, i) => [
      x + (i % 4) * 0.01,
      0.3 + Math.floor(i / 4) * 0.02,
      0,
    ]),
  };
}
test("overlay colors and positions stay with the physical hand when labels and order swap", () => {
  const filter = new HandOverlay();
  const data = {
    hands: [hand("Left", 0.2), hand("Right", 0.7)],
    elapsed_ms: 30,
  };
  const before = JSON.stringify(data);
  filter.update(data, 0);
  const initial = filter.sample(30);
  filter.update(
    { hands: [hand("Left", 0.7), hand("Right", 0.2)], elapsed_ms: 30 },
    40,
  );
  const result = filter.sample(70);
  for (const old of initial.hands) {
    const current = result.hands.find((h) => h.overlayId === old.overlayId)!;
    expect(current.colorIndex).toBe(old.colorIndex);
    expect(current.landmarks[0][0]).toBe(old.landmarks[0][0]);
  }
  expect(JSON.stringify(data)).toBe(before);
});
test("overlay separates duplicate side labels and never blends a distant replacement hand", () => {
  const filter = new HandOverlay();
  filter.update(
    { hands: [hand("Left", 0.1), hand("Left", 0.7)], elapsed_ms: 5 },
    0,
  );
  const first = filter.sample(5);
  expect(new Set(first.hands.map((h) => h.colorIndex)).size).toBe(2);
  filter.update({ hands: [hand("Left", 0.45)], elapsed_ms: 5 }, 10);
  const next = filter.sample(15);
  expect(next.hands[0].landmarks[0][0]).toBe(0.45);
  expect(first.hands.some((h) => h.overlayId === next.hands[0].overlayId)).toBe(
    false,
  );
});
test("overlay age starts at capture and old or missing detections disappear immediately", () => {
  const filter = new HandOverlay();
  filter.update({ hands: [hand("Left", 0.2)], elapsed_ms: 350 }, 0);
  expect(filter.sample(MAX_OVERLAY_AGE_MS + 1).hands).toEqual([]);
  filter.update({ hands: [hand("Left", 0.2)], elapsed_ms: 30 }, 400);
  expect(filter.sample(430).hands).toHaveLength(1);
  filter.update({ hands: [], elapsed_ms: 30 }, 440);
  expect(filter.sample(470).hands).toEqual([]);
});
test("intentional hand motion snaps to the new frame instead of trailing behind", () => {
  const filter = new HandOverlay();
  filter.update({ hands: [hand("Left", 0.2)], elapsed_ms: 25 }, 0);
  filter.sample(25);
  filter.update({ hands: [hand("Left", 0.28)], elapsed_ms: 25 }, 40);
  expect(filter.sample(65).hands[0].landmarks[0][0]).toBe(0.28);
  filter.update({ hands: [hand("Left", 0.281)], elapsed_ms: 25 }, 80);
  expect(filter.sample(105).hands[0].landmarks[0][0]).toBe(0.281);
});
