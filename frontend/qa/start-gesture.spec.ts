import { test, expect } from "@playwright/test";
import { StartGesture, triggerPose } from "../src/startGesture";

function hand(pose: "open" | "fist", overlayId = 1) {
  const landmarks: [number, number, number][] = Array.from(
    { length: 21 },
    () => [0.5, 0.8, 0],
  );
  for (const [finger, base] of [5, 9, 13, 17].entries()) {
    const x = 0.4 + finger * 0.06;
    for (let j = 0; j < 4; j++)
      landmarks[base + j] = [
        x,
        (pose === "open" ? [0.55, 0.42, 0.3, 0.18] : [0.55, 0.4, 0.48, 0.6])[j],
        0,
      ];
  }
  return { overlayId, landmarks };
}
test("remote trigger distinguishes a full open palm and fist from incomplete finger poses", () => {
  expect(triggerPose(hand("open").landmarks)).toBe("open");
  expect(triggerPose(hand("fist").landmarks)).toBe("fist");
  const pointing = hand("fist").landmarks;
  pointing.splice(5, 4, ...hand("open").landmarks.slice(5, 9));
  expect(triggerPose(pointing)).toBe("other");
  expect(triggerPose([])).toBe("other");
});
test("remote trigger needs held open then held fist on the same hand and only fires once", () => {
  const state = new StartGesture();
  expect(state.update([hand("fist")], 0, false)).toBe(false);
  state.update([hand("open")], 1000, false);
  state.update([hand("open")], 1200, false);
  expect(state.armed).toBe(false);
  state.update([hand("open")], 1400, false);
  expect(state.armed).toBe(true);
  expect(state.update([hand("fist")], 1500, false)).toBe(false);
  expect(state.update([hand("fist")], 1800, false)).toBe(true);
  expect(state.update([hand("fist")], 3000, false)).toBe(false);
  expect(state.armed).toBe(false);
});
test("remote trigger cancels on hand loss, another hand, timeout or capture being blocked", () => {
  for (const interruption of ["loss", "other", "timeout", "blocked"]) {
    const state = new StartGesture();
    state.update([hand("open")], 0, false);
    state.update([hand("open")], 200, false);
    state.update([hand("open")], 400, false);
    expect(state.armed).toBe(true);
    if (interruption === "loss") {
      state.update([], 500, false);
      state.update([], 1000, false);
    }
    if (interruption === "other") {
      const other = hand("fist", 2);
      other.landmarks = other.landmarks.map((p) => [p[0] + 0.4, p[1], p[2]]);
      state.update([other], 500, false);
      state.update([other], 1000, false);
    }
    if (interruption === "timeout") state.update([hand("fist")], 4100, false);
    if (interruption === "blocked") state.update([hand("fist")], 500, true);
    expect(state.armed).toBe(false);
    expect(state.update([hand("fist")], 5000, false)).toBe(false);
  }
});

test("remote trigger tolerates a brief dropout and a changed tracking id near the same wrist", () => {
  const state = new StartGesture();
  state.update([hand("open")], 0, false);
  state.update([hand("open")], 100, false);
  state.update([hand("open")], 220, false);
  expect(state.armed).toBe(true);
  state.update([], 300, false);
  expect(state.armed).toBe(true);
  expect(state.update([hand("fist", 9)], 400, false)).toBe(false);
  expect(state.update([hand("fist", 9)], 550, false)).toBe(true);
});
