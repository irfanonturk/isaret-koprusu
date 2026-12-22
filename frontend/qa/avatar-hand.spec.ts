import { expect, test } from "@playwright/test";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { recordedHandGeometry, palmCrossings } from "../src/avatarHand";
import {
  sampleMotion,
  fitHandToAvatar,
  previewPhase,
} from "../src/avatarMotion";
import { applySpatialCues } from "../src/avatarSpatial";
import type { MotionClip } from "../src/types";

test("all fifty hand meshes retain articulation and finite fitted volumes through every source phase", async () => {
  const library = JSON.parse(
    await readFile("../references/avatar_motions.json", "utf8"),
  ) as { clips: Record<string, MotionClip> };
  const before = JSON.stringify(library);
  let checked = 0;
  let finite = true,
    anchorError = 0,
    boneError = 0,
    boundaryError = 0;
  for (const clip of Object.values(library.clips)) {
    for (let step = 0; step < 64; step++) {
      for (const limb of applySpatialCues(
        clip,
        sampleMotion(clip, step / 63),
      )) {
        if (!limb.hand) continue;
        const geometry = recordedHandGeometry(limb.hand);
        const fitted = fitHandToAvatar(limb.hand);
        for (const i of [0, 1, 5, 9, 13, 17]) {
          const p = geometry.points[i];
          p.toArray().forEach((v, axis) => {
            anchorError = Math.max(anchorError, Math.abs(v - fitted[i][axis]));
          });
        }
        for (const joint of [
          2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20,
        ]) {
          const expected = Math.hypot(
            ...fitted[joint].map((v, axis) => v - fitted[joint - 1][axis]),
          );
          boneError = Math.max(
            boneError,
            Math.abs(
              geometry.points[joint].distanceTo(geometry.points[joint - 1]) -
                expected,
            ),
          );
        }
        if (clip.id === "ben")
          expect(palmCrossings(geometry.points, geometry.palmSurface)).toBe(0);
        finite =
          finite &&
          [
            ...geometry.palmSurface,
            ...geometry.orientation.toArray(),
            geometry.fingerRadius,
          ].every(Number.isFinite);
        // Front/back average at each knuckle must remain on the source knuckle,
        // so the palm cannot bulge into the spaces above the finger bases.
        for (const [outline, joint] of [
          [2, 5],
          [3, 9],
          [4, 13],
          [5, 17],
        ]) {
          for (let axis = 0; axis < 3; axis++) {
            const midpoint =
              (geometry.palmSurface[outline * 3 + axis] +
                geometry.palmSurface[(outline + 7) * 3 + axis]) /
              2;
            boundaryError = Math.max(
              boundaryError,
              Math.abs(midpoint - fitted[joint][axis]),
            );
          }
        }
        checked++;
      }
    }
  }
  expect(checked).toBeGreaterThan(6000);
  expect(finite).toBe(true);
  expect(anchorError).toBe(0);
  expect(boneError).toBeLessThan(1e-6);
  expect(boundaryError).toBeLessThan(1e-6);
  expect(JSON.stringify(library)).toBe(before);
  const ben = library.clips.ben;
  const reference = sampleMotion(ben, previewPhase(ben));
  const dominant = reference[0].wrist[1] > reference[1].wrist[1] ? 0 : 1;
  let previous:
    ReturnType<typeof recordedHandGeometry>["orientation"] | undefined;
  for (let step = 0; step < 64; step++) {
    const pose = applySpatialCues(ben, sampleMotion(ben, step / 63))[dominant];
    const orientation = recordedHandGeometry(pose.hand!).orientation;
    if (previous) expect(previous.angleTo(orientation)).toBeLessThan(0.001);
    previous = orientation;
  }
});

test("Ben hand remains readable in close front and side views at several motion phases", async ({
  page,
}, info) => {
  test.setTimeout(120000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  await expect(page.locator(".avatar-canvas")).toHaveAttribute(
    "data-source",
    "ben",
    { timeout: 15000 },
  );
  await page
    .getByRole("button", { name: "El yakın görünüm", exact: true })
    .click();
  const out = `../reports/verification/avatar-handfit-${info.project.name}`;
  await mkdir(out, { recursive: true });
  for (const phase of [25, 50, 75]) {
    await page
      .getByLabel("Avatar hareket adımı", { exact: true })
      .fill(String(phase));
    await expect(page.locator(".avatar-canvas")).toHaveAttribute(
      "data-phase",
      (phase / 100).toFixed(4),
    );
    for (const angle of ["Önden", "Yandan"]) {
      await page.getByRole("button", { name: angle, exact: true }).click();
      if (info.project.name === "chromium")
        await page.locator(".avatar-stage").screenshot({
          path: `${out}/ben-${phase}-${angle === "Önden" ? "front" : "side"}.png`,
        });
    }
  }
  expect(errors).toEqual([]);
  await writeFile(
    `${out}/audit.json`,
    JSON.stringify(
      {
        errors,
        source: "ben",
        phases: [0.25, 0.5, 0.75],
        camera_opened: false,
        linguistic_validation: false,
      },
      null,
      2,
    ),
  );
});
