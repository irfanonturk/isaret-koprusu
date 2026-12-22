import { expect, test } from "@playwright/test";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import {
  sampleMotion,
  previewPhase,
  fitHandToAvatar,
} from "../src/avatarMotion";
import {
  applySpatialCues,
  recommendedDisplayAngle as recommendedAngle,
} from "../src/avatarSpatial";
import type { MotionClip } from "../src/types";

test("all fifty depth estimates retain source XY, finite proportions and a visible inspection pose", async () => {
  const library = JSON.parse(
    await readFile("../references/avatar_motions.json", "utf8"),
  ) as { clips: Record<string, MotionClip> };
  const before = JSON.stringify(library);
  expect(Object.keys(library.clips)).toHaveLength(50);
  for (const clip of Object.values(library.clips)) {
    const preview = previewPhase(clip);
    expect(preview).toBeGreaterThan(0.1);
    expect(preview).toBeLessThan(0.9);
    expect(Math.abs(recommendedAngle(clip))).toBeLessThanOrEqual(
      Math.PI * 0.23,
    );
    const rest = [2, 3].map((joint) =>
      clip.points[0][joint].map(
        (v, axis) => (v + clip.points.at(-1)![joint][axis]) / 2,
      ),
    );
    const source = clip.points[Math.round(preview * (clip.points.length - 1))];
    expect(
      [2, 3].reduce(
        (sum, joint, hand) =>
          sum +
          Math.hypot(
            source[joint][0] - rest[hand][0],
            source[joint][1] - rest[hand][1],
          ),
        0,
      ),
    ).toBeGreaterThan(0.05);
    let depthRange = 0,
      finite = true,
      validDepth = true,
      bodyIntersections = 0,
      xyError = 0,
      fittedReach = 0;
    for (let step = 0; step < 64; step++) {
      const limbs = sampleMotion(clip, step / 63);
      for (const limb of applySpatialCues(clip, limbs)) {
        for (const point of limb.hand ? fitHandToAvatar(limb.hand) : []) {
          const torso =
            (point[0] / 0.372) ** 2 +
            ((point[1] - 1.13) / 0.496) ** 2 +
            (point[2] / 0.232) ** 2;
          const head =
            (point[0] / 0.202) ** 2 +
            ((point[1] - 1.94) / 0.276) ** 2 +
            (point[2] / 0.204) ** 2;
          if (torso < 1 || head < 1) bodyIntersections++;
        }
      }
      for (const [limb, start] of [
        [limbs[0], 25],
        [limbs[1], 4],
      ] as const) {
        const points = [...(limb.hand || []), limb.wrist, limb.elbow];
        finite = finite && points.flat().every(Number.isFinite);
        validDepth =
          validDepth && points.every((point) => point[2] >= 0 && point[2] < 1);
        if (limb.hand) {
          limb.hand.forEach((point, index) => {
            const raw = clip.points[step][start + index];
            xyError = Math.max(
              xyError,
              Math.abs(point[0] - raw[0] * 0.56),
              Math.abs(
                point[1] -
                  (1.43 -
                    raw[1] * (raw[1] < 0 ? 0.5 / clip.nose_height : 0.56)),
              ),
            );
          });
          const fitted = fitHandToAvatar(limb.hand);
          fittedReach = Math.max(
            fittedReach,
            ...fitted.map((point) =>
              Math.hypot(...point.map((v, axis) => v - fitted[0][axis])),
            ),
          );
        }
        depthRange = Math.max(
          depthRange,
          ...points.map((point) => point[2] - limb.elbow[2]),
        );
      }
    }
    expect(finite).toBe(true);
    expect(bodyIntersections, `${clip.id}: fitted hand inside torso/head`).toBe(
      0,
    );
    expect(validDepth).toBe(true);
    expect(xyError).toBeLessThan(1e-5);
    expect(fittedReach).toBeLessThanOrEqual(0.245001);
    expect(depthRange).toBeGreaterThan(0.04);
    const displayed = applySpatialCues(clip, sampleMotion(clip, preview));
    expect(
      displayed
        .flatMap((limb) => [...limb.wrist, ...(limb.hand || []).flat()])
        .every(Number.isFinite),
    ).toBe(true);
    const active =
      displayed[0].wrist[1] > displayed[1].wrist[1]
        ? displayed[0]
        : displayed[1];
    if (clip.id === "sen" && active.hand) {
      const vector = active.hand[8].map(
        (value, axis) => value - active.hand![5][axis],
      );
      expect(vector[2] / Math.hypot(...vector)).toBeGreaterThan(0.9);
    }
  }
  expect(JSON.stringify(library)).toBe(before);
});

test("fifty avatars retain a visible pose in front, auto and side views", async ({
  page,
}, info) => {
  test.setTimeout(600000);
  await page.goto("/");
  const boot = await (await page.request.get("/api/bootstrap")).json();
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  const errors: string[] = [],
    rows = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const output = `../reports/verification/avatar-depth-${info.project.name}`;
  await mkdir(output, { recursive: true });
  for (const lesson of boot.lessons) {
    await page.getByLabel("Avatar ifadesi ara").fill(lesson.word);
    await page
      .locator(".avatar-phrase-options")
      .getByRole("button", { name: lesson.word, exact: true })
      .click();
    const canvas = page.locator(".avatar-canvas");
    await expect(canvas).toHaveAttribute("data-source", lesson.id, {
      timeout: 15000,
    });
    await expect(canvas).toHaveAttribute("data-depth", "estimated");
    const response = await page.request.get(
      `/api/experimental/motions/${lesson.id}`,
      { headers: { "X-Local-Token": boot.token }, maxRetries: 2 },
    );
    const clip = (await response.json()) as MotionClip;
    await expect(canvas).toHaveAttribute(
      "data-phase",
      previewPhase(clip).toFixed(4),
    );
    for (const view of ["Önerilen açı", "Önden", "Yandan"]) {
      await page.getByRole("button", { name: view, exact: true }).click();
      const expected =
        view === "Önden"
          ? 0
          : view === "Yandan"
            ? -Math.PI * 0.39
            : recommendedAngle(clip);
      await expect(canvas).toHaveAttribute(
        "data-camera-angle",
        expected.toFixed(4),
      );
      if (info.project.name === "chromium") {
        await page.waitForTimeout(150);
        await page.locator(".avatar-stage").screenshot({
          path: `${output}/${lesson.id}-${view === "Yandan" ? "side" : view === "Önden" ? "front" : "auto"}.png`,
        });
      }
    }
    rows.push({
      id: lesson.id,
      preview_phase: previewPhase(clip),
      auto_angle: recommendedAngle(clip),
    });
  }
  expect(errors).toEqual([]);
  await writeFile(
    `${output}/audit.json`,
    JSON.stringify(
      {
        words: rows.length,
        rows,
        errors,
        camera_opened: false,
        source_dimensions: 2,
        depth_estimated: true,
        linguistic_validation: false,
      },
      null,
      2,
    ),
  );
});

test("playback progress is truthful and completion holds the inspection pose", async ({
  page,
}) => {
  await page.goto("/");
  const boot = await (await page.request.get("/api/bootstrap")).json();
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  for (const id of ["ben", "sen"]) {
    const phrase = boot.lessons.find((p: { id: string }) => p.id === id);
    await page.getByLabel("Avatar ifadesi ara").fill(phrase.word);
    await page
      .locator(".avatar-phrase-options")
      .getByRole("button", { name: phrase.word, exact: true })
      .click();
    const response = await page.request.get(`/api/experimental/motions/${id}`, {
      headers: { "X-Local-Token": boot.token },
      maxRetries: 2,
    });
    const clip = (await response.json()) as MotionClip;
    await page.getByLabel("Avatar oynatma hızı").selectOption("1");
    await page
      .getByRole("button", { name: "Hareketi oynat", exact: true })
      .click();
    await expect
      .poll(async () =>
        Number(
          await page
            .getByLabel("Avatar hareket adımı", { exact: true })
            .inputValue(),
        ),
      )
      .toBeLessThan(40);
    await expect(
      page.getByRole("button", { name: "Durdur", exact: true }),
    ).toBeDisabled({ timeout: 10000 });
    await expect(page.locator(".avatar-canvas")).toHaveAttribute(
      "data-phase",
      previewPhase(clip).toFixed(4),
    );
    await expect(
      page.getByLabel("Avatar hareket adımı", { exact: true }),
    ).toHaveValue(String(Math.round(previewPhase(clip) * 100)));
  }
});
