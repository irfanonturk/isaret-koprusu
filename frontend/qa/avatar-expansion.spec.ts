import { expect, test } from "@playwright/test";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { sampleMotion } from "../src/avatarMotion";
import type { MotionClip } from "../src/types";

test("all source trajectories retain finite distinct hand and arm motion", async () => {
  const data = JSON.parse(
    await readFile("../references/avatar_motions.json", "utf8"),
  ) as { clips: Record<string, MotionClip> };
  expect(Object.keys(data.clips)).toHaveLength(50);
  const hashes = new Set<string>();
  for (const [id, clip] of Object.entries(data.clips)) {
    expect(clip.id).toBe(id);
    expect(clip.points).toHaveLength(64);
    expect(clip.has_hands.some(Boolean)).toBe(true);
    const trajectory = [];
    for (const phase of [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]) {
      const limbs = sampleMotion(clip, phase);
      for (const limb of limbs) {
        const points = [...(limb.hand ?? []), limb.wrist, limb.elbow];
        expect(
          points.every((p) =>
            p.every((v) => Number.isFinite(v) && Math.abs(v) < 4),
          ),
        ).toBe(true);
      }
      trajectory.push(limbs);
    }
    hashes.add(
      createHash("sha256").update(JSON.stringify(trajectory)).digest("hex"),
    );
    expect(JSON.stringify(trajectory[0])).not.toBe(
      JSON.stringify(trajectory[6]),
    );
  }
  expect(hashes.size).toBe(50);
});

test("every scoped word loads its own avatar motion and plays", async ({
  page,
}, info) => {
  test.setTimeout(180000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  const bootstrap = await (await page.request.get("/api/bootstrap")).json();
  const catalog = await (
    await page.request.get("/api/experimental/phrases", {
      headers: { "X-Local-Token": bootstrap.token },
    })
  ).json();
  const scoped = catalog.phrases.filter((p: { motion: string }) =>
    p.motion.startsWith("tid_"),
  );
  expect(scoped).toHaveLength(50);
  expect(catalog.phrases).toHaveLength(54);
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  await expect(page.locator(".avatar-phrase")).toHaveCount(54);
  for (const phrase of scoped) {
    await page.getByLabel("Avatar ifadesi ara").fill(phrase.text);
    await page
      .locator(".avatar-phrase-options")
      .getByRole("button", { name: phrase.text, exact: true })
      .click();
    await expect(page.locator(".avatar-lab-view h2")).toHaveText(phrase.text);
    await expect(page.locator(".avatar-canvas")).toHaveAttribute(
      "data-source",
      phrase.id,
    );
    const play = page.getByRole("button", {
      name: "Hareketi oynat",
      exact: true,
    });
    await expect(play).toBeEnabled();
    if (info.project.name === "chromium") {
      await page.waitForTimeout(400);
      const png = await page
        .locator(".avatar-stage canvas")
        .evaluate(
          (canvas: HTMLCanvasElement) =>
            new Promise<string>((resolve) =>
              requestAnimationFrame(() =>
                resolve(canvas.toDataURL("image/png")),
              ),
            ),
        );
      await mkdir("../reports/verification/avatar-50", { recursive: true });
      await writeFile(
        `../reports/verification/avatar-50/${phrase.id}.png`,
        Buffer.from(png.split(",")[1], "base64"),
      );
    }
    await play.click();
    await expect(
      page.getByRole("button", { name: "Durdur", exact: true }),
    ).toBeEnabled();
    await page.getByRole("button", { name: "Durdur", exact: true }).click();
  }
  await page.getByLabel("Avatar ifadesi ara").fill("abi");
  await expect(page.locator(".avatar-phrase")).toHaveCount(1);
  await expect(page.locator(".avatar-phrase")).toContainText("Ağabey");
  await page.getByLabel("Avatar ifadesi ara").fill("kapsam dışı ifade");
  await expect(page.locator(".avatar-phrase")).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("late motion and missing assets cannot replace the selected word", async ({
  page,
}) => {
  await page.route("**/api/experimental/motions/ben", async (route) => {
    const response = await route.fetch();
    await new Promise((resolve) => setTimeout(resolve, 700));
    await route.fulfill({ response });
  });
  await page.goto("/");
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  await page.getByLabel("Avatar ifadesi ara").fill("Sen");
  await page
    .locator(".avatar-phrase-options")
    .getByRole("button", { name: "Sen", exact: true })
    .click();
  await expect(page.locator(".avatar-canvas")).toHaveAttribute(
    "data-source",
    "sen",
  );
  await page.waitForTimeout(900);
  await expect(page.locator(".avatar-canvas")).toHaveAttribute(
    "data-source",
    "sen",
  );
  await page.route("**/api/experimental/motions/aile", (route) =>
    route.fulfill({ status: 503, json: { detail: "Hareket dosyası eksik." } }),
  );
  await page.getByLabel("Avatar ifadesi ara").fill("Aile");
  await page
    .locator(".avatar-phrase-options")
    .getByRole("button", { name: "Aile", exact: true })
    .click();
  await expect(page.getByRole("alert")).toContainText("Hareket dosyası eksik");
  await expect(
    page.getByRole("button", { name: "Hareketi oynat", exact: true }),
  ).toBeDisabled();
  await expect(page.locator(".avatar-canvas")).toHaveAttribute(
    "data-source",
    "",
  );
  await page.unroute("**/api/experimental/motions/aile");
  await page
    .getByRole("button", { name: "Yeniden yükle", exact: true })
    .click();
  await expect(page.locator(".avatar-canvas")).toHaveAttribute(
    "data-source",
    "aile",
  );
  await expect(
    page.getByRole("button", { name: "Hareketi oynat", exact: true }),
  ).toBeEnabled();
});
