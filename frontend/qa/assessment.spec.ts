import { expect, test } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import { mkdir, writeFile } from "node:fs/promises";

const pages = ["İşaretten sese", "Konuşmadan avatara", "Öğren ve dene"];

test("app bar, keyboard access and reflow across screen widths", async ({
  page,
  browserName,
}) => {
  const external: string[] = [];
  await page.route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (
      url.protocol.startsWith("http") &&
      !["127.0.0.1", "localhost"].includes(url.hostname)
    ) {
      external.push(url.href);
      return route.abort();
    }
    return route.continue();
  });
  await page.goto("/");
  await expect(page.getByText("Yerel çalışma", { exact: true })).toHaveCount(0);
  if (browserName === "webkit") {
    // WebKit's default keyboard policy skips links unless full keyboard access is enabled.
    await page.getByRole("link", { name: "İçeriğe geç" }).focus();
  } else {
    await page.keyboard.press("Tab");
  }
  await expect(page.getByRole("link", { name: "İçeriğe geç" })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("main")).toBeFocused();
  for (const width of [320, 375, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 1000 });
    for (const name of pages) {
      await page
        .getByRole("navigation")
        .getByRole("button", { name, exact: true })
        .click();
      await expect
        .poll(() =>
          page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth + 1,
          ),
        )
        .toBe(true);
    }
  }
  expect(external).toEqual([]);
});

test("selected source entry is cropped for Ben, Sen and İyi", async ({
  page,
}, info) => {
  await page.goto("/");
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Öğren ve dene", exact: true })
    .click();
  await page.getByRole("button", { name: "MEB sözlüğü", exact: true }).click();
  for (const word of ["Ben", "Sen", "İyi"]) {
    await page.getByLabel("Öğrenilecek kelime ara").fill(word);
    await expect(page.locator(".lesson-choice")).toHaveCount(1);
    await page.locator(".lesson-choice").click();
    const canvas = page.locator(".reference-reader canvas");
    await expect(canvas).toHaveAttribute("data-cropped", "true");
    await expect(canvas).toHaveAttribute("data-render-scale", /^[23]$/);
    await expect(canvas).toHaveAttribute(
      "aria-label",
      new RegExp(word.toLocaleUpperCase("tr")),
    );
    await expect(page.locator(".reference-entry-heading")).toHaveText(word);
    await expect(page.locator(".reference-panel figcaption")).toContainText(
      "Sağ el",
    );
    expect(
      await canvas.evaluate((node) => node.getBoundingClientRect().width),
    ).toBeLessThanOrEqual(261);
    await canvas.screenshot({
      path: `../reports/verification/${info.project.name}-source-${word}.png`,
    });
    await page.locator(".source-study").screenshot({
      path: `../reports/verification/${info.project.name}-study-card-${word}.png`,
    });
  }
  await page.getByLabel("Öğrenilecek kelime ara").fill("Tuvalet");
  await page.locator(".lesson-choice").click();
  await expect(page.locator(".reference-instruction")).toHaveCount(3);
  await expect(page.locator(".reference-instruction").nth(0)).toContainText(
    "başparmak",
  );
  await expect(page.locator(".reference-instruction").nth(1)).toContainText(
    "serçe",
  );
  await expect(page.locator(".reference-instruction").nth(2)).toContainText(
    "(C el)",
  );
  await page
    .getByRole("button", { name: "El biçimlerini incele", exact: true })
    .click();
  await expect(page.locator(".reference-entry-heading")).toHaveCount(0);
  await expect(page.locator(".reference-reader canvas")).toHaveAttribute(
    "data-cropped",
    "false",
  );
});

test("spoken text maps only supported phrases and avatar views stay distinct", async ({
  page,
}, info) => {
  await page.goto("/");
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  await page
    .getByLabel("Söylediğiniz ifade")
    .fill("bu cümle kapsamda bulunmuyor");
  await page
    .getByRole("button", { name: "Hareketi göster", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Hareketi oynat", exact: true }),
  ).toBeDisabled();
  const hashes: string[] = [];
  for (const word of ["Ben", "Sen", "İyi"]) {
    await page.getByLabel("Söylediğiniz ifade").fill(word);
    await page
      .getByRole("button", { name: "Hareketi göster", exact: true })
      .click();
    await expect(page.locator(".avatar-lab-view h2")).toHaveText(word);
    await expect(
      page.getByRole("button", { name: /Hareketi oynat|Yeniden oynat/ }),
    ).toBeEnabled();
    await page.waitForTimeout(250);
    const screenshot = await page.locator(".avatar-stage").screenshot({
      path: `../reports/verification/${info.project.name}-avatar-${word}.png`,
    });
    const { createHash } = await import("node:crypto");
    hashes.push(createHash("sha256").update(screenshot).digest("hex"));
  }
  expect(new Set(hashes).size).toBe(3);
  await expect(page.locator(".avatar-lab-notice")).toHaveCount(0);
});

for (const name of pages) {
  test(`automated accessibility: ${name}`, async ({ page }, info) => {
    await page.goto("/");
    await page
      .getByRole("navigation")
      .getByRole("button", { name, exact: true })
      .click();
    if (name === "Öğren ve dene")
      await expect(page.locator(".source-motion-canvas")).toBeVisible({
        timeout: 20000,
      });
    if (name === "Konuşmadan avatara")
      await expect(page.getByLabel("Söylediğiniz ifade")).toBeVisible();
    const results = await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
      .analyze();
    await mkdir("../reports/verification", { recursive: true });
    await writeFile(
      `../reports/verification/axe-${info.project.name}-${pages.indexOf(name)}.json`,
      JSON.stringify(results, null, 2),
    );
    expect(
      results.violations.map((v) => ({
        id: v.id,
        impact: v.impact,
        targets: v.nodes.map((n) => n.target),
      })),
    ).toEqual([]);
  });
}
