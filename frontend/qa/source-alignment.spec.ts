import { expect, test } from "@playwright/test";

test("all fifty model references match the chosen word, can seek and remain separate from MEB", async ({
  page,
}) => {
  test.setTimeout(120000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  const boot = await (await page.request.get("/api/bootstrap")).json();
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Öğren ve dene", exact: true })
    .click();
  for (const lesson of boot.lessons) {
    await page.getByLabel("Öğrenilecek kelime ara").fill(lesson.word);
    await page
      .locator(".lesson-choice")
      .filter({ hasText: lesson.word })
      .first()
      .click();
    const viewer = page.locator(".source-motion");
    await expect(viewer).toHaveAttribute("data-source-word", lesson.id);
    await expect(viewer.locator(".source-motion-canvas")).toBeVisible();
    await page.getByLabel("Kaynak hareket adımı", { exact: true }).fill("0");
    await expect(viewer.locator(".source-motion-canvas")).toHaveAttribute(
      "data-phase",
      "0.0000",
    );
    await page.getByLabel("Kaynak hareket adımı", { exact: true }).fill("25");
    await expect(viewer.locator(".source-motion-canvas")).toHaveAttribute(
      "data-phase",
      "0.2500",
    );
    await expect(page.locator(".reference-reader")).toHaveCount(0);
    await expect(page.locator(".reference-attribution")).toContainText("AUTSL");
  }
  await page.getByRole("button", { name: "MEB sözlüğü", exact: true }).click();
  await expect(page.locator(".reference-reader canvas")).toBeVisible({
    timeout: 20000,
  });
  await expect(page.locator(".source-motion")).toHaveCount(0);
  await expect(page.locator(".reference-attribution")).toContainText("MEB");
  expect(errors).toEqual([]);
});

test("avatar can freeze an exact motion step and compare the same source record", async ({
  page,
}) => {
  await page.goto("/");
  await page
    .getByRole("navigation")
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  const avatar = page.locator(".avatar-canvas");
  await expect(avatar).toHaveAttribute("data-source", "ben");
  await page.getByLabel("Avatar hareket adımı", { exact: true }).fill("25");
  await expect(avatar).toHaveAttribute("data-phase", "0.2500");
  await page
    .getByText("Kaynak hareketiyle karşılaştır", { exact: true })
    .click();
  await expect(page.locator(".source-motion")).toHaveAttribute(
    "data-source-word",
    "ben",
  );
  await page
    .getByRole("button", { name: "Hareketi oynat", exact: true })
    .click();
  await expect.poll(() => avatar.getAttribute("data-phase")).not.toBe("0.2500");
});
