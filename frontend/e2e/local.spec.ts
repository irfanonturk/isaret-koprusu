import { expect, test, type Page } from "@playwright/test";

async function capture(page: Page) {
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  await page
    .getByRole("button", { name: "İşareti başlat", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: /Bitir ve tanı/ }),
  ).toContainText(/1\.[8-9] sn|2\.\d sn/);
  await page.getByRole("button", { name: /Bitir ve tanı/ }).click();
  await expect(
    page.getByRole("button", { name: "Onayla ve metne ekle" }),
  ).toBeEnabled();
}

test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Model hazır", { exact: true })).toBeVisible();
});

test("recognition uses the exact frames paired with the preview hands", async ({
  page,
}) => {
  const packets = new Map<string, string>();
  let matched = 0;
  await page.route("**/api/track", async (route) => {
    const response = await route.fetch();
    const data = await response.json();
    packets.set(data.packet_id, route.request().postDataJSON().frame);
    await route.fulfill({ response, json: data });
  });
  await page.route("**/api/recognize", async (route) => {
    const payload = route.request().postDataJSON();
    expect(payload.tracking_ids).toHaveLength(payload.frames.length);
    expect(new Set(payload.tracking_ids).size).toBe(payload.frames.length);
    for (let i = 0; i < payload.frames.length; i++)
      expect(packets.get(payload.tracking_ids[i])).toBe(payload.frames[i]);
    matched = payload.frames.length;
    await route.continue();
  });
  await capture(page);
  expect(matched).toBeGreaterThanOrEqual(8);
  await page
    .getByRole("button", { name: "Kamerayı kapat", exact: true })
    .click();
  await page.unrouteAll({ behavior: "wait" });
});

test("rejection details explain the score without accepting its nearest candidate", async ({
  page,
}) => {
  let spoken = false;
  page.on("request", (r) => {
    if (r.url().endsWith("/api/speak")) spoken = true;
  });
  await page.route("**/api/recognize", (route) =>
    route.fulfill({
      json: {
        word: null,
        candidate_id: null,
        score: 0.65,
        message: "Kelime modeli bu çekimle yeterli eşleşme bulamadı.",
        rejection_reason: "score",
        detected_frames: 32,
        elapsed_ms: 50,
        candidates: [
          { word: "Ev", score: 0.65 },
          { word: "Kitap", score: 0.13 },
        ],
        quality: {
          sampled_steps: 32,
          shoulders_visible_steps: 32,
          left_hand_steps: 32,
          right_hand_steps: 25,
          minimum_score: 0.7,
          minimum_margin: 0.05,
          minimum_hand_steps: 24,
          model_evaluated: true,
        },
      },
    }),
  );
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  await page
    .getByRole("button", { name: "İşareti başlat", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: /Bitir ve tanı/ }),
  ).toContainText(/1\.[8-9] sn|2\.\d sn/);
  await page.getByRole("button", { name: /Bitir ve tanı/ }).click();
  await expect(
    page.getByRole("heading", { name: "Belirsiz / reddedildi", exact: true }),
  ).toBeVisible();
  await page.getByText("Tanıma ayrıntıları", { exact: true }).click();
  await expect(page.locator(".capture-quality")).toContainText(
    "Ev (onaylanmadı)",
  );
  await expect(page.locator(".capture-quality")).toContainText(
    "0,65 · eşik 0,7",
  );
  await expect(page.locator(".capture-quality")).toContainText("32/32 · 25/32");
  await expect(
    page.getByRole("button", { name: "Onayla ve metne ekle", exact: true }),
  ).toBeDisabled();
  await expect(page.getByLabel("Onaylanan iletişim metni")).toHaveValue("");
  expect(spoken).toBe(false);
});

test("hand visibility feedback is readable and keeps the 32 sample counts in details", async ({
  page,
}) => {
  await page.route("**/api/recognize", (route) =>
    route.fulfill({
      json: {
        word: null,
        candidate_id: null,
        score: 0,
        candidates: [],
        elapsed_ms: 1,
        message: "Eller 22/32 adımda görüldü; en az 24 adım gerekiyor.",
        rejection_reason: "hand_visibility",
        detected_frames: 22,
        quality: {
          sampled_steps: 32,
          shoulders_visible_steps: 32,
          left_hand_steps: 22,
          right_hand_steps: 0,
          minimum_score: 0.7,
          minimum_margin: 0.05,
          minimum_hand_steps: 24,
          model_evaluated: false,
        },
      },
    }),
  );
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  await page
    .getByRole("button", { name: "İşareti başlat", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: /Bitir ve tanı/ }),
  ).toContainText(/1\.[8-9] sn|2\.\d sn/);
  await page.getByRole("button", { name: /Bitir ve tanı/ }).click();
  await expect(
    page.getByText(
      "El takibi çekim boyunca yeterince korunamadı. Ellerinizi kadrajda tutarak tekrar deneyin.",
      { exact: true },
    ),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Onayla ve metne ekle" }),
  ).toBeDisabled();
  await page.getByText("Tanıma ayrıntıları", { exact: true }).click();
  await expect(page.locator(".capture-quality")).toContainText(
    "32 zaman örneğine dönüştürülür",
  );
  await expect(page.locator(".capture-quality")).toContainText(
    "22/32 · gereken 24",
  );
});

test("local microphone proposal requires confirmation before the avatar", async ({
  page,
}) => {
  let pcmBytes = 0;
  page.on("request", (r) => {
    if (r.url().endsWith("/api/transcribe"))
      pcmBytes = Buffer.from(r.postDataJSON().pcm, "base64").length;
  });
  await page
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  await page.getByRole("button", { name: "Mikrofonu aç", exact: true }).click();
  await expect(
    page.getByRole("button", { name: /Bitir ve çözümle/ }),
  ).toContainText(/[1-9]\.\d sn/);
  await page.getByRole("button", { name: /Bitir ve çözümle/ }).click();
  await expect(page.getByLabel("Söylediğiniz ifade")).toHaveValue("ben");
  await expect(page.locator(".avatar-lab-view h2")).toHaveText("Hareket seçin");
  await expect(
    page.getByText(
      "Duyulan ifadeyi kontrol edip Hareketi göster ile devam edin.",
    ),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Hareketi göster", exact: true })
    .click();
  await expect(page.locator(".avatar-lab-view h2")).toHaveText("Ben");
  await expect(
    page.getByRole("button", { name: "Yeniden oynat", exact: true }),
  ).toBeEnabled();
  expect(pcmBytes).toBeGreaterThan(6400);
  await page.getByRole("button", { name: "Yandan", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Yandan", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
});

test("a mistaken speech proposal can be corrected before any movement", async ({
  page,
}) => {
  await page.route("**/api/transcribe", (route) =>
    route.fulfill({
      json: {
        text: "sevmek",
        phrase: {
          id: "sevmek",
          text: "Sevmek",
          motion: "tid_sevmek",
          verified: false,
        },
        needs_confirmation: true,
      },
    }),
  );
  await page
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  await page.getByRole("button", { name: "Mikrofonu aç", exact: true }).click();
  await expect(
    page.getByRole("button", { name: /Bitir ve çözümle/ }),
  ).toContainText(/[1-9]\.\d sn/);
  await page.getByRole("button", { name: /Bitir ve çözümle/ }).click();
  await expect(page.getByLabel("Söylediğiniz ifade")).toHaveValue("sevmek");
  await expect(page.locator(".avatar-lab-view h2")).toHaveText("Hareket seçin");
  await page.getByLabel("Söylediğiniz ifade").fill("ben");
  await page
    .getByRole("button", { name: "Hareketi göster", exact: true })
    .click();
  await expect(page.locator(".avatar-lab-view h2")).toHaveText("Ben");
});

test("leaving the avatar releases microphone tracks and ignores late recognition", async ({
  page,
}) => {
  await page.evaluate(() => {
    const original = navigator.mediaDevices.getUserMedia.bind(
      navigator.mediaDevices,
    );
    (window as any).__audioTracks = [];
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      const stream = await original(constraints);
      (window as any).__audioTracks.push(...stream.getAudioTracks());
      return stream;
    };
  });
  await page
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  await page.getByRole("button", { name: "Mikrofonu aç", exact: true }).click();
  await expect(
    page.getByRole("button", { name: /Bitir ve çözümle/ }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "İşaretten sese", exact: true })
    .click();
  await expect
    .poll(() =>
      page.evaluate(() =>
        (window as any).__audioTracks.every(
          (t: MediaStreamTrack) => t.readyState === "ended",
        ),
      ),
    )
    .toBe(true);
  await page
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  await page.route("**/api/transcribe", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 800));
    await route.fulfill({
      json: {
        text: "ben",
        phrase: { id: "ben", text: "Ben", motion: "self", verified: false },
      },
    });
  });
  await page.getByRole("button", { name: "Mikrofonu aç", exact: true }).click();
  await expect(
    page.getByRole("button", { name: /Bitir ve çözümle/ }),
  ).toContainText(/[1-9]\.\d sn/);
  await page.getByRole("button", { name: /Bitir ve çözümle/ }).click();
  await page.getByLabel("Söylediğiniz ifade").fill("sen");
  await page.waitForTimeout(1000);
  await expect(page.getByLabel("Söylediğiniz ifade")).toHaveValue("sen");
  await expect(page.locator(".avatar-lab-view h2")).toHaveText("Hareket seçin");
});

test("microphone denial still permits typed expressions", async ({ page }) => {
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      throw new DOMException("denied", "NotAllowedError");
    };
  });
  await page
    .getByRole("button", { name: "Konuşmadan avatara", exact: true })
    .click();
  await page.getByRole("button", { name: "Mikrofonu aç", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText(
    "Mikrofon izni verilmedi",
  );
  await page.getByLabel("Söylediğiniz ifade").fill("sen");
  await page
    .getByRole("button", { name: "Hareketi göster", exact: true })
    .click();
  await expect(page.locator(".avatar-lab-view h2")).toHaveText("Sen");
});

test("approval precedes text and local speech; refresh clears personal text", async ({
  page,
}) => {
  const sounds: string[] = [];
  page.on("request", (r) => {
    if (r.url().endsWith("/api/speak")) sounds.push(r.postDataJSON().text);
  });
  await capture(page);
  await expect(page.getByLabel("Onaylanan iletişim metni")).toHaveValue("");
  expect(sounds).toEqual([]);
  await page.getByRole("button", { name: "Onayla ve metne ekle" }).click();
  await expect(page.getByLabel("Onaylanan iletişim metni")).toHaveValue("Ben");
  await expect.poll(() => sounds).toEqual(["Ben"]);
  await expect(
    page.getByRole("button", { name: "Metne eklendi" }),
  ).toBeDisabled();
  await expect(
    page.getByRole("button", { name: "Metni seslendir" }),
  ).toBeEnabled();
  await page.getByRole("button", { name: "Metni seslendir" }).click();
  await expect.poll(() => sounds.length).toBe(2);
  await page.reload();
  await expect(page.getByLabel("Onaylanan iletişim metni")).toHaveValue("");
});

test("cancel clears a capture and closing releases media tracks", async ({
  page,
}) => {
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  const stream = await page
    .locator("video")
    .evaluateHandle((v: HTMLVideoElement) => v.srcObject as MediaStream);
  await page
    .getByRole("button", { name: "İşareti başlat", exact: true })
    .click();
  await page.getByRole("button", { name: "Çekimi iptal et" }).click();
  await expect(
    page.getByRole("button", { name: "Onayla ve metne ekle" }),
  ).toBeDisabled();
  await page.getByRole("button", { name: "Kamerayı kapat" }).click();
  expect(
    await stream.evaluate((s) =>
      s.getTracks().every((t) => t.readyState === "ended"),
    ),
  ).toBe(true);
});

test("late confirmation does not add text or speak after navigation", async ({
  page,
}) => {
  await capture(page);
  await page.route("**/api/confirm", async (route) => {
    const response = await route.fetch();
    await new Promise((resolve) => setTimeout(resolve, 350));
    await route.fulfill({ response });
  });
  await page.getByRole("button", { name: "Onayla ve metne ekle" }).click();
  await page
    .getByRole("button", { name: "Öğren ve dene", exact: true })
    .click();
  await page.waitForTimeout(500);
  await page
    .getByRole("button", { name: "İşaretten sese", exact: true })
    .click();
  await expect(page.getByLabel("Onaylanan iletişim metni")).toHaveValue("");
});

test("learning combines the full searchable vocabulary and local source PDF", async ({
  page,
}) => {
  const external: string[] = [];
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (!["127.0.0.1", "localhost"].includes(url.hostname)) {
      external.push(url.href);
      return route.abort();
    }
    return route.continue();
  });
  await page
    .getByRole("button", { name: "Öğren ve dene", exact: true })
    .click();
  await expect(page.locator(".lesson-choice")).toHaveCount(50);
  await page.getByLabel("Öğrenilecek kelime ara").fill("HASTANE");
  await expect(page.locator(".lesson-choice")).toHaveCount(1);
  await page.locator(".lesson-choice").click();
  await expect(page.locator(".lesson-heading h2")).toHaveText("Hastane");
  await expect(
    page.locator(
      '.source-motion[data-source-word="hastane"] .source-motion-canvas',
    ),
  ).toBeVisible();
  await page.getByRole("button", { name: "MEB sözlüğü", exact: true }).click();
  await expect(page.locator(".reference-reader canvas")).toBeVisible({
    timeout: 20000,
  });
  await page.screenshot({
    path: "../reports/browser/learning.png",
    fullPage: true,
  });
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
});

test("camera denial leaves text and speech usable", async ({ page }) => {
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      throw new DOMException("denied", "NotAllowedError");
    };
  });
  await page.reload();
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("Kamera izni verilmedi");
  await page.getByLabel("Onaylanan iletişim metni").fill("Merhaba");
  await expect(
    page.getByRole("button", { name: "Metni seslendir" }),
  ).toBeEnabled();
});

test("desktop and mobile pages fit the viewport", async ({ page }) => {
  await page.screenshot({
    path: "../reports/browser/communication.png",
    fullPage: true,
  });
  for (const width of [390, 768]) {
    await page.setViewportSize({ width, height: 900 });
    for (const name of [
      "İşaretten sese",
      "Öğren ve dene",
      "Konuşmadan avatara",
    ]) {
      await page.getByRole("button", { name, exact: true }).click();
      await expect
        .poll(() =>
          page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth + 1,
          ),
        )
        .toBe(true);
    }
  }
  await page.setViewportSize({ width: 390, height: 900 });
  await page
    .getByRole("button", { name: "İşaretten sese", exact: true })
    .click();
  const preview = await page.locator(".camera-stage").boundingBox();
  const openCamera = await page
    .getByRole("button", { name: "Kamerayı aç", exact: true })
    .boundingBox();
  expect(preview).not.toBeNull();
  expect(openCamera).not.toBeNull();
  expect(openCamera!.y + openCamera!.height).toBeLessThanOrEqual(
    preview!.y + preview!.height - 8,
  );
  await page.screenshot({
    path: "../reports/browser/mobile.png",
    fullPage: true,
  });
});

test("navigation only includes the three user tasks", async ({ page }) => {
  const navigation = page.getByRole("navigation", { name: "Ana menü" });
  await expect(navigation.getByRole("button")).toHaveCount(3);
  await expect(
    navigation.getByRole("button", { name: "İşaretten sese", exact: true }),
  ).toBeVisible();
  await expect(
    navigation.getByRole("button", { name: "Öğren ve dene", exact: true }),
  ).toBeVisible();
  await expect(
    navigation.getByRole("button", { name: "Konuşmadan avatara", exact: true }),
  ).toBeVisible();
  await expect(page.getByRole("button", { name: "Sistem durumu" })).toHaveCount(
    0,
  );
  await expect(
    page.getByRole("button", { name: "Araştırma sonuçları" }),
  ).toHaveCount(0);
});

test("hand overlay updates without the old delay and clears on loss", async ({
  page,
}) => {
  let visible = true;
  let active = 0;
  let maximumActive = 0;
  const responseTimes: number[] = [];
  const landmarks = Array.from({ length: 21 }, (_, i) => [
    0.3 + (i % 5) * 0.04,
    0.3 + Math.floor(i / 5) * 0.05,
    0,
  ]);
  await page.route("**/api/track", async (route) => {
    active++;
    maximumActive = Math.max(maximumActive, active);
    await new Promise((resolve) => setTimeout(resolve, 35));
    await route.fulfill({
      json: {
        hands: visible ? [{ side: "Left", landmarks }] : [],
        elapsed_ms: 35,
      },
    });
    responseTimes.push(performance.now());
    active--;
  });
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  const canvas = page.locator("canvas.camera-landmarks");
  await expect(canvas).toHaveAttribute("data-hands", "1");
  const paintedPixels = () =>
    canvas.evaluate((canvas: HTMLCanvasElement) => {
      const pixels = canvas
        .getContext("2d")!
        .getImageData(0, 0, canvas.width, canvas.height).data;
      let count = 0;
      for (let i = 3; i < pixels.length; i += 4) if (pixels[i]) count++;
      return count;
    });
  await expect.poll(paintedPixels).toBeGreaterThan(0);
  await expect.poll(() => responseTimes.length).toBeGreaterThanOrEqual(12);
  const averageInterval =
    (responseTimes.at(-1)! - responseTimes[0]) / (responseTimes.length - 1);
  expect(averageInterval).toBeLessThan(180);
  expect(maximumActive).toBe(1);
  await expect(page.getByLabel("El takibi hızı")).toBeVisible();
  visible = false;
  await expect(canvas).toHaveAttribute("data-hands", "0");
  await expect.poll(paintedPixels).toBe(0);
});

test("overlay colors survive swapped hand labels and delayed frames do not reappear", async ({
  page,
}) => {
  let swapped = false,
    delayed = false,
    delayedResponses = 0;
  const hand = (side: string, x: number) => ({
    side,
    landmarks: Array.from({ length: 21 }, (_, i) => [
      x + (i % 4) * 0.015,
      0.3 + Math.floor(i / 4) * 0.025,
      0,
    ]),
  });
  await page.route("**/api/track", async (route) => {
    const isDelayed = delayed;
    await new Promise((resolve) => setTimeout(resolve, isDelayed ? 330 : 25));
    await route.fulfill({
      json: {
        hands: [
          hand(swapped ? "Right" : "Left", 0.2),
          hand(swapped ? "Left" : "Right", 0.7),
        ],
        elapsed_ms: isDelayed ? 330 : 25,
      },
    });
    if (isDelayed) delayedResponses++;
  });
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  const canvas = page.locator("canvas.camera-landmarks");
  await expect(canvas).toHaveAttribute("data-hands", "2");
  const greenCenter = () =>
    canvas.evaluate((element: HTMLCanvasElement) => {
      const data = element
        .getContext("2d")!
        .getImageData(0, 0, element.width, element.height).data;
      let total = 0,
        count = 0;
      for (let i = 0; i < data.length; i += 4)
        if (
          data[i] === 98 &&
          data[i + 1] === 232 &&
          data[i + 2] === 199 &&
          data[i + 3]
        ) {
          total += (i / 4) % element.width;
          count++;
        }
      return count ? total / count / element.width : -1;
    });
  await expect.poll(greenCenter).toBeGreaterThan(0.18);
  await expect.poll(greenCenter).toBeLessThan(0.3);
  swapped = true;
  await page.waitForTimeout(250);
  await expect.poll(greenCenter).toBeGreaterThan(0.18);
  await expect.poll(greenCenter).toBeLessThan(0.3);
  const aligned = await canvas.evaluate((element) => {
    const video = document.querySelector(
      "video.camera-video",
    ) as HTMLVideoElement;
    const overlay = element as HTMLCanvasElement;
    return (
      overlay.width === video.videoWidth &&
      overlay.height === video.videoHeight &&
      getComputedStyle(overlay).objectFit ===
        getComputedStyle(video).objectFit &&
      getComputedStyle(overlay).transform === getComputedStyle(video).transform
    );
  });
  expect(aligned).toBe(true);
  delayed = true;
  await expect.poll(() => delayedResponses).toBeGreaterThanOrEqual(2);
  await expect(canvas).toHaveAttribute("data-hands", "0");
  await expect.poll(greenCenter).toBe(-1);
  await expect(
    page.getByText("El takibi gecikiyor · Noktalar yenileniyor", {
      exact: true,
    }),
  ).toBeVisible();
});

test("remote palm then fist control is opt in and starts only one preparation countdown", async ({
  page,
}) => {
  let pose: "open" | "fist" = "open";
  let intermittent = false,
    packets = 0;
  await page.route("**/api/track", async (route) => {
    const landmarks = Array.from({ length: 21 }, () => [0.5, 0.8, 0]);
    for (const [finger, base] of [5, 9, 13, 17].entries())
      for (let j = 0; j < 4; j++)
        landmarks[base + j] = [
          0.4 + finger * 0.06,
          (pose === "open" ? [0.55, 0.42, 0.3, 0.18] : [0.55, 0.4, 0.48, 0.6])[
            j
          ],
          0,
        ];
    await route.fulfill({
      json: {
        hands:
          intermittent && ++packets % 4 === 0
            ? []
            : [{ side: "Left", landmarks }],
        elapsed_ms: 10,
      },
    });
  });
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  await expect(page.getByLabel("El hareketiyle başlat")).not.toBeChecked();
  await page.waitForTimeout(500);
  pose = "fist";
  await page.waitForTimeout(500);
  await expect(
    page.getByRole("button", { name: "İşareti başlat", exact: true }),
  ).toBeEnabled();
  await page.getByLabel("El hareketiyle başlat").check();
  pose = "open";
  await expect(
    page.getByText("Avuç algılandı · Şimdi yumruk yapın", { exact: true }),
  ).toBeVisible({ timeout: 5000 });
  pose = "fist";
  intermittent = true;
  await expect(
    page.getByRole("button", { name: /Hazırlanın ·/ }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Çekimi iptal et", exact: true })
    .click();
  await page.waitForTimeout(1200);
  await expect(
    page.getByRole("button", { name: "İşareti başlat", exact: true }),
  ).toBeEnabled();
  await expect(page.getByRole("button", { name: /Hazırlanın ·/ })).toHaveCount(
    0,
  );
});

test("preview image and skeleton come from the same captured frame", async ({
  page,
}) => {
  await page.evaluate(() => {
    const image = document.createElement("canvas");
    image.width = 640;
    image.height = 480;
    const draw = (x: number) => {
      const ctx = image.getContext("2d")!;
      ctx.fillStyle = "white";
      ctx.fillRect(0, 0, 640, 480);
      ctx.fillStyle = "red";
      ctx.fillRect(x - 35, 200, 70, 80);
    };
    let x = 160;
    draw(x);
    (window as any).__moveSyntheticHand = () => {
      x = 480;
      draw(x);
    };
    navigator.mediaDevices.getUserMedia = async () => {
      const stream = image.captureStream(30);
      setInterval(() => draw(x), 30);
      return stream;
    };
  });
  let first = true;
  await page.route("**/api/track", async (route) => {
    if (first) {
      first = false;
      await page.evaluate(() => (window as any).__moveSyntheticHand());
      await new Promise((resolve) => setTimeout(resolve, 70));
      await route.fulfill({
        json: {
          hands: [
            {
              side: "Left",
              landmarks: Array.from({ length: 21 }, () => [0.25, 0.5, 0]),
            },
          ],
          elapsed_ms: 70,
        },
      });
    } else {
      await new Promise((resolve) => setTimeout(resolve, 500));
      await route.fulfill({ json: { hands: [], elapsed_ms: 500 } });
    }
  });
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  const preview = page.locator("canvas.camera-preview");
  await expect(preview).toHaveAttribute("data-synchronized", "true");
  const values = await page.evaluate(() => {
    const canvas = document.querySelector(
      "canvas.camera-preview",
    ) as HTMLCanvasElement;
    const ctx = canvas.getContext("2d")!;
    return {
      left: Array.from(ctx.getImageData(160, 240, 1, 1).data),
      right: Array.from(ctx.getImageData(480, 240, 1, 1).data),
    };
  });
  expect(values.left[0]).toBeGreaterThan(220);
  expect(values.left[1]).toBeLessThan(20);
  expect(values.left[2]).toBeLessThan(20);
  expect(Math.min(...values.right.slice(0, 3))).toBeGreaterThan(230);
});

test("model and voice errors remain visible at their relevant actions", async ({
  page,
}) => {
  await page.route("**/api/bootstrap", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    json.status = {
      sign: "error",
      speech: "error",
      sign_error: "missing model",
      speech_error:
        "Yerel Türkçe ses bulunamadı. Tanıma ve metin kullanılabilir.",
    };
    await route.fulfill({ response, json });
  });
  await page.route("**/api/status", (route) =>
    route.fulfill({
      json: {
        sign: "error",
        speech: "error",
        sign_error: "missing model",
        speech_error:
          "Yerel Türkçe ses bulunamadı. Tanıma ve metin kullanılabilir.",
      },
    }),
  );
  await page.reload();
  await expect(page.getByRole("alert")).toContainText(
    "İşaret tanıma başlatılamadı",
  );
  await expect(
    page.getByText(
      "Yerel Türkçe ses bulunamadı. Tanıma ve metin kullanılabilir.",
      { exact: true },
    ),
  ).toBeVisible();
  await page
    .getByLabel("Onaylanan iletişim metni")
    .fill("Metin kullanılabilir");
  await expect(
    page.getByRole("button", { name: "Metni seslendir", exact: true }),
  ).toBeDisabled();
  await page
    .getByRole("button", { name: "Öğren ve dene", exact: true })
    .click();
  await expect(page.getByRole("alert")).toContainText(
    "İşaret tanıma başlatılamadı",
  );
});

test("capture defaults to two seconds of preparation and three seconds of sampling", async ({
  page,
}) => {
  let frames = 0;
  let sentAt = 0;
  page.on("request", (request) => {
    if (request.url().endsWith("/api/recognize")) {
      frames = request.postDataJSON().frames.length;
      sentAt = Date.now();
    }
  });
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  await expect(page.getByLabel("Çekim süresi", { exact: true })).toHaveValue(
    "3",
  );
  const started = Date.now();
  await page
    .getByRole("button", { name: "İşareti başlat", exact: true })
    .click();
  await expect(page.locator(".camera-countdown")).toContainText(
    "Ellerinizi yerleştirin",
  );
  await expect(page.getByLabel("Çekim süresi", { exact: true })).toBeDisabled();
  await expect(
    page.getByRole("button", { name: "Onayla ve metne ekle" }),
  ).toBeEnabled({ timeout: 9000 });
  expect(frames).toBeGreaterThanOrEqual(8);
  expect(frames).toBeLessThanOrEqual(26);
  expect(sentAt - started).toBeGreaterThanOrEqual(4500);
  expect(sentAt - started).toBeLessThan(8000);
});

test("canceling preparation prevents a late capture and a longer duration can be selected", async ({
  page,
}) => {
  let recognitions = 0;
  let sentAt = 0;
  page.on("request", (request) => {
    if (request.url().endsWith("/api/recognize")) {
      recognitions++;
      sentAt = Date.now();
    }
  });
  await page.getByRole("button", { name: "Kamerayı aç", exact: true }).click();
  await page.getByLabel("Çekim süresi", { exact: true }).selectOption("5");
  await page
    .getByRole("button", { name: "İşareti başlat", exact: true })
    .click();
  await expect(page.locator(".camera-countdown")).toBeVisible();
  await page
    .getByRole("button", { name: "Çekimi iptal et", exact: true })
    .click();
  await expect(page.locator(".camera-countdown")).toHaveCount(0);
  await page.waitForTimeout(2400);
  expect(recognitions).toBe(0);
  await expect(page.getByLabel("Çekim süresi", { exact: true })).toHaveValue(
    "5",
  );
  await expect(
    page.getByRole("button", { name: "İşareti başlat", exact: true }),
  ).toBeEnabled();
  const restarted = Date.now();
  await page
    .getByRole("button", { name: "İşareti başlat", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Onayla ve metne ekle", exact: true }),
  ).toBeEnabled({ timeout: 10000 });
  expect(recognitions).toBe(1);
  expect(sentAt - restarted).toBeGreaterThanOrEqual(6500);
  expect(sentAt - restarted).toBeLessThan(10000);
});

test("experimental avatar has stable natural and hand close views", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.getByRole("button", { name: "Konuşmadan avatara" }).click();
  await expect(page.locator(".avatar-stage canvas")).toBeVisible();
  await expect(page.locator(".avatar-phrase")).toHaveCount(54);
  await page.waitForTimeout(500);
  await page.screenshot({
    path: "../reports/browser/avatar-upper.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "El yakın görünüm" }).click();
  await page
    .getByRole("button", { name: "Hareketi oynat", exact: true })
    .click();
  await page.waitForTimeout(900);
  await page.screenshot({
    path: "../reports/browser/avatar-hands.png",
    fullPage: true,
  });
  await expect(page.locator(".avatar-lab-notice")).toHaveCount(0);
  expect(errors).toEqual([]);
});
