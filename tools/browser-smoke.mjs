import { chromium } from "playwright";
import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";

const args = process.argv.slice(2);
const option = (name, fallback) =>
  args.includes(name) ? args[args.indexOf(name) + 1] : fallback;
const base = option("--url", "http://127.0.0.1:8000");
const videoPath = option("--video", null);
let session = option("--session", null);
if (args.includes("--latest"))
  session = JSON.parse(
    await readFile("output/site-smoke.json", "utf8"),
  ).session_id;
await mkdir("output/browser-tests", { recursive: true });
const browser = await chromium.launch({ headless: true });
const errors = [];
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
  });
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(base);
  await page.locator("#upload-zone").waitFor({ state: "visible" });
  assert(await page.locator("#upload-button").isEnabled());
  await page.screenshot({
    path: "output/browser-tests/desktop-empty.png",
    fullPage: true,
  });
  if (videoPath) {
    await page.locator("#video-file").setInputFiles(videoPath);
    await page
      .locator("#workspace")
      .waitFor({ state: "visible", timeout: 120000 });
    await page.locator("#frame-number").fill("180");
    await page.locator("#frame-number").press("Tab");
    await page.waitForFunction(
      () =>
        document.querySelector("#frame-image").complete &&
        document.querySelector("#frame-image").naturalWidth > 0,
    );
    await page.locator("#coordinate-fallback summary").click();
    const points = [
      [109, 1029],
      [1795, 1035],
      [1405, 616],
      [527, 615],
    ];
    for (let i = 0; i < 4; i++)
      for (let coordinate = 0; coordinate < 2; coordinate++)
        await page
          .locator(`[data-coordinate="${i}-${coordinate}"]`)
          .fill(String(points[i][coordinate]));
    await page.locator("#apply-coordinates").click();
    await page.screenshot({
      path: "output/browser-tests/desktop-calibration.png",
      fullPage: true,
    });
    await page.locator("#save-calibration").click();
    await page.locator("#run-preview").waitFor({ state: "visible" });
    assert.equal(
      await page.locator("#calibration-status").textContent(),
      "Court calibrated",
    );
  }
  if (session) {
    await page.goto(`${base}/?video=${session}`);
    await page.locator("#results-section").waitFor({ state: "visible" });
    await page.locator("#result-video").waitFor({ state: "visible" });
    await page.waitForFunction(
      () => document.querySelector("#result-video").readyState >= 2,
    );
    const media = await page.locator("#result-video").evaluate((v) => ({
      width: v.videoWidth,
      height: v.videoHeight,
      duration: v.duration,
    }));
    assert(
      media.width > 0 && media.height > 0 && media.duration > 0,
      "Browser video must decode",
    );
    await page.locator("#frame-number").fill("200");
    await page.locator("#frame-number").press("Tab");
    await page.waitForFunction(() => {
      const v = document.querySelector("#result-video");
      return v.currentTime > 6.5 && v.readyState >= 2 && !v.seeking;
    });
    await page.screenshot({
      path: "output/browser-tests/desktop-results.png",
      fullPage: true,
    });
    const nonblank = await page.locator("#court-map").evaluate((c) => {
      const pixels = c
        .getContext("2d")
        .getImageData(0, 0, c.width, c.height).data;
      return pixels.filter((v, i) => i % 4 === 3 && v > 0).length;
    });
    assert(nonblank > 10000, "Court canvas must contain rendered pixels");
    const videoPixels = await page.locator("#result-video").evaluate((v) => {
      const c = document.createElement("canvas");
      c.width = 32;
      c.height = 18;
      const ctx = c.getContext("2d");
      ctx.drawImage(v, 0, 0, 32, 18);
      return ctx
        .getImageData(0, 0, 32, 18)
        .data.filter((value, i) => i % 4 !== 3 && value > 30).length;
    });
    assert(videoPixels > 100, "Video must render nonblank decoded pixels");
    await page.locator('[data-tab="movement"]').click();
    assert.equal(await page.locator("#results-table tbody tr").count(), 6);
    await page.locator('[data-tool="label"]').click();
    await page.locator("#frame-image").waitFor({ state: "visible" });
    await page.locator('[data-tool="playback"]').click();
    await page.locator("#result-video").waitFor({ state: "visible" });
    await page.locator("#add-event").click();
    await page.locator("#event-player").selectOption("P1");
    await page.locator("#event-type").selectOption("Kill");
    await page.locator("#event-time").fill("7");
    await page.getByRole("button", { name: "Save reviewed event" }).click();
    await page.locator("#event-dialog").waitFor({ state: "hidden" });
    await page.locator('[data-tab="stats"]').click();
    assert.equal(await page.locator("#results-table tbody tr").count(), 6);
    assert.equal(
      await page
        .locator("#results-table tbody tr")
        .first()
        .locator("td")
        .nth(1)
        .textContent(),
      "1",
    );
    await page.locator('[data-tab="contacts"]').click();
    const checkbox = page.locator("[data-contact-reviewed]").last();
    const reviewResponse = page.waitForResponse(
      (r) => r.url().endsWith("/review") && r.request().method() === "PUT",
    );
    await checkbox.uncheck();
    await reviewResponse;
    await page.locator('[data-tab="stats"]').click();
    assert.equal(
      await page
        .locator("#results-table tbody tr")
        .first()
        .locator("td")
        .nth(1)
        .textContent(),
      "0",
    );
    await page.locator('[data-tab="exports"]').click();
    assert(await page.locator('a[href$="/player_tracking.csv"]').isVisible());
    await page.reload();
    await page.locator("#results-section").waitFor({ state: "visible" });
  }
  for (const width of [390, 768]) {
    await page.setViewportSize({ width, height: 844 });
    await page.locator(".settings").evaluate((el) => (el.open = false));
    if (session)
      await page.waitForFunction(
        () =>
          document.querySelector("#result-video").readyState >= 2 &&
          !document.querySelector("#result-video").seeking,
      );
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > innerWidth + 1,
    );
    assert(!overflow, `No horizontal page overflow at ${width}px`);
    await page.screenshot({
      path: `output/browser-tests/mobile-${width}.png`,
      fullPage: true,
    });
  }
  if (session) {
    await page.locator('[data-tool="identity"]').click();
    await page.locator("#identity-controls").waitFor({ state: "visible" });
    await page.locator("#frame-image").waitFor({ state: "visible" });
    assert(await page.locator("#save-identity").isDisabled());
    for (const width of [1440, 390, 768]) {
      await page.setViewportSize({ width, height: 1000 });
      assert(
        !(await page.evaluate(
          () => document.documentElement.scrollWidth > innerWidth + 1,
        )),
      );
      await page.screenshot({
        path: `output/browser-tests/identity-view-${width}.png`,
        fullPage: true,
      });
    }
  }
  assert.deepEqual(errors, [], "No browser JavaScript errors");
  await writeFile(
    "output/browser-tests/report.json",
    JSON.stringify(
      { session, errors, viewports: [1440, 768, 390], passed: true },
      null,
      2,
    ),
  );
  console.log(
    "Browser smoke passed: desktop/mobile, canvas, playback, reviewed stats, exports and refresh.",
  );
} finally {
  await browser.close();
}
