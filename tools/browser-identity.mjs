import { chromium } from "playwright";
import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";

const args = process.argv.slice(2);
const option = (name, fallback) =>
  args.includes(name) ? args[args.indexOf(name) + 1] : fallback;
const base = option("--url", "http://127.0.0.1:8000");
const session = option("--session", null);
const labels = JSON.parse(
  await readFile(
    option("--labels", "tests/fixtures/online_identity_corrections.json"),
    "utf8",
  ),
);
assert(session, "Specify a completed test session with --session");
await mkdir("output/browser-tests", { recursive: true });
const browser = await chromium.launch({ headless: true });
const errors = [];
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
  });
  page.on("pageerror", (error) => errors.push(error.message));
  const api = async (suffix) => {
    const response = await page.request.get(
      `${base}/api/videos/${session}${suffix}`,
    );
    assert(response.ok(), `API ${suffix}: ${response.status()}`);
    return response.json();
  };
  const before = await api("/results");
  const initialSession = await api("");
  const audit = (result) =>
    labels.map((label) => ({
      ...label,
      predictions: result.tracking
        .filter(
          (r) =>
            r.frame_number === label.frame_number &&
            label.x >= r.bbox_x1 &&
            label.x <= r.bbox_x2 &&
            label.y >= r.bbox_y1 &&
            label.y <= r.bbox_y2,
        )
        .map((r) => r.roster_id),
    }));
  await page.goto(`${base}/?video=${session}`);
  await page.locator("#results-section").waitFor({ state: "visible" });
  await page.locator('[data-tool="identity"]').click();
  const anchors = [];
  let loadedFrame = null;
  for (const label of labels) {
    const candidates = await api(`/candidates?number=${label.frame_number}`);
    const hit = candidates
      .filter(
        (r) =>
          label.x >= r.bbox_x1 &&
          label.x <= r.bbox_x2 &&
          label.y >= r.bbox_y1 &&
          label.y <= r.bbox_y2,
      )
      .sort(
        (a, b) =>
          (a.bbox_x2 - a.bbox_x1) * (a.bbox_y2 - a.bbox_y1) -
          (b.bbox_x2 - b.bbox_x1) * (b.bbox_y2 - b.bbox_y1),
      )[0];
    assert(hit, `No observed box for ${label.player} at ${label.frame_number}`);
    if (loadedFrame !== label.frame_number) {
      const loaded = page.waitForResponse((r) =>
        r.url().endsWith(`/candidates?number=${label.frame_number}`),
      );
      await page.locator("#frame-number").fill(String(label.frame_number));
      await page.locator("#frame-number").press("Tab");
      await loaded;
      loadedFrame = label.frame_number;
    }
    await page.locator("#identity-player").selectOption(label.player);
    const bounds = await page.locator("#overlay").boundingBox();
    await page.locator("#overlay").click({
      position: {
        x: (label.x * bounds.width) / initialSession.metadata.width,
        y: (label.y * bounds.height) / initialSession.metadata.height,
      },
    });
    const saved = page.waitForResponse(
      (r) => r.url().endsWith("/identity") && r.request().method() === "PUT",
    );
    await page.locator("#save-identity").click();
    assert((await saved).ok());
    anchors.push({
      frame_number: label.frame_number,
      player_id: label.player,
      raw_track_id: hit.track_id,
    });
  }
  await page.locator("#identity-notice").waitFor({ state: "visible" });
  for (const width of [1440, 390, 768]) {
    await page.setViewportSize({ width, height: 1000 });
    assert(
      !(await page.evaluate(
        () => document.documentElement.scrollWidth > innerWidth + 1,
      )),
      `Identity controls overflow at ${width}`,
    );
    await page.screenshot({
      path: `output/browser-tests/identity-${width}.png`,
      fullPage: true,
    });
  }
  await page.reload();
  await page.locator("#identity-notice").waitFor({ state: "visible" });
  const persisted = await api("");
  for (const anchor of anchors)
    assert(
      persisted.identity_anchors.some(
        (a) => JSON.stringify(a) === JSON.stringify(anchor),
      ),
    );
  const started = page.waitForResponse((r) =>
    r.url().endsWith("/identity/rebuild"),
  );
  await page.locator("#rebuild-identities").click();
  assert.equal((await started).status(), 202);
  const deadline = Date.now() + 20 * 60 * 1000;
  let current;
  do {
    await new Promise((resolve) => setTimeout(resolve, 3000));
    current = await api("");
    console.log(`${current.job.state}: ${current.job.message}`);
    assert(
      !["error", "cancelled"].includes(current.job.state),
      current.job.message,
    );
    assert(Date.now() < deadline, "Identity rebuild timed out");
  } while (current.job.state !== "done");
  assert.equal(current.identity_dirty, false);
  assert.notEqual(current.generation, initialSession.generation);
  const after = await api("/results");
  for (const anchor of anchors) {
    const row = after.tracking.find(
      (r) =>
        r.frame_number === anchor.frame_number &&
        r.roster_id === anchor.player_id,
    );
    assert(row && row.raw_track_id === anchor.raw_track_id);
    assert.equal(row.identity_method, "manual_anchor");
  }
  const frames = new Map();
  for (const row of after.tracking) {
    const ids = frames.get(row.frame_number) ?? new Set();
    assert(!ids.has(row.roster_id), "Duplicate player in one frame");
    ids.add(row.roster_id);
    assert(ids.size <= 6);
    frames.set(row.frame_number, ids);
  }
  assert(
    (
      await page.request.get(
        `${base}/api/videos/${session}/files/player_tracking.csv`,
      )
    ).ok(),
  );
  await page.reload();
  await page.locator("#result-video").waitFor({ state: "visible" });
  await page.waitForFunction(
    () => document.querySelector("#result-video").readyState >= 2,
  );
  assert.deepEqual(errors, []);
  await writeFile(
    "output/browser-tests/identity-report.json",
    JSON.stringify(
      {
        session,
        anchors,
        before: audit(before),
        after: audit(after),
        generation: current.generation,
        passed: true,
      },
      null,
      2,
    ),
  );
  console.log(
    "Identity browser test passed: corrections, persistence, rebuild, six-player exclusivity, exports and video.",
  );
} finally {
  await browser.close();
}
