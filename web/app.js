const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const state = {
  session: null,
  view: "setup",
  tool: "corners",
  frame: 0,
  corners: [],
  net: [],
  lines: [],
  preview: [],
  selected: [],
  jerseys: ["", "", "", "", "", ""],
  results: null,
  tab: "contacts",
  measurement: [],
  ballPoint: null,
  identityCandidates: [],
  identitySelection: null,
  events: [],
  poll: null,
};
const colors = [
  "#087b65",
  "#a6476c",
  "#4e72b0",
  "#c08b14",
  "#a55436",
  "#7067a1",
];
const canvas = $("#overlay"),
  context = canvas.getContext("2d"),
  video = $("#result-video");
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const icons = () => window.lucide?.createIcons();
const fmt = (value, digits = 1) =>
  value == null || !Number.isFinite(Number(value))
    ? "N/A"
    : Number(value).toFixed(digits);
const timestamp = (seconds) =>
  `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${(seconds % 60).toFixed(2).padStart(5, "0")}`;
const url = (path) => `/api/videos/${state.session.id}${path}`;
function error(message) {
  $("#error span").textContent = message;
  $("#error").hidden = false;
  icons();
}
const safe =
  (fn) =>
  async (...args) => {
    try {
      await fn(...args);
    } catch (e) {
      error(e.message);
    }
  };
async function api(path, method = "GET", data) {
  const response = await fetch(path, {
    method,
    headers: data ? { "Content-Type": "application/json" } : {},
    body: data ? JSON.stringify(data) : undefined,
  });
  const result = await response
    .json()
    .catch(() => ({ detail: "The server returned an unreadable response." }));
  if (!response.ok)
    throw new Error(
      typeof result.detail === "string"
        ? result.detail
        : result.detail
            ?.map((d) => `${d.loc.slice(1).join(" ")}: ${d.msg}`)
            .join("; ") || "Request failed.",
    );
  return result;
}
function settings() {
  return {
    player_model: $("#player-model").value,
    tracker: $("#tracker").value,
    confidence: Number($("#confidence").value),
    ball_confidence: Number($("#ball-confidence").value),
    tiled_ball: $("#tiled-ball").checked,
    ball_backend: $("#ball-backend").value,
    duration_seconds: Number($("#duration").value),
    selected_player_id: Number($("#selected-player").value),
  };
}
function restoreSettings(s) {
  $("#selected-player").value = s.selected_player_id ?? 1;
  $("#player-model").value = s.player_model;
  $("#tracker").value = s.tracker;
  $("#confidence").value = s.confidence;
  $("#ball-confidence").value = s.ball_confidence;
  $("#tiled-ball").checked = s.tiled_ball;
  $("#ball-backend").value = s.ball_backend || "temporal";
  $("#duration").value = s.duration_seconds;
  updateThresholds();
}
function updateThresholds() {
  const temporal = $("#ball-backend").value === "temporal";
  $("#ball-confidence").min = temporal ? "0.5" : "0.05";
  if (temporal && Number($("#ball-confidence").value) < 0.5)
    $("#ball-confidence").value = "0.5";
  $("#tiled-ball").disabled = temporal;
  for (const name of ["confidence", "ball-confidence"])
    $(`#${name}-value`).textContent = Number($(`#${name}`).value).toFixed(2);
}
function near(r) {
  return (
    r.court_x_m != null &&
    r.court_x_m >= -0.75 &&
    r.court_x_m <= 9.75 &&
    r.court_y_m >= -1.5 &&
    r.court_y_m <= 9
  );
}
function frameRows() {
  return state.preview.filter((r) => r.frame_number === state.frame);
}
function progress(job) {
  const busy = ["running", "queued"].includes(job.state);
  $("#job").hidden = !busy;
  $("#job-message").textContent = job.message;
  $("#job-progress").value = job.progress;
  $("#job-percent").textContent = `${Math.round(job.progress * 100)}%`;
  for (const id of [
    "save-calibration",
    "run-preview",
    "lock-roster",
    "run-analysis",
    "new-video",
    "save-identity",
    "delete-identity",
    "rebuild-identities",
  ])
    $(`#${id}`).disabled = busy;
  $$(".settings input,.settings select").forEach((el) => (el.disabled = busy));
  if (!busy) updateThresholds();
}
async function pollJob() {
  clearTimeout(state.poll);
  state.session = await api(url(""));
  progress(state.session.job);
  if (["running", "queued"].includes(state.session.job.state)) {
    state.poll = setTimeout(safe(pollJob), 900);
    return;
  }
  if (state.session.job.state === "error")
    throw new Error(state.session.job.message);
  if (state.session.job.state === "cancelled") return;
  if (state.session.job.kind === "preview" && state.session.has_preview) {
    state.preview = await api(url("/preview"));
    state.selected = [];
    await showView("roster");
    const frames = [
      ...new Set(state.preview.filter(near).map((r) => r.frame_number)),
    ];
    const best =
      frames.find(
        (f) =>
          state.preview.filter((r) => r.frame_number === f && near(r)).length >=
          6,
      ) ?? frames[0];
    if (best != null) await loadFrame(best);
  }
  if (
    ["analysis", "repair"].includes(state.session.job.kind) &&
    state.session.has_results
  ) {
    state.results = await api(url("/results"));
    prepareResults();
    await showView("analysis");
  }
}
async function upload(file) {
  if (!file) return;
  if (!/\.(mp4|mov|avi|mkv)$/i.test(file.name))
    throw new Error("Use an MP4, MOV, AVI or MKV video.");
  if (file.size > 2 * 1024 ** 3)
    throw new Error("Video exceeds the 2 GB limit.");
  clearTimeout(state.poll);
  $("#upload-progress").hidden = false;
  $("#upload-button").disabled = true;
  $("#error").hidden = true;
  const form = new FormData();
  form.append("file", file);
  try {
    const session = await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/videos");
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable)
          $("#upload-progress").value = (100 * e.loaded) / e.total;
      };
      xhr.onload = () => {
        let response;
        try {
          response = JSON.parse(xhr.responseText);
        } catch {
          return reject(new Error("Upload failed. Check the server terminal."));
        }
        xhr.status === 201
          ? resolve(response)
          : reject(new Error(response.detail || "Upload failed."));
      };
      xhr.onerror = () => reject(new Error("Cannot reach the server."));
      xhr.send(form);
    });
    await adoptSession(session);
  } finally {
    $("#upload-button").disabled = false;
    $("#upload-progress").hidden = true;
  }
}
async function adoptSession(session) {
  state.session = session;
  state.results = null;
  state.preview = [];
  state.selected = session.roster?.track_ids ?? [];
  state.jerseys = session.roster?.jerseys ?? ["", "", "", "", "", ""];
  state.corners = session.calibration?.corners ?? [];
  state.net = session.calibration?.net_points ?? [];
  state.lines = session.court_lines ?? [];
  localStorage.setItem("volleyball-session", session.id);
  history.replaceState(null, "", `/?video=${session.id}`);
  $("#clip-name").textContent = session.name;
  const m = session.metadata;
  $("#clip-meta").textContent =
    `${m.width} x ${m.height} / ${fmt(m.fps)} fps / ${timestamp(m.duration_seconds)}`;
  $("#viewer").style.aspectRatio = `${m.width}/${m.height}`;
  canvas.width = m.width;
  canvas.height = m.height;
  $("#frame-slider").max = m.frame_count - 1;
  $("#frame-number").max = m.frame_count - 1;
  $("#upload-zone").hidden = true;
  $("#workspace").hidden = false;
  $("#bundle").hidden = true;
  restoreSettings(session.settings);
  $("#net-height").value = session.calibration?.net_height_m ?? 2.43;
  if (session.has_preview) state.preview = await api(url("/preview"));
  if (session.has_results) {
    state.results = await api(url("/results"));
    prepareResults();
  }
  await showView(
    state.results ? "analysis" : session.roster ? "roster" : "setup",
  );
  await loadFrame(
    session.roster?.frame_number ?? session.calibration?.frame_number ?? 0,
  );
  progress(session.job);
  if (["queued", "running"].includes(session.job.state)) await pollJob();
}
async function showView(view) {
  if (!state.session) return;
  state.view = view;
  const labels = {
    setup: ["01 / COURT CALIBRATION", "Court setup"],
    roster: ["02 / NEAR-SIDE TEAM", "Lock your six players"],
    analysis: ["03 / ANALYSIS & REVIEW", "Match analysis"],
  };
  $("#view-eyebrow").textContent = labels[view][0];
  $("#view-title").textContent = labels[view][1];
  $$("[data-view]").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === view);
    b.disabled =
      b.dataset.view === "roster"
        ? !state.session.calibration
        : b.dataset.view === "analysis"
          ? !state.results
          : false;
  });
  $("#calibration-status").textContent = state.session.calibration
    ? "Court calibrated"
    : "Not calibrated";
  $("#calibration-status").classList.toggle(
    "ready",
    !!state.session.calibration,
  );
  $("#calibration-inspector").hidden = view !== "setup";
  $("#roster-inspector").hidden = view !== "roster";
  $("#selected-player-wrap").hidden =
    view === "setup" || (view === "roster" && !state.session.roster);
  $("#coordinate-fallback").hidden = view !== "setup";
  $("#results-section").hidden = view !== "analysis";
  $("#quality").hidden = view !== "analysis";
  $("#save-calibration").hidden = view !== "setup";
  $("#run-preview").hidden = view !== "roster" || state.preview.length > 0;
  $("#lock-roster").hidden =
    view !== "roster" || !state.preview.length || !!state.session.roster;
  $("#run-analysis").hidden = view !== "roster" || !state.session.roster;
  $$('[data-tool="corners"],[data-tool="net"]').forEach(
    (b) => (b.hidden = view !== "setup"),
  );
  $$(
    '[data-tool="measure"],[data-tool="label"],[data-tool="playback"],[data-tool="identity"]',
  ).forEach((b) => (b.hidden = view !== "analysis"));
  $("#tools").hidden = view === "roster";
  $("#refresh-preview").hidden = view !== "roster" || !state.preview.length;
  $(".icon-actions").hidden = view === "roster";
  $("#frame-slider").min =
    view === "roster" && state.preview.length
      ? Math.min(...state.preview.map((r) => r.frame_number))
      : 0;
  $("#frame-slider").max =
    view === "roster" && state.preview.length
      ? Math.max(...state.preview.map((r) => r.frame_number))
      : state.session.metadata.frame_count - 1;
  if (view === "analysis") {
    video.src = url("/files/annotated_video.mp4");
    video.hidden = false;
    $("#frame-image").hidden = true;
    canvas.classList.add("playing");
    state.tool = "playback";
    video.currentTime = state.frame / state.session.metadata.fps;
  } else {
    video.pause();
    video.hidden = true;
    $("#frame-image").hidden = false;
    canvas.classList.remove("playing");
    state.tool = view === "roster" ? "roster" : "corners";
  }
  updateTools();
  renderRoster();
  draw();
  icons();
}
let frameRequest = 0;
async function loadFrame(number) {
  if (!state.session) return;
  number = Math.round(
    Math.max(0, Math.min(state.session.metadata.frame_count - 1, number)),
  );
  const request = ++frameRequest;
  if (
    state.view === "roster" &&
    number !== state.frame &&
    !state.session.roster
  ) {
    state.selected = [];
    state.jerseys = ["", "", "", "", "", ""];
  }
  state.frame = number;
  state.identityCandidates = [];
  state.identitySelection = null;
  $("#save-identity").disabled = true;
  $("#frame-number").value = number;
  $("#frame-slider").value = number;
  $("#time-label").textContent = timestamp(number / state.session.metadata.fps);
  $("#frame-badge").textContent = `Frame ${number}`;
  if (state.tool === "playback") {
    video.currentTime = number / state.session.metadata.fps;
    drawMap();
    return;
  }
  const image = new Image();
  image.src = url(`/frame?number=${number}`);
  await new Promise((resolve, reject) => {
    image.onload = resolve;
    image.onerror = () => reject(new Error("This frame could not be loaded."));
  });
  if (request !== frameRequest) return;
  $("#frame-image").src = image.src;
  if (state.tool === "identity") {
    const candidates = await api(url(`/candidates?number=${number}`));
    if (request !== frameRequest) return;
    state.identityCandidates = candidates.filter(
      (r) =>
        r.court_x_m != null &&
        r.court_x_m >= -2 &&
        r.court_x_m <= 11 &&
        r.court_y_m >= -3 &&
        r.court_y_m <= 18,
    );
  }
  state.measurement = [];
  state.ballPoint = null;
  renderRoster();
  draw();
}
function updateTools() {
  const busy = ["running", "queued"].includes(state.session?.job?.state);
  $("#identity-controls").hidden = state.tool !== "identity";
  $("#identity-notice").hidden =
    state.view !== "analysis" || !state.session?.identity_dirty;
  const anchors = state.session?.identity_anchors ?? [];
  $("#identity-count").textContent =
    `Identity changes pending (${anchors.length} anchors). Results show the previous analysis.`;
  $("#save-identity").disabled = busy || state.identitySelection == null;
  $("#delete-identity").disabled =
    busy ||
    !anchors.some(
      (a) =>
        a.frame_number === state.frame &&
        a.player_id === $("#identity-player").value,
    );
  $("#rebuild-identities").disabled = busy;
  $("#identity-history").innerHTML =
    '<option value="">Choose correction</option>' +
    anchors
      .map(
        (a) =>
          `<option value="${a.frame_number}/${a.player_id}">${a.player_id} / frame ${a.frame_number}</option>`,
      )
      .join("");
  $$("[data-tool]").forEach((b) =>
    b.classList.toggle("active", b.dataset.tool === state.tool),
  );
  $("#measurement-controls").hidden = !["measure", "label"].includes(
    state.tool,
  );
  $("#measurement-player").parentElement.hidden = state.tool === "label";
  $("#measurement-action").parentElement.hidden = state.tool === "label";
  $("#label-radius-wrap").hidden = state.tool !== "label";
  $("#ball-absent").hidden = state.tool !== "label";
  $("#save-measurement").innerHTML =
    state.tool === "label"
      ? '<i data-lucide="check"></i>Save ball label'
      : '<i data-lucide="check"></i>Save contact';
  const cornerNames = [
    "Near left corner",
    "Near right corner",
    "Far right corner",
    "Far left corner",
  ];
  $("#point-status").textContent =
    state.tool === "corners"
      ? (cornerNames[state.corners.length] ?? "Four corners selected")
      : state.tool === "net"
        ? state.net.length === 0
          ? "Net tape at left sideline"
          : state.net.length === 1
            ? "Net tape at right sideline"
            : "Net endpoints selected"
        : state.tool === "roster"
          ? `${state.selected.length} / 6 players selected`
          : state.tool === "measure"
            ? state.measurement.length === 0
              ? "Ball contact point"
              : state.measurement.length === 1
                ? "Ground point directly below ball"
                : "Contact points selected"
            : state.tool === "label"
              ? "Ball centre"
              : state.tool === "identity"
                ? state.identitySelection == null
                  ? "Player identity"
                  : `${$("#identity-player").value} / detection ${state.identitySelection}`
                : "Annotated video";
  $$("#corner-list li").forEach((li, i) =>
    li.classList.toggle("marked", i < state.corners.length),
  );
  $("#lock-roster").disabled = state.selected.length !== 6;
  $("#save-calibration").disabled = state.corners.length !== 4;
  icons();
}
function pointAt(event) {
  const r = canvas.getBoundingClientRect();
  return [
    ((event.clientX - r.left) / r.width) * canvas.width,
    ((event.clientY - r.top) / r.height) * canvas.height,
  ];
}
function marker(point, label, color) {
  const scale = canvas.width / 1100;
  context.fillStyle = color;
  context.beginPath();
  context.arc(...point, 6 * scale, 0, Math.PI * 2);
  context.fill();
  context.font = `${16 * scale}px Arial`;
  context.fillStyle = "#fff";
  context.strokeStyle = "#10241e";
  context.lineWidth = 3 * scale;
  context.strokeText(label, point[0] + 9 * scale, point[1] - 9 * scale);
  context.fillText(label, point[0] + 9 * scale, point[1] - 9 * scale);
}
function draw() {
  context.clearRect(0, 0, canvas.width, canvas.height);
  const scale = canvas.width / 1100;
  if (state.view === "analysis" && state.results && state.tool !== "identity") {
    const row = state.trackingFrames
      ?.get(state.frame)
      ?.find((r) => r.track_id === Number($("#selected-player").value));
    if (row) {
      context.strokeStyle = "#54efa7";
      context.lineWidth = 4 * scale;
      context.strokeRect(
        row.bbox_x1,
        row.bbox_y1,
        row.bbox_x2 - row.bbox_x1,
        row.bbox_y2 - row.bbox_y1,
      );
    }
  }
  context.lineWidth = 2.5 * scale;
  context.strokeStyle = "#68e8af";
  state.lines.forEach((line) => {
    context.beginPath();
    context.moveTo(...line[0]);
    context.lineTo(...line[1]);
    context.stroke();
  });
  if (state.view === "setup") {
    state.corners.forEach((p, i) => marker(p, String(i + 1), "#12bc91"));
    state.net.forEach((p, i) => marker(p, `Net ${i + 1}`, "#ec852b"));
  }
  if (state.view === "roster") {
    for (const r of frameRows()) {
      const n = near(r),
        slot = state.selected.indexOf(r.track_id);
      context.strokeStyle =
        slot >= 0 ? colors[slot] : n ? "#3fe1a8" : "#a8aaa9";
      context.lineWidth = (slot >= 0 ? 4 : 2) * scale;
      context.strokeRect(
        r.bbox_x1,
        r.bbox_y1,
        r.bbox_x2 - r.bbox_x1,
        r.bbox_y2 - r.bbox_y1,
      );
      marker(
        [r.bbox_x1, r.bbox_y1],
        slot >= 0 ? `P${slot + 1}` : `ID ${r.track_id}`,
        context.strokeStyle,
      );
    }
  }
  if (state.tool === "identity") {
    for (const r of state.identityCandidates) {
      const selected = r.track_id === state.identitySelection;
      const saved = (state.session.identity_anchors ?? []).find(
        (a) => a.frame_number === state.frame && a.raw_track_id === r.track_id,
      );
      context.strokeStyle = selected
        ? "#f0b92d"
        : saved
          ? "#54efa7"
          : "#70ccec";
      context.lineWidth = (selected ? 4 : 2) * scale;
      context.strokeRect(
        r.bbox_x1,
        r.bbox_y1,
        r.bbox_x2 - r.bbox_x1,
        r.bbox_y2 - r.bbox_y1,
      );
      if (selected || saved) {
        marker(
          [r.bbox_x1, r.bbox_y1],
          selected ? $("#identity-player").value : saved.player_id,
          context.strokeStyle,
        );
      }
    }
  }
  state.measurement.forEach((p, i) =>
    marker(p, i ? "Ground" : "Ball", i ? "#12bc91" : "#ec852b"),
  );
  if (state.ballPoint) marker(state.ballPoint, "Ball", "#ec852b");
  updateTools();
  drawMap();
}
function renderRoster() {
  $("#roster-count").textContent = `${state.selected.length} / 6`;
  $("#roster-list").innerHTML = Array.from(
    { length: 6 },
    (_, i) =>
      `<div class="roster-row"><b>P${i + 1}</b><span>${state.selected[i] != null ? `Raw ID ${state.selected[i]}` : "Unassigned"}</span><input data-jersey="${i}" aria-label="Jersey number for P${i + 1}" placeholder="Jersey" maxlength="12" value="${esc(state.jerseys[i])}" ${state.session?.roster ? "disabled" : ""}></div>`,
  ).join("");
}
function drawMap() {
  const ctx = $("#court-map").getContext("2d");
  ctx.clearRect(0, 0, 360, 540);
  const project = (x, y) => [60 + x * 26.6667, 510 - y * 26.6667];
  ctx.fillStyle = "#e9f0ea";
  ctx.fillRect(60, 30, 240, 480);
  ctx.fillStyle = "#d7eade";
  ctx.fillRect(60, 270, 240, 240);
  ctx.strokeStyle = "#7b9c86";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(60, 30, 240, 480);
  [6, 9, 12].forEach((y) => {
    ctx.beginPath();
    ctx.moveTo(...project(0, y));
    ctx.lineTo(...project(9, y));
    ctx.lineWidth = y === 9 ? 3 : 1;
    ctx.stroke();
  });
  ctx.font = "11px Arial";
  ctx.fillStyle = "#6d8376";
  ctx.textAlign = "center";
  ctx.fillText("FAR SIDE", 180, 18);
  ctx.fillText("NEAR SIDE", 180, 530);
  const dots = state.results
    ? (state.trackingFrames?.get(state.frame) ?? [])
    : state.view === "roster"
      ? frameRows().filter((r) => state.selected.includes(r.track_id))
      : [];
  if (state.results) {
    for (let slot = 1; slot <= 6; slot++) {
      const trail = [];
      for (let f = Math.max(0, state.frame - 89); f <= state.frame; f++) {
        const row = state.trackingFrames
          ?.get(f)
          ?.find((r) => r.track_id === slot);
        if (row) trail.push(row);
      }
      ctx.strokeStyle = colors[slot - 1] + "55";
      ctx.lineWidth = 2;
      ctx.beginPath();
      let previous = null;
      trail.forEach((r) => {
        if (!Number.isFinite(r.court_x_m) || !Number.isFinite(r.court_y_m))
          return;
        const p = project(r.court_x_m, r.court_y_m);
        if (previous && r.frame_number - previous < 8) ctx.lineTo(...p);
        else ctx.moveTo(...p);
        previous = r.frame_number;
      });
      ctx.stroke();
    }
  }
  for (const r of dots) {
    if (!Number.isFinite(r.court_x_m) || !Number.isFinite(r.court_y_m))
      continue;
    const slot = state.results
      ? r.track_id - 1
      : state.selected.indexOf(r.track_id);
    const p = project(r.court_x_m, r.court_y_m);
    ctx.fillStyle = colors[slot] ?? colors[0];
    ctx.beginPath();
    ctx.arc(...p, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.font = "10px Arial";
    ctx.fillText(String(slot + 1), p[0], p[1] + 3);
  }
  const ball = state.ballFrames?.get(state.frame);
  if (state.results) {
    ctx.beginPath();
    ctx.strokeStyle = "#dc671e";
    ctx.lineWidth = 2;
    let previous = null;
    for (let f = Math.max(0, state.frame - 45); f <= state.frame; f++) {
      const b = state.ballFrames?.get(f);
      if (
        !b ||
        b.court_x_m < 0 ||
        b.court_x_m > 9 ||
        b.court_y_m < 0 ||
        b.court_y_m > 18
      ) {
        previous = null;
        continue;
      }
      const p = project(b.court_x_m, b.court_y_m);
      if (previous != null && f - previous < 8) ctx.lineTo(...p);
      else ctx.moveTo(...p);
      previous = f;
    }
    ctx.stroke();
  }
  if (
    ball &&
    ball.court_x_m >= 0 &&
    ball.court_x_m <= 9 &&
    ball.court_y_m >= 0 &&
    ball.court_y_m <= 18
  ) {
    const p = project(ball.court_x_m, ball.court_y_m);
    ctx.fillStyle = "#dc671e";
    ctx.beginPath();
    ctx.arc(...p, 5, 0, Math.PI * 2);
    ctx.fill();
  }
}
function prepareResults() {
  const r = state.results;
  state.trackingFrames = new Map();
  for (const row of r.tracking) {
    if (!state.trackingFrames.has(row.frame_number))
      state.trackingFrames.set(row.frame_number, []);
    state.trackingFrames.get(row.frame_number).push(row);
  }
  populateTrackingGaps();
  state.ballFrames = new Map(
    r.ball.map((b) => [
      b.frame_number,
      {
        ...b,
        court_x_m: b.world_x_m ?? b.court_x_m,
        court_y_m: b.world_y_m ?? b.court_y_m,
      },
    ]),
  );
  $("#bundle").href = url("/bundle");
  $("#bundle").hidden = false;
  const distance = r.players.reduce((sum, p) => sum + (p.distance_m || 0), 0),
    coverage = r.players.reduce((sum, p) => sum + (p.coverage_pct || 0), 0) / 6;
  $("#metric-strip").innerHTML =
    `<div><span>Team distance estimate</span><strong>${fmt(distance)}<small>m</small></strong></div><div><span>Mean player coverage</span><strong>${fmt(coverage, 0)}<small>%</small></strong></div><div><span>Contact candidates</span><strong>${r.contacts.length}<small>review required</small></strong></div><div><span>Detected ball frames</span><strong>${r.ball.length}</strong></div>`;
  $("#quality-content").innerHTML =
    r.players
      .map(
        (p) =>
          `<div class="coverage-bar"><b>${esc(p.roster_id)}</b><span>${fmt(p.coverage_pct, 0)}% coverage</span></div>`,
      )
      .join("") +
    r.warnings.map((w) => `<p class="quality-note">${esc(w)}</p>`).join("") +
    `<p class="quality-note">Ball benchmark: ${r.evaluation.reviewed_frames} reviewed frames. Precision ${r.evaluation.precision == null ? "N/A" : fmt(r.evaluation.precision * 100, 0) + "%"}, recall ${r.evaluation.recall == null ? "N/A" : fmt(r.evaluation.recall * 100, 0) + "%"} at ${r.evaluation.tolerance_px}px. This is not a representative test set.</p>`;
  const lowCoverage = r.players.filter((p) => p.coverage_pct < 80);
  $("#quality summary").textContent = lowCoverage.length
    ? `Low coverage: ${lowCoverage.map((p) => p.roster_id).join(", ")}`
    : "Evidence & coverage";
  renderTable();
  icons();
}
function renderTable() {
  if (!state.results) return;
  const r = state.results;
  if (state.tab === "contacts") {
    if (!r.contacts.length) {
      $("#results-table").innerHTML =
        '<p class="empty-table">No confident contact candidates. Reviewed events can still be added from the video.</p>';
      return;
    }
    $("#results-table").innerHTML =
      "<table><thead><tr><th>Time</th><th>Player</th><th>Contact candidate</th><th>Height estimate</th><th>Stat event</th><th>Reviewed</th><th>Evidence</th></tr></thead><tbody>" +
      r.contacts
        .map(
          (c) =>
            `<tr><td><button data-seek="${c.frame_number}" title="Go to contact">${timestamp(c.timestamp_seconds)}<i data-lucide="play"></i></button></td><td><select data-contact-player="${esc(c.id)}" aria-label="Contact player">${Array.from({ length: 6 }, (_, i) => `<option ${c.player_id === `P${i + 1}` ? "selected" : ""}>P${i + 1}</option>`).join("")}</select></td><td>${esc(c.action_guess)}</td><td>${c.contact_height_estimate_m == null ? "N/A" : fmt(c.contact_height_estimate_m, 2) + " m"}</td><td><select data-contact-event="${esc(c.id)}" aria-label="Stat event"><option value="">Unclassified</option>${state.events.map((e) => `<option ${c.Event === e ? "selected" : ""}>${esc(e)}</option>`).join("")}</select></td><td><input data-contact-reviewed="${esc(c.id)}" type="checkbox" aria-label="Reviewed contact" ${c.Reviewed ? "checked" : ""}></td><td title="${esc(c.confidence_note)}">${c.height_reprojection_error_px != null ? fmt(c.height_reprojection_error_px, 1) + " px fit" : c.action_guess === "Manual stat event" ? "Manual" : "Candidate"}</td></tr>`,
        )
        .join("") +
      "</tbody></table>";
  } else if (state.tab === "movement") {
    $("#results-table").innerHTML = table(
      r.players,
      [
        "roster_id",
        "frames",
        "coverage_pct",
        "time_s",
        "distance_m",
        "avg_speed_mps",
        "raw_track_ids_seen",
      ],
      [
        "Player",
        "Frames",
        "Coverage %",
        "Tracked seconds",
        "Distance (m)",
        "Average speed (m/s)",
        "Raw IDs seen",
      ],
    );
  } else if (state.tab === "stats") {
    const keys = [
      "Player",
      "Kills",
      "Attack errors",
      "Attack attempts",
      "Hitting percentage",
      "Serve attempts",
      "Aces",
      "Service errors",
      "Assists",
      "Digs",
      "Solo blocks",
      "Block assists",
    ];
    $("#results-table").innerHTML = table(r.stat_sheet, keys, keys);
  } else {
    const files = {
      "annotated_video.mp4": "Annotated H.264 video",
      "player_tracking.csv": "Player observations",
      "team_players.csv": "Movement estimates",
      "ball_tracking.csv": "Ball trajectory",
      "ball_contacts.csv": "Reviewed contacts",
      "reviewed_stat_sheet.csv": "Volleyball stat sheet",
      "top_down_court.png": "Court movement map",
    };
    $("#results-table").innerHTML =
      '<div class="export-list">' +
      Object.entries(files)
        .map(
          ([f, label]) =>
            `<a href="${url("/files/" + f)}"><i data-lucide="file-down"></i><span>${label}</span>${f.endsWith(".csv") ? "CSV" : f.endsWith(".png") ? "PNG" : "MP4"}</a>`,
        )
        .join("") +
      `<a href="${url("/files/ball_labels.csv")}"><i data-lucide="file-down"></i><span>Human ball labels</span>CSV</a></div>`;
  }
  icons();
}
function table(rows, keys, labels) {
  return `<table><thead><tr>${labels.map((l) => `<th>${esc(l)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${keys.map((k) => `<td>${esc(r[k] ?? "N/A")}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
async function saveReview(id) {
  const c = state.results.contacts.find((c) => c.id === id);
  state.results.stat_sheet = await api(url("/review"), "PUT", {
    id,
    player_id: c.player_id,
    event: c.Event || "",
    reviewed: !!c.Reviewed,
  });
}
$("#upload-button").onclick = () => $("#video-file").click();
$("#video-file").onchange = safe((e) => upload(e.target.files[0]));
$("#upload-zone").ondragover = (e) => {
  e.preventDefault();
  $("#upload-zone").classList.add("drag");
};
$("#upload-zone").ondragleave = () =>
  $("#upload-zone").classList.remove("drag");
$("#upload-zone").ondrop = safe((e) => {
  e.preventDefault();
  $("#upload-zone").classList.remove("drag");
  return upload(e.dataTransfer.files[0]);
});
$("#new-video").onclick = () => {
  if (state.session && ["running", "queued"].includes(state.session.job.state))
    return;
  clearTimeout(state.poll);
  video.pause();
  state.session = null;
  state.results = null;
  state.preview = [];
  localStorage.removeItem("volleyball-session");
  history.replaceState(null, "", "/");
  $("#workspace").hidden = true;
  $("#upload-zone").hidden = false;
  $("#bundle").hidden = true;
  $("#error").hidden = true;
  $("#job").hidden = true;
  $("#clip-name").textContent = "No video selected";
  $("#clip-meta").textContent = "Back-view, fixed-camera footage";
  $("#view-title").textContent = "Court setup";
  $("#calibration-status").textContent = "Not calibrated";
  $("#calibration-status").classList.remove("ready");
  state.view = "setup";
  $("#view-eyebrow").textContent = "01 / COURT CALIBRATION";
  $$("[data-view]").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === "setup");
    b.disabled = b.dataset.view !== "setup";
  });
  $("#video-file").value = "";
};
$("#dismiss-error").onclick = () => ($("#error").hidden = true);
$$("[data-view]").forEach(
  (b) => (b.onclick = safe(() => showView(b.dataset.view))),
);
$$("[data-tool]").forEach(
  (b) =>
    (b.onclick = safe(async () => {
      state.tool = b.dataset.tool;
      if (state.tool === "playback") {
        video.hidden = false;
        $("#frame-image").hidden = true;
        canvas.classList.add("playing");
        state.measurement = [];
        state.ballPoint = null;
        await loadFrame(state.frame);
        draw();
        return;
      }
      video.pause();
      video.hidden = true;
      $("#frame-image").hidden = false;
      canvas.classList.remove("playing");
      state.measurement = [];
      state.ballPoint = null;
      await loadFrame(state.frame);
      updateTools();
    })),
);
$("#frame-slider").onchange = safe((e) => loadFrame(Number(e.target.value)));
$("#frame-number").onchange = safe((e) => loadFrame(Number(e.target.value)));
$("#previous-frame").onclick = safe(() => loadFrame(state.frame - 1));
$("#next-frame").onclick = safe(() => loadFrame(state.frame + 1));
$("#confidence").oninput = updateThresholds;
$("#ball-confidence").oninput = updateThresholds;
$("#ball-backend").onchange = updateThresholds;
canvas.onclick = safe((e) => {
  const p = pointAt(e);
  if (state.tool === "corners" && state.corners.length < 4) {
    state.corners.push(p);
    state.lines = [];
  } else if (state.tool === "net" && state.net.length < 2) state.net.push(p);
  else if (state.tool === "measure" && state.measurement.length < 2)
    state.measurement.push(p);
  else if (state.tool === "label") state.ballPoint = p;
  else if (state.tool === "identity") {
    const hits = state.identityCandidates
      .filter(
        (r) =>
          p[0] >= r.bbox_x1 &&
          p[0] <= r.bbox_x2 &&
          p[1] >= r.bbox_y1 &&
          p[1] <= r.bbox_y2,
      )
      .sort(
        (a, b) =>
          (a.bbox_x2 - a.bbox_x1) * (a.bbox_y2 - a.bbox_y1) -
          (b.bbox_x2 - b.bbox_x1) * (b.bbox_y2 - b.bbox_y1),
      );
    const current = hits.findIndex((r) => r.track_id === state.identitySelection);
    state.identitySelection = hits.length ? hits[(current + 1) % hits.length].track_id : null;
  } else if (state.tool === "roster" && !state.session.roster) {
    const hit = frameRows()
      .filter(
        (r) =>
          near(r) &&
          p[0] >= r.bbox_x1 &&
          p[0] <= r.bbox_x2 &&
          p[1] >= r.bbox_y1 &&
          p[1] <= r.bbox_y2,
      )
      .sort(
        (a, b) =>
          (a.bbox_x2 - a.bbox_x1) * (a.bbox_y2 - a.bbox_y1) -
          (b.bbox_x2 - b.bbox_x1) * (b.bbox_y2 - b.bbox_y1),
      )[0];
    if (hit) {
      const index = state.selected.indexOf(hit.track_id);
      if (index >= 0) state.selected.splice(index, 1);
      else if (state.selected.length < 6) state.selected.push(hit.track_id);
    }
  }
  renderRoster();
  draw();
});
$("#roster-list").oninput = (e) => {
  if (e.target.dataset.jersey != null)
    state.jerseys[Number(e.target.dataset.jersey)] = e.target.value;
};
$("#undo").onclick = () => {
  if (state.tool === "corners") {
    state.corners.pop();
    state.lines = [];
  } else if (state.tool === "net") state.net.pop();
  else if (state.tool === "measure") state.measurement.pop();
  else state.ballPoint = null;
  draw();
};
$("#reset-points").onclick = () => {
  if (state.tool === "corners") {
    state.corners = [];
    state.lines = [];
  } else if (state.tool === "net") state.net = [];
  else if (state.tool === "measure") state.measurement = [];
  else state.ballPoint = null;
  draw();
};
$("#save-calibration").onclick = safe(async () => {
  const c = {
    frame_number: state.frame,
    corners: state.corners,
    net_points: state.net,
    net_height_m: Number($("#net-height").value),
  };
  const result = await api(url("/calibration"), "PUT", c);
  state.lines = result.lines;
  state.session.calibration = c;
  state.session.roster = null;
  state.results = null;
  state.preview = [];
  draw();
  await showView("roster");
});
$("#run-preview").onclick = safe(async () => {
  const job = await api(url("/jobs/preview"), "POST", settings());
  state.results = null;
  state.preview = [];
  state.selected = [];
  state.session.roster = null;
  $("#bundle").hidden = true;
  state.session.job = job;
  progress(job);
  await pollJob();
});
$("#refresh-preview").onclick = $("#run-preview").onclick;
$("#lock-roster").onclick = safe(async () => {
  state.session.roster = await api(url("/roster"), "PUT", {
    frame_number: state.frame,
    track_ids: state.selected,
    jerseys: state.jerseys,
  });
  await showView("roster");
});
$("#run-analysis").onclick = safe(async () => {
  const job = await api(url("/jobs/analysis"), "POST", settings());
  state.session.job = job;
  progress(job);
  await pollJob();
});
$("#cancel-job").onclick = safe(() => api(url("/cancel"), "POST"));
$$("[data-tab]").forEach(
  (b) =>
    (b.onclick = () => {
      state.tab = b.dataset.tab;
      $$("[data-tab]").forEach((tab) =>
        tab.classList.toggle("active", tab === b),
      );
      renderTable();
    }),
);
$("#results-table").onclick = safe((e) => {
  const target = e.target.closest("[data-seek]");
  if (target) {
    state.tool = "playback";
    video.hidden = false;
    $("#frame-image").hidden = true;
    canvas.classList.add("playing");
    $("#measurement-controls").hidden = true;
    updateTools();
    return loadFrame(Number(target.dataset.seek));
  }
});
$("#results-table").onchange = safe(async (e) => {
  const target = e.target;
  let id =
    target.dataset.contactPlayer ??
    target.dataset.contactEvent ??
    target.dataset.contactReviewed;
  if (!id) return;
  const c = state.results.contacts.find((c) => c.id === id);
  if (target.dataset.contactPlayer) c.player_id = target.value;
  if (target.dataset.contactEvent) c.Event = target.value;
  if (target.dataset.contactReviewed) c.Reviewed = target.checked;
  await saveReview(id);
});
$("#save-measurement").onclick = safe(async () => {
  if (state.tool === "label") {
    if (!state.ballPoint) throw new Error("Select the visible ball centre.");
    await api(url("/labels"), "PUT", {
      frame_number: state.frame,
      visible: true,
      x: state.ballPoint[0],
      y: state.ballPoint[1],
      radius_px: Number($("#label-radius").value),
    });
  } else {
    if (state.measurement.length !== 2)
      throw new Error(
        "Select the ball and the ground point directly beneath it.",
      );
    await api(url("/measurements"), "POST", {
      frame_number: state.frame,
      player_id: $("#measurement-player").value,
      action: $("#measurement-action").value,
      ball_pixel: state.measurement[0],
      ground_pixel: state.measurement[1],
    });
  }
  state.results = await api(url("/results"));
  prepareResults();
  state.measurement = [];
  state.ballPoint = null;
  draw();
});
$("#ball-absent").onclick = safe(async () => {
  await api(url("/labels"), "PUT", {
    frame_number: state.frame,
    visible: false,
  });
  state.results = await api(url("/results"));
  prepareResults();
});
$("#coordinate-fallback").ontoggle = () => {
  if (!$("#coordinate-fallback").open) return;
  $("#coordinate-inputs").innerHTML = [
    "Near left",
    "Near right",
    "Far right",
    "Far left",
  ]
    .map(
      (n, i) =>
        `<label class="coordinate-point"><span>${n}</span><input data-coordinate="${i}-0" aria-label="${n} x" type="number" value="${Math.round(state.corners[i]?.[0] ?? 0)}"><input data-coordinate="${i}-1" aria-label="${n} y" type="number" value="${Math.round(state.corners[i]?.[1] ?? 0)}"></label>`,
    )
    .join("");
};
$("#apply-coordinates").onclick = () => {
  state.corners = Array.from({ length: 4 }, (_, i) => [
    Number($(`[data-coordinate="${i}-0"]`).value),
    Number($(`[data-coordinate="${i}-1"]`).value),
  ]);
  state.lines = [];
  draw();
};
$("#add-event").onclick = () => {
  $("#event-time").value = (state.frame / state.session.metadata.fps).toFixed(
    2,
  );
  $("#event-dialog").showModal();
};
$("#close-dialog").onclick = () => $("#event-dialog").close();
$("#event-form").onsubmit = safe(async (e) => {
  e.preventDefault();
  await api(url("/events"), "POST", {
    player_id: $("#event-player").value,
    event: $("#event-type").value,
    timestamp_seconds: Number($("#event-time").value),
  });
  state.results = await api(url("/results"));
  $("#event-dialog").close();
  prepareResults();
});
video.addEventListener("timeupdate", () => {
  if (state.tool !== "playback") return;
  state.frame = Math.min(
    state.session.metadata.frame_count - 1,
    Math.round(video.currentTime * state.session.metadata.fps),
  );
  $("#frame-number").value = state.frame;
  $("#frame-slider").value = state.frame;
  $("#time-label").textContent = timestamp(video.currentTime);
  $("#frame-badge").textContent = `Frame ${state.frame}`;
  draw();
});
$("#selected-player").onchange = () => draw();
function populateTrackingGaps() {
  const select = $("#identity-gaps");
  const player = $("#identity-player").value;
  const result = state.results;
  const frames = result.tracking
    .filter((row) => row.roster_id === player)
    .map((row) => row.frame_number)
    .sort((a, b) => a - b);
  let next = result.analysed_start_frame;
  const options = [];
  for (const frame of [...frames, result.analysed_end_frame]) {
    if (frame > next) {
      const seconds = (frame - next) / state.session.metadata.fps;
      options.push(new Option(`Frames ${next}-${frame - 1} (${seconds.toFixed(2)}s)`, String(next)));
    }
    next = Math.max(next, frame + 1);
  }
  select.replaceChildren(new Option(options.length ? "Choose a gap" : "No gaps", ""), ...options);
  select.disabled = !options.length;
}
$("#identity-player").onchange = () => {
  state.identitySelection = null;
  populateTrackingGaps();
  draw();
};
$("#identity-gaps").onchange = safe(async (e) => {
  if (e.target.value) await loadFrame(Number(e.target.value));
});
$("#save-identity").onclick = safe(async () => {
  if (state.identitySelection == null) return;
  state.session.identity_anchors = await api(url("/identity"), "PUT", {
    frame_number: state.frame,
    player_id: $("#identity-player").value,
    raw_track_id: state.identitySelection,
  });
  state.session.identity_dirty = true;
  draw();
});
$("#delete-identity").onclick = safe(async () => {
  state.session.identity_anchors = await api(
    url(
      `/identity?frame_number=${state.frame}&player_id=${$("#identity-player").value}`,
    ),
    "DELETE",
  );
  state.session.identity_dirty = true;
  draw();
});
$("#identity-history").onchange = safe(async (e) => {
  if (!e.target.value) return;
  const [frame, player] = e.target.value.split("/");
  $("#identity-player").value = player;
  populateTrackingGaps();
  await loadFrame(Number(frame));
});
$("#rebuild-identities").onclick = safe(async () => {
  video.pause();
  await api(url("/identity/rebuild"), "POST");
  await pollJob();
});
video.addEventListener("error", () =>
  error(
    "Annotated video could not be played. Download it or check the encoder output.",
  ),
);
async function init() {
  icons();
  $(".settings").open = window.innerWidth > 850;
  drawMap();
  const health = await api("/api/health");
  state.events = health.events;
  const options = Array.from(
    { length: 6 },
    (_, i) => `<option>P${i + 1}</option>`,
  ).join("");
  $("#event-player").innerHTML = options;
  $("#measurement-player").innerHTML = options;
  $("#identity-player").innerHTML = options;
  $("#event-type").innerHTML = state.events
    .map((e) => `<option>${esc(e)}</option>`)
    .join("");
  const previous =
    new URLSearchParams(location.search).get("video") ??
    localStorage.getItem("volleyball-session");
  if (previous) {
    try {
      await adoptSession(await api(`/api/videos/${previous}`));
    } catch (e) {
      localStorage.removeItem("volleyball-session");
      error(e.message);
    }
  }
}
safe(init)();
