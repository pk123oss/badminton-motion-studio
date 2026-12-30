const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

global.window = {};
require('../web/camera-manager.js');
const { ShuttleTrack } = window.StudioVisionUtils;
const point = (x, y, confidence = 0.7) => ({ x, y, w: 9, h: 9, confidence });
const frame = (...candidates) => ({ width: 640, height: 360, model: 'ball', inferenceMs: 12, candidates });
const newTrack = () => new ShuttleTrack(() => {}, assert.fail);

function canvas() {
  return {
    circles: [], lines: [], save() {}, restore() {}, beginPath() {}, stroke() {}, moveTo() {},
    arc(x, y) { this.circles.push([x, y]); },
    lineTo(x, y) { this.lines.push([x, y]); },
  };
}

test('chooses a continuous path, drops outliers and never invents detections', () => {
  const track = newTrack();
  track.update(frame(point(20, 30)), 0);
  track.update(frame(point(26, 30)), 0.04);
  const hit = track.update(frame(point(100, 60, 0.73), point(32, 30)), 0.08);
  assert.equal(hit.point.x, 32);
  assert.equal(track.update(frame(point(500, 30)), 0.12).point, null);
  assert.equal(track.update(frame(), 0.16).point, null);
  assert.equal(track.points.length, 3);
  assert.equal(track.update(frame(point(500, 30)), 0.34).point.x, 500);
  assert.equal(track.points.length, 1);
});

test('camera and file are independent, jumps and resolution changes reset history', () => {
  const live = newTrack(), file = newTrack();
  for (let i = 0; i < 100; i++) live.update(frame(point(i, i)), i * 0.01);
  assert.equal(live.points.length, 30);
  file.update(frame(point(310, 120)), 3);
  file.update(frame(point(350, 150)), 3.04);
  file.update(frame(point(80, 80)), 1);
  assert.equal(file.points.length, 1);
  file.update({ ...frame(point(200, 230)), width: 960 }, 1.04);
  assert.equal(file.points.length, 1);
  assert.equal(file.frame.point.x, 200);
  file.reset();
  assert.equal(file.frame, null);
  assert.equal(live.frame.point.x, 99);
});

test('reticle follows scaling and mirroring, trail switch does not hide the shuttle', () => {
  const track = newTrack();
  track.update(frame(point(150, 85)), 0.25);
  track.update(frame(point(160, 90)), 0.30);
  const raw = canvas(), mirrored = canvas();
  track.draw(raw, 1280, 720, false, true);
  track.draw(mirrored, 1280, 720, true, false);
  assert.deepEqual(raw.circles, [[320, 180]]);
  assert.deepEqual(mirrored.circles, [[960, 180]]);
  assert.equal(raw.lines.length, mirrored.lines.length + 1);
  track.update(frame(), 0.34);
  const miss = canvas();
  track.draw(miss, 1280, 720, true, false);
  assert.deepEqual(miss.circles, []);
  assert.deepEqual(miss.lines, []);
});

test('late results cannot repaint a stale frame or a new source', async t => {
  const video = { currentTime: 1 };
  const track = newTrack();
  let resolve;
  const sent = new Promise(ready => {
    t.mock.method(global, 'fetch', () => new Promise(done => { resolve = done; ready(); }));
  });
  const first = track.sample(video, 1, 0.18, 640, () => new Blob(['jpeg']));
  await sent;
  assert.equal(track.sample(video, 1, 0.18, 640, assert.fail), first);
  track.reset();
  resolve({ ok: true, json: async () => frame(point(300, 100)) });
  assert.equal(await first, null);
  assert.equal(track.frame, null);
  assert.equal(track.pending, null);
});

test('camera sends one JPEG to both detectors, keeps recording with skeleton off', async t => {
  const ctx = canvas();
  ctx.clearRect = () => {};
  global.document = { createElement: () => ({ getContext: () => ctx }) };
  global.localStorage = { getItem: () => null, setItem() {} };
  const driver = new window.StudioCameraDriver();
  driver.running = driver.recording = true;
  driver.sessionBuffer = { pose: [], shuttle: [] };
  driver.recordStartedAt = performance.now() - 2500;
  driver.videoEl = { currentTime: 1.25, videoWidth: 1280, videoHeight: 720, readyState: 4 };
  driver.overlayEl = {};
  driver.overlayCtx = ctx;
  driver._scheduleNextInfer = () => {};
  const blob = new Blob(['jpeg']);
  driver._captureBlob = async () => blob;
  driver._sendHTTP = async data => {
    assert.equal(data, blob);
    return { type: 'pose', points: [], inferenceMs: 10 };
  };
  const post = t.mock.method(global, 'fetch', async (url, request) => {
    assert.match(url, /shuttle\/infer-binary\?confidence=0.18&imgsz=640/);
    assert.equal(request.body, blob);
    return { ok: true, json: async () => frame(point(160, 90)) };
  });
  await driver._inferStep();
  assert.equal(post.mock.calls.length, 0);
  driver.updateConfig({ shuttleEnabled: true, showSkeleton: false });
  await driver._inferStep();
  await driver.shuttle.pending?.promise;
  assert.equal(post.mock.calls.length, 1);
  assert.equal(driver.sessionBuffer.pose.length, 2);
  assert.equal(driver.sessionBuffer.shuttle[0].tMs, Math.round(driver.lastInferStart - driver.recordStartedAt));
  assert.deepEqual(ctx.circles.at(-1), [960, 180]);
  driver.updateConfig({ shuttleEnabled: false });
  assert.equal(driver.shuttle.frame, null);
});

test('offline analysis archives the matching shuttle in JSON and CSV, then clears on seek', async () => {
  let app, saved, exported;
  const storage = { getItem() {}, removeItem() {}, setItem(key, data) { saved = JSON.parse(data); } };
  const noop = () => {};
  const fakeCanvas = () => ({
    getContext: () => ({ drawImage: noop, clearRect: noop }),
    toBlob: callback => callback(new Blob(['image'])),
  });
  const browser = {
    Blob, crypto, window: {
      StudioBLEDriver: class { getSnapshot() { return {}; } },
      StudioCameraDriver: class { config = { shuttleEnabled: true, confidence: 0.25, shuttleConfidence: 0.18 }; },
      StudioVisionUtils: window.StudioVisionUtils,
    },
    Vue: {
      createApp: ({ setup }) => ({ mount: () => { app = setup(); } }),
      reactive: data => data, ref: value => ({ value }), computed: get => ({ get value() { return get(); } }),
      watch: noop, onMounted: noop, onBeforeUnmount: noop,
    },
    document: { createElement: type => type === 'canvas' ? fakeCanvas() : { click: noop } },
    URL: { createObjectURL: blob => { exported = blob; } },
    setTimeout: noop, localStorage: storage, sessionStorage: storage,
    fetch: async () => ({ ok: true, json: async () => ({ points: [], model: 'pose', inferenceMs: 10 }) }),
  };
  const appScript = fs.readFileSync(require.resolve('../web/studio-app.js'), 'utf8');
  vm.runInNewContext(appScript, browser);
  const mock = require('node:test').mock.method(global, 'fetch', async () => ({
    ok: true, json: async () => frame(point(310, 130)),
  }));
  try {
    app.stageMode.value = 'video';
    app.offlineVideoRef.value = { videoWidth: 1280, videoHeight: 720, readyState: 4, pause: noop, currentTime: 3 };
    await app.analyzeOfflineFrame();
    app.saveArchiveRecord(app.offline.currentSummary);
    assert.equal(saved[0].time, 3);
    assert.equal(saved[0].shuttle.time, 3);
    assert.equal(saved[0].shuttle.point.x, 310);
    app.exportArchiveJson(saved[0]);
    assert.equal(JSON.parse(await exported.text()).shuttle.point.confidence, 0.7);
    app.exportArchiveCsv(saved[0]);
    assert.match(await exported.text(), /"ShuttleY","130"/);
    app.seekOffline();
    assert.equal(app.offline.currentSummary, null);
    assert.equal(app.shuttle.video, null);
  } finally {
    mock.mock.restore();
  }
});
