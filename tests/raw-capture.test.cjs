const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');

function makeCapture({ packet = true, overflow = false, modality } = {}) {
  const track = { readyState: 'live' };
  const sent = [];
  let camera, recording, stopped = 0, closed = 0;
  let now = 300;
  const info = { label: 'clear', label_name: '高远球', device: '01', fps: 30 };
  if (modality) info.modality = modality;
  if (modality === 'imu') delete info.fps;
  if (modality === 'pose') delete info.device;
  const sample = {
    sequence: 8, timestamp: 1920, time: 1302, deviceId: '01', gap: false,
    raw: [1, 2, 3, 4, 5, 6], acceleration_m_s2: [1, 2, 3], angular_velocity_rad_s: [0, 0, 0],
  };
  class Socket {
    constructor(url) {
      assert.equal(url, 'ws://127.0.0.1:8000/ws/capture');
      this.bufferedAmount = overflow ? 33 * 1024 * 1024 : 0;
      queueMicrotask(() => this.onopen());
    }
    send(payload) {
      sent.push(payload);
      if (typeof payload !== 'string') return;
      const result = sent.length === 1 ? { type: 'ready', maxSeconds: 120 } : { type: 'saved' };
      queueMicrotask(() => this.onmessage({ data: JSON.stringify(result) }));
    }
    close() { this.onclose(); }
  }
  class Processor {
    constructor({ track: input }) {
      camera = input;
      let i = 0;
      this.readable = {
        getReader: () => ({
          read: async () => {
            if (i++ === 2) {
              recording.stop();
              return { done: true };
            }
            now += 33;
            return { value: {
              timestamp: 300000 + (i - 1) * 33275, format: 'I420',
              visibleRect: { width: 2, height: 2 },
              allocationSize: () => 6,
              copyTo: async view => view.set([10, 20, 30, 40, 128, 128]),
              close: () => { closed++; },
            }};
          },
          cancel: async () => {},
        }),
      };
    }
  }
  // There is no canvas, MediaRecorder, encoder, GPU or model in this context.
  const browser = {
    window: { MediaStreamTrackProcessor: Processor }, MediaStreamTrackProcessor: Processor,
    location: { protocol: 'http:', host: '127.0.0.1:8000' }, WebSocket: Socket,
    performance: { timeOrigin: 1000, now: () => now }, setTimeout: cb => queueMicrotask(cb),
  };
  if (modality === 'imu') {
    delete browser.window.MediaStreamTrackProcessor;
    delete browser.MediaStreamTrackProcessor;
  }
  vm.runInNewContext(fs.readFileSync(require.resolve('../web/raw-capture.js'), 'utf8'), browser);
  recording = new browser.window.StudioRawCapture(modality === 'imu' ? null : track, info, max => {
    assert.equal(max, 120);
    now = 310;
    recording.ingest([{ ...sample, time: 1200 }], '01');
    recording.ingest([sample], '02');
    recording.ingest([{ ...sample, deviceId: '02' }], '01');
    if (packet) recording.ingest([sample, sample], '01');
    if (modality === 'imu') {
      now = 340;
      recording.stop();
      recording.stop();
    }
  }, () => { stopped++; }, async () => {
    if (modality === 'pose') throw new Error('unexpected BLE flush');
    if (!packet) return;
    recording.ingest([{ ...sample, sequence: 9, time: 1320 },
      { ...sample, sequence: 10, time: 1666 }], '01');
  });
  return { recording, sent, track, info, state: () => ({ camera, closed, stopped }) };
}

test('sends original pixels, camera timestamps and every unique in-range packet, including the final batch', async () => {
  const { recording, sent, track, info, state } = makeCapture();
  assert.equal((await recording.run()).type, 'saved');
  assert.deepEqual(state(), { camera: track, closed: 2, stopped: 1 });
  assert.deepEqual(JSON.parse(sent[0]), info);
  assert.equal(sent.length, 4);
  const head = new DataView(sent[2]);
  assert.equal(head.getFloat64(0, true), 333275);
  assert.equal(head.getFloat64(8, true), 1376);
  assert.equal(head.getUint16(16, true), 2);
  assert.equal(head.getUint16(18, true), 2);
  assert.equal(head.getUint8(20), 0);
  assert.deepEqual([...new Uint8Array(sent[2], 21)], [10, 20, 30, 40, 128, 128]);
  const end = JSON.parse(sent[3]);
  assert.equal(end.frames, 2);
  assert.equal(end.stopped_at_ms, 1376);
  assert.equal(end.interrupted, false);
  assert.deepEqual(end.packets.map(p => p.sequence), [8, 9]);
  assert.equal(end.packets[0].page_ms - end.packets[0].time, 8);
  assert.deepEqual(end.packets[0].raw, [1, 2, 3, 4, 5, 6]);
});

test('IMU-only recording uses no camera or video API and drains exactly once', async () => {
  const { recording, sent, state } = makeCapture({ modality: 'imu' });
  assert.equal((await recording.run()).type, 'saved');
  assert.deepEqual(state(), { camera: undefined, closed: 0, stopped: 1 });
  assert.equal(sent.length, 2);
  const end = JSON.parse(sent[1]);
  assert.deepEqual(end.packets.map(p => p.sequence), [8, 9]);
  assert.equal(end.frames, 0);
  assert.equal(end.started_at_ms, 1300);
  assert.equal(end.stopped_at_ms, 1340);
  await assert.rejects(makeCapture({ modality: 'imu', packet: false }).recording.run(), /没有传感器数据/);
});

test('video-only recording never drains or stores IMU even if packets are present', async () => {
  const { recording, sent } = makeCapture({ modality: 'pose' });
  assert.equal((await recording.run()).type, 'saved');
  const end = JSON.parse(sent.at(-1));
  assert.equal(end.frames, 2);
  assert.deepEqual(end.packets, []);
  assert.equal(end.interrupted, false);
});

test('missing IMU or an overflowing video channel cannot produce an empty successful sample', async () => {
  for (const options of [{ packet: false }, { overflow: true }]) {
    const { recording, sent } = makeCapture(options);
    await assert.rejects(recording.run(), /未保存/);
    assert.equal(sent.filter(data => typeof data === 'string').length, 1);
  }
});

test('raw preview cancels a pending camera request and blocks new pose and shuttle work', async () => {
  global.window = {};
  global.document = { createElement: () => ({ getContext: () => ({}) }) };
  global.localStorage = { getItem: () => null };
  require('../web/camera-manager.js');
  const camera = new window.StudioCameraDriver();
  camera.running = true;
  camera.config.shuttleEnabled = true;
  camera.videoEl = { readyState: 4, videoWidth: 640 };
  let captures = 0, calls = 0, finish;
  camera._captureBlob = () => { captures++; return new Promise(resolve => { finish = resolve; }); };
  camera._sendHTTP = camera.shuttle.sample = () => { calls++; };
  const pending = camera._inferStep();
  camera.setAnalysisEnabled(false);
  finish(new Blob(['frame']));
  await pending;
  await camera._inferStep();
  assert.equal(captures, 1);
  assert.equal(calls, 0);
  assert.equal(camera.requestTimer, null);
  assert.equal(camera.lastPoseData, null);
});
