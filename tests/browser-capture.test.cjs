const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const source = name => fs.readFileSync(require.resolve('../web/' + name), 'utf8');

function browserBle(secure = true) {
  const calls = [];
  const listeners = new Map();
  const events = {
    addEventListener(key, fn) { listeners.set(key, fn); },
    removeEventListener(key) { listeners.delete(key); },
  };
  const characteristic = { ...events, startNotifications: async () => calls.push('notify') };
  const device = {
    ...events, name: 'Badminton-IMU-01', id: 'browser-id',
    gatt: {
      connected: true, disconnect() { calls.push('disconnect'); },
      async connect() {
        return { async getPrimaryService() { return { getCharacteristic: async () => characteristic }; } };
      },
    },
  };
  const ctx = {
    window: { location: { hostname: 'court.example' }, isSecureContext: secure },
    localStorage: { getItem: () => 'bridge', setItem() {} },
    setTimeout, clearTimeout, setInterval: () => 123, clearInterval() {},
    location: { host: 'court.example', protocol: 'https:' },
    navigator: { bluetooth: { requestDevice: async () => { calls.push('select'); return device; } } },
    WebSocket: class { constructor() { calls.push('ws/imu'); } },
    fetch: async () => calls.push('api/imu'),
    performance: { timeOrigin: Date.now(), now: () => 0 },
  };
  vm.runInNewContext(source('ble-client.js'), ctx);
  const driver = new ctx.window.StudioBLEDriver();
  const send = (seq, v = 2, gx = 164) => {
    const value = new DataView(new ArrayBuffer(20));
    value.setUint8(0, v);
    value.setUint16(2, seq, true);
    value.setUint32(4, seq * (v === 2 ? 10 : 20), true);
    value.setInt16(12, v === 2 ? 2048 : 16384, true);
    value.setInt16(14, gx, true);
    listeners.get('characteristicvaluechanged')({ target: { value } });
  };
  return { driver, calls, listeners, send };
}

test('remote mode never starts the server BLE bridge, even with a saved preference', async () => {
  const { driver, calls, listeners, send } = browserBle();
  driver.start();
  driver.setMode('bridge');
  assert.equal(driver.getSnapshot().mode, 'web_bluetooth');
  await driver.scan();
  assert.deepEqual(calls, ['select', 'notify']);
  const received = [];
  driver.onSamples = items => received.push(...items);
  for (let n = 0; n < 15; n++) send(n);
  await driver.calibrate();
  send(15);
  await driver.flushCapturePackets();
  assert.equal(received.length, 16);
  assert.equal(received[0].deviceId, 'browser-id');
  assert.equal(received[0].gap, false);
  assert.equal(received[0].gyro_magnitude_dps, 10);
  assert.equal(received[0].acceleration_m_s2[2], 9.80665);
  assert.equal(received[15].gyro_magnitude_dps, 0);
  assert.equal(received[15].raw[3], 164);
  assert.equal(driver.getSnapshot().selected.targetRateHz, 100);
  send(16, 1, 131);
  const legacy = driver.getSnapshot().selected;
  assert.equal(legacy.calibrated, false);
  assert.equal(legacy.sample.gyro_magnitude_dps, 1);
  assert.equal(legacy.sample.accel_magnitude_g, 1);
  driver.destroy();
  assert.equal(listeners.size, 0);
  assert.equal(calls.at(-1), 'disconnect');
});

test('insecure remote page explains HTTPS and never calls either bluetooth adapter', async () => {
  const { driver, calls } = browserBle(false);
  driver.start();
  await driver.scan();
  assert.match(driver.getSnapshot().webHint, /HTTPS/);
  assert.deepEqual(calls, []);
});

test('remote VP8 uses WSS, matches PTS to read times, drains encoder before stop', async () => {
  const sent = [];
  let now = 0, recording, configured;
  const timestamps = [100000, 132776, 166000];
  class Encoder {
    static async isConfigSupported(c) { configured = c; return { supported: true }; }
    constructor({output}) { this.out = output; this.queue = []; }
    configure() {}
    encode(f) { this.queue.push(f.timestamp); }
    async flush() {
      for (const timestamp of this.queue) {
        this.out({ timestamp, byteLength: 3, copyTo: a => a.set([2, 4, 6]) });
      }
    }
    close() { this.state = 'closed'; }
  }
  class Socket {
    constructor(url) {
      assert.equal(url, 'wss://court.example/ws/capture');
      this.bufferedAmount = 0;
      queueMicrotask(() => this.onopen());
    }
    send(item) {
      sent.push(item);
      if (typeof item === 'string') queueMicrotask(() => this.onmessage({
        data: JSON.stringify({ type: sent.length === 1 ? 'ready' : 'saved' }),
      }));
    }
    close() {}
  }
  class Processor {
    constructor() {
      let i = 0;
      this.readable = { getReader: () => ({
        async read() {
          if (i === timestamps.length) { recording.stop(); return { done: true }; }
          now += 33;
          return { value: { timestamp: timestamps[i++], visibleRect: { width: 640, height: 480 }, close() {} } };
        },
        async cancel() {},
      }) };
    }
  }
  const ctx = {
    window: { VideoEncoder: Encoder, MediaStreamTrackProcessor: Processor },
    location: { protocol: 'https:', host: 'court.example' }, MediaStreamTrackProcessor: Processor,
    WebSocket: Socket, performance: { timeOrigin: 1000, now: () => now }, setTimeout: cb => queueMicrotask(cb),
  };
  vm.runInNewContext(source('raw-capture.js'), ctx);
  const track = { readyState: 'live', getSettings: () => ({width: 640, height: 480}) };
  recording = new ctx.window.StudioRawCapture(track, { device: 'id', fps: 30, transport: 'vp8' }, () => {
    recording.ingest([{ raw: [0,0,2048,0,0,0], protocol: 2, time: 1000, timestamp: 700, sequence: 1 }], 'id');
  }, () => {});
  await recording.run();
  assert.equal(configured.hardwareAcceleration, 'prefer-software');
  assert.equal(configured.codec, 'vp8');
  assert.equal(sent.length, 5);
  for (let i = 0; i < 3; i++) {
    const head = new DataView(sent[i + 1]);
    assert.equal(head.getFloat64(0, true), timestamps[i]);
    assert.equal(head.getFloat64(8, true), 1000 + (i + 1) * 33);
    assert.equal(head.getUint8(20), 6);
  }
  const end = JSON.parse(sent.at(-1));
  assert.equal(end.frames, 3);
  assert.equal(end.packets[0].protocol, 2);
  assert.equal(end.interrupted, false);
});
