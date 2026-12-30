/* Headless Dual-Mode Commercial BLE IMU Driver for Vue 3
 * Supports:
 *  1) Local Python BLE Bridge over WebSocket (/ws/imu) + REST (/api/imu/*)
 *  2) Browser-Native Web Bluetooth API (navigator.bluetooth)
 */
(() => {
  const SERVICE_UUID = 'e3180c11-41ae-4c18-8ec5-522e6c753ef7';
  const DATA_UUID = 'e3180c12-41ae-4c18-8ec5-522e6c753ef7';
  const GRAVITY = 9.80665;
  const host = window.location?.hostname || 'localhost';
  const remote = !['localhost', '127.0.0.1', '[::1]'].includes(host);
  window.StudioRemote = remote;

  class StudioBLEDriver {
    constructor() {
      this.mode = remote ? 'web_bluetooth' : localStorage.getItem('studio.ble.mode') || 'bridge';
      if (!remote && this.mode === 'web_bluetooth' && !this.webBluetoothSupported()) {
        this.mode = 'bridge';
      }
      this.autoReconnect = localStorage.getItem('studio.ble.autoReconnect') !== 'false';
      this.includeAll = false;

      // Bridge state
      this.ws = null;
      this.wsTimer = null;
      this.pollTimer = null;
      this.polling = false;
      this.cursor = 0;
      this.bridgeState = {
        selected: null,
        scanning: false,
        lastScanAt: 0,
        adapterError: '',
        adapterErrorCode: '',
        devices: [],
      };

      // Web Bluetooth state
      this.webDevice = null;
      this.webSession = 0;
      this.destroyed = false;
      this.webChar = null;
      this.webManualDisconnect = false;
      this.webLastSeq = null;
      this.webArrivalTimes = [];
      this.webGyroWindow = [];
      this.webBatch = [];
      this.webFlushTimer = null;
      this.webState = this._emptyWebDevice();

      // Callbacks attached by Vue app
      this.onUpdate = null;
      this.onSamples = null;
      this.onNotify = null;
    }

    webBluetoothSupported() {
      return Boolean(navigator.bluetooth?.requestDevice && window.isSecureContext);
    }

    webHint() {
      if (!window.isSecureContext) return '蓝牙和摄像头需要可信的 HTTPS 地址，本机也可使用 localhost。';
      if (!this.webBluetoothSupported()) return '当前浏览器不支持蓝牙直连，请使用 Windows 上的新版 Chrome 或 Edge。';
      return '';
    }

    _emptyWebDevice() {
      return {
        id: 'web-bt',
        name: '浏览器直连传感器',
        localName: 'Web Bluetooth',
        address: '浏览器托管',
        rssi: null,
        signalQuality: 'unknown',
        serviceMatched: true,
        status: 'offline',
        lastSeen: 0,
        connectedAt: 0,
        packets: 0,
        gaps: 0,
        lossRate: 0,
        sampleRateHz: 0,
        targetRateHz: 50,
        reconnectAttempts: 0,
        maxReconnectAttempts: 5,
        autoReconnect: this.autoReconnect,
        calibrated: false,
        gyroOffset: null,
        peakAccelG: 0,
        peakGyroDps: 0,
        sample: {},
        error: '',
        errorCode: '',
      };
    }

    start() {
      if (this.mode === 'bridge') this._startBridge();
      this._emitState();
    }

    _startBridge() {
      if (remote || this.destroyed || this.pollTimer) return;
      this._connectBridgeWS();
      this._pollBridgeOnce();
      this.pollTimer = setInterval(() => {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
          this._pollBridgeOnce();
        }
      }, 1200);
    }

    _stopBridge() {
      clearTimeout(this.wsTimer);
      clearInterval(this.pollTimer);
      this.wsTimer = this.pollTimer = null;
      try { this.ws?.close(); } catch { /* noop */ }
      this.ws = null;
    }

    destroy() {
      this.destroyed = true;
      this._stopBridge();
      this.disconnectWebBluetooth(true);
    }

    setMode(mode) {
      if (mode === this.mode || (remote && mode !== 'web_bluetooth')) return;
      if (this.mode === 'bridge' && ['connected','connecting','reconnecting'].includes(this._getBridgeSelected()?.status)) {
        this._toast('请先断开本机桥接中的球拍，再选择浏览器直连', 'warn');
        return;
      }
      if (mode === 'web_bluetooth' && !this.webBluetoothSupported()) {
        this._toast('当前浏览器不支持 Web Bluetooth（请使用 Chrome/Edge 并通过 localhost/HTTPS 访问）', 'warn');
        return;
      }
      if (this.mode === 'web_bluetooth') this.disconnectWebBluetooth(true);
      this.mode = mode;
      if (mode === 'bridge') this._startBridge();
      else this._stopBridge();
      localStorage.setItem('studio.ble.mode', mode);
      this._emitState();
      this._toast(mode === 'bridge' ? '已切换至「本机蓝牙桥接」模式' : '已切换至「Web Bluetooth 直连」模式', 'info');
    }

    setAutoReconnect(enabled) {
      this.autoReconnect = Boolean(enabled);
      localStorage.setItem('studio.ble.autoReconnect', String(this.autoReconnect));
      this.webState.autoReconnect = this.autoReconnect;
      this._emitState();
    }

    setIncludeAll(enabled) {
      this.includeAll = Boolean(enabled);
    }

    getSnapshot() {
      const selected = this.mode === 'web_bluetooth'
        ? (this.webState.status !== 'offline' ? this.webState : null)
        : (this.bridgeState.devices.find((d) => d.id === this.bridgeState.selected) || null);
      return {
        mode: this.mode,
        remote,
        webHint: this.webHint(),
        webSupported: this.webBluetoothSupported(),
        autoReconnect: this.autoReconnect,
        includeAll: this.includeAll,
        scanning: this.mode === 'bridge' ? this.bridgeState.scanning : false,
        adapterError: this.mode === 'bridge' ? this.bridgeState.adapterError : this.webState.error,
        selectedId: this.mode === 'bridge' ? this.bridgeState.selected : (selected ? selected.id : null),
        selected: selected ? { ...selected, sample: { ...(selected.sample || {}) } } : null,
        active: selected?.status === 'connected',
        devices: (this.mode === 'bridge' ? this.bridgeState.devices : [this.webState]).map((d) => ({ ...d })),
      };
    }

    _toast(msg, tone = 'info') {
      this.onNotify?.(msg, tone);
    }

    _emitState() {
      this.onUpdate?.(this.getSnapshot());
    }

    // ---------- Local Python Bridge ----------

    _connectBridgeWS() {
      if (remote || this.mode !== 'bridge' || this.destroyed) return;
      if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) return;
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      try {
        const ws = new WebSocket(`${proto}//${location.host}/ws/imu`);
        this.ws = ws;
        ws.onopen = () => {
          if (this.wsTimer) { clearTimeout(this.wsTimer); this.wsTimer = null; }
        };
        ws.onmessage = (ev) => {
          if (this.ws !== ws) return;
          try {
            this._handleBridgeMessage(JSON.parse(ev.data));
          } catch { /* noop */ }
        };
        ws.onclose = () => {
          if (this.ws !== ws || this.mode !== 'bridge' || this.destroyed) return;
          this.ws = null;
          if (!this.wsTimer) {
            this.wsTimer = setTimeout(() => {
              this.wsTimer = null;
              this._connectBridgeWS();
            }, 2500);
          }
        };
        ws.onerror = () => { try { ws.close(); } catch { /* noop */ } };
      } catch { /* fallback polling handles it */ }
    }

    async _pollBridgeOnce() {
      if (remote || this.destroyed || this.mode !== 'bridge' || this.polling) return;
      this.polling = true;
      try {
        const resp = await fetch(`/api/imu/devices?after=${this.cursor}`, { cache: 'no-store' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        const prev = this._getBridgeSelected();
        this._applyBridgeData(data);
        const curr = this._getBridgeSelected();
        const batch = Array.isArray(data.samples) ? data.samples : [];
        if (curr?.status === 'connected' && batch.length) {
          this.cursor = batch[batch.length - 1].cursor;
        } else if (curr?.status !== 'connected' || (curr && curr.packets < this.cursor)) {
          this.cursor = 0;
        }
        if (this.mode === 'bridge') {
          this._notifyTransitions(prev, curr);
          this._emitState();
          if (batch.length) this.onSamples?.(batch, this.getSnapshot());
        }
      } catch {
        if (this.mode === 'bridge') {
          this.bridgeState.adapterError = '本机 Python 蓝牙服务未连接';
          this._emitState();
        }
      } finally {
        this.polling = false;
      }
    }

    async flushCapturePackets(ingest) {
      if (this.mode === 'web_bluetooth') {
        this._flushWebBatch();
      } else {
        // Recover notifications still in the bridge batch, including when
        // the UI has fallen back to polling on a slow websocket connection.
        const response = await fetch('/api/imu/devices?after=' + this.cursor, {
          cache: 'no-store', signal: AbortSignal.timeout(1500),
        });
        if (!response.ok) throw new Error('未能读取末尾蓝牙数据');
        const data = await response.json();
        if (data.samples?.length && data.selected === this.bridgeState.selected) {
          ingest(data.samples, data.selected);
        }
      }
    }

    _handleBridgeMessage(msg) {
      if (msg.type === 'samples') {
        const samples = msg.samples || [];
        const meta = msg.meta || {};
        const selected = this._getBridgeSelected();
        if (selected && samples.length) {
          const last = samples[samples.length - 1];
          selected.sample = last;
          selected.packets = meta.packets ?? selected.packets;
          selected.gaps = meta.gaps ?? selected.gaps;
          selected.lossRate = meta.lossRate ?? selected.lossRate;
          selected.sampleRateHz = meta.sampleRateHz ?? selected.sampleRateHz;
          selected.peakAccelG = meta.peakAccelG ?? selected.peakAccelG;
          selected.peakGyroDps = meta.peakGyroDps ?? selected.peakGyroDps;
          selected.targetRateHz = last.protocol === 2 ? 100 : 50;
          selected.lastSeen = last.time / 1000;
          this.cursor = last.cursor || this.cursor;
          if (this.mode === 'bridge') {
            const snap = this.getSnapshot();
            this.onUpdate?.(snap);
            this.onSamples?.(samples, snap);
          }
        }
        return;
      }
      const prev = this._getBridgeSelected();
      this._applyBridgeData(msg);
      const curr = this._getBridgeSelected();
      if (this.mode === 'bridge') {
        this._notifyTransitions(prev, curr, msg.type);
        this._emitState();
      }
    }

    _applyBridgeData(data) {
      this.bridgeState = {
        selected: data.selected ?? null,
        scanning: Boolean(data.scanning),
        lastScanAt: data.lastScanAt || 0,
        adapterError: data.adapterError || '',
        adapterErrorCode: data.adapterErrorCode || '',
        devices: Array.isArray(data.devices) ? data.devices : [],
      };
    }

    _getBridgeSelected() {
      return this.bridgeState.devices.find((d) => d.id === this.bridgeState.selected) || null;
    }

    _notifyTransitions(prev, curr, eventType = '') {
      if (!curr) {
        if (prev?.status === 'connected' && eventType === 'disconnected') this._toast(`已断开 ${prev.name}`, 'info');
        return;
      }
      if (prev?.status !== 'connected' && curr.status === 'connected') this._toast(`蓝牙传感器已连接：${curr.name}`, 'ok');
      else if (prev?.status === 'connected' && curr.status === 'reconnecting') this._toast(`${curr.name} 连接中断，正在自动重连…`, 'warn');
      else if (prev?.status !== 'error' && curr.status === 'error' && curr.error) this._toast(curr.error, 'err');
    }

    async scan(timeout = 5.0) {
      if (this.mode === 'web_bluetooth') return this.connectWebBluetooth();
      try {
        this.bridgeState.scanning = true;
        this._emitState();
        const resp = await fetch('/api/imu/scan', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ timeout, include_all: this.includeAll }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || '蓝牙扫描失败');
        this._applyBridgeData(data);
        const avail = this.bridgeState.devices.filter((d) => d.status === 'available' || d.status === 'connected').length;
        this._toast(`扫描完成，发现 ${avail} 台可用蓝牙传感器`, avail > 0 ? 'ok' : 'info');
      } catch (err) {
        this._toast(err.message || '蓝牙扫描失败', 'warn');
      } finally {
        this.bridgeState.scanning = false;
        this._emitState();
      }
    }

    async connect(deviceId, address = null) {
      if (this.mode === 'web_bluetooth') return this.connectWebBluetooth();
      try {
        const resp = await fetch('/api/imu/connect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ device_id: deviceId || null, address: address || null, auto_reconnect: this.autoReconnect }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || '连接请求失败');
        this._applyBridgeData(data);
        this._emitState();
      } catch (err) {
        this._toast(err.message || '连接失败', 'err');
      }
    }

    async disconnect() {
      if (this.mode === 'web_bluetooth') return this.disconnectWebBluetooth();
      try {
        const resp = await fetch('/api/imu/disconnect', { method: 'POST' });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || '断开失败');
        this._applyBridgeData(data);
        this.cursor = 0;
        this._emitState();
      } catch (err) {
        this._toast(err.message || '断开失败', 'warn');
      }
    }

    async calibrate(reset = false) {
      if (this.mode === 'web_bluetooth') {
        if (reset) {
          this.webState.gyroOffset = null;
          this.webState.calibrated = false;
          this._toast('已清除软件陀螺仪零偏校准', 'info');
          this._emitState();
          return;
        }
        if (this.webState.status !== 'connected' || this.webGyroWindow.length < 10 ||
            Date.now() - this.webState.lastSeen * 1000 > 500) {
          this._toast('有效采样不足，请保持球拍静止约 1 秒后重试', 'warn');
          return;
        }
        const v2 = this.webState.sample.protocol === 2;
        const recent = this.webGyroWindow.slice(v2 ? -60 : -30);
        const limits = v2 ? [82, 82, 82, 307, 307, 307] : [655, 655, 655, 2458, 2458, 2458];
        if (limits.some((limit, i) => {
          const v = recent.map(r => r[i]);
          return Math.max(...v) - Math.min(...v) > limit;
        })) {
          this._toast('检测到球拍移动，放稳 1 秒后再归零', 'warn');
          return;
        }
        const n = recent.length;
        this.webState.gyroOffset = [
          +(recent.reduce((s, r) => s + r[0], 0) / n).toFixed(2),
          +(recent.reduce((s, r) => s + r[1], 0) / n).toFixed(2),
          +(recent.reduce((s, r) => s + r[2], 0) / n).toFixed(2),
        ];
        this.webState.calibrated = true;
        this.webState.peakGyroDps = 0;
        this._toast('已完成静止陀螺仪零偏校准', 'ok');
        this._emitState();
        return;
      }
      try {
        const resp = await fetch('/api/imu/calibrate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reset }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || '校准失败');
        this._applyBridgeData(data);
        this._toast(reset ? '已清除软件陀螺仪零偏校准' : '已完成静止陀螺仪零偏校准', 'ok');
        this._emitState();
      } catch (err) {
        this._toast(err.message || '校准失败', 'warn');
      }
    }

    async resetStats() {
      if (this.mode === 'web_bluetooth') {
        this.webState.packets = 0;
        this.webState.gaps = 0;
        this.webState.lossRate = 0;
        this.webState.peakAccelG = 0;
        this.webState.peakGyroDps = 0;
        this.webLastSeq = null;
        this.webArrivalTimes = [];
        this._toast('已重置 IMU 统计计数', 'info');
        this._emitState();
        return;
      }
      try {
        const resp = await fetch('/api/imu/reset-stats', { method: 'POST' });
        const data = await resp.json();
        if (resp.ok) {
          this._applyBridgeData(data);
          this.cursor = 0;
          this._toast('已重置 IMU 统计计数', 'info');
          this._emitState();
        }
      } catch {
        this._toast('重置统计失败', 'warn');
      }
    }

    // ---------- Direct Web Bluetooth ----------

    async connectWebBluetooth() {
      if (!this.webBluetoothSupported()) {
        this._toast(this.webHint(), 'warn');
        return;
      }
      let session = this.webSession;
      let picked = false;
      try {
        const device = await navigator.bluetooth.requestDevice({
          filters: [{ services: [SERVICE_UUID] }, { namePrefix: 'Badminton-IMU' }],
          optionalServices: [SERVICE_UUID],
        });
        if (session !== this.webSession || this.mode !== 'web_bluetooth') return;
        picked = true;
        this.disconnectWebBluetooth(true);
        session = this.webSession;
        this.webManualDisconnect = false;
        this.webDevice = device;
        this.webState = {
          ...this._emptyWebDevice(),
          id: device.id || 'web-bt',
          name: device.name || 'Web Bluetooth IMU',
          localName: device.name || 'Badminton-IMU',
          address: 'Web Bluetooth 托管',
          status: 'connecting',
          autoReconnect: this.autoReconnect,
        };
        this.disconnectListener = () => {
          if (session === this.webSession) this._onWebDisconnected(session);
        };
        device.addEventListener('gattserverdisconnected', this.disconnectListener);
        this._emitState();
        await this._openWebGatt(device, session);
      } catch (err) {
        if (session !== this.webSession) return;
        if (!picked) {
          if (err.name !== 'NotFoundError') this._toast(err.message || '无法选择蓝牙设备，请检查权限', 'warn');
          return;
        }
        this.disconnectWebBluetooth(true);
        this.webState.status = 'error';
        this.webState.error = err.name === 'NotFoundError' ? '未找到球拍 IMU 服务，请检查固件' :
          (err.message || 'Web Bluetooth 连接失败，请确认球拍已与其他程序断开');
        this._toast(this.webState.error, 'err');
        this._emitState();
      }
    }

    async _openWebGatt(device, session) {
      const server = await device.gatt.connect();
      if (session !== this.webSession) {
        if (device !== this.webDevice) device.gatt.disconnect();
        return;
      }
      const service = await server.getPrimaryService(SERVICE_UUID);
      const char = await service.getCharacteristic(DATA_UUID);
      if (session !== this.webSession) return;
      this.webChar?.removeEventListener('characteristicvaluechanged', this.packetListener);
      this.webChar = char;
      this.webLastSeq = null;
      this.webArrivalTimes = [];
      this.webGyroWindow = [];
      this.webBatch = [];
      this.packetListener = ev => {
        if (session === this.webSession) this._onWebPacket(ev.target.value);
      };
      char.addEventListener('characteristicvaluechanged', this.packetListener);
      await char.startNotifications();
      if (session !== this.webSession) return;

      this.webState.status = 'connected';
      this.webState.connectedAt = Date.now() / 1000;
      this.webState.reconnectAttempts = 0;
      this.webState.error = '';
      clearInterval(this.webFlushTimer);
      this.webFlushTimer = setInterval(() => this._flushWebBatch(), 40);
      this._toast(`浏览器直连成功：${this.webState.name}`, 'ok');
      this._emitState();
    }

    _onWebPacket(view) {
      if (view.byteLength !== 20 || ![1, 2].includes(view.getUint8(0)) || view.getUint8(1) !== 0) {
        if (!this.webState.error) {
          this.webState.error = '球拍数据格式不兼容，请检查固件协议';
          this._emitState();
        }
        return;
      }
      const protocol = view.getUint8(0);
      const accelDiv = protocol === 2 ? 2048 : 16384;
      const gyroDiv = protocol === 2 ? 16.4 : 131;
      const accelScale = GRAVITY / accelDiv;
      const gyroScale = Math.PI / (180 * gyroDiv);
      this.webState.targetRateHz = protocol === 2 ? 100 : 50;
      if (this.webState.sample.protocol && this.webState.sample.protocol !== protocol) {
        this.webGyroWindow = [];
        this.webState.gyroOffset = null;
        this.webState.calibrated = false;
      }
      this.webState.error = '';
      const seq = view.getUint16(2, true);
      const timestamp = view.getUint32(4, true);
      const ax = view.getInt16(8, true), ay = view.getInt16(10, true), az = view.getInt16(12, true);
      const rawGx = view.getInt16(14, true), rawGy = view.getInt16(16, true), rawGz = view.getInt16(18, true);

      this.webGyroWindow.push([rawGx, rawGy, rawGz, ax, ay, az]);
      if (this.webGyroWindow.length > 60) this.webGyroWindow.shift();

      const off = this.webState.gyroOffset;
      const gx = off ? rawGx - off[0] : rawGx;
      const gy = off ? rawGy - off[1] : rawGy;
      const gz = off ? rawGz - off[2] : rawGz;

      const nowMs = performance.timeOrigin + performance.now();
      const nowSec = nowMs / 1000;
      const gap = this.webLastSeq !== null && seq !== ((this.webLastSeq + 1) & 0xffff);
      if (this.webLastSeq !== null) this.webState.gaps += (seq - this.webLastSeq - 1) & 0xffff;
      this.webLastSeq = seq;
      this.webState.packets += 1;
      this.webState.lastSeen = nowSec;
      this.webArrivalTimes.push(nowSec);
      while (this.webArrivalTimes.length > 150) this.webArrivalTimes.shift();

      const recent = this.webArrivalTimes.filter((t) => t >= nowSec - 2.0);
      const span = recent.length >= 2 ? recent[recent.length - 1] - recent[0] : 0;
      this.webState.sampleRateHz = span > 0.05 ? +((recent.length - 1) / span).toFixed(1) : 0;
      const total = this.webState.packets + this.webState.gaps;
      this.webState.lossRate = total > 0 ? +((this.webState.gaps / total) * 100).toFixed(2) : 0;

      const accelMagG = +(Math.hypot(ax, ay, az) / accelDiv).toFixed(3);
      const gyroMagDps = +(Math.hypot(gx, gy, gz) / gyroDiv).toFixed(1);
      this.webState.peakAccelG = Math.max(this.webState.peakAccelG, accelMagG);
      this.webState.peakGyroDps = Math.max(this.webState.peakGyroDps, gyroMagDps);

      const sample = {
        protocol,
        deviceId: this.webState.id,
        sequence: seq,
        timestamp,
        raw: [ax, ay, az, rawGx, rawGy, rawGz],
        ax, ay, az, gx, gy, gz,
        acceleration_m_s2: [ax * accelScale, ay * accelScale, az * accelScale],
        angular_velocity_rad_s: [gx * gyroScale, gy * gyroScale, gz * gyroScale],
        accel_magnitude_g: accelMagG,
        gyro_magnitude_dps: gyroMagDps,
        cursor: this.webState.packets,
        time: nowMs,
        gap,
      };
      this.webState.sample = sample;
      this.webBatch.push(sample);
    }

    _flushWebBatch() {
      if (this.mode !== 'web_bluetooth' || !this.webBatch.length) return;
      const batch = this.webBatch;
      this.webBatch = [];
      const snap = this.getSnapshot();
      this.onUpdate?.(snap);
      this.onSamples?.(batch, snap);
    }

    async _onWebDisconnected(session) {
      if (this.webState.status === 'reconnecting') return;
      this._flushWebBatch();
      clearInterval(this.webFlushTimer);
      this.webFlushTimer = null;
      if (this.webManualDisconnect) {
        this.webState.status = 'offline';
        this._emitState();
        return;
      }
      if (!this.autoReconnect || !this.webDevice) {
        this.webState.status = 'available';
        this.webState.error = '浏览器直连已断开';
        this._toast('Web Bluetooth 连接已断开', 'warn');
        this._emitState();
        return;
      }
      for (let attempt = 1; attempt <= 5; attempt++) {
        if (this.webManualDisconnect || session !== this.webSession) return;
        this.webState.status = 'reconnecting';
        this.webState.reconnectAttempts = attempt;
        this.webState.error = `连接中断，正在第 ${attempt}/5 次重连…`;
        this._emitState();
        await new Promise((r) => setTimeout(r, Math.min(1500 * attempt, 8000)));
        if (this.webManualDisconnect || session !== this.webSession) return;
        try {
          await this._openWebGatt(this.webDevice, session);
          return;
        } catch { /* retry */ }
      }
      if (session !== this.webSession) return;
      this.webState.status = 'error';
      this.webState.error = '自动重连失败，请重新选择设备';
      this._toast(this.webState.error, 'err');
      this._emitState();
    }

    disconnectWebBluetooth(silent = false) {
      this.webManualDisconnect = true;
      this.webSession++;
      clearInterval(this.webFlushTimer);
      this.webFlushTimer = null;
      this.webDevice?.removeEventListener('gattserverdisconnected', this.disconnectListener);
      this.webChar?.removeEventListener('characteristicvaluechanged', this.packetListener);
      try { if (this.webDevice?.gatt?.connected) this.webDevice.gatt.disconnect(); } catch { /* noop */ }
      this.webDevice = this.webChar = null;
      this.webBatch = [];
      this.webGyroWindow = [];
      this.webState.status = 'offline';
      this.webState.error = '';
      if (!silent) {
        this._toast('已断开 Web Bluetooth 传感器', 'info');
        this._emitState();
      }
    }
  }

  window.StudioBLEDriver = StudioBLEDriver;
})();
