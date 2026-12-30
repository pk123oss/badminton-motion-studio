/* Capture the unannotated camera track. Local mode copies the original pixels.
 * Remote mode uses software-preferred VP8 for transport, preserving each PTS. */
(() => {
  const formats = ['I420', 'NV12', 'BGRA', 'RGBA', 'BGRX', 'RGBX'];
  const headerBytes = 21;
  // Windows BLE may deliver several 20 ms readings together. Hold the tail
  // until the server can trim by the racket's sampling clock.
  const drainMs = 160;
  const wallTime = () => performance.timeOrigin + performance.now();
  const vp8 = 6;
  const reasonText = {
    camera: '摄像头已断开', bluetooth: '球拍连接中断或已更换',
    timeout: '超过 1.8 秒未收到球拍数据', flush: '末尾蓝牙数据读取失败',
    backlog: '视频发送积压，请降低到 480p / 30 FPS 或检查上行网络',
    encoder: '视频压缩跟不上摄像头，请降低分辨率或帧率',
  };

  function frameBuffer(timestamp, read, width, height, kind, size) {
    const buffer = new ArrayBuffer(headerBytes + size);
    const head = new DataView(buffer);
    head.setFloat64(0, timestamp, true);
    head.setFloat64(8, read, true);
    head.setUint16(16, width, true);
    head.setUint16(18, height, true);
    head.setUint8(20, kind);
    return buffer;
  }

  class RawCapture {
    static reasonText = reasonText;
    constructor(track, info, onReady, onStopping, flushPackets) {
      this.track = track;
      this.info = info;
      this.needsVideo = info.modality !== 'imu';
      this.needsImu = info.modality !== 'pose';
      this.onReady = onReady;
      this.onStopping = onStopping;
      this.flushPackets = flushPackets;
      this.packets = [];
      this.seen = new Set();
      this.frames = 0;
      this.reason = '';
      this.pending = new Map();
      this.submitted = 0;
      this.latency = null;
      this.startedAt = null;
      this.stoppedAt = null;
      this.done = false;
    }

    async run() {
      if (this.needsVideo && !window.MediaStreamTrackProcessor) {
        return Promise.reject(new Error('此浏览器不支持原始视频帧采集，请使用本机 Chrome 或 Edge'));
      }
      if (this.needsVideo && this.info.transport === 'vp8') await this.prepareEncoder();
      if (this.done) throw new Error('采集已取消');
      return new Promise((resolve, reject) => {
        this.resolve = resolve;
        this.reject = reject;
        const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
        const ws = this.ws = new WebSocket(proto + '//' + location.host + '/ws/capture');
        ws.onopen = () => ws.send(JSON.stringify(this.info));
        ws.onclose = () => this.fail('采集服务连接中断，未确认保存，请检查网络和采集目录');
        ws.onmessage = event => {
          if (this.done) return;
          try {
            const msg = JSON.parse(event.data);
            if (msg.type === 'error') return this.fail(msg.detail);
            if (msg.type === 'saved') {
              this.done = true;
              resolve(msg);
              return;
            }
            if (msg.type !== 'ready') return;
            if (this.needsVideo) {
              if (this.track?.readyState !== 'live') return this.fail('摄像头已断开');
              const processor = new MediaStreamTrackProcessor({ track: this.track, maxBufferSize: 5 });
              this.reader = processor.readable.getReader();
            }
            this.startedAt = wallTime();
            this.onReady(msg.maxSeconds);
            if (this.needsVideo) this.pump().catch(err => this.fail(err.message));
          } catch (err) {
            this.fail(err.message);
          }
        };
      });
    }

    async prepareEncoder() {
      if (!window.VideoEncoder) throw new Error('远程采集需要支持 WebCodecs 的新版 Chrome 或 Edge');
      const { width, height } = this.track.getSettings();
      const config = {
        codec: 'vp8', width, height, framerate: this.info.fps,
        bitrate: Math.round(Math.min(12000000, Math.max(1500000, width * height * this.info.fps * 0.16))),
        hardwareAcceleration: 'prefer-software', latencyMode: 'realtime',
      };
      const result = await window.VideoEncoder.isConfigSupported(config);
      if (!result.supported) throw new Error('当前浏览器不支持此规格的 VP8 压缩传输，请使用新版 Chrome 或 Edge 并选择 480p');
      if (this.done) return;
      this.encoder = new window.VideoEncoder({
        error: () => this.fail('压缩传输失败，请选择 480p / 30 FPS 后重试'),
        output: chunk => {
          if (this.done) return;
          const read = this.pending.get(chunk.timestamp);
          if (read == null || this.pending.keys().next().value !== chunk.timestamp) {
            this.fail('压缩过程中丢帧，未保存。请降低分辨率或帧率');
            return;
          }
          this.pending.delete(chunk.timestamp);
          try {
            const buffer = frameBuffer(chunk.timestamp, read, width, height, vp8, chunk.byteLength);
            chunk.copyTo(new Uint8Array(buffer, headerBytes));
            this.ws.send(buffer);
            this.frames++;
          } catch { this.fail('视频帧发送失败，请检查网络连接'); }
        },
      });
      this.encoder.configure(config);
      this.encodedSize = { width, height };
    }

    ingest(batch, device) {
      if (!this.needsImu || this.startedAt === null || this.done || device !== this.info.device) return;
      const page_ms = wallTime();
      for (const s of batch) {
        if (!s.raw || s.time < this.startedAt || (this.stoppedAt !== null && s.time > this.stoppedAt + drainMs)) continue;
        if (s.deviceId && s.deviceId !== device) continue;
        const key = s.timestamp + ':' + s.sequence;
        if (this.seen.has(key)) continue;
        this.seen.add(key);
        this.latency = page_ms - s.time;
        this.packets.push({
          sequence: s.sequence, timestamp: s.timestamp, time: s.time, page_ms,
          raw: s.raw, a: s.acceleration_m_s2, g: s.angular_velocity_rad_s, gap: s.gap,
          protocol: s.protocol || 1,
        });
      }
    }

    async pump() {
      while (!this.done && this.stoppedAt === null) {
        const { value: frame, done } = await this.reader.read();
        if (done) {
          if (this.stoppedAt === null) this.stop(true, 'camera');
          break;
        }
        try {
          const read = wallTime();
          if (this.ws.bufferedAmount > (this.encoder ? 8 : 32) * 1024 * 1024) {
            this.stop(true, 'backlog');
            break;
          }
          const { width, height } = frame.visibleRect;
          if (this.encoder) {
            if (width !== this.encodedSize.width || height !== this.encodedSize.height) {
              throw new Error('摄像头尺寸变化，请重新开启摄像头');
            }
            if (this.pending.size >= 16) {
              this.stop(true, 'encoder');
              break;
            }
            this.pending.set(frame.timestamp, read);
            this.encoder.encode(frame, { keyFrame: this.submitted++ % 60 === 0 });
            continue;
          }
          const kind = formats.indexOf(frame.format);
          if (kind < 0) throw new Error('不支持的摄像头像素格式，请切换摄像头或分辨率');
          const buffer = frameBuffer(frame.timestamp, read, width, height, kind, frame.allocationSize());
          await frame.copyTo(new Uint8Array(buffer, headerBytes));
          if (this.done) return;
          this.ws.send(buffer);
          this.frames++;
        } finally {
          frame.close();
        }
      }
      await this.finish();
    }

    async finish() {
      if (this.done) return;
      if (this.needsImu) {
        await new Promise(resolve => setTimeout(resolve, drainMs));
        if (this.done) return;
        try {
          await this.flushPackets?.();
        } catch {
          this.interrupted = true;
          this.reason ||= 'flush';
        }
      }
      if (this.done) return;
      if (this.encoder) {
        await this.encoder.flush();
        if (this.done) return;
        this.encoder.close();
        if (this.pending.size || this.frames !== this.submitted) return this.fail('压缩传输帧数不一致，未保存');
      }
      const empty = this.needsVideo && !this.frames ? '没有视频帧'
        : this.needsImu && !this.packets.length ? '没有传感器数据' : '';
      if (empty) return this.fail((reasonText[this.reason] || empty) + '，未保存样本');
      this.ws.send(JSON.stringify({
        started_at_ms: this.startedAt,
        packets: this.packets, frames: this.frames, interrupted: this.interrupted, reason: this.reason, stopped_at_ms: this.stoppedAt,
      }));
    }

    stop(interrupted = false, reason = '') {
      if (this.done || this.stoppedAt !== null) return;
      if (this.startedAt === null) return this.fail('采集已取消');
      this.interrupted = interrupted;
      this.reason = reason;
      this.stoppedAt = wallTime();
      this.onStopping();
      if (this.reader) this.reader.cancel().catch(() => {});
      else this.finish().catch(err => this.fail(err.message));
    }

    fail(message) {
      if (this.done) return;
      this.done = true;
      if (this.encoder && this.encoder.state !== 'closed') this.encoder.close();
      this.reader?.cancel().catch(() => {});
      this.ws?.close();
      this.reject?.(new Error(message));
    }
  }

  window.StudioRawCapture = RawCapture;
})();
