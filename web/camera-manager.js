/* Headless Commercial Sports Camera & Binary WebSocket Pose Driver for Vue 3
 * Features:
 *  - Multi-camera enumeration, devicechange hot-plug, live hot-swap
 *  - Resolution (auto/480p/720p/1080p) & Target FPS (30/60) with graceful fallback
 *  - Binary WebSocket (/ws/pose) zero-Base64 streaming + HTTP binary fallback
 *  - Adaptive EMA keypoint smoothing + Color-Coded Anatomical Skeleton + Angle HUD
 *  - Snapshot PNG & Synchronized WebM + Pose/IMU Session Recording
 */
(() => {
  const FALLBACK_LINKS = [
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12],
    [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 1],
    [0, 2], [1, 3], [2, 4],
  ];

  const RESOLUTION_PRESETS = {
    auto: null,
    '480p': { width: { ideal: 640 }, height: { ideal: 480 } },
    '720p': { width: { ideal: 1280 }, height: { ideal: 720 } },
    '1080p': { width: { ideal: 1920 }, height: { ideal: 1080 } },
  };

  function validKeypoint(point, width, height) {
    return (
      Boolean(point) &&
      Number.isFinite(point.x) &&
      Number.isFinite(point.y) &&
      Number.isFinite(point.confidence) &&
      point.confidence > 0.05 &&
      point.x >= 0 &&
      point.y >= 0 &&
      point.x <= width &&
      point.y <= height &&
      !(point.x < 1 && point.y < 1)
    );
  }

  function computeJointAngle(person, first, center, last) {
    if (!person || !person.length) return null;
    const find = (name) => person.find((p) => p.name.toLowerCase() === name);
    const a = find(first), b = find(center), c = find(last);
    if (![a, b, c].every((p) => p && p.confidence >= 0.15)) return null;
    const rad = Math.atan2(c.y - b.y, c.x - b.x) - Math.atan2(a.y - b.y, a.x - b.x);
    let deg = Math.abs(((rad * 180) / Math.PI + 360) % 360);
    if (deg > 180) deg = 360 - deg;
    return { deg: Math.round(deg), x: b.x, y: b.y };
  }

  function describeCameraError(err) {
    const name = err?.name || '';
    if (!navigator.mediaDevices?.getUserMedia) {
      return '当前环境不支持摄像头 API，请使用现代浏览器通过 http://127.0.0.1 或 HTTPS 访问';
    }
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      return '摄像头权限被拒绝，请在浏览器地址栏左侧允许访问摄像头后重试';
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return '未检测到可用摄像头设备，请检查 USB 摄像头连接状态';
    }
    if (name === 'NotReadableError' || name === 'TrackStartError') {
      return '摄像头正被其他软件占用，请关闭占用程序后重试';
    }
    if (name === 'OverconstrainedError') {
      return '所选分辨率或帧率超出该摄像头硬件能力，已自动切换为兼容模式';
    }
    return `无法启动摄像头：${err?.message || name || '未知错误'}`;
  }

  function drawBiomechanicalSkeleton(ctx, data, vw, vh, opts = {}) {
    const { mirror = false, displayThreshold = 0.2, showAngleHud = false } = opts;
    if (!data?.points?.length || !vw || !vh) return;
    const srcW = data.width || vw;
    const srcH = data.height || vh;
    const sx = vw / srcW;
    const sy = vh / srcH;
    const mapX = (x) => (mirror ? vw - x * sx : x * sx);
    const mapY = (y) => y * sy;

    const alphaOf = (pt) =>
      pt.confidence <= displayThreshold / 2
        ? 0
        : displayThreshold <= 0
          ? 1
          : Math.max(0.18, Math.min(1, (pt.confidence - displayThreshold / 2) / (displayThreshold / 2)));

    const sideColor = (name = '') => {
      const lower = String(name).toLowerCase();
      if (lower.includes('left')) return '#38bdf8';
      if (lower.includes('right')) return '#34d399';
      return '#a7f3d0';
    };

    ctx.save();
    const links = data.skeleton || FALLBACK_LINKS;
    const lineW = Math.max(2.4, vw / 360);
    const dotR = Math.max(3.6, vw / 230);

    for (const person of data.points) {
      ctx.lineCap = 'round';
      ctx.lineWidth = lineW;
      ctx.shadowBlur = 8;
      for (const [a, b] of links) {
        if (!validKeypoint(person[a], srcW, srcH) || !validKeypoint(person[b], srcW, srcH)) continue;
        const op = Math.min(alphaOf(person[a]), alphaOf(person[b]));
        if (!op) continue;
        const color = sideColor(person[a].name || person[b].name);
        ctx.globalAlpha = op * 0.92;
        ctx.strokeStyle = color;
        ctx.shadowColor = color;
        ctx.beginPath();
        ctx.moveTo(mapX(person[a].x), mapY(person[a].y));
        ctx.lineTo(mapX(person[b].x), mapY(person[b].y));
        ctx.stroke();
      }

      ctx.shadowBlur = 0;
      for (const pt of person) {
        if (!validKeypoint(pt, srcW, srcH)) continue;
        const op = alphaOf(pt);
        if (!op) continue;
        const color = sideColor(pt.name);
        const px = mapX(pt.x), py = mapY(pt.y);
        ctx.globalAlpha = op;
        ctx.beginPath();
        ctx.arc(px, py, dotR + 1.4, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(7, 11, 20, 0.72)';
        ctx.fill();
        ctx.beginPath();
        ctx.arc(px, py, dotR, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.beginPath();
        ctx.arc(px, py, Math.max(1.4, dotR * 0.42), 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
      }
    }

    if (showAngleHud && data.points[0]) {
      const primary = data.points[0];
      const joints = [
        ['左肘', computeJointAngle(primary, 'left_shoulder', 'left_elbow', 'left_wrist')],
        ['右肘', computeJointAngle(primary, 'right_shoulder', 'right_elbow', 'right_wrist')],
        ['左膝', computeJointAngle(primary, 'left_hip', 'left_knee', 'left_ankle')],
        ['右膝', computeJointAngle(primary, 'right_hip', 'right_knee', 'right_ankle')],
      ];
      ctx.globalAlpha = 0.94;
      const fontSize = Math.max(12, Math.round(vw / 68));
      ctx.font = `700 ${fontSize}px -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif`;
      for (const [label, info] of joints) {
        if (!info) continue;
        const text = `${label} ${info.deg}°`;
        const tx = mapX(info.x) + 10;
        const ty = mapY(info.y) - 8;
        const padX = 6;
        const tw = ctx.measureText(text).width + padX * 2;
        const th = fontSize + 8;
        ctx.fillStyle = 'rgba(7, 11, 20, 0.8)';
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(tx, ty - th + 4, tw, th, 5) : ctx.rect(tx, ty - th + 4, tw, th);
        ctx.fill();
        ctx.fillStyle = '#f8fafc';
        ctx.fillText(text, tx + padX, ty - 2);
      }
    }
    ctx.restore();
  }

  // One independent track per video. Coordinates use the submitted image's
  // pixels. Mirroring and display scaling happen only when drawing.
  class ShuttleTrack {
    constructor(onChange, onError) {
      this.onChange = onChange;
      this.onError = onError;
      this.points = [];
      this.frame = null;
      this.pending = null;
    }

    reset() {
      this.pending?.controller.abort();
      this.pending = null;
      this.points = [];
      this.frame = null;
      this.onChange(null);
    }

    // Prefer detections close to the previous flight path. Prediction is used
    // only to choose among real detections, never to fill a missed frame.
    update(data, time) {
      const { width, height, candidates, inferenceMs, model } = data;
      if (this.frame && (this.frame.width !== width || this.frame.height !== height ||
          time <= this.frame.time || time - this.frame.time > 0.35)) {
        this.points = [];
      }
      this.points = this.points.filter(p => time - p.time < 0.65);
      const last = this.points.at(-1);
      const prev = this.points.at(-2);
      const dt = last ? time - last.time : 0;
      if (dt > 0.22) this.points = [];
      const scale = Math.hypot(width, height);
      let point = null, bestScore = -Infinity;
      for (const candidate of candidates) {
        let score = candidate.confidence;
        if (this.points.length) {
          const jump = Math.hypot(candidate.x - last.x, candidate.y - last.y) / scale;
          if (jump > Math.min(0.5, 0.14 + dt * 3)) continue;
          const lead = prev ? Math.min(1.5, dt / (last.time - prev.time)) : 0;
          const x = last.x + (prev ? (last.x - prev.x) * lead : 0);
          const y = last.y + (prev ? (last.y - prev.y) * lead : 0);
          score -= Math.hypot(candidate.x - x, candidate.y - y) / scale;
        }
        if (score > bestScore) {
          point = candidate;
          bestScore = score;
        }
      }
      if (point) {
        this.points.push({ ...point, time });
        if (this.points.length > 30) this.points.shift();
      }
      this.frame = { time, width, height, model, inferenceMs, point };
      this.onChange(this.frame);
      return this.frame;
    }

    // Never queue video frames. An explicit pause/step can supersede an older
    // request, and a slow response cannot resurrect an old track after reset.
    sample(video, time, confidence, imgsz, capture) {
      if (this.frame?.time === time) return Promise.resolve(this.frame);
      if (this.pending?.time === time) return this.pending.promise;
      this.pending?.controller.abort();
      const controller = new AbortController();
      const task = { time, controller };
      this.pending = task;
      task.promise = this._detect(video, task, confidence, imgsz, capture);
      return task.promise;
    }

    async _detect(video, task, confidence, imgsz, capture) {
      const timeout = setTimeout(() => task.controller.abort(), 12000);
      try {
        const blob = await capture();
        if (this.pending !== task) return null;
        if (!blob) throw new Error('无法读取羽毛球识别画面');
        const query = new URLSearchParams({ confidence, imgsz });
        const response = await fetch('/api/shuttle/infer-binary?' + query, {
          method: 'POST', body: blob, signal: task.controller.signal,
          headers: { 'Content-Type': 'image/jpeg' },
        });
        const data = await response.json();
        if (this.pending !== task) return null;
        if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '羽毛球识别请求失败');
        if (Math.abs(video.currentTime - task.time) > 0.3) {
          this.reset();
          return null;
        }
        return this.update(data, task.time);
      } catch (err) {
        if (this.pending === task) {
          this.reset();
          this.onError(err.name === 'AbortError' ? '羽毛球识别超时' : err.message);
        }
        return null;
      } finally {
        clearTimeout(timeout);
        if (this.pending === task) this.pending = null;
      }
    }

    draw(ctx, width, height, mirror, showTrail) {
      const frame = this.frame;
      if (!frame || !width || !height) return;
      const x = p => (mirror ? 1 - p.x / frame.width : p.x / frame.width) * width;
      const y = p => p.y * height / frame.height;
      const unit = Math.max(1, width / 850);
      ctx.save();
      ctx.lineCap = 'round';
      ctx.shadowColor = 'rgba(0, 20, 24, .9)';
      ctx.shadowBlur = unit * 2;
      ctx.strokeStyle = '#ffcc45';
      if (showTrail) {
        for (let i = 1; i < this.points.length; i++) {
          const a = this.points[i - 1], b = this.points[i];
          if (b.time - a.time > 0.13) continue;
          const opacity = Math.max(0, 1 - (frame.time - a.time) / 0.65);
          ctx.globalAlpha = opacity;
          ctx.lineWidth = unit * (1 + 2 * opacity);
          ctx.beginPath();
          ctx.moveTo(x(a), y(a));
          ctx.lineTo(x(b), y(b));
          ctx.stroke();
        }
      }
      if (frame.point) {
        const p = frame.point;
        const radius = Math.max(12 * unit, 0.7 * Math.max(p.w * width / frame.width, p.h * height / frame.height));
        ctx.globalAlpha = 1;
        ctx.lineWidth = unit * 2.4;
        ctx.beginPath();
        ctx.arc(x(p), y(p), radius, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = unit * 1.8;
        for (const [dx, dy] of [[1,0], [-1,0], [0,1], [0,-1]]) {
          ctx.beginPath();
          ctx.moveTo(x(p) + dx * radius, y(p) + dy * radius);
          ctx.lineTo(x(p) + dx * (radius + unit * 5), y(p) + dy * (radius + unit * 5));
          ctx.stroke();
        }
      }
      ctx.restore();
    }
  }

  class StudioCameraDriver {
    constructor() {
      this.videoEl = null;
      this.overlayEl = null;
      this.overlayCtx = null;

      this.stream = null;
      this.running = false;
      this.busy = false;
      this.analysisEnabled = true;
      this.devices = [];

      // Settings (synced with Vue reactive prefs)
      this.config = {
        deviceId: localStorage.getItem('studio.cam.deviceId') || '',
        resolution: localStorage.getItem('studio.cam.resolution') || '480p',
        targetFps: Number(localStorage.getItem('studio.cam.targetFps') || '30'),
        mirror: localStorage.getItem('studio.cam.mirror') !== 'false',
        showSkeleton: localStorage.getItem('studio.cam.skeleton') !== 'false',
        shuttleEnabled: localStorage.getItem('studio.shuttle.enabled') === 'true',
        shuttleTrail: localStorage.getItem('studio.shuttle.trail') !== 'false',
        shuttleConfidence: Number(localStorage.getItem('studio.shuttle.confidence') || '0.18'),
        showAngleHud: localStorage.getItem('studio.cam.angleHud') === 'true',
        smooth: localStorage.getItem('studio.cam.smooth') !== 'false',
        confidence: 0.25,
        display: 0.2,
        imgsz: Number(localStorage.getItem('studio.pose.imgsz') || '640'),
        jpegQuality: Number(localStorage.getItem('studio.pose.jpegQuality') || '0.78'),
        inferCapFps: Number(localStorage.getItem('studio.pose.capFps') || '0'),
      };

      this.captureCanvas = document.createElement('canvas');
      this.captureCtx = this.captureCanvas.getContext('2d', { willReadFrequently: false });

      this.ws = null;
      this.wsReady = false;
      this.pendingResolve = null;
      this.pendingTimer = null;
      this.transportMode = 'idle';

      this.smoothedPoints = null;
      this.lastPoseData = null;
      this.lastVideoTime = 0;
      this.previewCallback = null;
      this.previewFrames = 0;
      this.previewWindow = 0;
      this.inferFrames = 0;
      this.inferWindow = 0;
      this.startedAt = 0;
      this.requestTimer = null;
      this.lastInferStart = 0;
      this.telemetry = [];

      // Synchronized WebM Recording
      this.recording = false;
      this.mediaRecorder = null;
      this.recordedChunks = [];
      this.recordCanvas = null;
      this.recordCtx = null;
      this.recordRaf = null;
      this.recordStartedAt = 0;
      this.sessionBuffer = null;

      // Callbacks attached by Vue app
      this.onShuttle = null;
      this.onShuttleError = null;
      this.shuttle = new ShuttleTrack(frame => {
        if (this.running) this.drawCurrentPose(this.lastPoseData);
        this.onShuttle?.(frame);
      }, message => this.onShuttleError?.(message));
      this.onDevices = null;
      this.onStatus = null;
      this.onPose = null;
      this.onStats = null;
      this.onRecording = null;
      this.onSessionSaved = null;
      this.onNotify = null;

      this._onDeviceChange = () => this.refreshDevices(true);
    }

    attach(videoEl, overlayEl) {
      this.videoEl = videoEl;
      this.overlayEl = overlayEl;
      this.overlayCtx = overlayEl?.getContext('2d') || null;
      this.refreshDevices(false);
      navigator.mediaDevices?.addEventListener?.('devicechange', this._onDeviceChange);
    }

    destroy() {
      navigator.mediaDevices?.removeEventListener?.('devicechange', this._onDeviceChange);
      if (this.recording) this.stopRecording(false);
      if (this.running) this.stop();
    }

    setAnalysisEnabled(enabled) {
      if (enabled === this.analysisEnabled) return;
      this.analysisEnabled = enabled;
      if (!enabled) {
        clearTimeout(this.requestTimer);
        this._closePoseWS();
        this.lastPoseData = null;
        this.smoothedPoints = null;
        this.shuttle.reset();
        this.onStatus?.({ transport: 'idle' });
      } else if (this.running) {
        this._openPoseWS();
        this._scheduleNextInfer();
      }
    }

    updateConfig(partial) {
      const needStreamRestart =
        this.running &&
        ((partial.deviceId !== undefined && partial.deviceId !== this.config.deviceId) ||
          (partial.resolution !== undefined && partial.resolution !== this.config.resolution) ||
          (partial.targetFps !== undefined && partial.targetFps !== this.config.targetFps));

      Object.assign(this.config, partial);
      if (partial.deviceId !== undefined) localStorage.setItem('studio.cam.deviceId', this.config.deviceId);
      if (partial.resolution !== undefined) localStorage.setItem('studio.cam.resolution', this.config.resolution);
      if (partial.targetFps !== undefined) localStorage.setItem('studio.cam.targetFps', String(this.config.targetFps));
      if (partial.mirror !== undefined) localStorage.setItem('studio.cam.mirror', String(this.config.mirror));
      if (partial.showSkeleton !== undefined) localStorage.setItem('studio.cam.skeleton', String(this.config.showSkeleton));
      if (partial.shuttleEnabled !== undefined) localStorage.setItem('studio.shuttle.enabled', String(this.config.shuttleEnabled));
      if (partial.shuttleTrail !== undefined) localStorage.setItem('studio.shuttle.trail', String(this.config.shuttleTrail));
      if (partial.shuttleConfidence !== undefined) localStorage.setItem('studio.shuttle.confidence', String(this.config.shuttleConfidence));
      if (partial.showAngleHud !== undefined) localStorage.setItem('studio.cam.angleHud', String(this.config.showAngleHud));
      if (partial.smooth !== undefined) {
        localStorage.setItem('studio.cam.smooth', String(this.config.smooth));
        this.smoothedPoints = null;
      }
      if (partial.imgsz !== undefined) localStorage.setItem('studio.pose.imgsz', String(this.config.imgsz));
      if (partial.jpegQuality !== undefined) localStorage.setItem('studio.pose.jpegQuality', String(this.config.jpegQuality));
      if (partial.inferCapFps !== undefined) localStorage.setItem('studio.pose.capFps', String(this.config.inferCapFps));

      if (partial.confidence !== undefined || partial.imgsz !== undefined) this.sendWsConfig();
      if (partial.shuttleEnabled !== undefined || partial.shuttleConfidence !== undefined || partial.imgsz !== undefined) {
        this.shuttle.reset();
      } else if (this.running) this.drawCurrentPose(this.lastPoseData);
      if (needStreamRestart) {
        this.restartStream('摄像头参数已热切换');
      }
    }

    pushImuForRecording(batch) {
      if (!this.recording || !this.sessionBuffer || !batch?.length) return;
      for (const s of batch) {
        this.sessionBuffer.imu.push({
          tMs: Math.round(performance.now() - this.recordStartedAt),
          wallMs: Math.round(s.time || Date.now()),
          seq: s.sequence,
          a: s.acceleration_m_s2,
          g: s.angular_velocity_rad_s,
          aMagG: s.accel_magnitude_g,
          gMagDps: s.gyro_magnitude_dps,
        });
      }
    }

    async refreshDevices(isHotPlug = false) {
      if (!navigator.mediaDevices?.enumerateDevices) {
        this.devices = [];
        this.onDevices?.([]);
        return [];
      }
      try {
        const all = await navigator.mediaDevices.enumerateDevices();
        this.devices = all
          .filter((d) => d.kind === 'videoinput')
          .map((d, i) => ({ deviceId: d.deviceId, label: d.label || `摄像头设备 ${i + 1}` }));
        if (!this.devices.some((d) => d.deviceId === this.config.deviceId) && this.devices[0]) {
          this.config.deviceId = this.devices[0].deviceId;
        }
        this.onDevices?.(this.devices, this.config.deviceId);
        if (isHotPlug) this.onNotify?.(`检测到摄像头设备变更（共 ${this.devices.length} 个可用）`, 'info');
        return this.devices;
      } catch {
        return [];
      }
    }

    _buildConstraints(strict = true) {
      const video = {};
      if (this.config.deviceId) {
        video.deviceId = strict ? { exact: this.config.deviceId } : { ideal: this.config.deviceId };
      } else {
        video.facingMode = 'user';
      }
      const preset = RESOLUTION_PRESETS[this.config.resolution];
      if (preset) {
        video.width = preset.width;
        video.height = preset.height;
      }
      if (this.config.targetFps) {
        video.frameRate = { ideal: this.config.targetFps, max: Math.max(60, this.config.targetFps) };
      }
      return { video, audio: false };
    }

    async _acquireStream() {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('当前浏览器不支持摄像头采集');
      try {
        return await navigator.mediaDevices.getUserMedia(this._buildConstraints(true));
      } catch (err) {
        if (err.name === 'OverconstrainedError' || err.name === 'NotFoundError') {
          this.onNotify?.('所选分辨率超出该摄像头能力，已自动切换为兼容模式', 'warn');
          return await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        }
        throw err;
      }
    }

    _inspectTrack(stream) {
      const track = stream.getVideoTracks()[0];
      if (!track) return { spec: '摄像头在线', resText: '' };
      const st = track.getSettings?.() || {};
      if (st.deviceId) this.config.deviceId = st.deviceId;
      const resText = st.width && st.height ? `${st.width}×${st.height}` : '';
      const fpsText = st.frameRate ? `${Math.round(st.frameRate)} FPS` : '';
      const spec = `${track.label || '摄像头'}${resText ? ' · ' + resText : ''}${fpsText ? ' @ ' + fpsText : ''}`;

      track.addEventListener('ended', () => {
        if (!this.running) return;
        this.onNotify?.('摄像头信号意外中断（可能已拔出或被其他程序占用）', 'err');
        this.stop();
      });
      return { spec, resText };
    }

    async start() {
      if (this.running || !this.videoEl) return;
      this.onStatus?.({ starting: true, running: false, hint: '正在请求摄像头权限…' });
      try {
        this.stream = await this._acquireStream();
        this.videoEl.srcObject = this.stream;
        await this.videoEl.play();
        await this.refreshDevices(false);
        const { spec, resText } = this._inspectTrack(this.stream);

        this.running = true;
        this.smoothedPoints = null;
        this.lastPoseData = null;
        this.previewWindow = performance.now();
        this.inferWindow = performance.now();
        this.previewFrames = 0;
        this.inferFrames = 0;
        this.startedAt = Date.now();

        if (this.analysisEnabled) this._openPoseWS();
        this.onStatus?.({
          starting: false,
          running: true,
          spec,
          resText,
          transport: this.transportMode,
          hint: window.StudioRemote ? '摄像头已开启 · 采集和推理将向服务器发送画面' : '摄像头已开启 · 图像仅在本机处理',
        });

        this._schedulePreview();
        this._scheduleNextInfer(0);
      } catch (err) {
        const msg = describeCameraError(err);
        this.stream?.getTracks().forEach((t) => t.stop());
        this.stream = null;
        this.onStatus?.({ starting: false, running: false, hint: msg, error: msg });
        this.onNotify?.(msg, 'err');
      }
    }

    async restartStream(reason) {
      if (!this.running) return;
      const old = this.stream;
      this.lastPoseData = null;
      this.shuttle.reset();
      try {
        old?.getTracks().forEach((t) => t.stop());
        this.stream = await this._acquireStream();
        this.videoEl.srcObject = this.stream;
        await this.videoEl.play();
        this.smoothedPoints = null;
        const { spec, resText } = this._inspectTrack(this.stream);
        this.onStatus?.({ starting: false, running: true, spec, resText, transport: this.transportMode });
        this.onNotify?.(reason, 'ok');
      } catch (err) {
        this.onNotify?.(describeCameraError(err), 'err');
        this.stop();
      }
    }

    stop() {
      if (this.recording) this.stopRecording(true);
      this.running = false;
      if (this.previewCallback != null) {
        if (this.videoEl?.cancelVideoFrameCallback) this.videoEl.cancelVideoFrameCallback(this.previewCallback);
        else cancelAnimationFrame(this.previewCallback);
        this.previewCallback = null;
      }
      this.shuttle.reset();
      clearTimeout(this.requestTimer);
      this.requestTimer = null;
      this._closePoseWS();

      this.stream?.getTracks().forEach((t) => t.stop());
      this.stream = null;
      if (this.videoEl) this.videoEl.srcObject = null;
      if (this.overlayCtx && this.overlayEl) {
        this.overlayCtx.clearRect(0, 0, this.overlayEl.width, this.overlayEl.height);
      }
      this.smoothedPoints = null;
      this.lastPoseData = null;

      this.onStatus?.({
        starting: false,
        running: false,
        spec: '多摄像头热切换 · WebSocket 低延迟通道',
        resText: '',
        transport: 'idle',
        hint: '开启摄像头即可采集样本或实时推理',
      });
    }

    _openPoseWS() {
      this._closePoseWS();
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      try {
        const ws = new WebSocket(`${proto}//${location.host}/ws/pose`);
        this.ws = ws;
        ws.onopen = () => {
          if (this.ws !== ws || !this.analysisEnabled) return;
          this.wsReady = true;
          this.transportMode = 'ws';
          this.sendWsConfig();
          this.onStatus?.({ transport: 'ws' });
        };
        ws.onmessage = (ev) => {
          if (this.ws !== ws || !this.analysisEnabled) return;
          try {
            const msg = JSON.parse(ev.data);
            if ((msg.type === 'pose' || msg.type === 'error') && this.pendingResolve) {
              const r = this.pendingResolve;
              this.pendingResolve = null;
              clearTimeout(this.pendingTimer);
              r(msg);
            }
          } catch { /* noop */ }
        };
        ws.onclose = () => {
          if (this.ws !== ws) return;
          if (this.ws === ws) {
            this.ws = null;
            this.wsReady = false;
            if (this.running) {
              this.transportMode = 'http';
              this.onStatus?.({ transport: 'http' });
            }
          }
          if (this.pendingResolve) {
            const r = this.pendingResolve;
            this.pendingResolve = null;
            clearTimeout(this.pendingTimer);
            r({ type: 'error', detail: '推理通道断开，自动切换 HTTP 二进制通道' });
          }
        };
        ws.onerror = () => { try { ws.close(); } catch { /* noop */ } };
      } catch {
        this.transportMode = 'http';
      }
    }

    _closePoseWS() {
      this.wsReady = false;
      this.transportMode = 'idle';
      clearTimeout(this.pendingTimer);
      this.pendingResolve?.({ type: 'error', detail: '摄像头已停止' });
      this.pendingResolve = null;
      if (this.ws) { try { this.ws.close(); } catch { /* noop */ } this.ws = null; }
    }

    sendWsConfig() {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
      this.ws.send(JSON.stringify({
        type: 'config',
        confidence: Number(this.config.confidence) || 0.25,
        imgsz: Number(this.config.imgsz) || 640,
      }));
    }

    _captureBlob() {
      const vw = this.videoEl?.videoWidth || 0;
      const vh = this.videoEl?.videoHeight || 0;
      if (!vw || !vh) return Promise.resolve(null);
      const targetW = Math.min(this.config.imgsz, vw);
      const targetH = Math.max(1, Math.round((targetW * vh) / vw));
      if (this.captureCanvas.width !== targetW || this.captureCanvas.height !== targetH) {
        this.captureCanvas.width = targetW;
        this.captureCanvas.height = targetH;
      }
      this.captureCtx.drawImage(this.videoEl, 0, 0, targetW, targetH);
      return new Promise((resolve) => this.captureCanvas.toBlob(resolve, 'image/jpeg', this.config.jpegQuality));
    }

    _sendWS(blob) {
      return new Promise((resolve) => {
        this.pendingResolve = resolve;
        this.pendingTimer = setTimeout(() => {
          if (this.pendingResolve === resolve) {
            this.pendingResolve = null;
            resolve({ type: 'error', detail: '推理超时' });
          }
        }, 8000);
        this.ws.send(blob);
      });
    }

    async _sendHTTP(blob) {
      const resp = await fetch(
        `/api/pose/infer-binary?confidence=${this.config.confidence}&imgsz=${this.config.imgsz}`,
        { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob }
      );
      const data = await resp.json();
      if (!resp.ok) return { type: 'error', detail: data.detail || '推理失败' };
      return { type: 'pose', transport: 'http', ...data };
    }

    _scheduleNextInfer(delayMs = 0) {
      if (!this.running || !this.analysisEnabled) return;
      clearTimeout(this.requestTimer);
      this.requestTimer = setTimeout(() => this._inferStep(), delayMs);
    }

    async _inferStep() {
      if (!this.running || this.busy || !this.analysisEnabled) return;
      if (!this.videoEl || this.videoEl.readyState < 2 || !this.videoEl.videoWidth) {
        this._scheduleNextInfer(40);
        return;
      }
      this.busy = true;
      this.lastInferStart = performance.now();
      let ok = false;
      try {
        const source = this.stream;
        const time = this.videoEl.currentTime;
        const session = this.recording ? this.sessionBuffer : null;
        const elapsedAtCapture = Math.round(this.lastInferStart - this.recordStartedAt);
        const blob = await this._captureBlob();
        if (!blob || !this.running || !this.analysisEnabled || source !== this.stream) return;
        // Share the camera JPEG. A busy shuttle detector skips frames instead of
        // holding up pose, BLE sampling or the next camera preview.
        if (this.config.shuttleEnabled && !this.shuttle.pending) {
          const previous = this.shuttle.frame;
          this.shuttle.sample(this.videoEl, time, this.config.shuttleConfidence, this.config.imgsz, () => blob)
            .then(frame => {
              // The camera clock may restart on a hot swap. Keep the same
              // monotonic timeline as WebM, pose and IMU throughout recording.
              if (frame && frame !== previous && session && session === this.sessionBuffer) {
                session.shuttle.push({ ...frame, tMs: elapsedAtCapture });
              }
            });
        }
        const result = (this.ws && this.ws.readyState === WebSocket.OPEN && this.wsReady)
          ? await this._sendWS(blob)
          : await this._sendHTTP(blob);
        if (!this.running || !this.analysisEnabled || source !== this.stream) return;
        const elapsed = Math.round(performance.now() - this.lastInferStart);

        if (result.type === 'error') {
          this._pushTelemetry(elapsed, false, 0, null);
          return;
        }
        ok = true;
        this.inferFrames += 1;
        let inferFps = null;
        const now = performance.now();
        if (now - this.inferWindow >= 1000) {
          inferFps = Math.round((this.inferFrames * 1000) / (now - this.inferWindow));
          this.inferWindow = now;
          this.inferFrames = 0;
        }

        const smoothed = this._applySmoothing(result);
        this.lastPoseData = smoothed;
        if (this.recording && this.sessionBuffer) {
          this.sessionBuffer.pose.push({
            tMs: Math.round(performance.now() - this.recordStartedAt),
            inferenceMs: result.inferenceMs,
            people: (result.points || []).length,
            firstPerson: result.points?.[0] || null,
          });
        }
        this.drawCurrentPose(smoothed);
        this._pushTelemetry(elapsed, true, (result.points || []).length, inferFps, result.inferenceMs);
        this.onPose?.(smoothed, elapsed, this.transportMode);
      } catch {
        if (this.running && this.analysisEnabled) this._pushTelemetry(0, false, 0, null);
      } finally {
        this.busy = false;
        if (this.running) {
          const minInterval = this.config.inferCapFps > 0 ? Math.round(1000 / this.config.inferCapFps) : 0;
          const spent = performance.now() - this.lastInferStart;
          this._scheduleNextInfer(ok ? Math.max(0, minInterval - spent) : 120);
        }
      }
    }

    _pushTelemetry(latency, ok, people, inferFps, modelMs = null) {
      this.telemetry.push({ latency, ok, people, time: Date.now() });
      if (this.telemetry.length > 40) this.telemetry.shift();
      const successPct = Math.round((this.telemetry.filter((t) => t.ok).length / this.telemetry.length) * 100);
      const valid = this.telemetry.filter((t) => t.latency > 0).map((t) => t.latency);
      const avgLatency = valid.length ? Math.round(valid.reduce((a, b) => a + b, 0) / valid.length) : 0;
      this.onStats?.({ latency, avgLatency, modelMs, successPct, people, inferFps, ok });
    }

    _applySmoothing(data) {
      if (!this.config.smooth || !data.points?.length) {
        this.smoothedPoints = null;
        return data;
      }
      const prev = this.smoothedPoints;
      const curr = data.points;
      if (!prev || prev.length !== curr.length) {
        this.smoothedPoints = curr.map((p) => p.map((k) => ({ ...k })));
        return data;
      }
      const diag = Math.hypot(data.width || 640, data.height || 480);
      const next = curr.map((person, pIdx) => {
        const prevP = prev[pIdx];
        if (!prevP || prevP.length !== person.length) return person.map((k) => ({ ...k }));
        return person.map((pt, kIdx) => {
          const old = prevP[kIdx];
          if (!validKeypoint(pt, data.width, data.height) || !validKeypoint(old, data.width, data.height)) {
            return { ...pt };
          }
          const speed = Math.hypot(pt.x - old.x, pt.y - old.y) / diag;
          const alpha = Math.min(0.92, Math.max(0.42, 0.42 + speed * 8.0));
          return { name: pt.name, x: old.x + alpha * (pt.x - old.x), y: old.y + alpha * (pt.y - old.y), confidence: pt.confidence };
        });
      });
      this.smoothedPoints = next;
      return { ...data, points: next };
    }

    drawCurrentPose(data) {
      if (!this.videoEl || !this.overlayEl || !this.overlayCtx) return;
      const vw = this.videoEl.videoWidth, vh = this.videoEl.videoHeight;
      if (!vw || !vh) return;
      if (this.overlayEl.width !== vw || this.overlayEl.height !== vh) {
        this.overlayEl.width = vw;
        this.overlayEl.height = vh;
      }
      this.overlayCtx.clearRect(0, 0, vw, vh);
      this._drawOverlays(this.overlayCtx, vw, vh, data);
    }

    _drawOverlays(ctx, w, h, data) {
      if (this.config.showSkeleton) {
        drawBiomechanicalSkeleton(ctx, data, w, h, {
          mirror: this.config.mirror,
          displayThreshold: Number(this.config.display) || 0.2,
          showAngleHud: this.config.showAngleHud,
        });
      }
      if (this.config.shuttleEnabled) this.shuttle.draw(ctx, w, h, this.config.mirror, this.config.shuttleTrail);
    }

    _schedulePreview() {
      // Only count newly presented video frames, not monitor refresh ticks.
      this.previewCallback = this.videoEl.requestVideoFrameCallback
        ? this.videoEl.requestVideoFrameCallback((t, meta) => this._previewLoop(t, meta.mediaTime))
        : requestAnimationFrame(t => this._previewLoop(t, this.videoEl.currentTime));
    }

    _previewLoop(now, mediaTime) {
      if (!this.running || !this.videoEl) return;
      if (mediaTime !== this.lastVideoTime) {
        this.previewFrames += 1;
        this.lastVideoTime = mediaTime;
      }
      if (now - this.previewWindow >= 1000) {
        const previewFps = Math.round((this.previewFrames * 1000) / (now - this.previewWindow));
        const durationSec = Math.floor((Date.now() - this.startedAt) / 1000);
        this.previewWindow = now;
        this.previewFrames = 0;
        this.onStats?.({ previewFps, durationSec });
      }
      this._schedulePreview();
    }

    _renderComposite(ctx, w, h) {
      ctx.save();
      if (this.config.mirror) {
        ctx.translate(w, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(this.videoEl, 0, 0, w, h);
      ctx.restore();
      this._drawOverlays(ctx, w, h, this.lastPoseData);
    }

    takeSnapshot() {
      if (!this.running || !this.videoEl?.videoWidth) return;
      const w = this.videoEl.videoWidth, h = this.videoEl.videoHeight;
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      const ctx = c.getContext('2d');
      this._renderComposite(ctx, w, h);
      const stamp = new Date().toLocaleString('zh-CN', { hour12: false });
      ctx.fillStyle = 'rgba(7, 11, 20, 0.78)';
      ctx.fillRect(14, h - 38, 290, 26);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '600 12px -apple-system, "Segoe UI", sans-serif';
      ctx.fillText(`羽动 AI Motion Studio · ${stamp}`, 22, h - 21);
      c.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `yudong-snapshot-${Date.now()}.png`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
        this.onNotify?.('实时画面截图已保存', 'ok');
      }, 'image/png');
    }

    startRecording(imuDeviceName = null) {
      if (!this.running || this.recording) return;
      if (typeof MediaRecorder === 'undefined') {
        this.onNotify?.('当前浏览器不支持本地视频录制 (MediaRecorder)', 'warn');
        return;
      }
      const w = this.videoEl.videoWidth || 1280, h = this.videoEl.videoHeight || 720;
      this.recordCanvas = document.createElement('canvas');
      this.recordCanvas.width = w; this.recordCanvas.height = h;
      this.recordCtx = this.recordCanvas.getContext('2d');

      const drawLoop = () => {
        if (!this.recording) return;
        this._renderComposite(this.recordCtx, w, h);
        this.recordRaf = requestAnimationFrame(drawLoop);
      };
      const stream = this.recordCanvas.captureStream ? this.recordCanvas.captureStream(30) : this.stream;
      const mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find((m) => MediaRecorder.isTypeSupported(m)) || '';
      try {
        this.mediaRecorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
      } catch (err) {
        this.onNotify?.(`无法启动录制：${err.message}`, 'err');
        return;
      }

      this.recordedChunks = [];
      this.recordStartedAt = performance.now();
      this.sessionBuffer = {
        id: crypto.randomUUID ? crypto.randomUUID() : `rec-${Date.now()}`,
        kind: 'session',
        created: new Date().toISOString(),
        resolution: `${w}x${h}`,
        imuDevice: imuDeviceName,
        shuttle: [],
        pose: [],
        imu: [],
      };
      this.mediaRecorder.ondataavailable = (e) => { if (e.data?.size > 0) this.recordedChunks.push(e.data); };
      this.mediaRecorder.onstop = () => this._finalizeRecording();

      this.recording = true;
      this.mediaRecorder.start(500);
      drawLoop();
      this.onRecording?.(true, 0);
      this._recTick = setInterval(() => {
        this.onRecording?.(true, Math.floor((performance.now() - this.recordStartedAt) / 1000));
      }, 500);
      this.onNotify?.('开始同步录制 WebM 视频与姿态/IMU 数据', 'info');
    }

    stopRecording(saveFiles = true) {
      if (!this.recording) return;
      this.recording = false;
      this._exportRec = saveFiles;
      cancelAnimationFrame(this.recordRaf);
      clearInterval(this._recTick);
      this.onRecording?.(false, 0);
      try { if (this.mediaRecorder?.state !== 'inactive') this.mediaRecorder.stop(); } catch { /* noop */ }
    }

    _finalizeRecording() {
      const durationSec = +((performance.now() - this.recordStartedAt) / 1000).toFixed(1);
      const session = this.sessionBuffer;
      this.sessionBuffer = null;
      if (!this._exportRec || !session) return;

      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      const videoBlob = new Blob(this.recordedChunks, { type: 'video/webm' });
      this.recordedChunks = [];
      if (videoBlob.size > 0) {
        const url = URL.createObjectURL(videoBlob);
        const a = document.createElement('a');
        a.href = url; a.download = `yudong-capture-${stamp}.webm`; a.click();
        setTimeout(() => URL.revokeObjectURL(url), 2000);
      }

      const maxAccelG = session.imu.reduce((m, s) => Math.max(m, s.aMagG || 0), 0);
      const maxGyroDps = session.imu.reduce((m, s) => Math.max(m, s.gMagDps || 0), 0);
      const avgInfer = session.pose.length
        ? +(session.pose.reduce((s, p) => s + (p.inferenceMs || 0), 0) / session.pose.length).toFixed(1)
        : 0;
      const summary = {
        id: session.id,
        kind: 'session',
        name: `实时同步录制 (${session.resolution})`,
        created: session.created,
        time: durationSec,
        people: session.pose.reduce((m, p) => Math.max(m, p.people || 0), 0),
        poseFrames: session.pose.length,
        shuttleFrames: session.shuttle.length,
        shuttleHits: session.shuttle.filter(frame => frame.point).length,
        imuSamples: session.imu.length,
        imuDevice: session.imuDevice,
        peakAccelG: +maxAccelG.toFixed(2),
        peakGyroDps: Math.round(maxGyroDps),
        inferenceMs: avgInfer,
      };
      if (session.pose.length || session.imu.length || session.shuttle.length) {
        const jsonBlob = new Blob(
          [JSON.stringify({ summary, pose: session.pose, imu: session.imu, shuttle: session.shuttle }, null, 2)],
          { type: 'application/json' }
        );
        const url = URL.createObjectURL(jsonBlob);
        const a = document.createElement('a');
        a.href = url; a.download = `yudong-telemetry-${stamp}.json`; a.click();
        setTimeout(() => URL.revokeObjectURL(url), 2000);
      }
      this.onSessionSaved?.(summary);
      this.onNotify?.(`录制完成（${durationSec}s · ${session.pose.length} 姿态帧 · ${session.imu.length} IMU 样本），已导出归档`, 'ok');
    }
  }

  window.StudioVisionUtils = { validKeypoint, computeJointAngle, drawBiomechanicalSkeleton, ShuttleTrack };
  window.StudioCameraDriver = StudioCameraDriver;
})();
