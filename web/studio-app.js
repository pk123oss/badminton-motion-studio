/* 羽动 Motion Studio Pro — Unified Vue 3 Composition API Application */
(() => {
  const { createApp, ref, reactive, computed, watch, onMounted, onBeforeUnmount, nextTick } = Vue;
  const ARC_LEN = 69.1;
  const MODALITY_LABELS = {
    pose: '人体关节', imu: '球拍 IMU', fusion: '融合模型',
  };
  const modes = {
    pose: { name: '仅视频', model: '人体关节', files: 'MP4', detail: '保存原始视频，训练时再提取人体关节。无需连接球拍。',
      training: '使用仅视频和同步样本的画面。提取 28 维关节特征，训练动作分类器。' },
    imu: { name: '仅球拍', model: '球拍 IMU', files: 'CSV', detail: '每包一行，保留六轴原值、时间戳和接收延迟。无需摄像头。',
      training: '使用仅球拍和同步样本的传感器数据。只读 CSV，训练 26 维 IMU 动作分类器。' },
    fusion: { name: '同步采集', model: '融合模型', files: 'MP4 + CSV', detail: '原始视频与逐帧 CSV 同时保存，两路数据也可以分开训练。',
      training: '只使用同步采集的样本，合并 28 维关节和 26 维 IMU 特征。' },
  };

  createApp({
    setup() {
      // ---------- UI Navigation & Theme ----------
      const theme = ref(localStorage.getItem('studio.theme') === 'dark' ? 'dark' : 'light');
      const activeTab = ref('collect'); // 'collect' | 'train' | 'infer' | 'assets'
      const stageMode = ref('camera');  // 'camera' | 'video'
      const dockChartTab = ref('acc');  // 'acc' | 'gyro' | 'latency' | 'hw'
      const assetSubTab = ref('dataset'); // 'dataset' | 'models' | 'archive'
      const bleDrawerOpen = ref(false);
      const settingsOpen = ref(false);
      const toasts = ref([]);

      // Template Refs
      const videoRef = ref(null);
      const overlayRef = ref(null);
      const stageWrapRef = ref(null);
      const dockChartRef = ref(null);
      const trainChartRef = ref(null);
      const offlineVideoRef = ref(null);
      const offlineWrapRef = ref(null);
      const offlineOverlayRef = ref(null);
      const shuttleOverlayRef = ref(null);

      // Hardware Drivers (guard against stale cached script)
      if (!window.StudioBLEDriver || !window.StudioCameraDriver || !window.StudioVisionUtils?.ShuttleTrack) {
        const reloadKey = 'studio.assetReloaded';
        if (!sessionStorage.getItem(reloadKey)) {
          sessionStorage.setItem(reloadKey, '1');
          location.reload();
        }
        throw new Error('前端驱动脚本版本不匹配，请按 Ctrl+F5 强制刷新页面');
      }
      sessionStorage.removeItem('studio.assetReloaded');
      const bleDriver = new window.StudioBLEDriver();
      const camDriver = new window.StudioCameraDriver();

      // ---------- Reactive Domain State ----------
      const ble = reactive(bleDriver.getSnapshot());

      const cam = reactive({
        running: false,
        starting: false,
        devices: [],
        spec: '多摄像头热切换 · WebSocket 低延迟通道',
        resText: '',
        transport: 'idle',
        hint: '开启摄像头即可采集标注样本或进行实时羽球动作推理',
        recording: false,
        recSeconds: 0,
        config: { ...camDriver.config },
      });

      const vision = reactive({
        previewFps: null,
        inferFps: null,
        latency: null,
        avgLatency: null,
        modelMs: null,
        successPct: null,
        people: 0,
        detected: false,
        reliablePoints: 0,
        totalPoints: 0,
        avgConfidence: null,
        keypointStrategy: '等待采集',
        angles: { leftElbow: null, rightElbow: null, leftKnee: null, rightKnee: null },
      });

      const sys = reactive({
        online: false,
        compatible: false,
        rawCapture: false,
        device: 'CPU',
        modelAvailable: false,
        modelError: '',
        backends: [],
        selectedBackend: 'yolo',
        cpu: null,
        memPct: null,
        memDetail: '-- / -- GB',
        gpu: null,
        gpuTemp: null,
        vramPct: null,
        vramDetail: '-- / -- GB',
      });

      const dataset = reactive({
        trainingCounts: { ready: 0, review: 0, excluded: 0 },
        captureDir: '',
        total: 0,
        distinctClasses: 0,
        classCounts: [],
        modalityCounts: { fusion: 0, pose: 0, imu: 0 },
        trainingByModality: {},
        defaultLabels: [],
        readiness: { ready: false, message: '正在加载数据集…' },
        samples: [],
      });
      const reviewFilter = ref('all');
      const reviewMode = ref('');
      const reviewData = computed(() => dataset.trainingByModality[reviewMode.value] || dataset);
      const previewSample = ref('');
      const updatingReview = ref(false);
      const videoBust = ref(0);
      const skeletonJob = reactive({
        status: 'idle',
        mode: '',
        currentSample: '',
        done: 0,
        total: 0,
        failed: 0,
        progress: 0,
        elapsedSec: 0,
        error: '',
      });
      let skeletonPollTimer = null;
      const unconvertedVideoCount = computed(() =>
        dataset.samples.filter(s => s.rawFolder && s.modality !== 'imu' && !s.skeletonOnly && !s.quality?.videoInvalid).length
      );
      const statusNames = { ready: '已选', review: '待复核', excluded: '已排除' };
      const visibleSamples = computed(() => {
        const target = reviewMode.value;
        const samples = target ? dataset.samples.filter(s => s.byModality?.[target])
          .map(s => ({ ...s, ...s.byModality[target] })) : dataset.samples;
        return samples.filter(s => reviewFilter.value === 'all' || s.trainingStatus === reviewFilter.value);
      });
      function openReviews(filter, mode = reviewMode.value) {
        reviewMode.value = mode;
        previewSample.value = '';
        reviewFilter.value = filter;
        assetSubTab.value = 'dataset';
        activeTab.value = 'assets';
      }
      async function reviewSample(sample, decision) {
        if (updatingReview.value || captureBusy.value) return;
        updatingReview.value = true;
        try {
          const resp = await fetch('/api/dataset/samples/' + encodeURIComponent(sample.id) + '/review', {
            method: 'PUT', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ decision, modality: reviewMode.value || null }),
          });
          if (!resp.ok) throw new Error('训练选择保存失败，请重新加载样本');
          applyDatasetSummary(await resp.json());
          notify('已更新训练选择，原始文件保留', 'ok');
        } catch (err) {
          notify(err.message || '保存失败，请检查连接', 'err');
        } finally {
          updatingReview.value = false;
        }
      }
      const sampleUrl = (s, file) => '/api/dataset/samples/' + encodeURIComponent(s.id) + '/files/' + file + (file === 'video.mp4' && videoBust.value ? '?v=' + videoBust.value : '');

      async function pollSkeletonJobOnce() {
        try {
          const resp = await fetch('/api/dataset/samples/skeletonize/status', { cache: 'no-store' });
          if (!resp.ok) return;
          const d = await resp.json();
          const prev = skeletonJob.status;
          Object.assign(skeletonJob, d);
          if (d.status !== 'running') {
            clearInterval(skeletonPollTimer);
            skeletonPollTimer = null;
            if (prev === 'running') {
              videoBust.value++;
              await refreshDataset();
              if (d.status === 'completed') {
                const msg = d.failed
                  ? `骨架视频转换完成：成功 ${d.done} 条，失败 ${d.failed} 条`
                  : `已将 ${d.done} 条视频转为纯黑 YOLO 骨架视频`;
                notify(msg, d.failed ? 'warn' : 'ok');
              } else if (d.status === 'failed') {
                notify(d.error || '骨架视频转换失败', 'err');
              }
            }
          }
        } catch { /* noop */ }
      }

      async function startSkeletonize(sample = null) {
        if (captureBusy.value || skeletonJob.status === 'running') return;
        const count = sample ? 1 : unconvertedVideoCount.value;
        if (!count) return notify('没有需要转换的原视频（均已为纯骨架）', 'info');
        const targetLabel = sample ? `「${sample.rawFolder || sample.labelName}」` : `全部 ${count} 条未转换视频`;
        const ok = window.confirm(
          `确定将${targetLabel}转为 YOLO 纯骨架视频吗？\n\n` +
          `• 生成纯黑背景 + YOLO 骨骼视频，直接替换原 video.mp4（不保留真人画面）\n` +
          `• 同时自动保存姿态关键点 pose.json，不影响后续模型训练`
        );
        if (!ok) return;
        try {
          const resp = await fetch('/api/dataset/samples/skeletonize', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sample_id: sample ? sample.id : null }),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || '启动骨架视频转换失败');
          Object.assign(skeletonJob, data);
          clearInterval(skeletonPollTimer);
          skeletonPollTimer = setInterval(pollSkeletonJobOnce, 500);
        } catch (err) {
          notify(err.message || '启动骨架视频转换失败', 'err');
        }
      }

      const collect = reactive({
        modality: 'fusion',
        selectedLabel: 'clear',
        selectedLabelName: '高远球',
        customLabel: '',
        durationSec: 0, // 0 = manual
        starting: false,
        saving: false,
        capturing: false,
        elapsedSec: 0,
        frameCount: 0,
        imuCount: 0,
        latency: null,
        lastSaved: null,
      });

      const train = reactive({
        lastMode: '',
        preparing: false,
        modelName: '',
        modality: 'fusion',
        epochs: 80,
        lr: 0.003,
        hiddenDim: 128,
        status: 'idle',
        epoch: 0,
        totalEpochs: 0,
        progress: 0,
        loss: null,
        trainAcc: null,
        valAcc: null,
        valNote: '',
        elapsedSec: 0,
        device: 'CUDA',
        error: '',
        history: [],
      });

      const models = reactive({
        activeIds: {},
        list: [],
      });

      const infer = reactive({
        target: 'fusion',
        autoEnabled: true,
        ready: false,
        predictedLabel: '',
        predictedName: '等待检测',
        confidence: null,
        inferenceMs: null,
        modelName: '',
        modality: '',
        probabilities: [],
        eventLog: [],
      });

      const offline = reactive({
        fileName: '',
        url: '',
        file: null,
        isDemo: false,
        currentTime: 0,
        playbackRate: 1,
        analyzing: false,
        resultText: '拖入或选择本地训练视频，支持 0.25x 慢放、±1 帧步进与整段动作检测',
        pose: poseReadout(null),
        hasResult: false,
        currentSummary: null,
        dragover: false,
      });

      const matchAnalyzer = reactive({
        available: false,
        model: 'Badminton Match Analyzer',
        weights: 'events.pt',
        error: '',
        status: 'idle',
        stage: '',
        progress: 0,
        processedFrames: 0,
        totalFrames: 0,
        elapsedSec: 0,
        result: null,
      });
      let matchPollTimer = null;

      const activeMatchEvent = computed(() => {
        const events = matchAnalyzer.result?.events || [];
        if (!events.length) return null;
        const t = offline.currentTime + 0.08;
        let current = null;
        for (const ev of events) {
          if (ev.timeSec <= t) current = ev;
          else break;
        }
        return current;
      });

      const captureBusy = computed(() => collect.starting || collect.capturing || collect.saving);
      const needsVideo = computed(() => collect.modality !== 'imu');
      const needsImu = computed(() => collect.modality !== 'pose');
      const trainData = computed(() => dataset.trainingByModality[train.modality] || dataset);
      const selectedModel = computed(() => models.list.find(m => m.id === models.activeIds[infer.target]));
      const sensorStage = computed(() => stageMode.value === 'camera' && !cam.recording &&
        ((activeTab.value === 'collect' && !needsVideo.value) ||
        (activeTab.value === 'infer' && infer.target === 'imu' && !cam.config.shuttleEnabled)));
      const rawPreview = computed(() => captureBusy.value ||
        (stageMode.value === 'camera' && activeTab.value !== 'infer' && !cam.recording));
      const clockMs = ref(Date.now());
      const lastPacket = reactive({ device: '', time: 0, latency: null });
      const imuReady = computed(() => ble.active && !!ble.selectedId &&
        lastPacket.device === String(ble.selectedId) && clockMs.value - lastPacket.time < 1800);
      const captureHint = computed(() => {
        if (collect.starting) return '正在暂停分析并准备写入文件…';
        if (collect.saving) return '正在校验并保存 ' + modes[collect.modality].files;
        if (collect.capturing) return needsVideo.value ? '正在采集原始画面，镜像只影响预览' : '正在记录球拍六轴数据';
        if (!sys.online) return '正在等待采集服务连接';
        if (!sys.rawCapture || !window.StudioRawCapture) return '请重启平台并刷新页面以启用独立采集';
        if (train.status === 'running') return '请在训练完成后采集';
        if (cam.recording) return '请先结束 WebM 录制';
        if (needsVideo.value) {
          if (!window.MediaStreamTrackProcessor || (ble.remote && !window.VideoEncoder)) return '视频采集需要新版 Chrome 或 Edge';
          if (stageMode.value !== 'camera') return '请切换到实时摄像头';
          if (!cam.running) return '请先开启摄像头';
        }
        if (needsImu.value) {
          if (ble.remote && ble.webHint) return ble.webHint;
          if (!ble.active) return '请连接球拍 IMU';
          if (!imuReady.value) return '正在等待球拍发送六轴数据';
        }
        return '';
      });
      const captureButton = computed(() => collect.starting ? '准备采集…' : collect.saving ? '校验并保存…' :
        (collect.capturing ? '停止并保存' : '开始采集') + '「' + collect.selectedLabelName + '」');
      const capturePath = computed(() => {
        const dir = ble.remote ? '服务器 · 采集' : dataset.captureDir;
        return collect.lastSaved ? dir + (dir.includes('\\') ? '\\' : '/') + collect.lastSaved.rawFolder : dir;
      });
      const shuttle = reactive({
        available: null, demoAvailable: false, model: '', error: '', live: null, video: null,
        thresholdDraft: cam.config.shuttleConfidence,
      });
      const shuttleFrame = computed(() => stageMode.value === 'camera' ? shuttle.live : shuttle.video);
      const shuttleStatus = computed(() => {
        if (rawPreview.value) return '已暂停';
        if (!cam.config.shuttleEnabled) return '已关闭';
        if (stageMode.value === 'camera' ? !cam.running : !offline.url) return '等待画面';
        if (!shuttleFrame.value) return '识别中…';
        const point = shuttleFrame.value.point;
        return point ? '已识别 ' + Math.round(point.confidence * 100) + '%' : '未检出羽毛球';
      });
      const dockPose = computed(() => stageMode.value === 'video' ? offline.pose : vision);
      const offlineTrack = new window.StudioVisionUtils.ShuttleTrack(frame => {
        shuttle.video = frame;
        drawOfflineShuttle();
      }, shuttleFailed);
      const shuttleCapture = document.createElement('canvas');
      let videoCallback = null;
      let offlineRevision = 0;

      const archives = ref([]);
      const archiveSearch = ref('');

      // Internal Non-Reactive Buffers (zero Vue proxy overhead at 50Hz!)
      const chartSeries = { acc: [], gyro: [], latency: [], imuDelay: [], hw: [] };
      const windowPose = [];
      const windowImu = [];
      let rawCapture = null;
      let sampleTimer = null;
      let sampleAutoStop = null;
      let dockChart = null;
      let trainChart = null;
      let dockChartTimer = null;
      let trainPollTimer = null;
      let lastTrainStatus = 'idle';
      let healthTimer = null;
      let metricsTimer = null;
      let predictTimer = null;
      let predictBusy = false;
      let lastLoggedLabel = null;
      let lastLoggedAt = 0;

      // ---------- Helpers & Notifications ----------
      function notify(message, tone = 'info', duration = 3200) {
        if (!message) return;
        const id = Date.now() + Math.random();
        toasts.value.push({ id, message, tone });
        if (toasts.value.length > 3) toasts.value.shift();
        setTimeout(() => {
          toasts.value = toasts.value.filter((t) => t.id !== id);
        }, duration);
      }

      function refreshIcons() {
        nextTick(() => window.lucide?.createIcons?.({ attrs: { 'stroke-width': 1.8 } }));
      }

      function toggleTheme() {
        theme.value = theme.value === 'dark' ? 'light' : 'dark';
        if (theme.value === 'dark') document.documentElement.setAttribute('data-theme', 'dark');
        else document.documentElement.removeAttribute('data-theme');
        localStorage.setItem('studio.theme', theme.value);
        syncChartThemes();
        refreshIcons();
      }

      function arcOffset(deg) {
        if (deg == null || !Number.isFinite(deg)) return ARC_LEN.toFixed(1);
        const ratio = Math.max(0, Math.min(1, deg / 180));
        return (ARC_LEN * (1 - ratio)).toFixed(1);
      }

      function formatClock(sec) {
        const s = Math.max(0, Math.floor(sec || 0));
        return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
      }

      function modalityText(m) {
        return MODALITY_LABELS[m] || m;
      }

      function bleStatusBadge(dev) {
        switch (dev.status) {
          case 'connected': return { text: '已连接', cls: 'ok' };
          case 'connecting': return { text: '连接中…', cls: 'warn' };
          case 'reconnecting': return { text: `重连中 (${dev.reconnectAttempts || 1}/${dev.maxReconnectAttempts || 8})`, cls: 'warn' };
          case 'available': return { text: '可连接', cls: 'info' };
          case 'error': return { text: '异常', cls: 'err' };
          default: return { text: '离线', cls: '' };
        }
      }

      function signalLevel(q) {
        return { excellent: 4, good: 3, fair: 2, weak: 1 }[q] || 0;
      }

      function signalText(q, rssi) {
        const map = { excellent: '极佳', good: '良好', fair: '一般', weak: '较弱', unknown: '未知' };
        return Number.isFinite(rssi) ? `${rssi} dBm · ${map[q] || '未知'}` : (map[q] || '未知');
      }

      // ---------- Computed Views ----------
      const bleTopLabel = computed(() => {
        const sel = ble.selected;
        if (ble.active && sel) return `${sel.name} · ${(sel.sampleRateHz || 0).toFixed(0)}Hz`;
        if (sel?.status === 'connecting') return '蓝牙连接中…';
        if (sel?.status === 'reconnecting') return `重连中 (${sel.reconnectAttempts})`;
        const avail = ble.devices.filter((d) => d.status === 'available').length;
        return avail > 0 ? `发现 ${avail} 台 BLE` : '蓝牙未连接';
      });

      const bleDotClass = computed(() => {
        if (ble.active) return 'ok';
        if (ble.selected && ['connecting', 'reconnecting'].includes(ble.selected.status)) return 'warn';
        if (ble.selected?.status === 'error') return 'err';
        return ble.devices.some((d) => d.status === 'available') ? 'info' : '';
      });

      const imuAxes = computed(() => {
        const s = ble.active ? ble.selected?.sample : null;
        const acc = s?.acceleration_m_s2;
        const gyr = s?.angular_velocity_rad_s;
        const f = (v) => (Number.isFinite(v) ? v.toFixed(1) : '—');
        return [
          { k: 'AX', v: f(acc?.[0]) }, { k: 'AY', v: f(acc?.[1]) }, { k: 'AZ', v: f(acc?.[2]) },
          { k: 'GX', v: f(gyr?.[0]) }, { k: 'GY', v: f(gyr?.[1]) }, { k: 'GZ', v: f(gyr?.[2]) },
        ];
      });

      const accelBarPct = computed(() => {
        const v = ble.active ? ble.selected?.sample?.accel_magnitude_g : 0;
        const max = ble.selected?.sample?.protocol === 2 ? 16 : 2;
        return Number.isFinite(v) ? Math.min(100, (v / max) * 100) : 0;
      });

      const gyroBarPct = computed(() => {
        const v = ble.active ? ble.selected?.sample?.gyro_magnitude_dps : 0;
        const max = ble.selected?.sample?.protocol === 2 ? 2000 : 250;
        return Number.isFinite(v) ? Math.min(100, (v / max) * 100) : 0;
      });

      const mergedLabels = computed(() => {
        const classes = dataset.trainingByModality[collect.modality]?.classCounts || [];
        const counts = Object.fromEntries(classes.map((c) => [c.label, c.count]));
        const list = [];
        const seen = new Set();
        for (const item of dataset.defaultLabels || []) {
          list.push({ ...item, count: counts[item.label] || 0 });
          seen.add(item.label);
        }
        for (const item of dataset.classCounts || []) {
          if (!seen.has(item.label)) {
            list.push({ label: item.label, name: item.name, count: counts[item.label] || 0 });
            seen.add(item.label);
            seen.add(item.label);
          }
        }
        if (!seen.has(collect.selectedLabel)) {
          list.push({ label: collect.selectedLabel, name: collect.selectedLabelName, count: counts[collect.selectedLabel] || 0 });
        }
        return list;
      });

      const maxClassCount = computed(() => Math.max(1, ...trainData.value.classCounts.map(c => c.count)));

      const filteredArchives = computed(() => {
        const q = archiveSearch.value.trim().toLowerCase();
        if (!q) return archives.value;
        return archives.value.filter((r) => `${r.name} ${r.model || ''} ${r.imuDevice || ''}`.toLowerCase().includes(q));
      });

      const activeBackendName = computed(() => {
        const found = sys.backends.find((b) => b.id === sys.selectedBackend);
        return found ? found.name : 'YOLO COCO-17';
      });

      // ---------- Driver Actions ----------
      function goCollect() {
        stageMode.value = 'camera';
        activeTab.value = 'collect';
      }
      function startCamera() { if (!captureBusy.value) camDriver.start(); }
      function stopCamera() { if (!captureBusy.value) camDriver.stop(); }
      function refreshCameras() {
        camDriver.refreshDevices(false).then((list) => notify(`已刷新摄像头列表（共 ${list.length} 个设备）`, 'info'));
      }
      function applyCamConfig(partial) {
        if (captureBusy.value) return;
        Object.assign(cam.config, partial);
        camDriver.updateConfig(partial);
        if ('shuttleEnabled' in partial || 'shuttleConfidence' in partial) {
          resetOfflineTrack();
          syncOfflineTrack();
        }
        if ('shuttleTrail' in partial) drawOfflineShuttle();
      }
      function takeSnapshot() { camDriver.takeSnapshot(); }
      function toggleRecording() {
        if (captureBusy.value) return;
        if (cam.recording) camDriver.stopRecording(true);
        else {
          activeTab.value = 'infer';
          camDriver.startRecording(ble.active ? ble.selected?.name : null);
        }
      }
      function toggleFullscreen() {
        const el = stageMode.value === 'camera' ? stageWrapRef.value : offlineWrapRef.value;
        if (!el) return;
        if (!document.fullscreenElement) el.requestFullscreen?.().catch(() => notify('无法进入全屏', 'warn'));
        else document.exitFullscreen?.();
      }

      // BLE Actions
      function setBleMode(m) { if (!captureBusy.value) bleDriver.setMode(m); }
      function toggleBleAutoReconnect(e) { bleDriver.setAutoReconnect(e.target.checked); }
      function toggleBleIncludeAll(e) { bleDriver.setIncludeAll(e.target.checked); }
      function scanBle() { if (!captureBusy.value) bleDriver.scan(5.0); }
      function toggleDeviceConnect(dev) {
        if (captureBusy.value) return;
        if (['connected', 'connecting', 'reconnecting'].includes(dev.status)) bleDriver.disconnect();
        else bleDriver.connect(dev.id, dev.address || null);
      }
      function calibrateBle(reset = false) { bleDriver.calibrate(reset); }
      function resetBleStats() { bleDriver.resetStats(); }

      // Backend Pose Engine Selection
      async function selectPoseBackend(backendId) {
        if (captureBusy.value) return;
        try {
          const resp = await fetch('/api/pose/backend', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ backend: backendId }),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || '后端切换失败');
          sys.selectedBackend = data.selected;
          notify(`已切换视觉模型：${activeBackendName.value}`, 'ok');
        } catch (err) {
          notify(err.message, 'err');
        }
      }

      // ---------- Stage 01: Labeled Sample Collection ----------
      function chooseCapture(mode) {
        if (captureBusy.value || cam.recording || cam.starting) return;
        goCollect();
        if (train.status !== 'running') train.modality = mode;
        if (collect.modality === mode) return;
        Object.assign(collect, { modality: mode, frameCount: 0, imuCount: 0, elapsedSec: 0,
          lastSaved: null, latency: null });
      }

      function sampleDetail(s) {
        const parts = [s.durationSec + 's'];
        if (s.modality !== 'imu') parts.push(s.rawFolder ? '视频 ' + s.videoFramesCount + ' 帧' : '骨骼 ' + s.poseFramesCount + ' 帧');
        if (s.modality !== 'pose') parts.push('IMU ' + s.imuSamplesCount + ' 包');
        if (s.peakAccelG) parts.push('峰值 ' + s.peakAccelG + 'g');
        return parts.join(' · ');
      }

      function connectRacket() {
        if (ble.remote && !ble.active && ble.webSupported && !['connecting', 'reconnecting'].includes(ble.selected?.status)) scanBle();
        else bleDrawerOpen.value = true;
      }

      function selectLabel(item) {
        if (captureBusy.value) return;
        collect.selectedLabel = item.label;
        collect.selectedLabelName = item.name;
      }

      function applyCustomLabel() {
        if (captureBusy.value) return;
        const name = collect.customLabel.trim();
        if (!name) return notify('请输入自定义动作名称', 'warn');
        collect.selectedLabel = name.toLowerCase().replace(/\s+/g, '_');
        collect.selectedLabelName = name;
        collect.customLabel = '';
        notify(`已切换采集标签：${name}`, 'info');
      }

      function toggleSampleCapture() {
        if (collect.capturing) rawCapture?.stop();
        else if (!captureBusy.value) startSampleCapture();
      }

      function protectCapture(event) {
        if (captureBusy.value) {
          event.preventDefault();
          event.returnValue = '';
        }
      }

      async function startSampleCapture() {
        clockMs.value = Date.now();
        if (captureHint.value) return notify(captureHint.value, 'warn');
        const track = needsVideo.value ? camDriver.stream?.getVideoTracks()[0] : null;
        if (needsVideo.value && track?.readyState !== 'live') return notify('摄像头不可用，请重新开启', 'warn');
        goCollect();
        const device = needsImu.value ? String(ble.selectedId) : null;
        const info = {
          label: collect.selectedLabel, label_name: collect.selectedLabelName, modality: collect.modality,
        };
        if (device) info.device = device;
        if (track) {
          info.fps = track.getSettings().frameRate || cam.config.targetFps;
          info.transport = ble.remote ? 'vp8' : 'raw';
        }
        Object.assign(collect, { starting: true, elapsedSec: 0, frameCount: 0, imuCount: 0, latency: null });
        camDriver.setAnalysisEnabled(false);
        resetOfflineTrack();
        const recording = rawCapture = new window.StudioRawCapture(track, info, maxSeconds => {
          collect.capturing = true;
          collect.starting = false;
          sampleTimer = setInterval(() => {
            const now = performance.timeOrigin + performance.now();
            collect.elapsedSec = (now - recording.startedAt) / 1000;
            collect.frameCount = recording.frames;
            collect.imuCount = recording.packets.length;
            collect.latency = recording.latency;
            if (track && (!cam.running || track.readyState !== 'live')) recording.stop(true, 'camera');
            else if (device && (!ble.active || device !== String(ble.selectedId))) recording.stop(true, 'bluetooth');
            else if (device && !imuReady.value) recording.stop(true, 'timeout');
          }, 100);
          sampleAutoStop = setTimeout(() => recording.stop(), (collect.durationSec || maxSeconds) * 1000);
        }, () => {
          collect.saving = true;
          collect.capturing = false;
          clearInterval(sampleTimer);
          clearTimeout(sampleAutoStop);
        }, () => bleDriver.flushCapturePackets((batch, id) => recording.ingest(batch, id)));
        try {
          const { sample, summary } = await recording.run();
          applyDatasetSummary(summary);
          Object.assign(collect, {
            frameCount: sample.videoFramesCount, imuCount: sample.imuSamplesCount,
            elapsedSec: sample.durationSec, latency: recording.latency, lastSaved: sample,
          });
          const warning = sampleWarning(sample);
          notify('已保存 ' + sample.rawFolder + ' · ' + sampleDetail(sample) + warning,
            warning ? 'warn' : 'ok', 4800);
        } catch (err) {
          const last = collect.lastSaved;
          Object.assign(collect, {
            frameCount: last?.videoFramesCount || 0, imuCount: last?.imuSamplesCount || 0,
            elapsedSec: last?.durationSec || 0, latency: null,
          });
          notify(err.message || '采集失败，请检查设备连接和磁盘空间', 'err', 5500);
        } finally {
          clearInterval(sampleTimer);
          clearTimeout(sampleAutoStop);
          rawCapture = null;
          collect.starting = collect.capturing = collect.saving = false;
        }
      }

      function sampleWarning(sample) {
        const why = window.StudioRawCapture?.reasonText?.[sample.stopReason];
        const q = sample.quality || {};
        return (sample.interrupted ? ' · ' + (why || '采集提前中断') : '') +
          (sample.missingFrames ? ' · ' + sample.missingFrames + ' 帧缺少 IMU' : '') +
          (q.clipped ? ' · 加速度触顶 ' + q.clipped + ' 包' : '') +
          (q.gyroClipped ? ' · 角速度触顶 ' + q.gyroClipped + ' 包' : '') +
          (sample.trainingStatus === 'review' ? ' · 待复核' : '');
      }

      async function deleteSample(id) {
        const raw = dataset.samples.find(s => s.id === id)?.rawFolder;
        if (raw && !confirm('从训练集中移除「' + raw + '」？原始 MP4 和 CSV 会保留在磁盘上。')) return;
        try {
          const resp = await fetch(`/api/dataset/samples/${encodeURIComponent(id)}`, { method: 'DELETE' });
          if (!resp.ok) throw new Error('删除失败');
          applyDatasetSummary(await resp.json());
          notify(raw ? '已移出训练集，原始文件仍在采集目录' : '已删除样本', 'info');
        } catch (err) {
          notify(err.message, 'err');
        }
      }

      function applyDatasetSummary(s) {
        if (!s) return;
        dataset.total = s.total || 0;
        dataset.trainingCounts = s.trainingCounts || { ready: s.total, review: 0, excluded: 0 };
        dataset.distinctClasses = s.distinctClasses || 0;
        dataset.classCounts = s.classCounts || [];
        dataset.modalityCounts = s.modalityCounts || { fusion: 0, pose: 0, imu: 0 };
        dataset.trainingByModality = s.trainingByModality || {};
        dataset.defaultLabels = s.defaultLabels || [];
        dataset.readiness = s.readiness || { ready: false, message: '' };
        dataset.samples = s.samples || [];
        dataset.captureDir = s.captureDir || '';
      }

      async function refreshDataset() {
        try {
          const resp = await fetch('/api/dataset/samples', { cache: 'no-store' });
          if (resp.ok) applyDatasetSummary(await resp.json());
        } catch { /* noop */ }
      }

      // ---------- Stage 02: PyTorch Action Model Training ----------
      async function startTraining() {
        if (captureBusy.value) return;
        try {
          const resp = await fetch('/api/training/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              model_name: train.modelName.trim(),
              modality: train.modality,
              epochs: Number(train.epochs) || 80,
              lr: Number(train.lr) || 0.003,
              hidden_dim: Number(train.hiddenDim) || 128,
            }),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || '启动训练失败');
          applyTrainStatus(data);
          lastTrainStatus = 'running';
          startTrainPolling();
          notify(`已启动模型训练：${data.modelName}`, 'ok');
        } catch (err) {
          notify(err.message, 'err');
        }
      }

      function startTrainPolling() {
        clearInterval(trainPollTimer);
        clearInterval(matchPollTimer);
        clearInterval(skeletonPollTimer);
        trainPollTimer = setInterval(pollTrainingOnce, 400);
      }

      async function pollTrainingOnce() {
        try {
          const resp = await fetch('/api/training/status', { cache: 'no-store' });
          if (!resp.ok) return;
          const st = await resp.json();
          applyTrainStatus(st);
          if (st.status === 'running') {
            if (!trainPollTimer) startTrainPolling();
          } else {
            clearInterval(trainPollTimer);
        clearInterval(matchPollTimer);
        clearInterval(skeletonPollTimer);
            trainPollTimer = null;
            if (lastTrainStatus === 'running' && st.status === 'completed') {
              notify(`模型训练完成并已自动部署：${st.modelName}`, 'ok', 4200);
              refreshModels(st.modality);
            } else if (lastTrainStatus === 'running' && st.status === 'failed') {
              notify(`训练失败：${st.error}`, 'err');
            }
          }
          lastTrainStatus = st.status;
        } catch { /* noop */ }
      }

      function applyTrainStatus(st) {
        train.status = st.status || 'idle';
        train.lastMode = train.status === 'idle' ? '' : st.modality;
        if (train.status === 'running') train.modality = st.modality;
        train.preparing = !!st.preparing;
        train.epoch = st.epoch || 0;
        train.totalEpochs = st.totalEpochs || 0;
        train.progress = st.progress || 0;
        train.loss = st.loss;
        train.trainAcc = st.trainAcc;
        train.valAcc = st.valAcc;
        train.valNote = st.valNote || '';
        train.elapsedSec = st.elapsedSec || 0;
        if (st.device && st.device !== '初始化中') train.device = st.device;
        train.error = st.error || '';
        train.history = st.history || [];
        nextTick(updateTrainChart);
      }

      function applyModels(d, target) {
        models.activeIds = d.activeIds || {};
        models.list = d.models || [];
        if (target) infer.target = target;
        else if (!selectedModel.value && d.activeModel) infer.target = d.activeModel.modality;
      }

      async function refreshModels(target) {
        try {
          const resp = await fetch('/api/models/actions', { cache: 'no-store' });
          if (!resp.ok) return;
          const d = await resp.json();
          applyModels(d, target);
        } catch { /* noop */ }
      }

      async function activateModel(id) {
        try {
          const resp = await fetch(`/api/models/actions/${encodeURIComponent(id)}/activate`, { method: 'POST' });
          const d = await resp.json();
          if (!resp.ok) throw new Error(d.detail || '部署失败');
          applyModels(d, d.activeModel?.modality);
          notify(`已部署「${d.activeModel?.name || id}」到实时推理引擎`, 'ok');
        } catch (err) {
          notify(err.message, 'err');
        }
      }

      async function deleteModel(id) {
        if (!confirm('确认删除该已训练动作模型权重文件？')) return;
        try {
          const resp = await fetch(`/api/models/actions/${encodeURIComponent(id)}`, { method: 'DELETE' });
          const d = await resp.json();
          if (!resp.ok) throw new Error(d.detail || '删除失败');
          applyModels(d);
          notify('已删除动作模型', 'info');
        } catch (err) {
          notify(err.message, 'err');
        }
      }

      // ---------- Stage 03: Live Sliding-Window Action Inference ----------
      let predictionVersion = 0;
      function clearPrediction(resetWindow = false) {
        predictionVersion++;
        if (resetWindow) {
          windowImu.length = windowPose.length = 0;
          lastLoggedLabel = '';
        }
        Object.assign(infer, { ready: false, predictedLabel: '', predictedName: '等待检测',
          confidence: null, inferenceMs: null, probabilities: [], modelName: '', modality: '' });
      }

      const predictionHint = computed(() => {
        if (!infer.autoEnabled) return '已暂停自动推理';
        if (stageMode.value !== 'camera') return '请切回实时输入';
        if (infer.target !== 'imu' && !cam.running) return '请开启摄像头，让球员全身入镜';
        if (infer.target !== 'pose' && !imuReady.value) return ble.active ? '等待球拍数据' : '请连接球拍 IMU';
        return '';
      });

      async function runSlidingWindowPredict() {
        if (activeTab.value !== 'infer' || captureBusy.value || predictBusy || predictionHint.value || !selectedModel.value) return;
        const modality = infer.target;
        const cutoff = performance.now() - 1600;
        const input = { modality };
        if (modality !== 'imu') input.pose = windowPose.filter(p => p.tMs >= cutoff).slice(-30);
        if (modality !== 'pose') input.imu = windowImu.filter(p => p.tMs >= cutoff).slice(-80);
        if ((input.pose && input.pose.length < 3) || (input.imu && input.imu.length < 6)) {
          if (infer.ready) clearPrediction();
          return;
        }
        const version = predictionVersion;
        predictBusy = true;
        try {
          const resp = await fetch('/api/action/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(input),
          });
          if (!resp.ok) return;
          const pred = await resp.json();
          if (version !== predictionVersion || !pred.ready || pred.modelId !== selectedModel.value?.id) return;
          infer.ready = true;
          infer.predictedLabel = pred.predictedLabel;
          infer.predictedName = pred.predictedName;
          infer.confidence = Math.round(pred.confidence * 100);
          infer.inferenceMs = pred.inferenceMs;
          infer.modelName = pred.modelName;
          infer.modality = pred.modality;
          infer.probabilities = (pred.probabilities || []).slice(0, 4);

          const now = Date.now();
          if (pred.confidence >= 0.55 && (pred.predictedLabel !== lastLoggedLabel || now - lastLoggedAt > 2500)) {
            lastLoggedLabel = pred.predictedLabel;
            lastLoggedAt = now;
            infer.eventLog.unshift({
              id: now,
              time: new Date().toLocaleTimeString('zh-CN', { hour12: false }),
              name: pred.predictedName,
              modality,
              conf: infer.confidence,
            });
            if (infer.eventLog.length > 25) infer.eventLog.pop();
          }
        } catch { /* noop */ }
        finally { predictBusy = false; }
      }

      // ---------- Shuttlecock overlay & offline playback ----------
      function poseReadout(data) {
        const pts = data?.points?.[0] || [];
        const scores = pts.map(p => p.confidence).filter(Number.isFinite);
        const ang = window.StudioVisionUtils.computeJointAngle;
        return {
          detected: Boolean(data?.detected),
          people: data?.points?.length || 0,
          reliablePoints: scores.filter(s => s >= 0.5).length,
          totalPoints: scores.length,
          avgConfidence: scores.length ? Math.round(scores.reduce((a, b) => a + b, 0) * 100 / scores.length) : null,
          keypointStrategy: !data ? '等待分析' : data.detected ? `${data.keypointNames.length} 点` : '未检测到人体',
          angles: {
            leftElbow: ang(pts, 'left_shoulder', 'left_elbow', 'left_wrist')?.deg ?? null,
            rightElbow: ang(pts, 'right_shoulder', 'right_elbow', 'right_wrist')?.deg ?? null,
            leftKnee: ang(pts, 'left_hip', 'left_knee', 'left_ankle')?.deg ?? null,
            rightKnee: ang(pts, 'right_hip', 'right_knee', 'right_ankle')?.deg ?? null,
          },
        };
      }

      function shuttleFailed(message) {
        applyCamConfig({ shuttleEnabled: false });
        notify(message + '，鹰眼已暂停。可点击「鹰眼识别」重试。', 'warn', 5500);
      }

      function toggleShuttle() {
        if (captureBusy.value) return;
        if (rawPreview.value) {
          activeTab.value = 'infer';
          if (cam.config.shuttleEnabled) return;
        }
        if (!cam.config.shuttleEnabled && shuttle.available === false) {
          return notify(shuttle.error || '羽毛球识别模型不可用', 'warn');
        }
        applyCamConfig({ shuttleEnabled: !cam.config.shuttleEnabled });
      }

      function setShuttleConfidence() {
        const value = Number(shuttle.thresholdDraft);
        if (!Number.isFinite(value) || value < 0.01 || value > 1) {
          shuttle.thresholdDraft = cam.config.shuttleConfidence;
          return notify('请输入 0.01 到 1 之间的置信度', 'warn');
        }
        applyCamConfig({ shuttleConfidence: value });
      }

      function drawOfflineShuttle() {
        const canvas = shuttleOverlayRef.value, v = offlineVideoRef.value;
        if (!canvas) return;
        if (v?.videoWidth && (canvas.width !== v.videoWidth || canvas.height !== v.videoHeight)) {
          canvas.width = v.videoWidth;
          canvas.height = v.videoHeight;
        }
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        offlineTrack.draw(ctx, canvas.width, canvas.height, false, cam.config.shuttleTrail);
      }

      function resetOfflineTrack() {
        if (videoCallback !== null) {
          const v = offlineVideoRef.value;
          if (v?.cancelVideoFrameCallback) v.cancelVideoFrameCallback(videoCallback);
          else cancelAnimationFrame(videoCallback);
          videoCallback = null;
        }
        offlineTrack.reset();
      }

      function sampleOfflineShuttle(v, time) {
        return offlineTrack.sample(v, time, cam.config.shuttleConfidence, 960, () => {
          const c = shuttleCapture;
          c.width = Math.min(960, v.videoWidth);
          c.height = Math.round(c.width * v.videoHeight / v.videoWidth);
          c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
          return new Promise(resolve => c.toBlob(resolve, 'image/jpeg', 0.86));
        });
      }

      function syncOfflineTrack() {
        const v = offlineVideoRef.value;
        if (captureBusy.value || !cam.config.shuttleEnabled || stageMode.value !== 'video' ||
            !v || v.readyState < 2 || v.seeking || !v.videoWidth) return;
        if (v.paused || !offlineTrack.pending) sampleOfflineShuttle(v, v.currentTime);
        if (!v.paused && videoCallback === null) {
          const next = () => {
            videoCallback = null;
            syncOfflineTrack();
          };
          videoCallback = v.requestVideoFrameCallback ? v.requestVideoFrameCallback(next) : requestAnimationFrame(next);
        }
      }

      function openShuttleDemo() {
        if (captureBusy.value) return;
        stageMode.value = 'video';
        activeTab.value = 'infer';
        if (!cam.config.shuttleEnabled) toggleShuttle();
        loadOfflineVideo('/api/shuttle/demo', '羽毛球比赛示例', { isDemo: true });
        nextTick(() => {
          setOfflineRate(0.5);
          offlineVideoRef.value?.play().catch(() => { /* Native controls remain available. */ });
        });
      }

      function resetMatchAnalyzerResult() {
        clearInterval(matchPollTimer);
        matchPollTimer = null;
        matchAnalyzer.status = 'idle';
        matchAnalyzer.stage = '';
        matchAnalyzer.progress = 0;
        matchAnalyzer.processedFrames = 0;
        matchAnalyzer.totalFrames = 0;
        matchAnalyzer.elapsedSec = 0;
        matchAnalyzer.result = null;
        offline.currentTime = 0;
      }

      function loadOfflineVideo(url, name, opts = {}) {
        resetOfflineTrack();
        resetMatchAnalyzerResult();
        if (offline.url.startsWith('blob:')) URL.revokeObjectURL(offline.url);
        offline.url = url;
        offline.fileName = name;
        offline.file = opts.file || null;
        offline.isDemo = Boolean(opts.isDemo);
        offline.playbackRate = 1;
        clearOfflineOverlay();
        offline.resultText = `已加载 · ${name}`;
      }

      function loadOfflineFile(file) {
        if (file) loadOfflineVideo(URL.createObjectURL(file), file.name, { file, isDemo: false });
      }

      function offlineVideoError() {
        resetOfflineTrack();
        clearOfflineOverlay();
        if (offline.url.startsWith('blob:')) URL.revokeObjectURL(offline.url);
        offline.url = '';
        offline.resultText = '无法播放此视频，请选择浏览器支持的 MP4 或 WebM 文件';
        notify(offline.resultText, 'warn');
      }

      function clearOfflineOverlay() {
        offlineRevision++;
        offline.hasResult = false;
        offline.pose = poseReadout(null);
        offline.currentSummary = null;
        offline.resultText = offline.fileName;
        const c = offlineOverlayRef.value;
        if (c) c.getContext('2d')?.clearRect(0, 0, c.width, c.height);
      }

      function seekOffline() {
        clearOfflineOverlay();
        resetOfflineTrack();
      }

      function onOfflineFileInput(e) {
        loadOfflineFile(e.target.files?.[0]);
        e.target.value = '';
      }
      function onOfflineDrop(e) {
        offline.dragover = false;
        const f = e.dataTransfer?.files?.[0];
        if (f && f.type.startsWith('video/')) loadOfflineFile(f);
        else notify('请拖入有效的视频文件', 'warn');
      }
      function setOfflineRate(rate) {
        offline.playbackRate = rate;
        if (offlineVideoRef.value) offlineVideoRef.value.playbackRate = rate;
      }
      function stepOfflineFrame(delta) {
        const v = offlineVideoRef.value;
        if (!v) return;
        v.pause();
        v.currentTime = Math.max(0, Math.min(v.duration || Infinity, v.currentTime + delta * (1 / 30)));
      }

      async function analyzeOfflineFrame() {
        if (captureBusy.value) return;
        const v = offlineVideoRef.value;
        if (!v || v.readyState < 2 || v.seeking) return notify('请等待视频加载完成', 'warn');
        const revision = offlineRevision;
        offline.analyzing = true;
        offline.resultText = '正在执行二进制帧姿态推理…';
        try {
          v.pause();
          const time = v.currentTime;
          const ball = cam.config.shuttleEnabled ? sampleOfflineShuttle(v, time) : null;
          const c = document.createElement('canvas');
          c.width = Math.min(960, v.videoWidth);
          c.height = Math.round((c.width * v.videoHeight) / v.videoWidth);
          c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
          const blob = await new Promise((resolve) => c.toBlob(resolve, 'image/jpeg', 0.86));
          const resp = await fetch(`/api/pose/infer-binary?confidence=${cam.config.confidence}&imgsz=960`, {
            method: 'POST',
            headers: { 'Content-Type': 'image/jpeg' },
            body: blob,
          });
          const res = await resp.json();
          const detection = await ball;
          if (revision !== offlineRevision || v !== offlineVideoRef.value) return;
          if (!resp.ok) throw new Error(res.detail || '分析失败');

          const ov = offlineOverlayRef.value;
          if (ov) {
            ov.width = v.videoWidth;
            ov.height = v.videoHeight;
            const ctx = ov.getContext('2d');
            ctx.clearRect(0, 0, ov.width, ov.height);
            window.StudioVisionUtils.drawBiomechanicalSkeleton(ctx, res, ov.width, ov.height, {
              mirror: false,
              displayThreshold: cam.config.display,
              showAngleHud: true,
            });
          }

          offline.pose = poseReadout(res);
          offline.hasResult = true;
          offline.currentSummary = {
            id: crypto.randomUUID ? crypto.randomUUID() : `va-${Date.now()}`,
            kind: 'frame',
            name: offline.fileName || '本地视频',
            created: new Date().toISOString(),
            time,
            shuttle: detection,
            people: res.points.length,
            model: res.model,
            inferenceMs: res.inferenceMs,
            angles: { ...offline.pose.angles },
            points: res.points,
          };
          offline.resultText = `${time.toFixed(2)}s · ${res.points.length} 人 · ${res.model} · ${res.inferenceMs} ms` +
            (detection ? (detection.point ? ' · 羽毛球 ' + Math.round(detection.point.confidence * 100) + '%' : ' · 未检出羽毛球') : '');
        } catch (err) {
          if (revision !== offlineRevision) return;
          offline.resultText = err.message;
          notify(err.message, 'err');
        } finally {
          offline.analyzing = false;
        }
      }

      function onOfflineTimeUpdate() {
        const v = offlineVideoRef.value;
        if (v) offline.currentTime = v.currentTime || 0;
      }

      function jumpToMatchEvent(ev) {
        const v = offlineVideoRef.value;
        if (!v || !ev) return;
        v.currentTime = Math.max(0, ev.timeSec - 0.15);
        offline.currentTime = ev.timeSec;
        v.play().catch(() => {});
      }

      function applyMatchAnalyzerState(d) {
        if (!d) return;
        matchAnalyzer.status = d.status || 'idle';
        matchAnalyzer.stage = d.stage || '';
        matchAnalyzer.progress = d.progress || 0;
        matchAnalyzer.processedFrames = d.processedFrames || 0;
        matchAnalyzer.totalFrames = d.totalFrames || 0;
        matchAnalyzer.elapsedSec = d.elapsedSec || 0;
        if (d.status === 'completed' && d.result) {
          matchAnalyzer.result = d.result;
          const hits = d.result.summary?.totalHits || 0;
          offline.resultText = `Badminton Match Analyzer · 检出 ${hits} 次击球 · 耗时 ${d.result.elapsedSec}s`;
          offline.currentSummary = {
            id: crypto.randomUUID ? crypto.randomUUID() : `ma-${Date.now()}`,
            kind: 'match',
            name: `${d.result.videoName || offline.fileName || '离线视频'} · 动作分析`,
            created: new Date().toISOString(),
            time: d.result.durationSec || 0,
            model: d.result.model,
            people: 2,
            inferenceMs: Math.round((d.result.elapsedSec || 0) * 1000),
            matchAnalysis: d.result,
          };
        } else if (d.status === 'failed') {
          offline.resultText = d.error || '动作检测失败';
        }
      }

      async function pollMatchAnalyzerOnce() {
        try {
          const resp = await fetch('/api/offline/match-analyze/status', { cache: 'no-store' });
          if (!resp.ok) return;
          const d = await resp.json();
          const prev = matchAnalyzer.status;
          applyMatchAnalyzerState(d);
          if (d.status !== 'running') {
            clearInterval(matchPollTimer);
            matchPollTimer = null;
            if (prev === 'running' && d.status === 'completed') {
              const hits = d.result?.summary?.totalHits || 0;
              notify(`Badminton Match Analyzer 完成 · 检出 ${hits} 次击球`, 'ok');
            } else if (prev === 'running' && d.status === 'failed') {
              notify(d.error || '离线动作检测失败', 'err');
            }
          }
        } catch { /* noop */ }
      }

      async function startOfflineMatchAnalyze() {
        if (captureBusy.value) return;
        if (!offline.url) return notify('请先选择或拖入离线视频', 'warn');
        if (!matchAnalyzer.available) return notify(matchAnalyzer.error || 'Badminton Match Analyzer 不可用', 'warn');
        if (matchAnalyzer.status === 'running') return;
        activeTab.value = 'infer';
        matchAnalyzer.status = 'running';
        matchAnalyzer.stage = '正在提交视频…';
        matchAnalyzer.progress = 2;
        matchAnalyzer.result = null;
        offline.resultText = '正在启动 Badminton Match Analyzer 整段动作检测…';
        try {
          let resp;
          if (offline.isDemo) {
            resp = await fetch('/api/offline/match-analyze?demo=true', { method: 'POST' });
          } else {
            let fileObj = offline.file;
            if (!fileObj) {
              const blob = await fetch(offline.url).then((r) => r.blob());
              fileObj = new File([blob], offline.fileName || 'offline.mp4', { type: blob.type || 'video/mp4' });
            }
            const form = new FormData();
            form.append('file', fileObj, fileObj.name || 'offline.mp4');
            resp = await fetch('/api/offline/match-analyze', { method: 'POST', body: form });
          }
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || '启动动作检测失败');
          applyMatchAnalyzerState(data);
          clearInterval(matchPollTimer);
          matchPollTimer = setInterval(pollMatchAnalyzerOnce, 500);
        } catch (err) {
          matchAnalyzer.status = 'failed';
          matchAnalyzer.stage = '启动失败';
          offline.resultText = err.message;
          notify(err.message, 'err');
        }
      }

      async function openDemoAndAnalyze() {
        openShuttleDemo();
        await nextTick();
        await startOfflineMatchAnalyze();
      }

      // ---------- Archive Storage & Export ----------
      function loadArchives() {
        try { archives.value = JSON.parse(localStorage.getItem('motionArchive') || '[]'); }
        catch { archives.value = []; }
      }
      function saveArchiveRecord(rec) {
        if (!rec) return;
        const next = [rec, ...archives.value.filter((i) => i.id !== rec.id)].slice(0, 120);
        archives.value = next;
        try {
          localStorage.setItem('motionArchive', JSON.stringify(next));
          notify('已保存到动作资产档案', 'ok');
        } catch {
          notify('浏览器本地存储空间不足', 'err');
        }
      }
      function deleteArchiveRecord(id) {
        if (!confirm('确认删除该档案记录？')) return;
        archives.value = archives.value.filter((i) => i.id !== id);
        localStorage.setItem('motionArchive', JSON.stringify(archives.value));
      }
      function exportArchiveJson(rec) {
        const url = URL.createObjectURL(new Blob([JSON.stringify(rec, null, 2)], { type: 'application/json' }));
        const a = document.createElement('a'); a.href = url; a.download = `yudong-${rec.id}.json`; a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }
      function exportArchiveCsv(rec) {
        const rows = [
          ['Field', 'Value'], ['ID', rec.id], ['Type', rec.kind || 'frame'], ['Name', rec.name],
          ['Created', rec.created], ['TimeOrDurationSec', rec.time], ['People', rec.people],
          ['InferenceMs', rec.inferenceMs ?? ''], ['PoseFrames', rec.poseFrames ?? ''],
          ['ImuSamples', rec.imuSamples ?? ''], ['PeakAccelG', rec.peakAccelG ?? ''], ['PeakGyroDps', rec.peakGyroDps ?? ''],
          ['ShuttleModel', rec.shuttle?.model ?? ''], ['ShuttleConfidence', rec.shuttle?.point?.confidence ?? ''],
          ['ShuttleX', rec.shuttle?.point?.x ?? ''], ['ShuttleY', rec.shuttle?.point?.y ?? ''],
          ['ImageWidth', rec.shuttle?.width ?? ''], ['ImageHeight', rec.shuttle?.height ?? ''],
          ['ShuttleFrames', rec.shuttleFrames ?? ''], ['ShuttleHits', rec.shuttleHits ?? ''],
        ];
        const csv = rows.map((r) => r.map((v) => `"${String(v ?? '').replace(/"/g, '""')}"`).join(',')).join('\n');
        const url = URL.createObjectURL(new Blob(['\ufeff' + csv], { type: 'text/csv;charset=utf-8' }));
        const a = document.createElement('a'); a.href = url; a.download = `yudong-${rec.id}.csv`; a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }

      // ---------- Charts (Bottom Dock Live Oscilloscope & Training Curve) ----------
      function chartThemeColors() {
        const dark = theme.value === 'dark';
        return {
          grid: dark ? 'rgba(148,163,184,0.12)' : 'rgba(15,23,42,0.07)',
          tick: dark ? '#94a3b8' : '#64748b',
        };
      }

      function initDockChart() {
        if (!dockChartRef.value || !window.Chart) return;
        const c = chartThemeColors();
        dockChart = new Chart(dockChartRef.value, {
          type: 'line',
          data: { datasets: [] },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            parsing: false,
            interaction: { mode: 'nearest', intersect: false },
            plugins: { legend: { display: true, labels: { boxWidth: 8, boxHeight: 2, color: c.tick, font: { size: 10, weight: '600' }, padding: 6 } } },
            scales: {
              x: {
                type: 'linear',
                grid: { color: c.grid },
                ticks: { color: c.tick, maxTicksLimit: 3, font: { size: 9 }, callback: (t) => new Date(t).toLocaleTimeString('zh-CN', { hour12: false }) },
              },
              y: { grid: { color: c.grid }, ticks: { color: c.tick, maxTicksLimit: 4, font: { size: 9 } } },
            },
          },
        });
        updateDockChart();
      }

      const dockChartHasData = ref(false);
      function updateDockChart() {
        if (!dockChart) return;
        const kind = dockChartTab.value === 'latency' && (rawPreview.value || sensorStage.value) ? 'imuDelay' : dockChartTab.value;
        const now = Date.now();
        const span = (kind === 'acc' || kind === 'gyro' || kind === 'imuDelay') ? 10000 : 60000;
        const rows = chartSeries[kind].filter((r) => r.t >= now - span);
        dockChartHasData.value = rows.length > 0;

        const configs = {
          acc: [['AX', '#10b981'], ['AY', '#0ea5e9'], ['AZ', '#f59e0b']],
          gyro: [['GX', '#10b981'], ['GY', '#0ea5e9'], ['GZ', '#8b5cf6']],
          latency: [['端到端 ms', '#10b981'], ['模型 ms', '#0ea5e9']],
          imuDelay: [['IMU 接收延迟 ms', '#10b981']],
          hw: [['CPU %', '#10b981'], ['内存 %', '#0ea5e9'], ['GPU %', '#f59e0b']],
        }[kind];

        dockChart.options.scales.x.min = now - span;
        dockChart.options.scales.x.max = now;
        dockChart.data.datasets = configs.map(([label, color], i) => ({
          label,
          borderColor: color,
          backgroundColor: i === 0 && configs.length <= 2 ? 'rgba(16,185,129,0.12)' : 'transparent',
          fill: i === 0 && configs.length <= 2,
          borderWidth: 1.7,
          pointRadius: 0,
          tension: 0.15,
          data: rows.map((r) => ({ x: r.t, y: Number.isFinite(r.v[i]) ? r.v[i] : null })),
        }));
        dockChart.update('none');
      }

      function updateTrainChart() {
        const canvas = trainChartRef.value;
        if (!canvas || !window.Chart || !train.history.length) return;
        const c = chartThemeColors();
        if (trainChart && trainChart.canvas !== canvas) {
          trainChart.destroy();
          trainChart = null;
        }
        if (!trainChart) {
          trainChart = new Chart(canvas, {
            type: 'line',
            data: {
              labels: [],
              datasets: [
                { label: 'Loss', borderColor: '#f59e0b', borderWidth: 1.8, pointRadius: 0, tension: 0.2, yAxisID: 'yL', data: [] },
                { label: '训练 %', borderColor: '#10b981', borderWidth: 1.8, pointRadius: 0, tension: 0.2, yAxisID: 'yA', data: [] },
                { label: '验证 %', borderColor: '#0ea5e9', borderWidth: 1.8, borderDash: [3, 3], pointRadius: 0, tension: 0.2, yAxisID: 'yA', data: [] },
              ],
            },
            options: {
              responsive: true,
              maintainAspectRatio: false,
              animation: false,
              plugins: { legend: { labels: { boxWidth: 8, color: c.tick, font: { size: 10 }, padding: 6 } } },
              scales: {
                x: { grid: { color: c.grid }, ticks: { color: c.tick, maxTicksLimit: 5, font: { size: 9 } } },
                yL: { position: 'left', grid: { color: c.grid }, ticks: { color: '#f59e0b', maxTicksLimit: 4, font: { size: 9 } } },
                yA: { position: 'right', min: 0, max: 100, grid: { drawOnChartArea: false }, ticks: { color: '#10b981', maxTicksLimit: 4, font: { size: 9 } } },
              },
            },
          });
        }
        trainChart.data.labels = train.history.map((h) => `E${h.epoch}`);
        trainChart.data.datasets[0].data = train.history.map((h) => h.loss);
        trainChart.data.datasets[1].data = train.history.map((h) => h.trainAcc);
        trainChart.data.datasets[2].data = train.history.map((h) => h.valAcc);
        trainChart.update('none');
      }

      function syncChartThemes() {
        const c = chartThemeColors();
        for (const ch of [dockChart, trainChart]) {
          if (!ch) continue;
          if (ch.options.plugins?.legend?.labels) ch.options.plugins.legend.labels.color = c.tick;
          if (ch.options.scales?.x) { ch.options.scales.x.grid.color = c.grid; ch.options.scales.x.ticks.color = c.tick; }
          if (ch.options.scales?.y) { ch.options.scales.y.grid.color = c.grid; ch.options.scales.y.ticks.color = c.tick; }
          if (ch.options.scales?.yL) ch.options.scales.yL.grid.color = c.grid;
          ch.update('none');
        }
      }

      // ---------- Health & System Hardware Polling ----------
      async function pollHealth() {
        try {
          const resp = await fetch('/api/health', { cache: 'no-store' });
          if (!resp.ok) throw new Error();
          const d = await resp.json();
          sys.online = true;
          sys.compatible = !!d.capabilities?.independentCapture;
          sys.rawCapture = !!d.capabilities?.rawCapture && sys.compatible;
          sys.device = d.model?.device || 'CPU';
          sys.modelAvailable = Boolean(d.model?.available);
          sys.modelError = d.model?.error || '';
          sys.backends = d.model?.backends || [];
          sys.selectedBackend = d.model?.selected || 'yolo';
          Object.assign(shuttle, d.shuttle || { available: false, error: '请重启平台以启用鹰眼识别' });
          if (d.matchAnalyzer) {
            matchAnalyzer.available = Boolean(d.matchAnalyzer.available);
            matchAnalyzer.model = d.matchAnalyzer.model || 'Badminton Match Analyzer';
            matchAnalyzer.weights = d.matchAnalyzer.weights || 'events.pt';
            matchAnalyzer.error = d.matchAnalyzer.error || '';
          }
          if (!shuttle.available && cam.config.shuttleEnabled) shuttleFailed(shuttle.error);
          if (train.status === 'idle') train.device = sys.device.includes('CUDA') ? 'CUDA' : 'CPU';
        } catch {
          sys.online = false;
        }
      }

      async function pollSystemMetrics() {
        try {
          const resp = await fetch('/api/system/metrics', { cache: 'no-store' });
          if (!resp.ok) return;
          const d = await resp.json();
          const g = d.gpu;
          sys.cpu = Math.round(d.cpuPercent);
          sys.memPct = Math.round(d.memoryPercent);
          sys.memDetail = `${(d.memoryUsedMiB / 1024).toFixed(1)}/${(d.memoryTotalMiB / 1024).toFixed(0)}G`;
          sys.gpu = g ? Math.round(g.utilizationPercent) : null;
          sys.gpuTemp = g ? Math.round(g.temperatureC) : null;
          sys.vramPct = g && g.memoryTotalMiB ? Math.round((g.memoryUsedMiB / g.memoryTotalMiB) * 100) : null;
          sys.vramDetail = g ? `${(g.memoryUsedMiB / 1024).toFixed(1)}/${(g.memoryTotalMiB / 1024).toFixed(0)}G` : '--';

          const t = Date.now();
          chartSeries.hw.push({ t, v: [d.cpuPercent, d.memoryPercent, g?.utilizationPercent ?? null] });
          while (chartSeries.hw.length > 90) chartSeries.hw.shift();
        } catch { /* noop */ }
      }

      // ---------- Lifecycle ----------
      watch([activeTab, stageMode, sensorStage, bleDrawerOpen, settingsOpen, () => offline.url], () => {
        refreshIcons();
        if (activeTab.value === 'train') nextTick(updateTrainChart);
      });
      watch(dockChartTab, updateDockChart);
      watch([sensorStage, () => cam.running], ([sensor, running]) => {
        if (sensor && running) camDriver.stop();
      });
      watch([activeTab, stageMode, () => infer.target, () => selectedModel.value?.id, predictionHint,
        () => infer.target === 'pose' ? null : ble.selectedId], () => clearPrediction(true));
      const cameraAnalysis = computed(() => !sensorStage.value && !rawPreview.value && (stageMode.value === 'camera' || cam.recording));
      watch(cameraAnalysis, enabled => {
        camDriver.setAnalysisEnabled(enabled);
        if (!enabled) {
          Object.assign(vision, poseReadout(null), { inferFps: null, latency: null, modelMs: null, avgLatency: null });
          windowImu.length = windowPose.length = 0;
          infer.ready = false;
        }
      });
      watch(settingsOpen, () => { shuttle.thresholdDraft = cam.config.shuttleConfidence; });
      watch(stageMode, mode => {
        if (mode === 'camera') {
          offlineVideoRef.value?.pause();
          resetOfflineTrack();
        } else nextTick(syncOfflineTrack);
      });

      onMounted(() => {
        loadArchives();
        refreshIcons();

        // Bind BLE Driver
        bleDriver.onNotify = notify;
        bleDriver.onUpdate = (snap) => Object.assign(ble, snap);
        bleDriver.onSamples = (batch, snap) => {
          const device = String(snap?.selectedId || '');
          rawCapture?.ingest(batch, device);
          const last = batch[batch.length - 1];
          if (last?.raw && (!last.deviceId || last.deviceId === device)) {
            lastPacket.device = device;
            lastPacket.time = last.time;
            lastPacket.latency = performance.timeOrigin + performance.now() - last.time;
          }
          camDriver.pushImuForRecording(batch);
          const now = performance.now();
          for (const s of batch) {
            const ts = s.time || Date.now();
            if (s.acceleration_m_s2) chartSeries.acc.push({ t: ts, v: s.acceleration_m_s2 });
            if (s.angular_velocity_rad_s) chartSeries.gyro.push({ t: ts, v: s.angular_velocity_rad_s });
            chartSeries.imuDelay.push({ t: ts, v: [performance.timeOrigin + now - ts] });
            if (activeTab.value !== 'infer' || infer.target === 'pose' || captureBusy.value ||
                (s.deviceId && s.deviceId !== device) || !s.acceleration_m_s2 || !s.angular_velocity_rad_s) continue;
            const item = { tMs: Math.round(now), a: s.acceleration_m_s2, g: s.angular_velocity_rad_s, aMagG: s.accel_magnitude_g, gMagDps: s.gyro_magnitude_dps };
            windowImu.push(item);
          }
          const cutWall = Date.now() - 12000;
          while (chartSeries.acc.length && chartSeries.acc[0].t < cutWall) chartSeries.acc.shift();
          while (chartSeries.gyro.length && chartSeries.gyro[0].t < cutWall) chartSeries.gyro.shift();
          while (chartSeries.imuDelay.length && chartSeries.imuDelay[0].t < cutWall) chartSeries.imuDelay.shift();
          const cutPerf = now - 1600;
          while (windowImu.length && windowImu[0].tMs < cutPerf) windowImu.shift();
        };
        bleDriver.start();

        // Bind Camera Driver
        camDriver.onNotify = notify;
        camDriver.onShuttle = frame => { shuttle.live = frame; };
        camDriver.onShuttleError = shuttleFailed;
        camDriver.onDevices = (list, activeId) => {
          cam.devices = list;
          if (activeId) cam.config.deviceId = activeId;
        };
        camDriver.onStatus = st => {
          Object.assign(cam, st);
          if (!cam.running) vision.previewFps = null;
          if (st.running === false && rawCapture?.needsVideo) rawCapture.stop(true, 'camera');
        };
        camDriver.onRecording = (rec, sec) => { cam.recording = rec; cam.recSeconds = sec; };
        camDriver.onSessionSaved = (summary) => saveArchiveRecord(summary);
        camDriver.onStats = (st) => {
          if (st.previewFps != null) vision.previewFps = st.previewFps;
          if (st.inferFps != null) vision.inferFps = st.inferFps;
          if (st.latency != null) {
            vision.latency = st.latency;
            vision.avgLatency = st.avgLatency;
            vision.modelMs = st.modelMs ?? vision.modelMs;
            vision.successPct = st.successPct;
            vision.people = st.people;
            chartSeries.latency.push({ t: Date.now(), v: [st.latency, st.modelMs] });
            while (chartSeries.latency.length > 90) chartSeries.latency.shift();
          }
        };
        camDriver.onPose = (data) => {
          const pts = data.points?.[0] || [];
          Object.assign(vision, poseReadout(data));

          if (pts.length && infer.target !== 'imu' && activeTab.value === 'infer') {
            const now = performance.now();
            windowPose.push({ tMs: Math.round(now), firstPerson: pts });
            const cut = now - 1600;
            while (windowPose.length && windowPose[0].tMs < cut) windowPose.shift();
          }
        };
        camDriver.attach(videoRef.value, overlayRef.value);
        camDriver.setAnalysisEnabled(cameraAnalysis.value);
        window.addEventListener('beforeunload', protectCapture);

        initDockChart();
        dockChartTimer = setInterval(updateDockChart, 250);
        pollHealth();
        pollSystemMetrics();
        refreshDataset();
        refreshModels();
        pollTrainingOnce();
        healthTimer = setInterval(pollHealth, 15000);
        metricsTimer = setInterval(() => {
          clockMs.value = Date.now();
          pollSystemMetrics();
        }, 1000);
        predictTimer = setInterval(runSlidingWindowPredict, 450);

        window.addEventListener('keydown', (e) => {
          if (e.key === 'Escape') { bleDrawerOpen.value = false; settingsOpen.value = false; }
        });
      });

      onBeforeUnmount(() => {
        window.removeEventListener('beforeunload', protectCapture);
        rawCapture?.fail('页面已关闭，采集取消');
        clearInterval(dockChartTimer);
        clearInterval(trainPollTimer);
        clearInterval(matchPollTimer);
        clearInterval(skeletonPollTimer);
        clearInterval(healthTimer);
        clearInterval(metricsTimer);
        clearInterval(predictTimer);
        clearInterval(sampleTimer);
        clearTimeout(sampleAutoStop);
        dockChart?.destroy();
        trainChart?.destroy();
        resetOfflineTrack();
        if (offline.url.startsWith('blob:')) URL.revokeObjectURL(offline.url);
        bleDriver.destroy();
        camDriver.destroy();
      });

      return {
        theme, activeTab, stageMode, dockChartTab, assetSubTab, bleDrawerOpen, settingsOpen, toasts,
        videoRef, overlayRef, stageWrapRef, dockChartRef, trainChartRef, offlineVideoRef, offlineOverlayRef,
        shuttle, shuttleStatus, shuttleFrame, dockPose, shuttleOverlayRef, offlineWrapRef, toggleShuttle, setShuttleConfidence, openShuttleDemo,
        syncOfflineTrack, seekOffline, offlineVideoError,
        ble, cam, vision, sys, dataset, collect, train, models, infer, offline, matchAnalyzer, activeMatchEvent, archives, archiveSearch, dockChartHasData,
        bleTopLabel, bleDotClass, imuAxes, accelBarPct, gyroBarPct, mergedLabels, maxClassCount, filteredArchives, activeBackendName,
        toggleTheme, arcOffset, formatClock, modalityText, bleStatusBadge, signalLevel, signalText,
        startCamera, stopCamera, refreshCameras, applyCamConfig, takeSnapshot, toggleRecording, toggleFullscreen,
        setBleMode, toggleBleAutoReconnect, toggleBleIncludeAll, scanBle, toggleDeviceConnect, calibrateBle, resetBleStats,
        captureBusy, captureHint, captureButton, capturePath, rawPreview, imuReady, lastPacket, sampleWarning, goCollect,
        modes, chooseCapture, needsVideo, needsImu, sensorStage, connectRacket, sampleDetail, trainData,
        reviewMode, reviewData, selectedModel, predictionHint,
        reviewFilter, previewSample, visibleSamples, updatingReview, openReviews, reviewSample, statusNames, sampleUrl,
        skeletonJob, unconvertedVideoCount, startSkeletonize,
        selectPoseBackend, selectLabel, applyCustomLabel, toggleSampleCapture, deleteSample, refreshDataset,
        startTraining, activateModel, deleteModel,
        onOfflineFileInput, onOfflineDrop, setOfflineRate, stepOfflineFrame, clearOfflineOverlay, analyzeOfflineFrame,
        onOfflineTimeUpdate, startOfflineMatchAnalyze, jumpToMatchEvent, openDemoAndAnalyze,
        saveArchiveRecord, deleteArchiveRecord, exportArchiveJson, exportArchiveCsv,
      };
    },
  }).mount('#app');
})();
