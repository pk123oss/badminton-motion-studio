/* 羽动 Motion Studio Pro — Unified Vue 3 Composition API Application */
(() => {
  const { createApp, ref, reactive, computed, watch, onMounted, onBeforeUnmount, nextTick } = Vue;
  const ARC_LEN = 69.1;
  const MODALITY_LABELS = {
    fusion: '视觉 + IMU 融合',
    pose: '仅视觉骨骼',
    imu: '仅球拍 IMU',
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
      const offlineOverlayRef = ref(null);

      // Hardware Drivers (guard against stale cached script)
      if (typeof window.StudioBLEDriver !== 'function' || typeof window.StudioCameraDriver !== 'function') {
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
        total: 0,
        distinctClasses: 0,
        classCounts: [],
        modalityCounts: { fusion: 0, pose: 0, imu: 0 },
        defaultLabels: [],
        readiness: { ready: false, message: '正在加载数据集…' },
        samples: [],
      });

      const collect = reactive({
        selectedLabel: 'clear',
        selectedLabelName: '高远球',
        customLabel: '',
        durationSec: 0, // 0 = manual
        capturing: false,
        elapsedSec: 0,
        poseCount: 0,
        imuCount: 0,
      });

      const train = reactive({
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
        activeId: null,
        activeModel: null,
        list: [],
      });

      const infer = reactive({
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
        playbackRate: 1,
        analyzing: false,
        resultText: '拖入或选择本地训练视频，支持 0.25x 慢放与 ±1 帧步进分析',
        angles: { leftElbow: null, rightElbow: null, leftKnee: null, rightKnee: null },
        hasResult: false,
        currentSummary: null,
        dragover: false,
      });

      const archives = ref([]);
      const archiveSearch = ref('');

      // Internal Non-Reactive Buffers (zero Vue proxy overhead at 50Hz!)
      const chartSeries = { acc: [], gyro: [], latency: [], hw: [] };
      const windowPose = [];
      const windowImu = [];
      let samplePoseBuf = [];
      let sampleImuBuf = [];
      let sampleStartedAt = 0;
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
        return Number.isFinite(v) ? Math.min(100, (v / 4.0) * 100) : 0;
      });

      const gyroBarPct = computed(() => {
        const v = ble.active ? ble.selected?.sample?.gyro_magnitude_dps : 0;
        return Number.isFinite(v) ? Math.min(100, (v / 1000.0) * 100) : 0;
      });

      const mergedLabels = computed(() => {
        const counts = Object.fromEntries((dataset.classCounts || []).map((c) => [c.label, c.count]));
        const list = [];
        const seen = new Set();
        for (const item of dataset.defaultLabels || []) {
          list.push({ ...item, count: counts[item.label] || 0 });
          seen.add(item.label);
        }
        for (const item of dataset.classCounts || []) {
          if (!seen.has(item.label)) {
            list.push({ label: item.label, name: item.name, count: item.count });
            seen.add(item.label);
          }
        }
        if (!seen.has(collect.selectedLabel)) {
          list.push({ label: collect.selectedLabel, name: collect.selectedLabelName, count: counts[collect.selectedLabel] || 0 });
        }
        return list;
      });

      const maxClassCount = computed(() => Math.max(1, ...(dataset.classCounts || []).map((c) => c.count)));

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
      function startCamera() { camDriver.start(); }
      function stopCamera() { camDriver.stop(); }
      function refreshCameras() {
        camDriver.refreshDevices(false).then((list) => notify(`已刷新摄像头列表（共 ${list.length} 个设备）`, 'info'));
      }
      function applyCamConfig(partial) {
        Object.assign(cam.config, partial);
        camDriver.updateConfig(partial);
      }
      function takeSnapshot() { camDriver.takeSnapshot(); }
      function toggleRecording() {
        if (cam.recording) camDriver.stopRecording(true);
        else camDriver.startRecording(ble.active ? ble.selected?.name : null);
      }
      function toggleFullscreen() {
        const el = stageWrapRef.value;
        if (!el) return;
        if (!document.fullscreenElement) el.requestFullscreen?.().catch(() => notify('无法进入全屏', 'warn'));
        else document.exitFullscreen?.();
      }

      // BLE Actions
      function setBleMode(m) { bleDriver.setMode(m); }
      function toggleBleAutoReconnect(e) { bleDriver.setAutoReconnect(e.target.checked); }
      function toggleBleIncludeAll(e) { bleDriver.setIncludeAll(e.target.checked); }
      function scanBle() { bleDriver.scan(5.0); }
      function toggleDeviceConnect(dev) {
        if (['connected', 'connecting', 'reconnecting'].includes(dev.status)) bleDriver.disconnect();
        else bleDriver.connect(dev.id, dev.address || null);
      }
      function calibrateBle(reset = false) { bleDriver.calibrate(reset); }
      function resetBleStats() { bleDriver.resetStats(); }

      // Backend Pose Engine Selection
      async function selectPoseBackend(backendId) {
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
      function selectLabel(item) {
        if (collect.capturing) return;
        collect.selectedLabel = item.label;
        collect.selectedLabelName = item.name;
      }

      function applyCustomLabel() {
        const name = collect.customLabel.trim();
        if (!name) return notify('请输入自定义动作名称', 'warn');
        collect.selectedLabel = name.toLowerCase().replace(/\s+/g, '_');
        collect.selectedLabelName = name;
        collect.customLabel = '';
        notify(`已切换采集标签：${name}`, 'info');
      }

      function toggleSampleCapture() {
        if (collect.capturing) finishSampleCapture();
        else startSampleCapture();
      }

      function startSampleCapture() {
        if (!cam.running && !ble.active) {
          notify('请先开启摄像头或连接蓝牙 IMU 传感器后再采集样本', 'warn');
          return;
        }
        collect.capturing = true;
        collect.elapsedSec = 0;
        collect.poseCount = 0;
        collect.imuCount = 0;
        samplePoseBuf = [];
        sampleImuBuf = [];
        sampleStartedAt = performance.now();

        sampleTimer = setInterval(() => {
          collect.elapsedSec = +((performance.now() - sampleStartedAt) / 1000).toFixed(1);
          collect.poseCount = samplePoseBuf.length;
          collect.imuCount = sampleImuBuf.length;
        }, 100);

        if (collect.durationSec > 0) {
          sampleAutoStop = setTimeout(() => {
            if (collect.capturing) finishSampleCapture();
          }, collect.durationSec * 1000);
        }
        notify(`正在采集「${collect.selectedLabelName}」样本…`, 'info', 2000);
      }

      async function finishSampleCapture() {
        if (!collect.capturing) return;
        collect.capturing = false;
        clearInterval(sampleTimer);
        clearTimeout(sampleAutoStop);
        const dur = Math.max(0.2, (performance.now() - sampleStartedAt) / 1000);
        const pose = samplePoseBuf;
        const imu = sampleImuBuf;
        samplePoseBuf = [];
        sampleImuBuf = [];

        if (!pose.length && !imu.length) {
          notify('未采集到有效骨骼或 IMU 数据，请确认画面中检测到人体或蓝牙已连', 'warn');
          return;
        }
        try {
          const resp = await fetch('/api/dataset/samples', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              label: collect.selectedLabel,
              label_name: collect.selectedLabelName,
              duration_sec: +dur.toFixed(2),
              pose,
              imu,
            }),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || '保存失败');
          applyDatasetSummary(data.summary);
          notify(`已保存「${collect.selectedLabelName}」（骨骼 ${pose.length} 帧 · IMU ${imu.length} 包）`, 'ok');
        } catch (err) {
          notify(err.message, 'err');
        }
      }

      async function deleteSample(id) {
        try {
          const resp = await fetch(`/api/dataset/samples/${encodeURIComponent(id)}`, { method: 'DELETE' });
          if (!resp.ok) throw new Error('删除失败');
          applyDatasetSummary(await resp.json());
          notify('已删除样本', 'info');
        } catch (err) {
          notify(err.message, 'err');
        }
      }

      function applyDatasetSummary(s) {
        if (!s) return;
        dataset.total = s.total || 0;
        dataset.distinctClasses = s.distinctClasses || 0;
        dataset.classCounts = s.classCounts || [];
        dataset.modalityCounts = s.modalityCounts || { fusion: 0, pose: 0, imu: 0 };
        dataset.defaultLabels = s.defaultLabels || [];
        dataset.readiness = s.readiness || { ready: false, message: '' };
        dataset.samples = s.samples || [];
      }

      async function refreshDataset() {
        try {
          const resp = await fetch('/api/dataset/samples', { cache: 'no-store' });
          if (resp.ok) applyDatasetSummary(await resp.json());
        } catch { /* noop */ }
      }

      // ---------- Stage 02: PyTorch Action Model Training ----------
      async function startTraining() {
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
          startTrainPolling();
          notify(`已启动模型训练：${data.modelName}`, 'ok');
        } catch (err) {
          notify(err.message, 'err');
        }
      }

      function startTrainPolling() {
        clearInterval(trainPollTimer);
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
            trainPollTimer = null;
            if (lastTrainStatus === 'running' && st.status === 'completed') {
              notify(`模型训练完成并已自动部署：${st.modelName}`, 'ok', 4200);
              refreshModels();
            } else if (lastTrainStatus === 'running' && st.status === 'failed') {
              notify(`训练失败：${st.error}`, 'err');
            }
          }
          lastTrainStatus = st.status;
        } catch { /* noop */ }
      }

      function applyTrainStatus(st) {
        train.status = st.status || 'idle';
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

      async function refreshModels() {
        try {
          const resp = await fetch('/api/models/actions', { cache: 'no-store' });
          if (!resp.ok) return;
          const d = await resp.json();
          models.activeId = d.activeId;
          models.activeModel = d.activeModel;
          models.list = d.models || [];
        } catch { /* noop */ }
      }

      async function activateModel(id) {
        try {
          const resp = await fetch(`/api/models/actions/${encodeURIComponent(id)}/activate`, { method: 'POST' });
          const d = await resp.json();
          if (!resp.ok) throw new Error(d.detail || '部署失败');
          models.activeId = d.activeId;
          models.activeModel = d.activeModel;
          models.list = d.models || [];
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
          models.activeId = d.activeId;
          models.activeModel = d.activeModel;
          models.list = d.models || [];
          notify('已删除动作模型', 'info');
        } catch (err) {
          notify(err.message, 'err');
        }
      }

      // ---------- Stage 03: Live Sliding-Window Action Inference ----------
      async function runSlidingWindowPredict() {
        if (predictBusy || !infer.autoEnabled || !models.activeModel || stageMode.value !== 'camera') return;
        if (windowPose.length < 3 && windowImu.length < 6) return;
        predictBusy = true;
        try {
          const resp = await fetch('/api/action/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ pose: windowPose.slice(-30), imu: windowImu.slice(-80) }),
          });
          if (!resp.ok) return;
          const pred = await resp.json();
          if (!pred.ready) return;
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
              conf: infer.confidence,
            });
            if (infer.eventLog.length > 25) infer.eventLog.pop();
          }
        } catch { /* noop */ }
        finally { predictBusy = false; }
      }

      // ---------- Offline Video Analysis ----------
      function loadOfflineFile(file) {
        if (!file) return;
        if (offline.url) URL.revokeObjectURL(offline.url);
        offline.url = URL.createObjectURL(file);
        offline.fileName = file.name;
        offline.hasResult = false;
        offline.currentSummary = null;
        offline.resultText = `已加载：${file.name}（定位击球帧后点击「分析当前帧」）`;
        clearOfflineOverlay();
      }

      function onOfflineFileInput(e) { loadOfflineFile(e.target.files?.[0]); }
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
      function clearOfflineOverlay() {
        const c = offlineOverlayRef.value;
        if (c) c.getContext('2d')?.clearRect(0, 0, c.width, c.height);
      }

      async function analyzeOfflineFrame() {
        const v = offlineVideoRef.value;
        if (!v || v.readyState < 2) return notify('请等待视频加载完成', 'warn');
        offline.analyzing = true;
        offline.resultText = '正在执行二进制帧姿态推理…';
        try {
          v.pause();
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

          const first = res.points?.[0] || [];
          const ang = window.StudioVisionUtils.computeJointAngle;
          offline.angles = {
            leftElbow: ang(first, 'left_shoulder', 'left_elbow', 'left_wrist')?.deg ?? null,
            rightElbow: ang(first, 'right_shoulder', 'right_elbow', 'right_wrist')?.deg ?? null,
            leftKnee: ang(first, 'left_hip', 'left_knee', 'left_ankle')?.deg ?? null,
            rightKnee: ang(first, 'right_hip', 'right_knee', 'right_ankle')?.deg ?? null,
          };
          // Feed analyzed angles to bottom gauge dock too!
          vision.angles = { ...offline.angles };
          offline.hasResult = true;
          offline.currentSummary = {
            id: crypto.randomUUID ? crypto.randomUUID() : `va-${Date.now()}`,
            kind: 'frame',
            name: offline.fileName || '本地视频',
            created: new Date().toISOString(),
            time: v.currentTime,
            people: res.points.length,
            model: res.model,
            inferenceMs: res.inferenceMs,
            angles: { ...offline.angles },
            points: res.points,
          };
          offline.resultText = `时刻 ${v.currentTime.toFixed(2)}s · 检测 ${res.points.length} 人 · ${res.model} · ${res.inferenceMs} ms`;
        } catch (err) {
          offline.resultText = err.message;
          notify(err.message, 'err');
        } finally {
          offline.analyzing = false;
        }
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
        const kind = dockChartTab.value;
        const now = Date.now();
        const span = (kind === 'acc' || kind === 'gyro') ? 10000 : 60000;
        const rows = chartSeries[kind].filter((r) => r.t >= now - span);
        dockChartHasData.value = rows.length > 0;

        const configs = {
          acc: [['AX', '#10b981'], ['AY', '#0ea5e9'], ['AZ', '#f59e0b']],
          gyro: [['GX', '#10b981'], ['GY', '#0ea5e9'], ['GZ', '#8b5cf6']],
          latency: [['端到端 ms', '#10b981'], ['模型 ms', '#0ea5e9']],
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
          sys.device = d.model?.device || 'CPU';
          sys.modelAvailable = Boolean(d.model?.available);
          sys.modelError = d.model?.error || '';
          sys.backends = d.model?.backends || [];
          sys.selectedBackend = d.model?.selected || 'yolo';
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
      watch([activeTab, stageMode, bleDrawerOpen, settingsOpen], () => {
        refreshIcons();
        if (activeTab.value === 'train') nextTick(updateTrainChart);
      });
      watch(dockChartTab, updateDockChart);

      onMounted(() => {
        loadArchives();
        refreshIcons();

        // Bind BLE Driver
        bleDriver.onNotify = notify;
        bleDriver.onUpdate = (snap) => Object.assign(ble, snap);
        bleDriver.onSamples = (batch) => {
          camDriver.pushImuForRecording(batch);
          const now = performance.now();
          for (const s of batch) {
            const ts = s.time || Date.now();
            if (s.acceleration_m_s2) chartSeries.acc.push({ t: ts, v: s.acceleration_m_s2 });
            if (s.angular_velocity_rad_s) chartSeries.gyro.push({ t: ts, v: s.angular_velocity_rad_s });
            const item = { tMs: Math.round(now), a: s.acceleration_m_s2, g: s.angular_velocity_rad_s, aMagG: s.accel_magnitude_g, gMagDps: s.gyro_magnitude_dps };
            if (collect.capturing) sampleImuBuf.push({ ...item, tMs: Math.round(now - sampleStartedAt) });
            windowImu.push(item);
          }
          const cutWall = Date.now() - 12000;
          while (chartSeries.acc.length && chartSeries.acc[0].t < cutWall) chartSeries.acc.shift();
          while (chartSeries.gyro.length && chartSeries.gyro[0].t < cutWall) chartSeries.gyro.shift();
          const cutPerf = now - 1600;
          while (windowImu.length && windowImu[0].tMs < cutPerf) windowImu.shift();
        };
        bleDriver.start();

        // Bind Camera Driver
        camDriver.onNotify = notify;
        camDriver.onDevices = (list, activeId) => {
          cam.devices = list;
          if (activeId) cam.config.deviceId = activeId;
        };
        camDriver.onStatus = (st) => Object.assign(cam, st);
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
          const scores = pts.map((p) => p.confidence).filter(Number.isFinite);
          vision.detected = Boolean(data.detected);
          vision.people = (data.points || []).length;
          vision.reliablePoints = scores.filter((s) => s >= 0.5).length;
          vision.totalPoints = scores.length;
          vision.avgConfidence = scores.length ? Math.round((scores.reduce((a, b) => a + b, 0) / scores.length) * 100) : null;
          vision.keypointStrategy = data.detected ? `${data.keypointNames.length} 点` : '未检测到人体';

          const ang = window.StudioVisionUtils.computeJointAngle;
          vision.angles = {
            leftElbow: ang(pts, 'left_shoulder', 'left_elbow', 'left_wrist')?.deg ?? null,
            rightElbow: ang(pts, 'right_shoulder', 'right_elbow', 'right_wrist')?.deg ?? null,
            leftKnee: ang(pts, 'left_hip', 'left_knee', 'left_ankle')?.deg ?? null,
            rightKnee: ang(pts, 'right_hip', 'right_knee', 'right_ankle')?.deg ?? null,
          };

          if (pts.length) {
            const now = performance.now();
            if (collect.capturing) samplePoseBuf.push({ tMs: Math.round(now - sampleStartedAt), firstPerson: pts });
            windowPose.push({ tMs: Math.round(now), firstPerson: pts });
            const cut = now - 1600;
            while (windowPose.length && windowPose[0].tMs < cut) windowPose.shift();
          }
        };
        camDriver.attach(videoRef.value, overlayRef.value);

        initDockChart();
        dockChartTimer = setInterval(updateDockChart, 250);
        pollHealth();
        pollSystemMetrics();
        refreshDataset();
        refreshModels();
        pollTrainingOnce();
        healthTimer = setInterval(pollHealth, 15000);
        metricsTimer = setInterval(pollSystemMetrics, 1000);
        predictTimer = setInterval(runSlidingWindowPredict, 450);

        window.addEventListener('keydown', (e) => {
          if (e.key === 'Escape') { bleDrawerOpen.value = false; settingsOpen.value = false; }
        });
      });

      onBeforeUnmount(() => {
        clearInterval(dockChartTimer);
        clearInterval(trainPollTimer);
        clearInterval(healthTimer);
        clearInterval(metricsTimer);
        clearInterval(predictTimer);
        clearInterval(sampleTimer);
        clearTimeout(sampleAutoStop);
        dockChart?.destroy();
        trainChart?.destroy();
        bleDriver.destroy();
        camDriver.destroy();
      });

      return {
        theme, activeTab, stageMode, dockChartTab, assetSubTab, bleDrawerOpen, settingsOpen, toasts,
        videoRef, overlayRef, stageWrapRef, dockChartRef, trainChartRef, offlineVideoRef, offlineOverlayRef,
        ble, cam, vision, sys, dataset, collect, train, models, infer, offline, archives, archiveSearch, dockChartHasData,
        bleTopLabel, bleDotClass, imuAxes, accelBarPct, gyroBarPct, mergedLabels, maxClassCount, filteredArchives, activeBackendName,
        toggleTheme, arcOffset, formatClock, modalityText, bleStatusBadge, signalLevel, signalText,
        startCamera, stopCamera, refreshCameras, applyCamConfig, takeSnapshot, toggleRecording, toggleFullscreen,
        setBleMode, toggleBleAutoReconnect, toggleBleIncludeAll, scanBle, toggleDeviceConnect, calibrateBle, resetBleStats,
        selectPoseBackend, selectLabel, applyCustomLabel, toggleSampleCapture, deleteSample, refreshDataset,
        startTraining, activateModel, deleteModel,
        onOfflineFileInput, onOfflineDrop, setOfflineRate, stepOfflineFrame, clearOfflineOverlay, analyzeOfflineFrame,
        saveArchiveRecord, deleteArchiveRecord, exportArchiveJson, exportArchiveCsv,
      };
    },
  }).mount('#app');
})();
