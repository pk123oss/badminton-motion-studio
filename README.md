<div align="center">

# 🏸 羽动 Motion Studio Pro

**羽毛球动作 · 采集 → 训练 → 推理 一体化 AI 工作站**

*摄像头骨骼姿态 + 球拍蓝牙 IMU 多模态融合 · 本机工作站或 HTTPS 浏览器直连*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Vue](https://img.shields.io/badge/Vue-3-4FC08D?logo=vuedotjs&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![ESP32-C3](https://img.shields.io/badge/ESP32--C3-BLE%205.0-E7352C?logo=espressif&logoColor=white)
![Platform](https://img.shields.io/badge/Windows-一键启动-0078D6?logo=windows&logoColor=white)

</div>

---

## ✨ 项目简介

**羽动** 将摄像头的**人体骨骼姿态估计**与绑在球拍上的 **ESP32-C3 + MPU6050** 六轴数据结合。蓝牙协议 v1 和 v2 分别以 50 Hz 和 100 Hz 为目标频率。在同一个界面里完成 **数据采集 → 模型训练 → 实时推理**，识别高远球、杀球、挑球、平抽挡、吊球、发球等动作。

> 默认在本机回环地址处理。要从其他电脑访问，请按照 [公网部署与浏览器采集指南](deploy/公网部署.md) 设置可信 HTTPS 和工作站密码。远程模式由浏览器连接访问者的摄像头和球拍，采集数据、推理画面会发送到服务器。

## 🎯 核心功能

| 阶段 | 能力 |
| :-- | :-- |
| **01 数据采集** | 仅视频、仅球拍、同步采集。7 类动作与自定义标签，支持手动、3 秒及 5 秒采集，可导出训练集 JSON |
| **02 模型训练** | 人体关节、球拍 IMU、融合三个独立的 PyTorch 动作分类器，可分别选择样本、训练和启用权重，支持 CUDA / CPU 及实时训练曲线 |
| **03 推理检测** | 1.6 秒滑动窗口实时识别；Top-4 概率条；击球事件日志；离线视频逐帧 / 慢放分析 |
| **鹰眼识别** | 实时摄像头和离线视频共用羽毛球检测开关，显示球心、置信度和短时轨迹，可与人体骨骼叠加 |
| **摄像头** | 多摄像头热切换、480p–1080p / 30–60 FPS、镜像、平滑滤波、左右分色骨骼、关节角 HUD、截图、WebM + 姿态 + IMU 同步录制 |
| **蓝牙 BLE** | 本机 Bleak 桥接（WebSocket 推流）与 Web Bluetooth 直连双模式；RSSI / 丢包率 / 实测频率；断线指数退避重连；静止归零校准 |
| **姿态引擎** | YOLO-Pose · MediaPipe Pose / Holistic · RTMPose Halpe-26 · RTMW WholeBody-133，可热切换 |
| **监控** | CPU / 内存 / GPU / 显存 / 温度实时曲线 |

## 🏗️ 架构

```text
┌──────────────────────── 浏览器 (Vue 3 · 100vh 工作站) ────────────────────────┐
│  视觉舞台 + 遥测 Dock │ 01 采集 / 02 训练 / 03 推理 / 资产库 │ 球拍 BLE 常驻仪表 │
└───────────┬───────────────────────────┬───────────────────────────┬──────────┘
            │ WS /ws/pose (JPEG 二进制)  │ REST /api/dataset|training │ WS /ws/imu
┌───────────▼───────────────────────────▼───────────────────────────▼──────────┐
│                         FastAPI (server.py, 仅监听 127.0.0.1)                  │
│  pose_platform.py   action_pipeline.py (PyTorch)   imu_bridge.py (Bleak)      │
└───────────────────────────────────────────────────────────────────────────────┘
                                                        ▲ BLE 20 字节 · 50 Hz
                                            ESP32-C3 + MPU6050（球拍端）
```

## 🚀 快速开始（Windows）

```powershell
# 1. 创建环境并安装依赖
py -3.12 -m venv .venv-python
.\.venv-python\Scripts\python.exe -m pip install -r requirements.txt
# NVIDIA 显卡可选：
.\.venv-python\Scripts\python.exe -m pip install -r requirements-gpu.txt

# 2. 放置 YOLO 姿态权重到 models/ 目录（如 yolo11n-pose.pt）

# 3. 一键启动
双击 启动平台.cmd        # 自动检测端口、启动服务并打开浏览器
```

默认访问 `http://127.0.0.1:8000`。若已有旧版服务运行，启动脚本会寻找可用的新版服务或空闲端口。请使用启动窗口中显示的地址。浏览器本地档案和设置按端口分别保存。

升级前先停止旧版服务，避免两个进程同时写入同一数据目录。发布到另一台服务器时可运行 `.\.venv-python\Scripts\python.exe deploy/package.py` 生成部署包。打包清单只包含程序、必要的前端资源、说明、测试、球拍固件源码、指定权重和内置比赛示例。训练样本、手动复核、私人模型、证书和 Python 虚拟环境都不随包分发。

### 离线复盘与可选资源

在「推理检测 → 离线视频分析」导入比赛录像，点击「开始整段动作检测」。完成后，点击击球列表中的一拍即可跳到对应帧，核对击球方、正反手、球种和置信度。识别结果供人工复核。

源码仓库不包含训练数据、权重和比赛视频。按需准备以下资源：

| 功能 | 文件或目录 |
| --- | --- |
| 姿态与骨架视频 | `models/yolo11n-pose.pt` |
| 鹰眼追踪 | `Good-Badminton-main/weights/yolo11s-ball.pt`，也可设置 `MOTION_BALL_MODEL_PATH` |
| 内置示例 | `Good-Badminton-main/videos/demo.mp4` |
| 整段击球检测 | 姿态和鹰眼模型、[Badminton Match Analyzer](https://github.com/Ken0u/badminton-match-analyzer/tree/083ba86fbe027a0573624026cfd94f71859eecbd) 的 `backend` 源码及 `events.pt` |

将分析器放在 `github/badminton-match-analyzer/` 下，确保存在 `backend/badminton/event_model.py`。事件权重依次从 `models/`、分析器的 `demo_run/` 和 `weights/` 读取。部署包不分发分析器及事件权重，目标机器需要另行配置。打包前请按 [文件清单](deploy/package.py) 备齐指定权重、示例及第三方说明与许可文件。

## 采集原视频与球拍数据

在 **01 数据采集** 顶部选择采集方式。默认沿用同步采集。

| 方式 | 需要的设备 | 每条样本保存的文件 | 可训练的动作模型 |
| --- | --- | --- | --- |
| 仅视频 | 摄像头 | `video.mp4`，保留实际帧时间戳 | 人体关节 |
| 仅球拍 | 蓝牙球拍 | `imu.csv`，每个有效传感器包一行 | 球拍 IMU |
| 同步采集 | 摄像头和蓝牙球拍 | `video.mp4` 和 `frames.csv`，每个视频帧一行 | 人体关节、球拍 IMU、融合 |

1. 用 Chrome 或 Edge 打开平台，选择采集方式和动作标签，按提示连接所需设备。视频采集需要 `MediaStreamTrackProcessor`。切到仅球拍采集会关闭摄像头预览，显示六轴仪表，无需视频编码组件。
2. 选择手动起止（最长 120 秒）、3 秒或 5 秒，然后点击 **开始采集**。视频使用摄像头原始轨道、实际分辨率和实际帧间隔，不含声音、骨骼、球路或文字图层。镜像仅改变预览。
3. 点击 **停止并保存** 或等待定时结束。服务校验本次所选的数据，成功后显示保存路径。采集目录从 001 起跨动作、跨采集方式连续编号。根目录默认为 `data/采集`，可通过 `MOTION_DATA_DIR` 更改 `data` 的位置。

```text
data/采集/
├── 高远球001/
│   ├── video.mp4
│   └── frames.csv
├── 杀球002/
│   └── imu.csv
└── 发球003/
    └── video.mp4
```

**球拍单独采集**  `imu.csv` 采用 UTF-8 BOM 编码，`sample_index` 从 0 开始。保留设备标识、包序号、设备时间戳、估算采样时间、收包时间、页面接收时间、接收延迟、断序标记、协议版本、原始六轴及换算后的物理量。按序号和设备时间戳去重，保留批量到达的各个包。停止后才发送本次完整数据，看到已保存提示前请保持页面和网络连接。

**视频与算力**  采集前等待本服务中已有的推理结束，释放模型占用的显存。采集期间同一服务暂停姿态、鹰眼、动作预测和模型训练。本机模式直接发送原始像素，PyAV 使用 CPU 上的 libx264 做 H.264 压缩。远程模式先由浏览器压缩传输原画，服务端再用 CPU 写入 MP4。两种方式都使用有损压缩。浏览器显示、编解码和驱动仍可能产生 GPU 占用。新浏览器默认 480p / 30 FPS，可自行调整。单独的 **录制 WebM** 可保存带标记的分析画面。

**逐帧同步**  `frames.csv` 用 UTF-8 BOM 编码。首行为表头，之后每个实际保存的 MP4 帧对应一行。摄像头时间轴以首帧为零点，用整段中读取延迟最小的帧估算本机起始时间，保留真实帧间隔。Windows 会将多个通知批量送达，因此以球拍自身时间戳还原每包的采样间隔，再用整段最小的收包时间偏移把球拍时间轴映射到本机。停止后额外等待 160 毫秒接收在途数据，并按估计采样时间排除停止后的新动作。两台设备没有硬件同步，时间差不能说明曝光与实际挥拍之间的绝对时差。

| 字段 | 读法 |
| --- | --- |
| `frame_index`, `video_pts_ms` | 帧号从 0 起，时间对应 MP4 播放位置，单位毫秒 |
| `frame_time_ms`, `frame_read_ms` | 估计的帧时间、页面读取该帧的时间，均为 Unix 毫秒 |
| `frame_transport_ms` | 页面读取视频帧到本机服务接收该帧的时间差，远程模式留空 |
| `imu_protocol` | 设备协议版本，v1 为 ±2 g、±250 °/s，v2 为 ±16 g、±2000 °/s。旧版文件按 v1 处理 |
| `device`, `sequence`, `device_timestamp_ms`, `imu_time_ms`, `gap` | 球拍标识、包序号、设备毫秒计数、本机收到通知的 Unix 毫秒时间、序号中断标记 |
| `imu_sample_ms`, `sync_source` | 本机时间轴上的估计采样时刻。正常使用球拍时钟（device），单包或设备时钟无效时回退到收包时刻（receipt） |
| `sync_delta_ms` | 匹配的采样时刻减去帧时间，正值表示该包晚于画面。旧版 CSV 未提供 `imu_sample_ms` 时使用收包时刻 |
| `receipt_delta_ms` | 本机收到该包的时刻减去帧时间，可用于检查批量到达的影响 |
| `latency_ms` | 本机接收 IMU 通知至采集客户端收包的耗时，包含桥接或浏览器批量分发等待，不含蓝牙空中传输时间 |
| `ax` 到 `gz` | 球拍发送的六轴原始整数，保留软件归零前的值 |
| `ax_m_s2` 到 `gz_rad_s` | 加速度 m/s²、角速度 rad/s，应用当前的软件校准 |
| `imu_missing` | 最近的采样时刻与帧时间相差超过 50 ms 时为 1，对应传感器列留空 |
| `packet_count`, `packets_json` | 每帧附近的包数和包列表。按最近帧归组，去重后每包仅存一次，含两帧之间的全部已收包 |

当视频帧率高于传感器频率，邻近帧可能匹配同一个包。按帧使用六轴列，恢复完整传感器序列请按顺序读取 `packets_json`。中途断线会标注提前中断。无视频、无传感器、整段无法匹配或帧数校验失败时不会发布有效样本。

## 分别训练与使用动作模型

在 **02 模型训练** 顶部选择目标模型。每个模型单独统计已选样本，至少需要 2 类、合计 4 条有效样本。训练使用已保存的文件，无需连接设备。

- **人体关节** 读取视频，调用已有姿态引擎提取关键点，再训练基于 28 维关节特征的动作分类器。姿态引擎权重保持不变。没有检测到人体的视频会跳过。
- **球拍 IMU** 只读取传感器序列，使用 26 维特征。同步样本从 `packets_json` 恢复每个原始包，每包只用一次。
- **融合模型** 仅使用同一条样本内同时存在的关节和球拍数据，合并为 54 维特征。不会把不同时间单独采集的动作拼在一起。

旧版 JSON 样本和同步采集目录可以直接使用。一次运行一个训练任务。训练完成后仅更新同类型的启用版本，重启后可在 **03 推理检测** 分别选择使用。关节识别只需摄像头，球拍识别只需蓝牙，融合识别需要两路实时数据。输入不足时等待，不补零预测。鹰眼仍可单独开启。

索引存放在 `data/dataset/index.json`，权重和启用记录存放在 `models/actions`。导出的训练集 JSON 包含原始样本路径和已有传感器序列，备份时也要保留采集目录。

## 样本复核

资产库 → 训练集支持按模型和已选、待复核、已排除筛选。点击「回放与下载」或「详情与下载」查看实际文件。训练只读取已选样本，在点击开始训练时确定清单。

- 自动排除提前中断的采集。记录新增的中断原因，例如摄像头断开、球拍断线、传输积压等。旧文件没有的原因无法追溯。
- IMU 序号不连续，或首尾 3 帧（仅球拍为首尾 3 包）加速度达到量程边界，球拍和融合训练标记为待复核。未匹配视频帧只影响融合训练。关节训练不受这些 IMU 标记限制，可回放视频检查动作是否完整。
- 从训练页点击已选、待复核或已排除，进入对应模型的样本列表。这里的纳入、排除只影响该模型，恢复默认会沿用全局选择。**全部样本** 中的人工决定覆盖各模型的个别设置。移出会取消所有训练登记，原始目录保留。
- 复核选择单独保存在 `data/dataset/reviews.json`，不改视频、CSV 和原始索引。所需文件缺失、计数异常时需先修复文件再重启。同步样本中完好的一路仍可独立使用。

## 鹰眼识别

1. 在画面上方开启 **鹰眼识别**，再打开摄像头或选择 **离线视频分析**。有本地示例时，点击 **用比赛示例体验鹰眼** 可直接以 0.5 倍速查看球路。
2. 金色圆圈标出球心。**球路轨迹** 可单独开关，关闭人体骨骼仍可识别羽毛球。**03 推理检测** 中可查看本帧置信度、球心坐标和耗时。球心坐标基于推理图像，原点在镜像前的左上角。
3. 在 **设置 → 鹰眼识别置信度** 中调整阈值，默认 0.18。调高可减少误检，调低可减少漏检。快速移动、模糊和遮挡可能造成漏检。播放时会根据处理速度跳帧，暂停或逐帧查看会重新定位。轨迹只连接短时间内的检测点，不推算落点或判定界内外。
4. 离线视频暂停后点击 **分析当前帧 → 保存到资产库**，在 **档案** 中导出带球心和置信度的 JSON 或 CSV。实时截图和 WebM 包含当前可见标记，同步下载的遥测 JSON 中 `shuttle` 按录制时间 `tMs` 记录识别结果，未检出时 `point` 为 `null`。

鹰眼使用独立的 YOLO 羽毛球权重，首次识别时才加载。按以下顺序寻找权重，无需训练动作分类器或启动其他服务。

1. 环境变量 `MOTION_BALL_MODEL_PATH` 指定的本机文件（显式指定时仅使用该文件）。
2. `models/yolo11s-ball.pt`，模型目录也可通过 `MOTION_MODEL_DIR` 指定。
3. 当前工作区内的 `Good-Badminton-main/weights/yolo11s-ball.pt`。比赛示例来自同目录下的 `videos/demo.mp4`。权重来源及许可见 [Good-Badminton 说明](Good-Badminton-main/README.md)。

更换权重后请重启平台。未安装羽毛球权重时，姿态分析、动作采集、训练和推理仍可使用。

## 运行测试

```powershell
.\.venv-python\Scripts\python.exe -m unittest discover -s tests -v
# 前端追踪与录制测试（Node.js 20+）
node --test tests/shuttle.test.cjs tests/raw-capture.test.cjs tests/browser-capture.test.cjs
```

## R05 硬件设计

| [A 模块载板](hardware/A/README.md) | [C 集成板](hardware/C/README.md) |
| --- | --- |
| ![A 版铜层预览](hardware/A/Yudong-A-R05-PCB.png) | ![C 版铜层预览](hardware/C/Yudong-C-R05-PCB.png) |
| SuperMini + MPU6050，手工装配 | ESP32-C3-MINI-1-N4 + LSM6DS3TR-C，需适配传感器驱动 |

两版均为首件打样设计，尚未完成实物和射频验证。各目录包含嘉立创工程、Gerber 和检查记录，另见 [采购清单与工程文件](hardware/BOM-EPRO)。下方 MPU6050 固件仅适用于对应传感器。

## 🔌 硬件接线（ESP32-C3 + MPU6050）

| ESP32-C3 | MPU6050 | 说明 |
| :-- | :-- | :-- |
| 3V3 | VCC | 3.3V 供电 |
| GND | GND | 共地 |
| GPIO4 | SDA | I2C 数据 |
| GPIO5 | SCL | I2C 时钟 |

固件位于 [`ESP32/mpu6050_ble`](ESP32/mpu6050_ble/mpu6050_ble.ino)。广播名 `Badminton-IMU-01`，每包 20 字节 `<BBHI6h>`（版本、标志、序号、时间戳、ax/ay/az/gx/gy/gz）。v2 按原始量程传输，连接后请放平静置 1 秒，点击「静止归零」。原 v1 球拍仍可连接。详见 [固件与验证](ESP32/BLE_README.md)。

> ⚠️ 蓝牙天线附近请勿走线；连接期间平台会自动暂停扫描以避免 Windows 蓝牙信道冲突。

## 📁 目录结构

```text
├── 启动平台.cmd / start.ps1   一键启动
├── server.py                  FastAPI 服务与 WebSocket
├── access_policy.py           HTTPS 访问控制
├── deploy/                    公网部署指南及 Caddy 配置
├── sample_quality.py          饱和、断序、采集起止复核
├── raw_capture.py             CPU 编码与逐帧 IMU 时间对齐
├── data/采集/                 每条样本按采集方式存放 MP4、CSV 或两者
├── pose_platform.py           多后端姿态推理
├── match_analyzer.py          整段比赛击球事件分析
├── skeleton_video.py          骨架视频生成
├── hardware/                  R05 载板及集成板设计
├── shuttle_detection.py       本机羽毛球检测与候选框过滤
├── action_pipeline.py         数据集 · PyTorch 训练 · 动作预测
├── imu_bridge.py / imu_units.py  BLE 桥接与物理量换算
├── web/                       Vue 3 前端（index.html · studio-app.js · 驱动层）
├── ESP32/                     固件与接线说明
└── tests/                     自动化测试
```

## 🛣️ Roadmap

- [ ] 时序模型（1D-CNN / LSTM）替代特征 MLP
- [ ] 球拍轨迹与击球点 3D 重建
- [ ] 多人 / 双打场景支持
- [ ] 训练报告与动作评分

## 📄 License

MIT © [pk123oss](https://github.com/pk123oss)
