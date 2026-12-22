<div align="center">

# 🏸 羽动 Motion Studio Pro

**羽毛球动作 · 采集 → 训练 → 推理 一体化 AI 工作站**

*摄像头骨骼姿态 + 球拍蓝牙 IMU 多模态融合 · 全程本地运行，数据零上传*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Vue](https://img.shields.io/badge/Vue-3-4FC08D?logo=vuedotjs&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![ESP32-C3](https://img.shields.io/badge/ESP32--C3-BLE%205.0-E7352C?logo=espressif&logoColor=white)
![Platform](https://img.shields.io/badge/Windows-一键启动-0078D6?logo=windows&logoColor=white)

</div>

---

## ✨ 项目简介

**羽动** 是一套面向羽毛球训练的本地 AI 平台：用电脑摄像头做**人体骨骼姿态估计**，同时通过绑在球拍上的 **ESP32-C3 + MPU6050** 以 **50 Hz 低功耗蓝牙**回传六轴挥拍数据，在同一个界面里完成 **数据采集 → 模型训练 → 实时推理**，识别高远球、杀球、挑球、平抽挡、吊球、发球等动作。

> 🔒 所有画面与传感数据只在本机回环地址处理，不上传任何云端。

## 🎯 核心功能

| 阶段 | 能力 |
| :-- | :-- |
| **01 数据采集** | 7 类羽球动作标签 + 自定义标签；手动 / 3 秒 / 5 秒采样；骨骼序列与 IMU 同步入库；可导出 JSON 训练集 |
| **02 模型训练** | 基于 PyTorch 的 MLP 分类器（CUDA / CPU）；视觉 / IMU / 融合三种特征模态；实时 Loss / 准确率曲线；权重自动保存并一键部署 |
| **03 推理检测** | 1.6 秒滑动窗口实时识别；Top-4 概率条；击球事件日志；离线视频逐帧 / 慢放分析 |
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

访问 `http://127.0.0.1:8000`。运行测试：

```powershell
.\.venv-python\Scripts\python.exe -m unittest discover -s tests -v
```

## 🔌 硬件接线（ESP32-C3 + MPU6050）

| ESP32-C3 | MPU6050 | 说明 |
| :-- | :-- | :-- |
| 3V3 | VCC | 3.3V 供电 |
| GND | GND | 共地 |
| GPIO4 | SDA | I2C 数据 |
| GPIO5 | SCL | I2C 时钟 |

固件位于 [`ESP32/mpu6050_ble`](ESP32/mpu6050_ble/mpu6050_ble.ino)：上电自动做 200 点陀螺仪零偏校准（请保持静止），广播名 `Badminton-IMU-01`，每包 20 字节 `<BBHI6h>`（版本、标志、序号、时间戳、ax/ay/az/gx/gy/gz）。

> ⚠️ 蓝牙天线附近请勿走线；连接期间平台会自动暂停扫描以避免 Windows 蓝牙信道冲突。

## 📁 目录结构

```text
├── 启动平台.cmd / start.ps1   一键启动
├── server.py                  FastAPI 服务与 WebSocket
├── pose_platform.py           多后端姿态推理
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
