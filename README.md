# 多路口车流量统计 · Python 原型与模型转换

[![CI](https://github.com/ImJRong/multi-road-crossing-vehicle-count/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/multi-road-crossing-vehicle-count/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![RKNN Toolkit2](https://img.shields.io/badge/RKNN%20Toolkit2-1.6.0-005CED)
![License](https://img.shields.io/badge/license-MIT-green)

*Python reference implementation: YOLOv8n + ByteTrack vehicle counting, plus the ONNX to RKNN INT8 conversion pipeline.*

YOLOv8n 单车类检测 + ByteTrack 跟踪 + 穿线计数的 Python 实现，用于算法验证、参数标定、训练数据准备，以及 ONNX → RKNN INT8 的模型改造与转换。

板端部署、网页监控与量化精度问题在 [multi-road-crossing-vehicle-count-cpp](https://github.com/ImJRong/multi-road-crossing-vehicle-count-cpp) 中实现。两个仓库共用 `configs/*.json` 与模型文件。

## 功能

- 检测、跟踪、单线与多线分方向计数
- ROI 裁剪与多路口配置，一套脚本跑不同机位
- 多路视频并行处理
- 检测头改造（head3 / head4）与 RKNN INT8 转换
- 分数分布诊断与阈值标定

## 环境

| 组件 | 版本 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.11.16（conda 环境 `yolo`） |
| ultralytics | 8.4.157 |
| PyTorch | 2.14.0+cpu |
| OpenCV | 5.0.0.93 |
| NumPy | 2.4.6 |
| ONNX / ONNX Runtime | 1.23.0 / 1.30.0 |

纯 CPU 推理，实测单路约 22 FPS，四路并行合计约 31 FPS（i5-12500H / Iris Xe）。训练在 Kaggle GPU 上完成；模型转换在 WSL 中进行，使用 rknn-toolkit2 1.6.0。

## 安装

```bat
git clone https://github.com/ImJRong/multi-road-crossing-vehicle-count.git
cd multi-road-crossing-vehicle-count

conda create -n yolo python=3.11.16 -y
conda activate yolo
pip install -r requirements.txt
```

`requirements.txt` 已指定 PyTorch CPU wheel 的索引地址。也可以直接双击 `start-traffic.bat`，脚本会激活环境并打开终端。

## 数据

`data/videos/` 下的 test1～test4.mp4 不入库，需自备；文件名与 `configs/*.json` 中的 `video` 字段对应。

## 运行

所有命令在仓库根目录执行。

| 脚本 | 作用 | 示例 |
|---|---|---|
| `src/04_count_lanes.py` | 主入口：ROI + 跟踪 + 多线分方向计数 | `python src\04_count_lanes.py test3` |
| `src/01_detect_video.py` | 逐帧检测并画框 | `python src\01_detect_video.py test1` |
| `src/02_track_video.py` | 检测 + 跟踪编号 | `python src\02_track_video.py test1` |
| `src/03_count_video.py` | 单条计数线，分方向计数 | `python src\03_count_video.py test1` |
| `src/05_export_csv.py` | 汇总 `outputs/` 下的过线记录 | `python src\05_export_csv.py` |
| `src/06_multistream.py` | 多路并行 | `python src\06_multistream.py test1 test3` |
| `src/07_train.py` | 训练 | `python src\07_train.py` |

不带参数时默认使用 `test1`。`src/counter.py` 是计数核心，04 与 06 共用。

输出写入 `outputs/`：`records_<名称>.csv` 必定生成；带框视频仅在配置 `output` 为 `save` 时生成，`show` 表示实时播放窗口，按 Q 或 Esc 退出。

## 配置

每个路口一份 `configs/testN.json`：

```json
{
  "name": "test1",
  "video": "data/videos/test1.mp4",
  "max_frames": 0,
  "detect": { "imgsz": 640, "conf": 0.1, "iou": 0.4 },
  "roi": [[940,125],[185,125],[185,565],[940,565]],
  "lines": [
    { "name": "A", "a": [400,150], "b": [665,150],
      "count_dir": "neg", "margin": 6, "label_at": [406,140] }
  ],
  "draw": { "box": true, "id": true, "line": true },
  "output": "show"
}
```

| 字段 | 说明 |
|---|---|
| `video` | 视频路径，相对仓库根目录 |
| `max_frames` | 处理帧数上限，0 表示整段 |
| `detect.imgsz` / `conf` / `iou` | 输入尺寸、分数阈值、NMS IoU |
| `roi` | 多边形区域，用于过滤框中心 |
| `lines` | 计数线：`a`/`b` 为端点，`margin` 为死区像素，`count_dir` 为计数方向（`pos` / `neg`） |
| `draw` | 调试绘制开关 |
| `output` | `save` 存视频，`show` 实时显示 |

新增路口时复制一份最接近的配置，改 `roi` 与 `lines` 坐标即可。

原型配置（test1：conf 0.1 / iou 0.4）与板端配置（conf 0.3 / iou 0.3）不同：板端使用 INT8 模型重新标定，两边不要互相覆盖。

## 模型

单类检测（`vehicle`），基于 UA-DETRAC 的 7633 张图像微调，指标 P 0.88 / R 0.818 / mAP50 0.908。

![训练过程曲线](models/results.png)

板端使用 INT8 量化模型。量化前需改造检测头，流程与验证方法见 [docs/模型转换.md](docs/模型转换.md)。

## 模型转换

```bat
:: 1. Windows：改造检测头并校验，最后一步必须输出差值 0
python tools\01_convert\make_head3.py
python tools\01_convert\make_head4.py
python tools\01_convert\verify_head4_decode.py
```

```bash
# 2. WSL：转 RKNN（conda 环境 rknn16，rknn-toolkit2 1.6.0）
conda activate rknn16
python tools/01_convert/convert_head4_probe.py --calib /path/to/calib
```

```bash
# 3. 板端验证
cd ~/code && ./rknn_probe models/best_detrac.rknn data/videos/test1.mp4 200
```

判据：距离输出张量的 `scale` 应为 `0.046943`；`[OUT1 int8]` 中 `==zp(-128)` 的计数约 8340 属正常，8400 说明分数全为 0，模型不可用。

## 文档

- [docs/模型转换.md](docs/模型转换.md) — 检测头改造、量化参数、失败方案记录
- [docs/实操手册.md](docs/实操手册.md) — 数据准备、参数标定、量化精度实测
- [tools/README.md](tools/README.md) — 转换与诊断脚本

## 许可

[MIT](LICENSE)
