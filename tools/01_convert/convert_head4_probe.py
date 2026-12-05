#!/usr/bin/env python3
"""将 head4 ONNX 转为 RKNN INT8，并检查距离输出的量化刻度。

head4 把模型输出从坐标（0~640）改为 DFL 距离（0~15）。RKNN 按张量值域分配
量化刻度：距离输出应得到约 0.047 的刻度；若仍在 2.5 附近，说明输出结构不对，
模型不可用。

用法（WSL，conda 环境 rknn16）：
    python tools/01_convert/convert_head4_probe.py --calib /path/to/calib

不传参数时使用仓库内的默认路径，校准图目录默认为 data/calib。
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="head4 ONNX -> RKNN INT8")
    parser.add_argument("--onnx", default=str(ROOT / "models" / "best_detrac_head4.onnx"),
                        help="输入 ONNX 路径")
    parser.add_argument("--calib", default=str(ROOT / "data" / "calib"),
                        help="校准图目录（jpg）")
    parser.add_argument("--dataset", default=str(ROOT / "dataset_calib_head4.txt"),
                        help="生成的校准清单路径")
    parser.add_argument("--out", default=str(ROOT / "models" / "best_detrac_head4.rknn"),
                        help="输出 RKNN 路径")
    return parser.parse_args()


def make_dataset(calib_dir, dataset_path):
    images = sorted(f for f in os.listdir(calib_dir) if f.lower().endswith(".jpg"))
    with open(dataset_path, "w", encoding="utf-8") as f:
        for name in images:
            f.write(os.path.join(calib_dir, name) + "\n")
    print("校准清单 %d 张 -> %s" % (len(images), dataset_path))
    return images


def main():
    args = parse_args()

    import rknn
    from rknn.api import RKNN

    pkg = getattr(rknn, "__path__", [None])[0]
    version = open(os.path.join(pkg, "VERSION")).read().strip()
    print("rknn-toolkit2 版本: %s" % version)
    if version != "1.6.0":
        print("[中止] 需要 rknn-toolkit2 1.6.0（conda 环境 rknn16）")
        return 1

    if not os.path.isfile(args.onnx):
        print("[中止] 找不到 ONNX: %s" % args.onnx)
        return 1
    if not os.path.isdir(args.calib):
        print("[中止] 找不到校准图目录: %s" % args.calib)
        return 1

    print("ONNX: %s (%.2f MB)" % (args.onnx, os.path.getsize(args.onnx) / 1048576))
    images = make_dataset(args.calib, args.dataset)
    if not images:
        print("[中止] 校准目录内没有 jpg")
        return 1

    net = RKNN(verbose=False)
    if net.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                  target_platform="rk3588") != 0:
        print("[失败] config")
        return 1
    if net.load_onnx(model=args.onnx) != 0:
        print("[失败] load_onnx")
        return 1
    if net.build(do_quantization=True, dataset=args.dataset) != 0:
        print("[失败] build")
        return 1
    if net.export_rknn(args.out) != 0:
        print("[失败] export")
        return 1
    print("导出: %s (%d 字节)" % (args.out, os.path.getsize(args.out)))

    if net.init_runtime() != 0:
        print("[失败] init_runtime")
        return 1

    import cv2
    import numpy as np

    first = sorted(os.listdir(args.calib))[0]
    img = cv2.imread(os.path.join(args.calib, first))
    if img is None:
        print("[跳过] 读不到校准图: %s" % first)
        net.release()
        return 1
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    outputs = net.inference(inputs=[rgb[None]], data_format="nhwc")

    print("推理输出 %d 个" % len(outputs))
    for i, out in enumerate(outputs):
        arr = np.asarray(out)
        print("  输出[%d] shape=%-16s min=%-8.3f max=%-8.3f mean=%.3f"
              % (i, str(arr.shape), arr.min(), arr.max(), arr.mean()))

    net.release()

    print("""
下一步：在板端确认 scale
  ./rknn_probe %s data/videos/test1.mp4 200

判据：
  距离输出 scale 约 0.047  -> 正常
  scale 约 2.5             -> 输出仍为坐标，模型不可用
""" % os.path.basename(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
