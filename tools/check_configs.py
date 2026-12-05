"""校验 configs/*.json 的结构与取值范围。"""

import argparse
import glob
import json
import os
import sys

COUNT_DIRS = ("pos", "neg")


def fail(errors, path, msg):
    errors.append("%s: %s" % (path, msg))


def check_line(errors, path, idx, line):
    tag = "lines[%d]" % idx
    if not isinstance(line, dict):
        fail(errors, path, "%s 不是对象" % tag)
        return
    for key in ("name", "a", "b"):
        if key not in line:
            fail(errors, path, "%s 缺少 %s" % (tag, key))
    for key in ("a", "b"):
        pt = line.get(key)
        if pt is None:
            continue
        if not (isinstance(pt, list) and len(pt) == 2 and all(isinstance(v, (int, float)) for v in pt)):
            fail(errors, path, "%s.%s 应为 [x, y]" % (tag, key))
    if line.get("a") == line.get("b") and "a" in line and "b" in line:
        fail(errors, path, "%s 两端点重合" % tag)
    if "margin" in line and not (isinstance(line["margin"], (int, float)) and line["margin"] >= 0):
        fail(errors, path, "%s.margin 应为非负数" % tag)
    if "count_dir" in line and line["count_dir"] not in COUNT_DIRS:
        fail(errors, path, "%s.count_dir 只能是 pos 或 neg" % tag)


def check_config(errors, path, cfg):
    if not isinstance(cfg, dict):
        fail(errors, path, "根节点不是对象")
        return
    if not isinstance(cfg.get("video"), str) or not cfg.get("video"):
        fail(errors, path, "video 缺失或不是字符串")

    roi = cfg.get("roi")
    if not isinstance(roi, list) or len(roi) < 3:
        fail(errors, path, "roi 至少需要 3 个顶点")
    else:
        for i, pt in enumerate(roi):
            if not (isinstance(pt, list) and len(pt) == 2 and all(isinstance(v, (int, float)) for v in pt)):
                fail(errors, path, "roi[%d] 应为 [x, y]" % i)

    lines = cfg.get("lines")
    if not isinstance(lines, list) or not lines:
        fail(errors, path, "lines 不能为空")
    else:
        for i, line in enumerate(lines):
            check_line(errors, path, i, line)

    detect = cfg.get("detect", {})
    if not isinstance(detect, dict):
        fail(errors, path, "detect 应为对象")
    else:
        if "imgsz" in detect and not (isinstance(detect["imgsz"], int) and detect["imgsz"] > 0):
            fail(errors, path, "detect.imgsz 应为正整数")
        for key in ("conf", "iou"):
            if key in detect and not (isinstance(detect[key], (int, float)) and 0 < detect[key] <= 1):
                fail(errors, path, "detect.%s 应在 (0, 1] 内" % key)

    if "output" in cfg and cfg["output"] not in ("save", "show", "none"):
        fail(errors, path, "output 只能是 save / show / none")


def main():
    parser = argparse.ArgumentParser(description="校验 configs 下的路口配置")
    parser.add_argument("configs", nargs="?", default="configs", help="配置目录，默认 configs")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.configs, "*.json")))
    if not paths:
        print("未找到配置文件: %s" % args.configs)
        return 1

    errors = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fp:
                cfg = json.load(fp)
        except (OSError, ValueError) as exc:
            fail(errors, path, "读取失败: %s" % exc)
            continue
        check_config(errors, path, cfg)

    if errors:
        for item in errors:
            print(item)
        return 1

    print("已校验 %d 份配置" % len(paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
