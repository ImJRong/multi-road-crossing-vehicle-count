# tools

模型转换与阈值标定脚本。

## 01_convert — 模型转换

按顺序执行，从原始 ONNX 得到板端可用的 RKNN INT8 模型。

| 脚本 | 作用 | 运行环境 |
|---|---|---|
| `make_head3.py` | 删除末端 `Concat_3`，输出 boxes 与 scores 两路 | Windows |
| `make_head4.py` | 再删除 DFL 之后的 9 个坐标换算节点，输出 DFL 距离 | Windows |
| `verify_head4_decode.py` | 验证「距离 → 坐标」换算，最大差值必须为 0 | Windows |
| `convert_head4_probe.py` | 转换为 RKNN INT8，并检查量化刻度 | WSL（rknn-toolkit2 1.6.0） |

```bat
:: Windows
python tools\01_convert\make_head3.py
python tools\01_convert\make_head4.py
python tools\01_convert\verify_head4_decode.py
```

```bash
# WSL
conda activate rknn16
python tools/01_convert/convert_head4_probe.py --calib /path/to/calib
```

head4 将模型输出由坐标（0～640）改为 DFL 距离（0～15）。RKNN 按值域分配量化刻度：坐标输出得到 2.5，距离输出得到 0.047，精度相差 53 倍。原理见 C++ 仓库 [docs/head4_原理详解.md](https://github.com/ImJRong/multi-road-crossing-vehicle-count-cpp/blob/main/docs/head4_%E5%8E%9F%E7%90%86%E8%AF%A6%E8%A7%A3.md)。

## 02_diagnose — 阈值标定

| 脚本 | 作用 |
|---|---|
| `score_dist.py` | 统计检测框分数分布，为每个视频确定 `detect.conf` |

更换模型后先运行该脚本查看分数分布，再修改 `configs/*.json` 中的阈值。
