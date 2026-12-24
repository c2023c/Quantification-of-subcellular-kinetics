# Quantification of subcellular kinetics

用 Nikon ND2 荧光图像计算 **细胞质平均信号强度 ÷ 溶酶体平均信号强度**。可查看整图结果，也可以在预览图上圈选多个细胞，逐个导出比值、有效像素数和均值。

每次分析一个时间点、一个 Z 层和一个视野。通道和图层索引都从 **0** 开始。程序不自动追踪跨帧细胞。

## 快速试用

使用 Python 3.10–3.13。在项目目录中打开终端，建议先创建独立环境。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe nd2.py --demo
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python nd2.py --demo
```

下文的 `python` 指虚拟环境中的解释器。Windows 用户可以继续用 `.\.venv\Scripts\python.exe` 替换它。交互界面需要 Tkinter 和图形桌面。没有显示器时可直接试运行以下命令。

```bash
python nd2.py --demo --headless
python "nd2-no GFP.py" --demo --headless
```

内置演示图由固定随机种子生成，含两个模拟细胞。使用默认参数时，两条命令的整图比值分别约为 **0.4915** 和 **0.5202**。这两个数字仅用于检查安装和计算流程。

## 分析自己的图像

| 入口 | 模式 | 轮廓阈值 | 溶酶体阈值 | 细胞质判定 |
| --- | --- | ---: | ---: | --- |
| `python nd2.py` | GFP | 9 | 14 | 在轮廓掩膜内，排除溶酶体 |
| `python "nd2-no GFP.py"` | 无 GFP | 19 | 61 | 排除溶酶体，校正信号至少为整图溶酶体均值的 0.3 倍 |

1. 运行对应入口，选择 ND2 文件。也可以直接运行 `python nd2.py "sample.nd2"`。
2. 按通道名称核对**细胞轮廓、待测信号、溶酶体标记**。默认编号依次为 `1, 1, 2`。无 GFP 模式用待测信号通道估计轮廓。若通道数不足，先在下拉框中补选。
3. 拖动阈值滑块，切换原通道和二值图检查分割。叠加图中青绿色代表细胞质，玫红色代表溶酶体。显示用的直方图均衡化不参与定量。
4. 左键沿细胞边界依次选点，至少选择 3 个不共线的点。右键撤销一点，`Esc` 清空当前未确认的点，`Enter` 确认选区。可继续圈选或删除上个选区。所有选区使用保存时的同一组参数。
5. 点击**保存 CSV 和 JSON**，或用**另存为**选择其他路径。不圈选即可仅保存整图结果。

## 命令行与复算

以下示例分别演示选择图层、指定双通道输入和复算保存的选区。请把文件名和索引替换为实际值。

```bash
python nd2.py "sample.nd2" --time 2 --z 1 --field 0 -o results/run.csv
python nd2.py "two_channels.nd2" --mode no-gfp --signal-channel 0 --lyso-channel 1 --fraction 0.3 --headless
python nd2.py "sample.nd2" --replay results/run.json -o results/check.csv
python nd2.py --help
```

- `--time`、`--z`、`--field` 默认为 0。程序显式读取指定平面的通道，避免将时间帧或 Z 层当作颜色通道。
- `--cell-channel`、`--signal-channel`、`--lyso-channel` 用于选择通道。无 GFP 模式只需指定后两个。
- `--cell-threshold` 和 `--lyso-threshold` 接受 0 至 255 的整数。两种模式都沿用原脚本参数作为起点，请根据实际图像检查分割。
- `--headless` 直接导出整图。`--replay` 自动使用 JSON 中的图层、分析参数和选区，无需打开窗口。复算前会核对所选平面的尺寸和像素校验值，防止错用其他图像。

## 输出

默认在输入文件旁生成 `sample_results.csv` 和 `sample_results.json`。演示结果写入当前目录。自动命名遇到重名时会追加 `_2`、`_3` 等编号。显式指定 `-o` 时，已有的 CSV 或 JSON 均不会被覆盖。

- **CSV** 的前两列保留原来的“细胞序号”和“比值”。`all` 表示整图，各选区从 0 开始编号，比值四舍五入至 4 位小数。后续列记录两类区域的有效像素数、校正后平均强度、背景值和状态。
- 若缺少有效像素或溶酶体平均强度为零，比值留空。请查看“状态”列并检查通道、阈值或选区。空值不能当作比值 0。
- **JSON** 记录文件名、通道名、图层、像素校验值、参数和原图上的选区顶点 `[x, y]`。复算仍需原始 ND2。分享记录前请核对样本名称。

## 计算细节与旧结果对照

1. 生成二值掩膜时，原始强度整除 `--divisor` 后截到 0–255，严格大于阈值的像素入选。默认除数 16 对应 12 位强度范围。若图像使用完整的 8 位或 16 位范围，可分别设为 1 或 256。超过显示范围的亮点会饱和到 255，避免转成 8 位整数时回绕。
2. 背景值沿用原算法，将轮廓内的待测信号置零，求**整幅图**的均值并取整数部分。用原始待测信号减去背景，负值截为 0。阈值缩放不改变参与均值计算的原始强度单位。
3. 两种模式均只统计校正后大于 0 的细胞质像素。无 GFP 模式的轮廓阈值用于估算背景，细胞质强度下限由 `--fraction` 和整图溶酶体均值决定，所有选区共用。
4. 为便于对照历史结果，整图溶酶体均值包含标记掩膜内校正后为 0 的像素，单细胞选区只统计校正后大于 0 的溶酶体像素。标记掩膜不额外与细胞轮廓求交。即使选区覆盖整图，两种统计口径也可能得到不同结果。

## 开发与验证

```bash
python -m pip install pytest
python -m pytest -q
```

测试包含与旧公式的数值对照、三通道合成 ND2 读写、通道与图层索引、无效选区、文件保护和复算。Tk 测试需要可用的图形环境，Linux 无桌面环境可使用 `xvfb-run -a python -m pytest -q`。仓库不包含实验图像，使用新设备或不同 ND2 格式时，建议先选一张已知结果的图像核对通道与分割。
