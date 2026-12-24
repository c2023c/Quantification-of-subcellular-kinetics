"""Entry point for the original scripts. Importing never opens a window."""

import argparse
import sys
from pathlib import Path

from .analysis import Settings
from .io import Plane, demo_image, export, read_nd2, replay, result_path


def parser():
    p = argparse.ArgumentParser(description="ND2 细胞质与溶酶体信号定量。所有索引从 0 开始。")
    source = p.add_mutually_exclusive_group()
    source.add_argument("file", type=Path, nargs="?", help="ND2 文件，交互模式可弹窗选择")
    source.add_argument("--demo", action="store_true", help="使用内置合成图像")
    p.add_argument("--headless", action="store_true", help="仅计算整图，不打开窗口")
    p.add_argument("--replay", type=Path, help="按已有 JSON 复算整图与选区，不打开窗口")
    p.add_argument("-o", "--output", type=Path, help="新 CSV 文件路径，同时生成同名 JSON")
    p.add_argument("--mode", choices=("gfp", "no-gfp"), help="选择分析模式")
    for key, label in (("time", "时间点"), ("z", "Z 层"), ("field", "视野")):
        p.add_argument(f"--{key}", type=int, help=f"{label}编号，默认 0")
    for key, label in (("cell", "细胞轮廓"), ("signal", "待测信号"), ("lyso", "溶酶体标记")):
        p.add_argument(f"--{key}-channel", type=int, help=f"{label}通道编号")
    p.add_argument("--cell-threshold", type=int, help="轮廓阈值 0–255")
    p.add_argument("--lyso-threshold", type=int, help="溶酶体阈值 0–255")
    p.add_argument("--fraction", type=float, help="无 GFP 模式的比例系数，默认 0.3")
    p.add_argument("--divisor", type=int, help="阈值图像的强度除数，默认 16")
    return p


def get_settings(args, default_mode):
    values = {k: v for k, v in vars(args).items() if v is not None and k in Settings.__dataclass_fields__}
    mode = values.setdefault("mode", default_mode)
    if mode == "no-gfp":
        values.setdefault("cell_channel", values.get("signal_channel", 1))
        values.setdefault("cell_threshold", 19)
        values.setdefault("lyso_threshold", 61)
    elif args.fraction is not None:
        raise ValueError("--fraction 仅适用于 no-gfp 模式")
    return Settings(**values)


def main(default_mode="gfp", argv=None):
    p = parser()
    args = p.parse_args(argv)
    interactive = not (args.headless or args.replay)
    if not interactive and not (args.file or args.demo):
        p.error("无窗口运行需要提供 ND2 文件或 --demo")
    if args.replay and any(getattr(args, k) is not None for k in (*vars(Settings()), *vars(Plane()))):
        p.error("--replay 使用保存的参数，请勿同时指定通道、图层、模式或阈值")

    root = None
    try:
        if interactive:
            try:
                import tkinter as tk
                from tkinter import filedialog, messagebox

                from .gui import Editor
            except ImportError as exc:
                raise ValueError("交互界面需要 Tkinter 和 Pillow，也可用 --headless 运行") from exc
            try:
                root = tk.Tk()
            except tk.TclError as exc:
                raise ValueError("无法打开图形界面，请检查显示环境或使用 --headless") from exc
            root.withdraw()
            if not (args.file or args.demo):
                name = filedialog.askopenfilename(
                    parent=root, title="选择 ND2 图像", filetypes=[("Nikon ND2", "*.nd2 *.ND2")]
                )
                if not name:
                    return 0
                args.file = Path(name)

        def load_image(plane):
            return demo_image(plane) if args.demo else read_nd2(args.file, plane)

        if args.replay:
            image, settings, polygons = replay(args.replay, load_image)
        else:
            settings = get_settings(args, default_mode)
            image = load_image(Plane(args.time or 0, args.z or 0, args.field or 0))
            polygons = []
        if interactive:
            Editor(root, image, settings, args.output)
            root.deiconify()
            root.mainloop()
        else:
            output = args.output or result_path(image.path)
            measurements = export(image, settings, polygons, output)
            whole = measurements[0]
            print("整图比值", whole.ratio if whole.ratio is not None else whole.status)
            print(f"已写入 {output} 和 {output.with_suffix('.json')}，共 {len(polygons)} 个选区")
        return 0
    except (ValueError, OSError) as exc:
        if root is not None:
            messagebox.showerror("无法分析", str(exc), parent=root)
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    finally:
        if root is not None:
            root.destroy()
