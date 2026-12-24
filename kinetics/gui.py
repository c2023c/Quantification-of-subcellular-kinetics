"""Tk desktop editor. All polygons are stored in source pixel coordinates."""

import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .analysis import analyze, polygon_mask, scaled
from .io import export, result_path

VIEWS = ("分析叠加", "细胞轮廓通道", "待测信号通道", "溶酶体标记通道", "轮廓阈值", "溶酶体阈值")


class Editor:
    def __init__(self, root, image, settings, output):
        self.root, self.image, self.initial, self.output = root, image, settings, output
        self.rois, self.points = [], []
        self.preview = self.result = None
        self.pending = None
        self.dirty = False
        self.height, self.width = image.channels.shape[1:]
        no_gfp = settings.mode == "no-gfp"
        root.title(f"亚细胞信号定量   ·   {image.path.name}")
        root.geometry("1060x700")
        root.minsize(800, 625)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(root, bg="#101b28", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Button-1>", self.add)
        self.canvas.bind("<Button-3>", self.undo)
        self.hint = tk.StringVar()
        ttk.Label(root, textvariable=self.hint, padding=10).grid(row=1, column=0, sticky="ew")
        side = ttk.Frame(root, padding=(18, 14))
        side.grid(row=0, column=1, rowspan=2, sticky="nsew")
        side.columnconfigure(0, weight=1)
        ttk.Label(
            side, text="无 GFP 定量" if no_gfp else "GFP 定量", font=("TkDefaultFont", 15, "bold")
        ).pack(anchor="w")
        plane = image.plane
        ttk.Label(
            side,
            text=f"T {plane.time}    Z {plane.z}    视野 {plane.field}    ·    {self.width} × {self.height} px",
        ).pack(anchor="w", pady=(1, 9))
        self.channels = []
        names = [f"{i}   {name}" for i, name in enumerate(image.names)]
        for label, index in (
            ("细胞轮廓", settings.cell_channel),
            ("待测信号", settings.signal_channel),
            ("溶酶体标记", settings.lyso_channel),
        ):
            row = ttk.Frame(side)
            row.pack(fill="x", pady=2)
            box = ttk.Combobox(row, values=names, state="readonly", width=19)
            if 0 <= index < len(names):
                box.current(index)
            box.bind("<<ComboboxSelected>>", self.schedule)
            self.channels.append(box)
            if no_gfp and len(self.channels) == 1:
                continue
            ttk.Label(row, text=label).pack(side="left")
            box.pack(side="right")

        self.thresholds = []
        for label, value in (("轮廓阈值", settings.cell_threshold), ("溶酶体阈值", settings.lyso_threshold)):
            scale = tk.Scale(side, label=label, from_=0, to=255, orient="horizontal", highlightthickness=0)
            scale.set(value)
            scale.configure(command=self.schedule)
            scale.pack(fill="x", pady=3)
            self.thresholds.append(scale)
        if no_gfp:
            ttk.Label(side, text=f"细胞质比例系数   {settings.fraction:g}").pack(anchor="w")
        self.view = ttk.Combobox(side, values=VIEWS, state="readonly")
        self.view.current(0)
        self.view.bind("<<ComboboxSelected>>", self.schedule)
        self.view.pack(fill="x", pady=(10, 4))
        legend = ttk.Frame(side)
        legend.pack(fill="x")
        ttk.Label(legend, text="● 细胞质", foreground="#087567").pack(side="left")
        ttk.Label(legend, text="   ● 溶酶体", foreground="#b43e6e").pack(side="left")
        self.summary = tk.StringVar()
        ttk.Label(side, textvariable=self.summary, wraplength=265, justify="left").pack(anchor="w", pady=10)
        ttk.Separator(side).pack(fill="x", pady=4)
        ttk.Label(side, text="左键沿轮廓选点，右键撤销一点\nEnter 确认选区，Esc 清空当前选点").pack(
            anchor="w", pady=5
        )
        row = ttk.Frame(side)
        row.pack(fill="x", pady=4)
        ttk.Button(row, text="确认选区", command=self.confirm).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="删除上个选区", command=self.remove).pack(side="right", fill="x", expand=True)
        actions = ttk.Frame(side)
        actions.pack(side="bottom", fill="x")
        ttk.Button(actions, text="保存 CSV 和 JSON", command=self.save).pack(
            side="left", fill="x", expand=True, ipady=5
        )
        ttk.Button(actions, text="另存为…", command=self.save_as).pack(side="right", ipady=5)
        root.bind("<Return>", self.confirm)
        root.bind("<Escape>", self.clear)
        self.refresh()

    def schedule(self, event=None):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(80, self.refresh)

    def settings(self):
        cell, signal, lyso = [box.current() for box in self.channels]
        if self.initial.mode == "no-gfp":
            cell = signal
        if min(cell, signal, lyso) < 0:
            raise ValueError("请先选择所有通道")
        return replace(
            self.initial,
            cell_channel=cell,
            signal_channel=signal,
            lyso_channel=lyso,
            cell_threshold=self.thresholds[0].get(),
            lyso_threshold=self.thresholds[1].get(),
        )

    def refresh(self):
        self.pending = None
        try:
            s = self.settings()
            self.result = analyze(self.image.channels, s)
        except ValueError as exc:
            self.result = self.preview = None
            self.summary.set(str(exc))
            self.draw()
            return
        view = self.view.current()
        index = [
            s.cell_channel,
            s.cell_channel,
            s.signal_channel,
            s.lyso_channel,
            s.cell_channel,
            s.lyso_channel,
        ][view]
        raw = scaled(self.image.channels[index], s.divisor)
        if view >= 4:
            threshold = s.cell_threshold if view == 4 else s.lyso_threshold
            self.preview = Image.fromarray((raw > threshold).astype(np.uint8) * 255)
        else:
            gray = cv2.equalizeHist(raw)
            if view == 0:
                rgb = cv2.cvtColor(gray // 2, cv2.COLOR_GRAY2RGB)
                rgb[self.result.cyt] += np.array([0, 116, 100], dtype=np.uint8)
                rgb[self.result.lyso] += np.array([127, 8, 64], dtype=np.uint8)
                self.preview = Image.fromarray(rgb)
            else:
                self.preview = Image.fromarray(gray)
        self.update_summary()
        self.draw()

    def update_summary(self):
        if self.result is None:
            return

        def label(m):
            return m.status if m.ratio is None else f"{m.ratio:.4f}"

        text = f"整图比值  {label(self.result.measure())}    背景  {self.result.background}"
        if self.rois:
            roi = polygon_mask((self.height, self.width), self.rois[-1])
            text += f"\n选区 {len(self.rois) - 1} 比值  {label(self.result.measure(roi))}"
        self.summary.set(text)

    def draw(self, event=None):
        self.canvas.delete("all")
        self.update_hint()
        if self.preview is None:
            return
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        scale = min(w / self.width, h / self.height)
        self.w, self.h = max(1, round(self.width * scale)), max(1, round(self.height * scale))
        self.x, self.y = (w - self.w) // 2, (h - self.h) // 2
        self.photo = ImageTk.PhotoImage(self.preview.resize((self.w, self.h), Image.Resampling.BILINEAR))
        self.canvas.create_image(self.x, self.y, anchor="nw", image=self.photo)
        self.draw_points()

    def update_hint(self):
        self.hint.set(
            f"已确认 {len(self.rois)} 个选区    ·    当前 {len(self.points)} 个顶点    ·    不选区可仅保存整图"
        )

    def draw_points(self):
        self.canvas.delete("roi")
        for i, polygon in enumerate([*self.rois, self.points]):
            coords = [
                (self.x + (x + 0.5) * self.w / self.width, self.y + (y + 0.5) * self.h / self.height)
                for x, y in polygon
            ]
            if i < len(self.rois):
                self.canvas.create_polygon(coords, outline="#ffd166", width=2, fill="", tags="roi")
                self.canvas.create_text(*coords[0], text=str(i), anchor="sw", fill="#ffd166", tags="roi")
            else:
                if len(coords) > 1:
                    self.canvas.create_line(coords, fill="#ffffff", width=2, tags="roi")
                for x, y in coords:
                    self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#ffd166", tags="roi")
        self.update_hint()

    def add(self, event):
        if self.preview is None:
            return
        x, y = event.x - self.x, event.y - self.y
        if 0 <= x < self.w and 0 <= y < self.h:
            self.points.append((x * self.width // self.w, y * self.height // self.h))
            self.draw_points()

    def undo(self, event=None):
        if self.points:
            self.points.pop()
            self.draw_points()

    def clear(self, event=None):
        self.points.clear()
        self.draw_points()

    def confirm(self, event=None):
        try:
            polygon_mask((self.height, self.width), self.points)
        except ValueError as exc:
            messagebox.showwarning("无法确认选区", str(exc), parent=self.root)
            return
        self.rois.append(self.points)
        self.points = []
        self.dirty = True
        self.draw_points()
        self.update_summary()

    def remove(self):
        if self.rois:
            self.rois.pop()
            self.dirty = True
            self.draw_points()
            self.update_summary()

    def save_as(self):
        name = filedialog.asksaveasfilename(
            parent=self.root,
            title="选择新的文件名",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialfile=result_path(self.image.path).name,
            confirmoverwrite=False,
        )
        if name:
            self.save(Path(name))

    def save(self, target=None):
        if self.points:
            messagebox.showwarning("选区尚未确认", "请按 Enter 确认选区或按 Esc 清空选点", parent=self.root)
            return
        path = target or self.output or result_path(self.image.path)
        try:
            export(self.image, self.settings(), self.rois, path)
        except (ValueError, OSError) as exc:
            messagebox.showerror("无法保存", str(exc), parent=self.root)
            return
        self.dirty = False
        messagebox.showinfo(
            "已保存", f"{path.resolve()}\n{path.with_suffix('.json').resolve()}", parent=self.root
        )
        self.root.quit()

    def close(self):
        if (self.dirty or self.points) and not messagebox.askyesno(
            "退出", "放弃未保存的选区并退出？", parent=self.root
        ):
            return
        self.root.quit()
