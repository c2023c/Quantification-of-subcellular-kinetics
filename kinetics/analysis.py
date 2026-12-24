"""Numerical definitions shared by the desktop and command-line workflows."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

Polygon = list[tuple[int, int]]


@dataclass(frozen=True)
class Settings:
    mode: str = "gfp"
    cell_channel: int = 1
    signal_channel: int = 1
    lyso_channel: int = 2
    cell_threshold: int = 9
    lyso_threshold: int = 14
    fraction: float = 0.3
    divisor: int = 16

    def __post_init__(self):
        if self.mode not in ("gfp", "no-gfp"):
            raise ValueError("模式必须是 gfp 或 no-gfp")
        if self.mode == "no-gfp" and self.cell_channel != self.signal_channel:
            raise ValueError("无 GFP 模式使用信号通道确定背景，请勿指定不同的细胞通道")
        for value in (self.cell_threshold, self.lyso_threshold):
            if type(value) is not int or not 0 <= value <= 255:
                raise ValueError("阈值必须是 0 至 255 的整数")
        if type(self.divisor) is not int or not 1 <= self.divisor <= 65535:
            raise ValueError("强度除数必须是 1 至 65535 的整数")
        if type(self.fraction) not in (int, float) or not math.isfinite(self.fraction) or self.fraction < 0:
            raise ValueError("细胞质比例系数必须是非负有限数")

    def check_channels(self, count):
        for i in (self.cell_channel, self.signal_channel, self.lyso_channel):
            if type(i) is not int or not 0 <= i < count:
                raise ValueError(f"通道 {i} 不可用。可用通道为 0 至 {count - 1}，请指定通道编号")


def scaled(image, divisor):
    """Match the original 12-bit conversion without wrapping brighter pixels."""
    return np.clip(image // divisor, 0, 255).astype(np.uint8)


def polygon_mask(shape, points: Polygon):
    """Convert original image coordinates to an inclusive OpenCV polygon."""
    height, width = shape
    if len(points) < 3:
        raise ValueError("请至少选择 3 个顶点")
    for x, y in points:
        if type(x) is not int or type(y) is not int or not (0 <= x < width and 0 <= y < height):
            raise ValueError("选区顶点必须是图像范围内的整数坐标")
    vertices = np.asarray(points, dtype=np.int32)
    if not cv2.contourArea(vertices):
        raise ValueError("选区面积为零，请按轮廓顺序重新选点")
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [vertices], 1)
    return mask.astype(bool)


@dataclass(frozen=True)
class Measurement:
    cyt_count: int
    lyso_count: int
    cyt_mean: float | None
    lyso_mean: float | None

    @property
    def status(self):
        if not self.lyso_count:
            return "无有效溶酶体像素"
        if not self.lyso_mean:
            return "溶酶体平均强度为零"
        if not self.cyt_count:
            return "无有效细胞质像素"
        return "正常"

    @property
    def ratio(self):
        if self.cyt_mean is None or not self.lyso_mean:
            return None
        return self.cyt_mean / self.lyso_mean


@dataclass
class Analysis:
    signal: np.ndarray
    cyt: np.ndarray
    lyso: np.ndarray
    background: int

    def measure(self, roi=None):
        cyt, lyso = self.cyt, self.lyso
        if roi is not None:
            if roi.shape != self.signal.shape or roi.dtype != bool:
                raise ValueError("选区必须是与图像同尺寸的布尔掩膜")
            # The original ROI calculation counts only positive corrected signals.
            # The whole-image lysosomal mean intentionally includes zeros.
            cyt = cyt & roi
            lyso = lyso & roi & (self.signal > 0)
        nc, nl = np.count_nonzero(cyt), np.count_nonzero(lyso)
        return Measurement(
            nc,
            nl,
            float(self.signal[cyt].mean()) if nc else None,
            float(self.signal[lyso].mean()) if nl else None,
        )


def analyze(channels, settings: Settings) -> Analysis:
    """Analyze one (channel, y, x) plane. Never change the input pixels."""
    if channels.ndim != 3 or not channels.size or channels.dtype.kind not in "uif":
        raise ValueError("需要非空的三维图像数组 (通道, 高, 宽)")
    settings.check_channels(len(channels))
    cell, raw, marker = (
        channels[i] for i in (settings.cell_channel, settings.signal_channel, settings.lyso_channel)
    )
    if not all(np.isfinite(a).all() for a in (cell, raw, marker)):
        raise ValueError("所选通道存在缺失或无效像素，请检查时间点和图层")
    outline = scaled(cell, settings.divisor) > settings.cell_threshold
    lyso = scaled(marker, settings.divisor) > settings.lyso_threshold

    # Preserve the original denominator (all pixels, including masked zeros).
    background = int(raw.sum(where=~outline, dtype=np.float64) / raw.size)
    signal = raw.astype(np.float64)
    signal -= background
    np.maximum(signal, 0, out=signal)
    cyt = (signal > 0) & ~lyso
    if settings.mode == "gfp":
        cyt &= outline
    elif lyso.any():
        cyt &= signal >= settings.fraction * signal[lyso].mean()
    else:
        cyt[:] = False
    return Analysis(signal, cyt, lyso, background)
