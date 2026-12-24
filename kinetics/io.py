"""Read a single plane and save measurements with their original coordinates."""

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from nd2reader import ND2Reader

from .analysis import Settings, analyze, polygon_mask


@dataclass(frozen=True)
class Plane:
    time: int = 0
    z: int = 0
    field: int = 0

    def check(self, sizes):
        for label, axis, n in (("时间点", "t", self.time), ("Z 层", "z", self.z), ("视野", "v", self.field)):
            size = sizes.get(axis, 1)
            if type(n) is not int or not 0 <= n < size:
                raise ValueError(f"{label} {n} 超出范围，可用编号为 0 至 {size - 1}")


@dataclass
class Image:
    path: Path
    plane: Plane
    names: list[str]
    channels: np.ndarray

    @property
    def fingerprint(self):
        return hashlib.sha256(np.ascontiguousarray(self.channels)).hexdigest()


def read_nd2(path: Path, plane: Plane) -> Image:
    if path.suffix.lower() != ".nd2":
        raise ValueError("请选择 .nd2 文件")
    try:
        with path.open("rb") as stream, ND2Reader(stream) as reader:
            sizes = reader.sizes
            plane.check(sizes)
            frames = []
            for c in range(sizes.get("c", 1)):
                frame = np.asarray(reader.get_frame_2D(c=c, t=plane.time, z=plane.z, v=plane.field))
                if frame.shape != (sizes["y"], sizes["x"]):
                    raise ValueError(f"通道 {c} 缺帧或图像尺寸与元数据不符")
                frames.append(frame)
            names = reader.metadata.get("channels") or []
            labels = [str(names[i]) if i < len(names) else f"Channel {i}" for i in range(len(frames))]
            return Image(path, plane, labels, np.stack(frames))
    except Exception as exc:
        # The reader can raise format-specific errors as well as struct/IO errors.
        raise ValueError(f"无法读取 {path.name}，{exc}") from exc


def demo_image(plane: Plane) -> Image:
    """Deterministic synthetic intensities for testing both analysis modes."""
    plane.check({})
    y, x = np.ogrid[:360, :560]
    rng = np.random.default_rng(42)
    signal = rng.integers(30, 110, (360, 560), dtype=np.uint16)
    marker = np.zeros_like(signal)
    for cx, cy, intensity in [(150, 155, 640), (402, 205, 920)]:
        inside = ((x - cx) / 111) ** 2 + ((y - cy) / 128) ** 2 <= 1
        signal[inside] += intensity
        signal[(x - cx) ** 2 + (y - cy) ** 2 < 38**2] = 370
        for dx, dy in rng.integers(-68, 69, (16, 2)):
            spot = (x - cx - dx) ** 2 + (y - cy - dy) ** 2 <= 9**2
            marker[spot] = 1800
            signal[spot] = 1600
    return Image(
        Path("demo.nd2"), plane, ["空白", "信号", "溶酶体"], np.stack([np.zeros_like(signal), signal, marker])
    )


def result_path(source: Path) -> Path:
    """Keep all suffixes except the final .nd2 and skip existing runs."""
    stem = source.stem + "_results"
    path = source.with_name(stem + ".csv")
    number = 1
    while path.exists() or path.with_suffix(".json").exists():
        number += 1
        path = source.with_name(f"{stem}_{number}.csv")
    return path


def export(image, settings, polygons, path):
    if path.suffix.lower() != ".csv":
        raise ValueError("结果文件名必须以 .csv 结尾")
    result = analyze(image.channels, settings)
    rows = [
        ["细胞序号", "比值", "细胞质像素数", "溶酶体像素数", "细胞质均值", "溶酶体均值", "背景值", "状态"]
    ]
    measurements = [result.measure()]
    for points in polygons:
        measurements.append(result.measure(polygon_mask(result.signal.shape, points)))
    for i, measurement in enumerate(measurements):
        ratio = measurement.ratio
        if i and ratio is not None:
            ratio = round(ratio, 4)
        rows.append(
            [
                i - 1 if i else "all",
                ratio,
                measurement.cyt_count,
                measurement.lyso_count,
                measurement.cyt_mean,
                measurement.lyso_mean,
                result.background,
                measurement.status,
            ]
        )
    record = {
        "version": 1,
        "source": image.path.name,
        "plane": asdict(image.plane),
        "shape": list(image.channels.shape),
        "channels": image.names,
        "pixels_sha256": image.fingerprint,
        "settings": asdict(settings),
        "rois": polygons,
    }
    sidecar = path.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with path.open("x", encoding="utf-8-sig", newline="") as table:
            created.append(path)
            with sidecar.open("x", encoding="utf-8") as meta:
                created.append(sidecar)
                csv.writer(table).writerows(rows)
                json.dump(record, meta, ensure_ascii=False, indent=2, allow_nan=False)
    except (OSError, ValueError, TypeError, csv.Error):
        for file in created:
            file.unlink(missing_ok=True)
        raise
    return measurements


def replay(path, load_image):
    try:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if record["version"] != 1:
            raise ValueError("不支持的记录版本")
        if (
            record["plane"].keys() != vars(Plane()).keys()
            or record["settings"].keys() != vars(Settings()).keys()
        ):
            raise ValueError("记录中的图层或分析参数不完整")
        plane = Plane(**record["plane"])
        settings = Settings(**record["settings"])
        polygons = record["rois"]
        if not isinstance(polygons, list):
            raise TypeError("选区列表格式错误")
        image = load_image(plane)
        if list(image.channels.shape) != record["shape"] or image.fingerprint != record["pixels_sha256"]:
            raise ValueError("当前图像与记录中的像素或尺寸不一致，请检查输入文件")
        for points in polygons:
            polygon_mask(image.channels.shape[1:], points)
        return image, settings, polygons
    except (ValueError, KeyError, TypeError, OverflowError, AttributeError) as exc:
        raise ValueError(f"无法复算 {path.name}，{exc}") from exc
