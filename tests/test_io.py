import csv
import json
import runpy
import struct
from pathlib import Path

import numpy as np
import pytest
from nd2reader.artificial import ArtificialND2

from kinetics import io
from kinetics.analysis import Settings
from kinetics.cli import main


class ThreeChannelND2(ArtificialND2):
    """Supply real interleaved pixels in the test writer's placeholder image chunk."""

    def _pack_dict_with_metadata(self, data):
        # Each nested item's byte length is relative to the start of that item.
        pack = super()._pack_dict_with_metadata
        return b"".join(pack({key: value}) for key, value in data.items())

    @staticmethod
    def _get_slx_img_attrib():
        attrs = ArtificialND2._get_slx_img_attrib()
        attrs.update(uiComp=3, uiWidthBytes=128 * 6, uiSequenceCount=1, uiVirtualComponents=3)
        return attrs

    @staticmethod
    def _get_slx_picture_metadata():
        channels = {f"a{i}": {"sDescription": name} for i, name in enumerate(["A", "B", "C"])}
        return {"sPicturePlanes": {"uiCount": 3, "uiComp": 3, "sPlaneNew": channels}}

    def _get_file_data(self, labels):
        blocks, metadata = super()._get_file_data(labels)
        pixels = np.zeros((128, 128, 3), dtype="<u2")
        pixels[:, :, 0] = 32
        pixels[:, :, 1] = 800
        pixels[64:, :, 1:] = 1600
        data = struct.pack("<d", 0) + pixels.tobytes()
        blocks[labels.index("image_frame_0")] = struct.pack("<IIQ", self.header, 0, len(data)) + data
        return blocks, metadata


@pytest.mark.filterwarnings("ignore:Z-levels details missing")
def test_binary_nd2_end_to_end(tmp_path):
    path = tmp_path / "图像.01.ND2"
    with ThreeChannelND2(str(path)):
        pass
    image = io.read_nd2(path, io.Plane())
    assert image.names == ["A", "B", "C"]
    assert image.channels.shape == (3, 128, 128)
    assert image.channels[:, 0, 0].tolist() == [32, 800, 0]
    assert image.channels[:, -1, -1].tolist() == [32, 1600, 1600]
    for mode in ["gfp", "no-gfp"]:
        out = io.result_path(path)
        assert main(argv=[str(path), "--mode", mode, "--headless"]) == 0
        with out.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows[0]["细胞序号"] == "all"
        assert rows[0]["比值"] == "0.5"
        assert rows[0]["溶酶体像素数"] == "8192"
        assert rows[0]["状态"] == "正常"
    assert out.name == "图像.01_results_2.csv"


def test_axes_are_selected_explicitly(tmp_path, monkeypatch):
    calls = []

    class Reader:
        def __init__(self, stream):
            self.stream = stream
            self.sizes = {"c": 3, "t": 5, "z": 4, "v": 2, "y": 2, "x": 4}
            self.metadata = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def get_frame_2D(self, **coords):
            calls.append(coords)
            return np.ones((2, 4))

    monkeypatch.setattr(io, "ND2Reader", Reader)
    path = tmp_path / "axes.nd2"
    path.touch()
    io.read_nd2(path, io.Plane(time=4, z=2, field=1))
    assert calls == [{"c": i, "t": 4, "z": 2, "v": 1} for i in range(3)]
    for invalid in [io.Plane(time=5), io.Plane(z=-1), io.Plane(field=2)]:
        with pytest.raises(ValueError, match="超出范围"):
            io.read_nd2(path, invalid)


def test_replay_is_identical_and_reports_empty_roi(tmp_path):
    image = io.demo_image(io.Plane())
    rois = [[(0, 0), (270, 0), (270, 330), (0, 330)], [(0, 0), (1, 0), (1, 1)]]
    out = tmp_path / "run.csv"
    io.export(image, Settings(), rois, out)
    second = tmp_path / "second.csv"
    meta = out.with_suffix(".json")
    assert main(argv=["--demo", "--replay", str(meta), "-o", str(second)]) == 0
    assert out.read_bytes() == second.read_bytes()
    with out.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["细胞序号"] for r in rows] == ["all", "0", "1"]
    assert rows[1]["比值"]
    assert rows[2]["比值"] == "" and rows[2]["状态"] == "无有效溶酶体像素"
    record = json.loads(meta.read_text(encoding="utf-8"))
    record["pixels_sha256"] = "mismatch"
    meta.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        io.replay(meta, io.demo_image)


@pytest.mark.parametrize("suffix", [".csv", ".json"])
def test_export_never_overwrites(tmp_path, suffix):
    out = tmp_path / "test.csv"
    existing = out.with_suffix(suffix)
    existing.write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        io.export(io.demo_image(io.Plane()), Settings(), [], out)
    assert existing.read_text(encoding="utf-8") == "keep me"
    assert list(tmp_path.iterdir()) == [existing]


def test_entry_points_import_without_launching():
    for name in ("nd2.py", "nd2-no GFP.py"):
        runpy.run_path(str(Path(__file__).resolve().parents[1] / name))


def test_replay_does_not_silently_replace_missing_settings(tmp_path):
    out = tmp_path / "partial.csv"
    io.export(io.demo_image(io.Plane()), Settings(), [], out)
    meta = out.with_suffix(".json")
    record = json.loads(meta.read_text(encoding="utf-8"))
    del record["settings"]["lyso_threshold"]
    meta.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="参数不完整"):
        io.replay(meta, io.demo_image)


@pytest.mark.parametrize("mode, thresholds", [("gfp", (9, 14)), ("no-gfp", (19, 61))])
def test_demo_defaults(tmp_path, mode, thresholds):
    out = tmp_path / "demo.csv"
    assert main(mode, ["--demo", "--headless", "-o", str(out)]) == 0
    record = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    settings = record["settings"]
    assert settings["mode"] == mode
    assert (settings["cell_threshold"], settings["lyso_threshold"]) == thresholds
    with out.open(encoding="utf-8-sig", newline="") as f:
        row = next(csv.DictReader(f))
    assert round(float(row["比值"]), 4) == (0.4915 if mode == "gfp" else 0.5202)


@pytest.mark.parametrize("extra", [["--cell-threshold", "-1"], ["--lyso-channel", "9"], ["--time", "1"]])
def test_invalid_arguments_do_not_write(tmp_path, extra):
    dest = tmp_path / "bad.csv"
    assert main(argv=["--demo", "--headless", "-o", str(dest), *extra]) == 1
    assert not dest.exists()


def test_corrupt_file_fails_without_output(tmp_path):
    path = tmp_path / "broken.nd2"
    path.write_bytes(b"not an image")
    assert main(argv=[str(path), "--headless"]) == 1
    assert not io.result_path(path).exists()
