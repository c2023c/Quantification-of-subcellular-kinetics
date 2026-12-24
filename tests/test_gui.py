"""Exercise the real editor without displaying a window or prompting the user."""

from types import SimpleNamespace

import pytest

from kinetics.analysis import Settings
from kinetics.io import Plane, demo_image, replay


@pytest.fixture(scope="module")
def desktop():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        if "display" not in str(exc).lower():
            raise
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.mark.parametrize("mode", ["gfp", "no-gfp"])
def test_editor(mode, tmp_path, monkeypatch, desktop):
    from kinetics import gui

    root = gui.tk.Toplevel(desktop)
    root.withdraw()
    try:
        path = tmp_path / "sample.csv"
        editor = gui.Editor(root, demo_image(Plane()), Settings(mode=mode), path)
        root.update_idletasks()
        # A hidden window is 1x1. Simulate a letterboxed preview at half resolution.
        monkeypatch.setattr(editor.canvas, "winfo_width", lambda: 300)
        monkeypatch.setattr(editor.canvas, "winfo_height", lambda: 180)
        for view in range(len(gui.VIEWS)):
            editor.view.current(view)
            editor.refresh()
            assert editor.preview.size == (560, 360)
        warnings = []
        monkeypatch.setattr(gui.messagebox, "showwarning", lambda *a, **kw: warnings.append(a))
        monkeypatch.setattr(gui.messagebox, "showinfo", lambda *a, **kw: None)

        def click(x, y):
            editor.add(SimpleNamespace(x=x, y=y))

        click(0, 20)
        assert not editor.points
        click(20, 5)
        click(40, 20)
        editor.undo()
        assert editor.points == [(20, 10)]
        editor.confirm()
        editor.save()
        assert len(warnings) == 2 and not path.exists()
        editor.clear()
        assert not editor.points
        for point in [(20, 5), (145, 5), (145, 165), (20, 165)]:
            click(*point)
        editor.confirm()
        assert not editor.points
        assert len(editor.rois) == 1
        editor.confirm()
        assert len(editor.rois) == 1
        editor.thresholds[1].set(17)
        if mode == "gfp":
            editor.save()
        else:
            monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **kw: str(path))
            editor.save_as()
        _, settings, polygons = replay(path.with_suffix(".json"), demo_image)
        assert settings.lyso_threshold == 17
        assert polygons == [[[20, 10], [270, 10], [270, 330], [20, 330]]]
        editor.remove()
        assert not editor.rois
    finally:
        root.destroy()
