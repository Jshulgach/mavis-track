import pytest

from handtrack.applications import _backend_selection, gui


@pytest.mark.parametrize(("configured_backend", "expected_backend"),
                         [(None, "webcam"), ("optitrack", "optitrack")])
def test_gui_defaults_to_webcam_and_honors_environment(monkeypatch, configured_backend, expected_backend):
    called = {}

    def fake_run(module_name, passthrough_args):
        called["module"] = module_name
        called["args"] = passthrough_args
        return 0

    if configured_backend is None:
        monkeypatch.delenv("HANDTRACK_BACKEND", raising=False)
    else:
        monkeypatch.setenv("HANDTRACK_BACKEND", configured_backend)
    monkeypatch.setattr(gui, "_run_module_entrypoint", fake_run)
    monkeypatch.setattr(_backend_selection, "optitrack_sdk_available", lambda: True)

    assert gui.main([]) == 0
    assert called == {
        "module": f"handtrack.applications.{expected_backend}_gui",
        "args": [],
    }


def test_optitrack_dispatch_does_not_forward_gui_token(monkeypatch):
    called = {}

    def fake_run(module_name, passthrough_args):
        called["module"] = module_name
        called["args"] = passthrough_args
        return 0

    monkeypatch.setattr(gui, "_run_module_entrypoint", fake_run)

    assert gui.main(["--backend", "optitrack"]) == 0
    assert called == {
        "module": "handtrack.applications.optitrack_gui",
        "args": [],
    }

def test_studio_is_explicit_and_forwards_source_and_mode(monkeypatch):
    called = []
    monkeypatch.setattr(gui, "_run_module_entrypoint", lambda module, args: called.append((module, args)) or 0)
    assert gui.main(["--studio", "--source", "clip.mp4", "--mode", "pose"]) == 0
    assert called == [("handtrack.applications.mediapipe_gui", ["--source", "clip.mp4", "--mode", "pose"])]


def test_advanced_compatibility_flag_is_not_forwarded(monkeypatch):
    called = []
    monkeypatch.setattr(gui, "_run_module_entrypoint", lambda module, args: called.append((module, args)) or 0)
    monkeypatch.setattr(gui, "resolve_backend", lambda backend: "webcam")
    assert gui.main(["--advanced-hands"]) == 0
    assert called == [("handtrack.applications.webcam_gui", [])]
