"""Packaged startup artwork stays local and never strands a splash window."""
from importlib.resources import files

import pytest

pytest.importorskip("PyQt5")
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel

from handtrack.applications._splash import startup_splash


def test_packaged_splash_is_logo_only_responsive_and_transparent(app):
    artwork = files("mavis_track").joinpath("assets/mavis-logo.png").read_bytes()
    assert artwork.startswith(b"\x89PNG\r\n\x1a\n")
    with startup_splash(app) as splash:
        assert splash.isVisible() and splash.message() == ""
        assert splash.accessibleName() == "MaViS"
        assert not splash.findChildren(QLabel)
        assert splash.testAttribute(Qt.WA_TranslucentBackground)
        assert splash.pixmap().hasAlphaChannel()
        screen = app.primaryScreen()
        assert splash.width() <= min(640, int(screen.availableGeometry().width() * .7))
        assert screen.availableGeometry().contains(splash.geometry())
    assert not splash.isVisible()


def test_initialization_error_closes_the_splash(app):
    with pytest.raises(RuntimeError, match="initialization failed"), startup_splash(app) as splash:
        assert splash.isVisible()
        raise RuntimeError("initialization failed")
    assert not splash.isVisible()
