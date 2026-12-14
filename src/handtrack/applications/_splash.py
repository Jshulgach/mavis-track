"""Logo-only, local-asset startup artwork for the desktop entry points."""
from contextlib import contextmanager
from importlib.resources import files

from PyQt5.QtCore import QEventLoop, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QSplashScreen


@contextmanager
def startup_splash(app):
    """Show the packaged logo during initialization and close even on errors."""
    artwork = QPixmap()
    data = files("mavis_track").joinpath("assets/mavis-logo.png").read_bytes()
    if not artwork.loadFromData(data, "PNG"):
        raise RuntimeError("The packaged MaViS logo could not be loaded")
    screen = app.primaryScreen()
    width = min(640, int(screen.availableGeometry().width() * .7)) if screen else 640
    ratio = screen.devicePixelRatio() if screen else 1.
    artwork = artwork.scaledToWidth(max(1, round(width * ratio)), Qt.SmoothTransformation)
    artwork.setDevicePixelRatio(ratio)
    splash = QSplashScreen(artwork, Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
    splash.setAttribute(Qt.WA_TranslucentBackground)
    splash.setWindowTitle("MaViS")
    splash.setAccessibleName("MaViS")
    if screen:
        splash.move(screen.availableGeometry().center() - splash.rect().center())
    try:
        splash.show()
        app.processEvents(QEventLoop.ExcludeUserInputEvents)
        yield splash
    finally:
        splash.close()
