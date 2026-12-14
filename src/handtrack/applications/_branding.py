"""Shared desktop identity; importing titles does not require Qt."""
from importlib.resources import files

from mavis_track import __version__

APPLICATION_NAME = "MaViS"


def window_title(view):
    return f"{APPLICATION_NAME} · {view} · v{__version__}"


def logo_pixmap():
    from PyQt5.QtGui import QPixmap

    artwork = QPixmap()
    if not artwork.loadFromData(files("mavis_track").joinpath("assets/mavis-logo.png").read_bytes(), "PNG"):
        raise RuntimeError("The packaged MaViS logo could not be loaded")
    return artwork


def brand_application(app, artwork=None):
    from PyQt5.QtGui import QIcon

    app.setApplicationName(APPLICATION_NAME)
    app.setApplicationDisplayName(APPLICATION_NAME)
    app.setApplicationVersion(__version__)
    if not app.property("mavisBrandingApplied"):
        app.setWindowIcon(QIcon(artwork if artwork is not None else logo_pixmap()))
        app.setProperty("mavisBrandingApplied", True)


def brand_window(window, view):
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance()
    brand_application(app)
    window.setWindowIcon(app.windowIcon())
    window.setWindowTitle(window_title(view))
