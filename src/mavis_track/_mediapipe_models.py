"""Cache the versioned MediaPipe Tasks assets needed for camera inference."""

import hashlib
import os
import tempfile
from pathlib import Path
from threading import Lock
from urllib.request import urlopen

from .calibration import default_calibration_dir

MODELS = {
    'hands': ('hand_landmarker', 'hand_landmarker', 7819105,
              'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'),
    'face': ('face_landmarker', 'face_landmarker', 3758596,
             '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'),
    'pose': ('pose_landmarker', 'pose_landmarker_full', 9398198,
             '5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1'),
    'holistic': ('holistic_landmarker', 'holistic_landmarker', 13683609,
                 'e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8'),
}
_DOWNLOAD_LOCK = Lock()


def _matches(path: Path, size: int, digest: str) -> bool:
    try:
        if path.stat().st_size != size:
            return False
        checksum = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1 << 20), b''):
                checksum.update(block)
        return checksum.hexdigest() == digest
    except FileNotFoundError:
        return False


def model_path(mode: str) -> Path:
    model, variant, size, digest = MODELS[mode]
    configured = os.environ.get('MAVIS_MEDIAPIPE_MODELS')
    directory = (Path(configured).expanduser() if configured else
                 default_calibration_dir('webcam').parents[1] / 'models' / 'mediapipe')
    target = directory / f'{variant}.task'
    with _DOWNLOAD_LOCK:
        if _matches(target, size, digest):
            return target
        if os.environ.get('MAVIS_MEDIAPIPE_OFFLINE') == '1':
            raise RuntimeError(f'Missing or invalid model: {target}. Run "mavis-track models {mode}" online.')
        url = f'https://storage.googleapis.com/mediapipe-models/{model}/{variant}/float16/1/{target.name}'
        temporary = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with (urlopen(url, timeout=25) as response,
                  tempfile.NamedTemporaryFile(dir=directory, suffix='.part', delete=False) as handle):
                temporary = Path(handle.name)
                remaining = size + 1
                while remaining and (block := response.read(min(remaining, 1 << 20))):
                    handle.write(block)
                    remaining -= len(block)
            if not _matches(temporary, size, digest):
                raise ValueError('downloaded model failed its size or SHA-256 check')
            temporary.replace(target)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f'Could not prepare {target}: {exc}. Run "mavis-track models {mode}" online.') from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return target
