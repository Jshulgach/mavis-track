import hashlib
import io

import pytest

from handtrack.applications import _cli
from mavis_track import _mediapipe_models as models


def test_model_download_checks_integrity_and_reuses_cache(tmp_path, monkeypatch):
    content = b'valid model'
    monkeypatch.setenv('MAVIS_MEDIAPIPE_MODELS', str(tmp_path))
    monkeypatch.delenv('MAVIS_MEDIAPIPE_OFFLINE', raising=False)
    monkeypatch.setitem(models.MODELS, 'hands',
                       ('hand', 'hand', len(content), hashlib.sha256(content).hexdigest()))
    monkeypatch.setattr(models, 'urlopen', lambda *args, **kwargs: io.BytesIO(b'wrong model'))

    with pytest.raises(RuntimeError, match='SHA-256'):
        models.model_path('hands')
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(models, 'urlopen', lambda *args, **kwargs: io.BytesIO(content))
    target = models.model_path('hands')
    assert target.read_bytes() == content

    monkeypatch.setenv('MAVIS_MEDIAPIPE_OFFLINE', '1')
    assert models.model_path('hands') == target
    target.write_bytes(b'wrong model')
    with pytest.raises(RuntimeError, match='Missing or invalid model'):
        models.model_path('hands')


@pytest.mark.parametrize('args', [[], ['hands', 'pose']])
def test_prefetch_command_can_request_all_or_selected_modes(monkeypatch, args):
    requested = []

    def model_path(mode):
        requested.append(mode)
        return f'{mode}.task'

    monkeypatch.setattr(models, 'model_path', model_path)
    assert _cli.main(['models', *args]) == 0
    assert requested == (args or list(models.MODELS))
