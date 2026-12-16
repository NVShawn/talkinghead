"""Model-free streaming contract: real paste-back, bounded render batches, no encoder."""
from contextlib import closing

import numpy as np
import pytest

from ampixa_talkinghead.avatar import Avatar
from ampixa_talkinghead._compositor import PutBack


class Renderer:
    batch, backend, active = 2, 'test', True

    def __init__(self):
        self.calls = 0

    def __call__(self, features, kp_s, kp_d):
        self.calls += 1
        return [np.full((3, 512, 512), frame / 10, np.float32) for frame in kp_d.ravel()]


def make_avatar():
    avatar = Avatar.__new__(Avatar)
    avatar._render = Renderer()
    avatar._prepare_speech = lambda *args: (5, lambda i, k: (np.array([k]), np.array([i + 1])))
    avatar.info = dict(is_image_flag=True, x_s_info_lst=[None], f_s_lst=[None],
                       img_rgb_lst=[np.zeros((32, 32, 3), np.uint8)],
                       M_c2o_lst=[np.array([[1/16, 0, 0], [0, 1/16, 0]], np.float32)])
    return avatar


def test_pull_order_backpressure_and_owned_frames():
    avatar = make_avatar()
    frames = avatar.speak_frames('synthetic')
    assert avatar._render.calls == 0
    first = next(frames)
    assert avatar._render.calls == 1
    second = next(frames)
    assert avatar._render.calls == 1
    result = [first, second, *frames]
    assert avatar._render.calls == 3 and len(result) == 5
    assert [int(f[16, 16, 0]) for f in result] == [25, 50, 76, 101, 127]
    first[:] = 0
    assert second.max() > 0


def test_close_releases_compositor_and_does_not_render_tail(monkeypatch):
    avatar = make_avatar()
    import ampixa_talkinghead.avatar as module
    paste = PutBack()
    monkeypatch.setattr(module, 'PutBack', lambda: paste)
    with closing(avatar.speak_frames('synthetic')) as frames:
        next(frames)
    assert avatar._render.calls == 1
    with pytest.raises(RuntimeError, match='shutdown'):
        paste.pool.submit(lambda: None)
    monkeypatch.setattr(module, 'PutBack', PutBack)
    assert len(list(avatar.speak_frames('next clip'))) == 5
