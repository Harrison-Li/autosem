import pytest
import torch

from autosem.models.network import build_network


@pytest.mark.parametrize("shape", [(2, 2, 32, 48), (1, 2, 64, 64)])
def test_forward(shape):
    net = build_network().eval()
    assert sum(p.numel() for p in net.parameters()) == 6_600_845
    x = torch.randn(shape)
    with torch.inference_mode():
        field, style, features = net(x)
        reordered, _, _ = net(x.flip(0))
    assert field.shape == (shape[0], 3, *shape[2:])
    assert style.shape == (shape[0], 256)
    assert [t.shape[1] for t in features] == [32, 64, 128, 256]
    assert all(t.isfinite().all() for t in (field, style, *features))
    torch.testing.assert_close(reordered, field.flip(0))
