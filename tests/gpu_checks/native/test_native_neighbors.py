"""PyDyn neighbor selection and ownership across Python and native CUDA."""
from importlib.util import find_spec

import pytest
import torch

pytestmark = pytest.mark.skipif(
    find_spec("pydyn.dynamics._native_device") is None,
    reason="Resident neighbor checks require the optional Torch device extension",
)


@pytest.mark.parametrize("n,length", [(100, 5.), (160, 7.), (300, 11.), (19, 2.1)])
def test_resident_row_search_matches_original_packet(n, length):
    from pydyn.dynamics import _native_device
    from pydyn.dynamics._native_neighbor_kernels import kernel_packet

    kernels, owners = kernel_packet()
    legacy = {key: val for key, val in kernels.items()
              if not key.startswith("search_rows") and key != "wind_stats"}
    with torch.cuda.stream(torch.cuda.Stream()):
        h = torch.eye(3, device="cuda", dtype=torch.float64) * length
        h[0, 1] = .24
        r = torch.arange(n * 3, device="cuda", dtype=torch.float64).reshape(n, 3)
        r = (r * 0.013).sin() * .3
        r[::3] += (2**32+3)*h[0]
        services = [_native_device.NativeNeighbors(r, h, 3., 0., .8, n, packet)
                    for packet in (legacy, kernels)]
        for scale in (1., .99, 1.01):
            h.mul_(scale)
            for service in services:
                service.prepare()
            assert services[0].max_neighbors == services[1].max_neighbors
            for a, b in zip(services[0].candidates(), services[1].candidates()):
                assert torch.equal(a, b)
        torch.cuda.current_stream().synchronize()


def test_large_packed_stencil_matches_general_search_with_windings():
    from pydyn.dynamics import _native_device
    from pydyn.dynamics._native_neighbor_kernels import kernel_packet

    kernels, owners = kernel_packet()
    assert "search_rows_u32" in kernels
    general = {k: v for k, v in kernels.items() if not k.startswith("search_rows")}
    with torch.cuda.stream(torch.cuda.Stream()):
        dims = (50, 50, 40)
        axes = [torch.arange(d, device="cuda", dtype=torch.float64) for d in dims]
        r = torch.cartesian_prod(*axes).contiguous() * 2.
        h = torch.diag(torch.tensor(dims, dtype=r.dtype, device=r.device) * 2.)
        r[::101] += (2**33 + 1) * h[1]
        r[1::103] -= (2**32 + 1) * h[0]
        services = [_native_device.NativeNeighbors(r, h, 2.8, .1, 1., 1, packet)
                    for packet in (general, kernels)]
        for service in services:
            service.prepare()
        assert services[0].max_neighbors == services[1].max_neighbors == 18
        for a, b in zip(services[0].candidates(), services[1].candidates()):
            assert torch.equal(a, b)
        torch.cuda.current_stream().synchronize()


def test_resident_winding_magnitude_guard():
    from pydyn.dynamics import _native_device
    from pydyn.dynamics._native_neighbor_kernels import kernel_packet

    kernels, owners = kernel_packet()
    r = torch.zeros((128, 3), device="cuda", dtype=torch.float64)
    h = torch.eye(3, device="cuda", dtype=torch.float64) * 16.
    service = _native_device.NativeNeighbors(r, h, 3., 0., 1., 128, kernels)
    r[-1, 2] = 16. * 2**40
    with pytest.raises(ValueError, match="Fractional coordinates"):
        service.prepare()
    r[-1, 2] = -16. * (2**40 - 1)
    service.prepare()
    assert service.max_neighbors == 127
