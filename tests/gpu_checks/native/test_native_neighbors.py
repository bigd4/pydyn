"""PyDyn neighbor selection and ownership across Python and native CUDA."""
import pytest
import torch


@pytest.mark.parametrize("n,length", [(100, 5.), (160, 7.), (300, 11.), (19, 2.1)])
def test_resident_row_search_matches_original_packet(n, length):
    from pydyn.dynamics import _native_device
    from pydyn.dynamics._native_neighbor_kernels import kernel_packet

    kernels, owners = kernel_packet()
    legacy = {key: val for key, val in kernels.items() if key not in ("search_rows", "wind_stats")}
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
