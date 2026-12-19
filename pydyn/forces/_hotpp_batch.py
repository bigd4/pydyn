"""Multi-graph packing and result assembly for ordinary HotPP bead forces."""

from contextlib import contextmanager
from typing import Any, NamedTuple

import cupy as cp
import torch

from .._state_fields import model_atoms
from ..neighbors._rebuild_policy import check_independent_geometries
from .hotpp_force import _hotpp_neighbors
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL


def check_hotpp_species_indexing(model):
    """Reject known stock embeddings with a compact, LAMMPS-indexed table."""
    elements = getattr(model, "all_elements", None)
    if not isinstance(elements, torch.Tensor) or not elements.numel():
        return
    max_z = int(elements.max().item())
    for module in model.modules():
        if getattr(module, "original_name", None) not in ("AtomicEmbedding", "AtomicOneHot", "AtomicNumber"):
            continue
        qualified = module._c._type().qualified_name()
        weight = getattr(getattr(module, "z_weights", None), "weight", None)
        if qualified.startswith("__torch__.hotpp.layer.embedding.") and weight is not None and len(weight) <= max_z:
            raise ValueError("HotPP bead batching needs an atomic-number-indexed ASE export; "
                             "the serialized HotPP embedding uses compact species indices")


class _Graph(NamedTuple):
    state: Any
    centers: cp.ndarray
    neighbors: cp.ndarray
    offsets: cp.ndarray


def _graph(state, provider, n, device):
    atoms, count = model_atoms(state)
    if (count != n or atoms.r.shape != (n, 3) or atoms.atomic_number.shape != (n,)
            or state.box is None or state.box.shape != (3, 3)):
        raise ValueError("HotPP bead states require matching atom counts, positions and 3x3 cells")
    arrays = (atoms.r, atoms.atomic_number, state.box)
    if not all(isinstance(a, cp.ndarray) and a.device.id == device for a in arrays):
        raise ValueError("HotPP bead inputs must be CuPy arrays on the current CUDA device")
    if atoms.atomic_number.dtype.kind not in "iu":
        raise ValueError("HotPP bead atomic numbers must be integers")
    centers, neighbors, offsets = _hotpp_neighbors(provider, state)

    # A later query may overwrite all three borrowed arrays, even at a new geometry.
    centers = centers.astype(cp.int64, copy=True)
    neighbors = neighbors.astype(cp.int64, copy=True)
    offsets = offsets.copy()
    return _Graph(state, centers, neighbors, offsets)


def _groups(provider, states, n, device):
    group = []
    edges = 0
    limit = provider.bead_batch_max_edges
    for index, state in enumerate(states):
        graph = _graph(state, provider, n, device)
        count = graph.centers.size
        provider._check_bead_edge_count(count, index)
        if group and limit is not None and edges + count > limit:
            yield group
            group, edges = [], 0
        group.append(graph)
        edges += count
        if len(group) == provider.bead_batch_size:
            yield group
            group, edges = [], 0
    if group:
        yield group


def _inputs(provider, group, n, device):
    size = len(group)
    rows = [model_atoms(g.state)[0] for g in group]
    return {
        "idx_i": provider.cupy_to_torch(cp.concatenate([g.centers + i * n for i, g in enumerate(group)])),
        "idx_j": provider.cupy_to_torch(cp.concatenate([g.neighbors + i * n for i, g in enumerate(group)])),
        "offset": provider.cupy_to_model_tensor(cp.concatenate([g.offsets for g in group])),
        "atomic_number": provider.cupy_to_torch(cp.concatenate([atoms.atomic_number for atoms in rows])),
        "coordinate": provider.cupy_to_model_tensor(cp.concatenate([atoms.r for atoms in rows])),
        "cell": provider.cupy_to_model_tensor(cp.stack([g.state.box for g in group])),
        "volume": provider.cupy_to_torch(cp.stack([g.state.volume for g in group]), dtype=torch.float32),
        "n_atoms": torch.full((size,), n, dtype=torch.long, device=device),
        "batch": torch.arange(size, dtype=torch.long, device=device).repeat_interleave(n),
        "scaling": torch.eye(3, dtype=torch.float32, device=device).repeat(size, 1, 1),
    }


@contextmanager
def _torch_on_cupy_stream(device):
    """Order model reads, neighbor snapshots and output copies on the caller's stream."""
    with torch.cuda.device(device):
        previous = torch.cuda.current_stream(device)
        ptr = cp.cuda.get_current_stream().ptr
        if previous.cuda_stream == ptr:
            yield
            return
        stream = (torch.cuda.ExternalStream(ptr, device=device) if ptr
                  else torch.cuda.default_stream(device))
        stream.wait_stream(previous)
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            previous.wait_stream(stream)


def _fill_group(provider, group, n, device, model_properties, result, start):
    size = len(group)
    raw = provider.run_model(_inputs(provider, group, n, device), model_properties)
    layout = {POTENTIAL_ENERGY: ("energy_p", (size,)), FORCES: ("forces_p", (size * n, 3)),
              VIRIAL: ("virial_p", (size, 3, 3))}
    for prop, array in result.items():
        key, expected = layout[prop]
        value = raw.get(key)
        if (not isinstance(value, torch.Tensor) or value.device != device
                or tuple(value.shape) != expected or not value.is_floating_point()):
            raise ValueError(f"HotPP batch output {key!r} must be a floating tensor of shape {expected} on {device}")
        target = array[start:start + size]
        target[...] = provider.torch_to_result_array(value).reshape(target.shape)


def evaluate_beads(provider, states, properties):
    provider.validate_neighbor_binding()
    _, n = model_atoms(states[0])
    tails = {POTENTIAL_ENERGY: (), FORCES: (n, 3), VIRIAL: (3, 3)}
    props = tuple(dict.fromkeys(properties))
    if any(prop not in tails for prop in props):
        raise ValueError(f"Unsupported non-spin HotPP batch properties: {props}")
    if not props:
        return {}
    device_id = cp.cuda.runtime.getDevice()
    device = torch.device("cuda", device_id)
    model_properties = provider.map_properties(list(props))
    result = {p: cp.empty((len(states), *tails[p]), dtype=cp.float64) for p in props}
    with (check_independent_geometries(len(states)), _torch_on_cupy_stream(device),
          torch.inference_mode(False), torch.enable_grad()):
        start = 0
        for group in _groups(provider, states, n, device_id):
            _fill_group(provider, group, n, device, model_properties, result, start)
            start += len(group)
    return result
