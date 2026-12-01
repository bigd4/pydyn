"""Shared helpers for Torch-based ML force models.
基于 Torch 的 ML 力场模型共享辅助工具。
"""

from typing import Any, Dict, List, Optional

import cupy as cp
import torch
import torch.utils.dlpack as torch_dlpack

from .base import ForceModel
from .properties import (
    FORCES,
    MAGNETIC_FORCES,
    MAGNETIC_ENERGY,
    POTENTIAL_ENERGY,
    SPIN_TORQUES,
    VIRIAL,
)


def require_torch_cuda() -> None:
    """Raise a clear error if CUDA-enabled PyTorch is unavailable."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyDyn Torch ML force models require CUDA-enabled PyTorch, "
            "but torch.cuda.is_available() is False."
        )


def cupy_to_torch(
    array: cp.ndarray,
    *,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Convert a CuPy GPU array to a Torch CUDA tensor via DLPack.

    This helper only converts containers. Torch autograd starts from operations
    performed on the returned tensor; it does not track prior CuPy operations.
    """
    try:
        tensor = torch_dlpack.from_dlpack(array)
    except TypeError:
        tensor = torch_dlpack.from_dlpack(array.toDlpack())
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor


def torch_to_cupy(
    tensor: torch.Tensor,
    *,
    dtype: Optional[Any] = None,
    detach: bool = True,
) -> cp.ndarray:
    """Convert a Torch CUDA tensor to a CuPy GPU array via DLPack."""
    if not tensor.is_cuda:
        raise ValueError("Expected a CUDA tensor when converting Torch tensor to CuPy.")
    if detach:
        tensor = tensor.detach()
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()

    try:
        array = cp.from_dlpack(tensor)
    except TypeError:
        array = cp.from_dlpack(torch_dlpack.to_dlpack(tensor))
    if dtype is not None:
        array = array.astype(dtype)
    return array


def checkpoint_neighbor_configuration(neighbor):
    """Describe the active geometry contract without serializing a neighbor search cache."""
    import sys
    from ..neighbors.shared import NeighborView, SharedNeighborList
    from ..neighbors.small_cell_neighbor import SmallCellNeighborList
    from ..neighbors.verlet_cuda_neighbor import VerletCudaNeighborList

    kind = type(neighbor)
    label = kind.__module__ + "." + kind.__qualname__
    if kind is SmallCellNeighborList:
        fields = ("cutoff", "list_type")
    elif kind is VerletCudaNeighborList:
        fields = ("N", "cutoff", "list_type", "skin", "every", "delay",
                  "check", "safety_check", "cell_policy")
    elif kind is NeighborView and type(neighbor.service) is SharedNeighborList:
        request = neighbor._request
        return {"class": label, "cutoff": request.cutoff, "list_type": request.list_type,
                "image_mode": request.image_mode, "max_neighbors": request.max_neighbors,
                "master_cutoff": neighbor.service.cutoff, "skin": neighbor.service.skin,
                "cell_policy": neighbor.service.cell_policy}
    else:
        # Importing the legacy CUDA neighbor class requires its optional extension.
        cuda_module = sys.modules.get("pydyn.neighbors.cuda_neighbor")
        if cuda_module is not None and kind is cuda_module.CudaNeighborList:
            fields = ("N", "rc")
        else:
            describe = vars(kind).get("checkpoint_model_identity")
            if callable(describe):
                return {"class": label, "configuration": describe(neighbor)}
            raise ValueError(f"unknown HotPP neighbor {label} needs its own checkpoint_model_identity")
    return {"class": label, **{name: getattr(neighbor, name) for name in fields}}


class TorchMLForceModel(ForceModel):
    """Base class for Torch CUDA ML force models.
    基于 Torch CUDA 的 ML 力场模型基类。

    Subclasses implement the model-specific hooks:
    / 子类实现模型相关的钩子：

    - build_input(): state/context -> model input
    - map_properties(): PyDyn property names -> model property names
    - run_model(): model input -> raw model output
    - update_results(): raw model output -> self.results
    """

    model_dtype = torch.float32
    result_dtype = cp.float64
    property_map: Dict[str, str] = {
        POTENTIAL_ENERGY: "energy",
        FORCES: FORCES,
        VIRIAL: VIRIAL,
        SPIN_TORQUES: SPIN_TORQUES,
        MAGNETIC_FORCES: MAGNETIC_FORCES,
        MAGNETIC_ENERGY: MAGNETIC_ENERGY,
    }

    def __init__(self) -> None:
        super().__init__()
        require_torch_cuda()

    def compute(
        self,
        state: Any,
        context: Any,
        properties: Optional[List[str]] = None,
    ) -> None:
        """Compute requested properties using the template ML force workflow."""
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return

        inputs = self.build_input(state, context, properties)
        model_properties = self.map_properties(properties)
        outputs = self.run_model(inputs, model_properties)
        self.update_results(outputs, properties, state, context)

    def build_input(
        self,
        state: Any,
        context: Any,
        properties: List[str],
    ) -> Any:
        """Build model input from PyDyn state/context.
        从 PyDyn state/context 构建模型输入。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement build_input()."
        )

    def map_properties(self, properties: List[str]) -> List[str]:
        """Map PyDyn force-property names to model-specific property names."""
        return [self.property_map.get(prop, prop) for prop in properties]

    def run_model(self, inputs: Any, model_properties: List[str]) -> Any:
        """Run the wrapped Torch model.
        运行包装的 Torch 模型。

        ML force models often use torch.autograd internally to obtain forces
        from energies. Do not wrap this default implementation in no_grad();
        subclasses should pass their own create_graph/eval flags to the model.
        / ML 力场模型通常会在内部使用 torch.autograd 从能量计算力。
        不要在默认实现外包 no_grad；子类应把 create_graph/eval 等标志传给模型。
        """
        return self.model(inputs, model_properties)

    def update_results(
        self,
        outputs: Any,
        properties: List[str],
        state: Any,
        context: Any,
    ) -> None:
        """Write model outputs into self.results using PyDyn property names."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement update_results()."
        )

    @staticmethod
    def cupy_to_torch(
        array: cp.ndarray,
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Convert a CuPy GPU array to a Torch CUDA tensor."""
        return cupy_to_torch(array, dtype=dtype)

    @classmethod
    def cupy_to_model_tensor(cls, array: cp.ndarray) -> torch.Tensor:
        """Convert a CuPy GPU array to the model input dtype."""
        return cupy_to_torch(array, dtype=cls.model_dtype)

    @staticmethod
    def torch_to_cupy(
        tensor: torch.Tensor,
        *,
        dtype: Optional[Any] = None,
        detach: bool = True,
    ) -> cp.ndarray:
        """Convert a Torch CUDA tensor to a CuPy GPU array."""
        return torch_to_cupy(tensor, dtype=dtype, detach=detach)

    @classmethod
    def torch_to_result_array(cls, tensor: torch.Tensor) -> cp.ndarray:
        """Convert a Torch CUDA tensor to the PyDyn result dtype."""
        return torch_to_cupy(tensor, dtype=cls.result_dtype)

    @staticmethod
    def load_torchscript_model(model_file: str) -> torch.jit.ScriptModule:
        """Load a TorchScript model on CUDA in eval mode."""
        model = torch.jit.load(model_file).cuda()
        model.eval()
        return model
