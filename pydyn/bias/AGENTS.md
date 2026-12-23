# Sampling integration

- Follow [source synchronization](../../docs/developer_manual.md#sampling-integration-and-source-synchronization).
  Import only committed pyGAS `main` blobs with `tools/sync_pygas.py`. Record
  revision, source hashes and deterministic relocation. Review local adapters
  separately. WSL helpers use caller-selected environments and derive
  site-packages from the active Python. Pin upstream sources and vendor
  portable resources deterministically. Keep local archives untracked.
  Keep `pydyn.bias` lightweight and generic upstream `base`,
  `tools` and `entrypoints` out of the global namespace.
- pyGAS owns scientific definitions and histories. The driver exposes
  [lifecycle and geometry events](../AGENTS.md#progress-and-restart).
  Separate initialization, evaluation, commit and output. Compose via
  `LinearCombinationForceModel` and ordinary evaluator routes. Each bias is
  a trajectory-owned hook with one commit per completed step. Rehydrate its
  pre-deposition packet on invalidation without evaluation. Resident adapters
  require exact identities and supported weights. Keep nonunit or multiple
  biases on checked paths.
- Preserve borrowed physical and bias arrays. Use [provider invalidation](../forces/AGENTS.md)
  including metadata. Keep [neighbor safety](../neighbors/AGENTS.md)
  independent. Only exact matching internal checked views may reuse current
  geometry validation. Fully check public probes and unknown providers.
  Compare owned coordinates and cell exactly on every call, including in-place
  edits. Fused guards use the current CuPy stream with an array-equality
  fallback. Compare guards using candidate pairs on both paths, separately
  from comparing candidate pairs against filtered pairs.

## Torch and CuPy

Follow [output checks and handoff](../../docs/developer_manual.md#npt--sampling-performance-work).

- Revalidate every field at commit and report the first invalid field.
  For plain CUDA tensors on one device, pack at most 1 MiB of contiguous
  FP64 outputs or batch scalar flags for other layouts. Keep serial fallback.
  Scope virial permutation indices to the device and stream.
- Group only exact supported tensors on the shared current device. Retain
  separate DLPack-owned storage, existing bias/force aliases and an owned
  reordered virial. For different streams insert a producer-to-consumer
  dependency after all outputs are ready. Equal streams need none. Use
  generic conversion otherwise. Never substitute unmanaged pointers.
- For [resident sampling](../../docs/developer_manual.md#resident-device-execution),
  freeze the whole serialized model at public boundaries. Execute original
  static `pairs_v1` TorchScript with zero-copy views of owned data, original
  dictionaries, configured CV sizes and the explicit dynamic edge-count
  readback. Preserve deposition and masked compatibility fallbacks.
- For `masked_pairs_v1`, keep stable prefixes, row capacity and device
  lengths. Check integer images and duplicates before model execution.
  Pad with legal indices and mask before singular operations. Keep boundary
  and history copies independent of captured outputs. Match model and
  protocol identity across backends without implicit legacy conversion.
- For [real checks](../../TESTING.md#test-environment) isolate Torch.
  Compare PyDyn and GPUMD with identical artifacts and matching LibTorch.
  Report model execution, handoff and complete dynamics separately.
