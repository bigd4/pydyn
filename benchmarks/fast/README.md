# Fast branch evidence

Main report: [中文](../../docs/FAST_DEVELOPMENT_REPORT_CN.md).

Small historical result files were copied byte-for-byte from the original workspace
before Git's normal text line-ending normalization.
[provenance.json](provenance.json) records their original paths and SHA-256 hashes.
Raw SHA-256 hashes can differ after a checkout that normalizes CRLF/LF.
The large per-run archives, weights and frozen source trees remain in that workspace;
embedded absolute paths describe the original runs and are not portable commands.

| Files | Scope |
|---|---|
| [hotpp_initial.csv](hotpp_initial.csv) | First HotPP integration, matched carbon checkpoint, five independent runs per case |
| [hotpp_review.csv](hotpp_review.csv), [precision](hotpp_review_precision.json) | Second review against the already accelerated frozen working tree; carbon formal and GaN partial pairs |
| [dpa4c_original.json](dpa4c_original.json), [dpa4c_optimized.csv](dpa4c_optimized.csv) | Near-frozen DPA4C scaling; includes separate GPUMD/NEP throughput |
| [dpa4c_moving_validation.json](dpa4c_moving_validation.json) | 1000-atom, 500-step moving trajectory, standard/fast state and E/F/virial comparison |
| [hotpp_2l32_n1000_exploratory.json](hotpp_2l32_n1000_exploratory.json) | Architecture-only random weights; five consecutive blocks, incomplete idle/source provenance; not final speed acceptance |
| [skin_carbon_historical.json](skin_carbon_historical.json), [skin_gan_historical.json](skin_gan_historical.json) | Original workspace validation of the new integer-image service; not timings |

Final branch checks are recorded separately in `branch_validation.json` and
`branch_hotpp_validation.json`. Their source fingerprints identify the tested
code. Unit tests mock Torch; real DPA4C and HotPP checks use separate processes.
No historical acceleration factor is a measured speedup of the final FP64 skin implementation.
