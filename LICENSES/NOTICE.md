# Third-party notices

LeanWAM-specific additions use [MIT](../LICENSE). Reused code keeps the following
copyright notices and licenses; the LeanWAM license does not replace them.

| Included code | Origin / license |
|---|---|
| Model interfaces, training, data, serving and evaluation adapters | StarVLA Team and community, [source license](StarVLA.txt) |
| `training/overwatch.py` | OpenVLA / Prismatic, [MIT](OpenVLA.txt) |
| `data/lerobot/` | Copyright 2025 NVIDIA CORPORATION & AFFILIATES, [Apache 2.0](Apache-2.0.txt), adapted through StarVLA |
| `vendor/cosmos/` | Copyright 2026 The EasyWAM Authors, [MIT](EasyWAM.txt) |
| `vendor/vggt_omega/` | Meta Platforms, Inc. and affiliates, [FAIR Noncommercial Research License](VGGT-Omega.txt); DINOv3-derived layers also retain their [DINOv3 License](DINOv3.txt) |
| Quaternion conversion in the LIBERO evaluators | ARISE Robosuite, [MIT](Robosuite.txt) |

Paths above are relative to `leanwam/`. Changes include package names, explicit
asset configuration and removal of unused experiments; original source notices
are retained. External model weights and datasets are not included and retain
their publishers' terms.

StarVLA source provenance: `48e588114071a898b861b5eeb59d5defde2ba361` and
`2fecda644e92a37d88514e3bece2113311a31f4e`. Its source license additionally says:
"Preserve attribution: keep at least the two latest upstream StarVLA commits as separate."
This repository records those commits but does not import their history; the
distribution requirement remains unresolved by these attribution records alone.
VGGT-Omega source revision: `48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6`.
