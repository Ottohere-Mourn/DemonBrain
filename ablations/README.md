# Ablation suites

| Factor | Files/variants | Cases per variant | Notes |
|---|---|---:|---|
| A: sequence order | `A_sequence_order/ord_87.jsonl`, `shuf_87.jsonl` | 87 | Same U/E/T Core cases; M1 vertex and face reindexing preserves connectivity. U/E/T and M1/V1/A1 slices are retained in manifests. |
| B: input modality | `blind_3d_u28`, `vision_4view_u28`, `dual_4view_3d_u28` | 28 | Restricted to the 28 Core U choice cases; no E/T image-only coordinate generation. Input four-view PNGs are suite-local. |
| C: tri-representation | `tri_m1`, `tri_v1`, `tri_a1` | 30 | 18 source-mesh C1 triplets plus 12 same-prompt G C2 generation triplets. C1 source SHA and license are in `C_tri_representation/c1_manifest.jsonl`. M1 is quadric-decimated, V1 is res-24 voxelization, and A1 is a deterministic surface-sampled Gaussian approximation; all variants use the same source geometry and transform, but the discretizations are not lossless-equivalent. |
| D: density scaling | `coarse_87`, `standard_87`, `dense_87` | 87 | Standard requests duplicate A ordinal inputs and therefore reuse the shared response cache. V1 resolution variants are 16/24/32; continuous sparsity/density rates are recorded in per-item suite metadata. |

The preliminary content-hash audit finds 482 unique request keys per model across the 609 rows as staged, before preflight. Preflight uses two A ordinal items and one B vision item, so successful preflight responses seed these cache keys instead of adding new unique jobs. If a provider rejects image content, its B vision and dual suites are explicitly skipped; no image request is retried in the full run.
