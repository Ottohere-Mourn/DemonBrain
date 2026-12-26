# Text-native cross-representation generation probe

`g_same_spec_36.jsonl` is the only retained probe set. It contains 12 Mini-144 scene specifications, each paired with Mesh, Voxel, and Gaussian output contracts (36 prompts total). The source scene text is retained, and only the representation-specific output protocol and constraints vary.

The sidecars `g_same_spec_truth_rubric_36.jsonl` and `g_same_spec_manifest_36.jsonl` preserve the original task-specific rubric, the shared ten-dimensional geometric rubric, and reuse provenance. Exactly 12 native-representation conditions are marked reuse-eligible and 24 conditions are cross-representation additions. Reuse eligibility does not imply byte-identical prompts; re-check the request hash before reusing a stored model score.

`prompts_g_new_24.jsonl` is the directly runnable subset for the 24 new conditions.  Each row carries an explicit `source_native_item_id` (the native Mini-144 scene to which the condition is aligned), `source_native_mode`, and `target_mode`; the other 12 rows can be joined from the main leaderboard using the same `source_native_item_id` mapping in `g_same_spec_manifest_36.jsonl`.

### Recommended run matrix

Run the 24-row file for each of four representative systems: **GPT-6.3 Astra**, **Gemini Helium**, **Qwen3.8 Flash**, and **Qwen4 Max** (96 generation requests total).  Store raw responses under a model-specific directory, for example:

```text
outputs/v1.8/cross_repr_probe/<model>/predictions_g_new_24.jsonl
outputs/v1.8/cross_repr_probe/<model>/sol_fourview_scores.jsonl
```

For each valid generation, use the repository's normal G-track parser, orthographic four-view renderer, and `GPT-6.2 Sol` ten-dimensional rubric scorer.  Do not substitute a secondary voxelizer or an external renderer.  `merge_native_results.py` merges the 24 new rows with the 12 reusable native rows after offline scoring:

```text
python benchmark/v1.8/ablation/cross_repr_probe/merge_native_results.py \
  --new outputs/v1.8/cross_repr_probe/<model>/predictions_g_new_24.jsonl \
  --native outputs/v1.8/<model>/native_g36_results.jsonl \
  --out outputs/v1.8/cross_repr_probe/<model>/g_same_spec_36_results.jsonl
```

The merge helper checks that all 24 `XR_*` conditions and all 12 `source_native_item_id` native conditions are present before writing output.

The former U1 same-asset set was removed because its Voxel and Gaussian states were derived through lossy secondary conversion and did not establish strict geometric equivalence. No recognition result or derived reference render from that set should be used as benchmark evidence.

Run `python benchmark/v1.8/ablation/cross_repr_probe/verify_probe.py` from the repository root to validate JSONL field alignment, scene/mode balance, and rubric coverage. This is a text/schema check only: it performs no inference, rendering, Stage-1 scoring, or API request.
