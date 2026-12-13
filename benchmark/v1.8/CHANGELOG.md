# DemonBrain v1.8 — Changelog

- 1,078 prompts: U=223 (U1=108, U2=60, U3=55), E=351, T=288, G=216; M1=510, V1=371, A1=197.
- Added `prompts_u223_only.jsonl` for the 223 U requests; the E/T/G request rows remain byte-identical to v1.7.1 and can reuse matching predictions.
- U1 uses neutral-gray geometry, tilted rigid poses, and independently resampled/shuffled mesh serialization; U3 uses shuffled serialization; U2 is a 60-item M1-only set with chirality and articulated-configuration comparisons, independent mesh resampling, and randomized vertex/face ordering.
- U2 geometry-distance checks are empirical results from 60 SO(3) initialization starts per candidate with ICP and point-to-triangle surface distances. These are sampled registration checks, not a proof over all rotations.
- Articulation collision checks use triangle-triangle SAT on non-adjacent components. Directly adjacent hinge/sleeve pairs are excluded from that collision test as an intentional kinematic contact boundary; no claim of exhaustive per-face 1e-4 clearance is made.
- No images are included in model requests.
