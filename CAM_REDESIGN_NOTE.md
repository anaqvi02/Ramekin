# CAM Redesign Note (G2.7 -> G2.8 -> G2.9 -> G3.0)

## Where We Stand (500M tokens, 25M params, seed 1409)
- **G2.7** (baseline): Val-Dev overall `3.3718`, `16k-32k` `3.2751`, recall `0/32` (chunk-boundary reset + dead CAM `theta_novel=1.023`).
- **G2.8** (local continuity fix): Val-Dev overall `3.2594`, `16k-32k` `3.1603`, recall `0/32` (beats Mamba `3.2836` and DeltaNet `3.2758` in every bin; CAM still dead `theta_novel=1.015`).
- **G2.9** (living CAM + B=64 C=512): Val-Dev overall `3.2352`, `16k-32k` `3.1323` (beats AR++ `3.1895` by `-0.0572`, beats G2.8 in every bin), ONLY model with flat positive recall at `32k` (`+0.036, 2/32`) and `131k` (`+0.035, 2/32`).

## G2.9 X-Ray Findings (job 7413)
- CAM already contributes `+0.1005` NLL at `16k-32k` (`24x` larger than SpatialCortex's `+0.0041`).
- Oracle `source_v` at `r_gate=0` gets **`30/32` (`S=+4.487`)** on `neutral_L1024`, proving the backbone + `v_proj`/`out_projs` already solve 94% of recall.
- Four exact bottlenecks throttle `30/32 -> 2/32`:
  1. Static scalar `r_gate` without a null-slot sink (prose-vs-recall deadlock forces `r_gate ~ 6%`).
  2. `6x` stored `V` norm attenuation (`best_v S=+0.22` vs `source_v S=+1.28` despite `final_cos=0.994`).
  3. Symmetric `w_lex` over raw `emb` (`lags 0..4` vs `1..4`) causing `67-81%` top-4 addressing misses.
  4. Raw `idf_prior` (`0..9.9`) drowning learned `gate` (`0..1`) in write selection (`36/64` selected), plus novelty-blended writes preventing clean in-place overwrite (`correction S=-0.136`).

## G3.0 First-Principles CAM Redesign
Treat CAM as a **silent-by-default, entity-keyed, in-place-mutable register file**:
1. **Pure asymmetric contextual keys & queries (`k_proj(z)`, `q_projs[j](z)`):** Delete `idf_prior`, `s_ent_net`, and `triton_lex_pool`.
2. **Clean hit-overwrite / free-admit writer (`triton_cam_write_g30.py`):** Delete writer-side `v_pre_h` softmax, `err_t`, `theta_novel`, `sig_nov`, and `budget`. Select top-4 per 16-token block by learned `salience` only; write full-scale `V` (`w=1.0`) on empty slots and clean in-place overwrite on key hits (`sim > theta_hit`).
3. **`softmax1` null-slot sink read (`triton_cam_read_g30.py`):** Fixed/clamped null cosine threshold (`cos_sink = 0.45`) returning both `out` and total hit confidence `conf = sum(p_top4)`.
4. **Confidence-gated normalized readout:** `conf * sigmoid(g_read(z)) * out_projs[j](rms_norm(out))` — exact `0` on misses, full unit-RMS strength on true hits.
