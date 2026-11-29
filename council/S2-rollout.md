# S2 whole-drive dev rehearsal

The renderer compares the S2 run's pinned S1 teacher, the raw warm-end student, and the DMD EMA with identical cameras, seed and tick coverage. All three use S2's four-step Euler sampler and four-plane attention cache. The teacher arm uses the S1 weights under that same causal sampler. This is the paired causal control. The separate S1 four-vs-30-step decider measurement is still outstanding.

The input is the verified training manifest's dev guides, source masks, camera tokens and rays, plus S1's tick and eligibility metadata. At the start of each segment, the guide codec encodes one camera tick in its first plane. Subsequent planes cover four ticks, with the last camera tick repeated to fill a partial tail. Each plane samples from the current camera group and the generated attention history. The decoder consumes only the generated latents and starts cold at the same boundaries. Hard ticks stay black and marked as restarts, tick gaps start a new segment, and soft rejects retain history. The offline renderer prepares the guide latents and decodes the generated latents a segment at a time with Wan's causal codec. The attention cache stays at four finished planes. Segment tensors and RGB buffers scale with segment length.

## One-drive rehearsal

Run from the S2 checkout root in a GPU allocation with the verified inputs and local Wan snapshot already available. Use the numbered S2 files and the trainer's pinned teacher. For an earlier warm-end rehearsal, omit the `--ema` line and score only `teacher warm`. The output directory must be fresh. The example uses the first sorted dev drive and both panel seeds.

```bash
export PYTHONPATH="$PWD" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1
OUT=runs/wroll/s2_u1250_rehearsal
RUN=runs/wan_s2
MAN=data/wan_manifest_v1.json
mkdir -p runs/wroll
.venv/bin/python -c 'import json; print(sorted(json.load(open("data/temporal_lists.json"))["dev"])[0])' \
  > "${OUT}_drive.txt"
time .venv/bin/python scripts/wan_s2_rollout.py \
  --teacher "$RUN/s1_teacher.pt" --warm "$RUN/ckpt_1000.pt" \
  --ema "$RUN/ckpt_1250.pt" \
  --manifest "$MAN" --manifest_sha "$(awk 'NR==1 {print $1}' "$MAN.sha256")" \
  --drive_list "${OUT}_drive.txt" --seeds 0,1 --out "$OUT"
```

Each arm emits `<scene>_s<seed>.pt` with full RGB and per-tick flags, the exact tick IDs and noise seed for each segment, the appends per attention layer and the maximum cache occupancy. Check that all arms have identical segments, flags and noise seeds on each paired run. Expect one append per plane per layer and eviction after the fourth committed plane in a long segment. `rgb_manifest.json` binds the input manifest, checkpoint digests, selected weight digests and each RGB artifact's file digest.

For the first warm-end rehearsal on scene-0043, render teacher and warm only. Keep both seeds. Score both arms on the parity-verified 2080 Ti, from the same checkout and using the same relative output path as the render:

```bash
for arm in teacher warm; do
  .venv/bin/python scripts/score_rgb.py \
    --rgb "$OUT/$arm" --rgb_manifest "$OUT/rgb_manifest.json" \
    --out "$OUT/${arm}_metrics.json" || exit 1
done
```

The signed A@20k record has 109 ticks for scene-0043, 96 accepted per seed, and 22 placement ticks (0 to 105 in steps of five). Check exact tick lists, restarts and segment noise seeds across corresponding arms, and check accepted counts and placement ticks against both reference seeds. This drive is too short for the 170-consecutive-tick late-drift and ghost-growth checks. Skip the cold-reference decode here. The RGB manifest records elapsed time, GPU model and peak allocated and reserved GPU memory.

For the existing six-dev-drive by two-seed read at the agreed exposure point, omit `--drive_list` and select the designated EMA milestone. Use the signed A@20k comparison and the existing A4 bars. Confirm the matched-cold input for the Wan A4 read before reporting a late-gap result. Decision and final drives are closed.

## Attention-history control

Use the same EMA checkpoint and renderer inputs as the ordinary four-plane result. Repeat the render command with `--ema_cold_only` and a fresh output path. This writes just the EMA arm with zero retained attention planes. Each clean commit advances the plane position. Each arm decodes a full generated segment with the same reset policy. The result measures the accumulated RGB effect of changing attention history.

Set `WARM_HISTORY` to the ordinary render directory and `COLD_HISTORY` to the zero-window render directory.

```bash
.venv/bin/python scripts/score_rgb.py \
  --rgb "$WARM_HISTORY/ema" --rgb_manifest "$WARM_HISTORY/rgb_manifest.json" \
  --cold "$COLD_HISTORY/ema_cold" --cold_rgb_manifest "$COLD_HISTORY/rgb_manifest.json" \
  --out "$COLD_HISTORY/ema_drift_metrics.json"
```

The scorer binds both RGB sources and checks that their checkpoint, condition manifest, precision, sampler, ticks, resets and noise match. The 200-tick scene-0468 is eligible for the late window on both seeds. This optical result is diagnostic. The full evaluation still needs the approved exposure, all dev drives and scorer parity for the current adapter.

## Local verification and outstanding checks

`python scripts/wan_s2_rollout_test.py` uses tiny random-weight Wan transformer and VAE classes and synthetic camera records through the renderer CLI entry point. It checks first-plane alignment, tail padding, both seeds, hard and gap resets, soft rejects, cache eviction, answer-key independence and future-camera perturbation after eviction. It also runs the actual `score_rgb.py` and signed `temporal_metrics.py` reader on CPU with synthetic metric backends to check file binding, tick placement and byte-exact RGB handoff.

The real dev-drive rehearsal, production checkpoint and cache compatibility, GPU runtime and peak memory, real scorer metrics including matched cold drift, and the six-drive read remain open. The CPU run supplies wiring evidence only.
