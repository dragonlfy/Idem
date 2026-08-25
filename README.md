# Maintaining LLM-Derived Views — artifact

Source, scripts, tests, and the measurement outputs behind every number the
paper reports. Each claim below names the script that produced it and the file
it lands in, so a number can be checked without re-running anything.

## Layout

```
src/svm/          library: routing, execution fingerprint, cache, normalisation,
                  provenance graph, prompt construction, local data-parallel runner
scripts/          one script per measurement; see the map below
tests/            120 unit tests, `python -m pytest tests/ -q`
results/tables/   the CSV/TXT the paper's tables and figures are built from
results/figures/  the vector figures, as included in the paper
work/             measurement outputs (JSON), in the layout `config.yaml` expects,
                  so every script and test runs against them unchanged
paper/            LaTeX sources, bibliography, compiled PDF
config.yaml       the pinned execution configuration (see "Determinism" below)
```

## Where each number comes from

| Paper | Claim | Script | Output |
|---|---|---|---|
| §3.2 | collapse, ten repositories: 0 difference | `measure_b4_hash.py` | `work/b4_hash.json` |
| §3.2 | collapse, thirty-one repositories; B3 misses 14 of 4882 | `measure_b4_hash.py --workload workload_extended.json` | `work/b4_hash_extended_noC4.json` |
| §3.3 | maintenance-layer CPU, 416 vs 155 ms | `measure_maintenance_cost.py` | `work/maintenance_cost.json` |
| §3.4 | coupling ladder 1.93× / 1.35× / 1.00× | `run_schema_coupling.py` | `work/schema_coupling.json` |
| §4.3 | prompt-identity failures (0/49→14/49; 15/149) | `analyze_informativeness.py`, `measure_truncation.py` | `results/tables/F17_truncation.*` |
| §4.4 | cross-instance: 208/208 homogeneous, 187/208 heterogeneous | `run_noise_floor_probe.py` | `work/noise_floor_code_ada4.json`, `work/noise_floor_probe.json` |
| §4.5 | composition invariance on a served endpoint | `probe_vllm_composition.py` | `work/vllm_composition.json` |
| §4.5 | local stack is not batch-invariant either (6/32) | `check_local_batch_invariance.py` | `work/local_batch_invariance.json` |
| §4.6 | end-to-end, three layers, 1305 comparisons, 0 stale | `validate_end_to_end.py` | `work/end_to_end_layered.json` |
| §5.1 | price of (R): 0.57 / 0.88 / 6.00 s per call | `probe_batch_invariance_fix.py` | `work/bi_{dense,hybrid}_{on,off}.json` |
| §5.2 | noise-induced call inflation, 1.02× | `measure_noise_inflation.py` | `work/noise_inflation*.json` |
| §5.3 | model-upgrade amortisation | `model_upgrade_amortization.py` | `work/upgrade_amortization.json` |
| §6.1 | normalisation: 100% absorbed, 0/149 false | `measure_normalization.py` | `work/normalization_measurement.json` |
| §6.2 | normalisation worth 1.15×; sensitivity sweep | `run_sensitivity.py` | `work/sensitivity.json` |
| §6.3 | aggregation trap, 2/2000 → 0/2000 | `validate_hard_guarantee.py` | `results/tables/F5_pruning_locality.*` |
| §7.1 | flip rate 32.1%; projection frontier | `analyze_projections.py` | `work/projection_analysis_w01.json` |
| §7.1 | flip-rate heterogeneity, best stratum 0.835 | `analyze_flip_heterogeneity.py` | `work/flip_heterogeneity.json` |
| §7.2 | semantic cache, three encoders | `run_semantic_cache_baseline.py` | `work/semantic_cache*.json` |
| §7.3 | scale curve; pre-registered prediction refuted | `run_scale_sweep.py`, `build_f14_scale.py` | `work/scale_sweep*.json` |
| §7.3 | backend confound isolated (−0.008) | `probe_backend_confound.py` | `work/backend_confound.json` |

Figures are regenerated from the tables alone by `build_paper_figures.py`; it
re-derives nothing, so a figure cannot drift from the number it plots.

## Reproducing

**Without a GPU.** Everything in §3 and §6, and the amortisation model in §5.3,
is decided from prompt bytes and a static graph. Clone the workload first:

```
python scripts/run_code_workload_pilot.py --config config.yaml   # clones and freezes
python scripts/measure_b4_hash.py --config config.yaml --revisions 40
python scripts/run_sensitivity.py --config config.yaml
python scripts/model_upgrade_amortization.py --config config.yaml
```

The thirty-one repository workload is `workload_extended.json`; the twenty-one
additional repositories are public and re-clonable at the head commits recorded
there.

**With GPUs.** The measurements in §4, §5.1–5.2 and §7 issue model calls.
`config.yaml` pins the execution configuration; changing it changes the
execution fingerprint and therefore what may be reused. Weights are not included.

**Against a served endpoint.** `probe_vllm_composition.py` and
`probe_vllm_stability.py` read `LLM_BASE_URL` and `LLM_API_KEY` from the
environment. The endpoint we used was site-specific and is not included.

## Determinism

Results in §4 depend on the execution configuration being held fixed: eager
attention, BF16, deterministic algorithms on, TF32 off, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
greedy decoding, one model instance per device, one request per batch. §4.5 and
§5.1 measure what happens when the last of these is relaxed, which is the point
of that section rather than an incidental detail.

## Not included

Model weights; the cloned repositories (public, re-clonable from
`workload_extended.json`); intermediate probes from earlier phases the paper
does not cite. Two result files had a served endpoint's address and credential
redacted.
