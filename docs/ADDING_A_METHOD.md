# Adding a method

Every method, ours or a baseline, is scored through one interface, so its numbers line up
case by case with every other row.

## 1. Write a builder and register it

In `anchor_ntl/methods/registry.py`, or in a new module under `anchor_ntl/methods/` that you
import there:

```python
from anchor_ntl.methods.registry import register

@register("idw", "Residual inverse-distance weighting", "classical baseline",
          notes="p30 + IDW of tonight's visible anomalies")
def _idw(store, device="cpu", power=2.0):
    def predictor(t, visible_idx, hidden_idx, mask_seed=None):
        ...                                   # return radiance at hidden_idx, np.float32
    return predictor
```

* `store` is a `FieldStore` (`anchor_ntl/data/field_store.py`): `store.frame(t)` (normalised
  values), `store.mask[t]`, `store.p30[t]`, `store.p_std[t]`, `store.radiance(x)`,
  `store.split`, `store.dates`.
* Return **physical radiance** at `hidden_idx`, in that order.
* Use only tonight's visible pixels and strictly earlier nights. If the method needs later
  nights, register it with `uses_future=True`; it is then reported as such.
* Trained methods with several seeds: `seeded=True`, and accept `seed=` in the builder.
  Put checkpoints under `checkpoints/<method>/` with a `MANIFEST.json` (see
  `checkpoints/anchor/`).

## 2. Score it

```bash
python -m anchor_ntl.eval.cmvit_test --method idw --limit 3      # quick look, 3 nights
python -m anchor_ntl.eval.cmvit_test --method idw                # all 8,550 cases
```

The CSV lands in `results/cmvit_test/metrics_<method>[_seed<k>].csv` with the same rows
as every other method, so paired comparisons are a merge on (`frame_idx`, `iter`).

## 3. Record it

* Add a row to the results tables (`fusion-prior-ablation-ntl/RESULTS.md` style: median
  R²_COD with seed sd, MAE, RMSE, Bias, and the share of cases won against ANCHOR and CMViT).
* Add it to the method list in `PROTOCOL_FREEZE.md` §5 if it is a benchmark row.

## Variants of ANCHOR-B01 (the earlier model)

The paper's model lives in `ANCHOR_improved/`; a variant of it is a new YAML file under
`ANCHOR_improved/configs/experiments/` with `base: ../../base.yaml` and only the keys that change,
trained with `ANCHOR_improved/scripts/train.py` and scored with `scripts/evaluate.py`.
The rest of this section is about the earlier B01 package in `anchor_ntl/model/`.

A change to B01 itself (K, a loss weight, an input) is a config, not a new method:
add `configs/variants/<name>.yaml` with `base: ../anchor.yaml` and only the keys that
change, train it with `anchor_ntl.train.anchor_train`, then score its checkpoint with
`--method anchor --checkpoint runs/anchor/<run>/best.pt`. If the change needs new code, add
an option to `AnchorConfig` whose default reproduces ANCHOR exactly, and extend
`tests/test_anchor_parity.py` so the default path is still checked. See docs/legacy/VARIANTS_B01.md
for what is tested and what is not yet ported.

## Registered now

| name | method | kind | checked against the published per-case scores |
|---|---|---|---|
| `anchor` | ANCHOR, `checkpoints/anchor/seed<k>.pt` (`--checkpoint` for a variant) | ours | all 8,550 cases, 3 seeds, ≤ 1e-6 |
| `cmvit924` | CMViT, published checkpoint 924, its own code and weights (read-only) | learned baseline | all 8,550 cases, exact |
| `cmvit4999` | CMViT, end-of-training checkpoint 4999 | learned baseline | 50 cases, exact |
| `cmvit_randmask` | CMViT trained on random masks (paper Fig. 4 ablation), checkpoint 1299 | learned baseline | 50 cases, exact |
| `cmvit_spatialonly` | CMViT without the 30-night input (paper Fig. 4 ablation), checkpoint 1849 | learned baseline | 50 cases, exact |
| `crystal_published` | CRYSTAL as published: references may be later nights (`uses_future`) | classical baseline | 2 cases: within 0.002 R²_COD* |
| `crystal_pastonly` | CRYSTAL with past nights only | classical baseline | 2 cases: within 1e-5 |
| `nasa30` | NASA temporal fill: the shipped 30-night mean (test nights only) | classical baseline | all 8,550 cases, exact |
| `prior` | the strict 30-night mean, no network | reference | all 8,550 cases, exact |

All run in every track-A city (`--city`), except CRYSTAL (Columbus stack only). CRYSTAL takes
about 86 CPU-seconds per case, so a full run belongs on a cluster (fusion-prior-ablation-ntl ran
it on OSC with 8 CPU jobs). *The reference CRYSTAL scores were computed on OSC; the as-published
variant is sensitive to tiny numerical differences between machines (it chooses among more
candidate nights), which is the likely cause of the 0.002; the past-only variant matches.

Byte-identical copies of the CMViT and CRYSTAL code and weights these rows load are kept in
`third_party/` for reference (with sha256 provenance); the registry itself still imports the
workspace originals, so the reference scores stay reproducible as they were made. The plain
Senseiver (no prior, R²_COD 0.7197 ± 0.0049) is in `third_party/senseiver_none/` with its
three checkpoints and reference scores, but is not registered: it runs only on the original
experiment code.

The benchmark's remaining planned rows (Hao et al., residual IDW / kriging, DINEOF, gappy POD,
U-Net, neural process, LightGBM, ...) are listed in `PROTOCOL_FREEZE.md` §5.
