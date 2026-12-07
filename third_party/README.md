# third_party: reference copies of the baselines

Byte-identical copies of the baseline code and weights the benchmark was scored with, kept so
the repo holds everything behind each published row. The registered methods
(`anchor_ntl/methods/registry.py`) load the originals from the workspace
(`../REU-2025-Orry-main`), exactly as when their reference scores were made. Without that
workspace (a clone of this repository), CMViT's loader (`anchor_ntl/methods/cmvit_released.py`)
falls back to `cmvit/`, whose files are byte-identical; that includes CMViT's four city
fine-tunes (checkpoint-999), added 2026-12-06. Nothing else here is imported.
Every folder has a `PROVENANCE.json`: the source path of each file in the workspace, its
size and its sha256 (checked equal to the source when copied, 2026-10-28).
One exception: `cmvit/download/Download Template.R` (added 2026-12-06), the CMViT team's raw-data
download script, had its plain-text Earthdata credentials replaced by environment variables
(`cmvit/download/README.md`).
In this public copy, lab paths are placeholders in `cmvit/download/Download Template.R`,
`crystal/apply_crystal.py` and two files of the vendored Senseiver code
(`senseiver_none/code/columbus_ntl/columbus_data.py`, `.../fusion-prior-ablation-ntl/dyn_loader.py`),
and in the training paths stored inside the three Senseiver checkpoints (weights unchanged).
Their `PROVENANCE.json` records carry the new SHA-256 and a `sanitized_for_public` note.

| folder | method | benchmark rows | reference per-case scores |
|---|---|---|---|
| `cmvit/` | CMViT (Orry et al.), model code + released Columbus weights | `cmvit924`, `cmvit4999`, `cmvit_randmask`, `cmvit_spatialonly` | `results/cmvit_test/reference/metrics_cmvit*.csv` |
| `crystal/` | CRYSTAL (authors' code, as shipped in the CMViT repo) + our test-bank runner | `crystal_published`, `crystal_pastonly` | `.../metrics_crystal_*.csv` |
| `senseiver_none/` | plain Senseiver, no prior (our training of the original Senseiver) | reference only, not registered | `.../metrics_senseiver_none_seed{0,1,2}.csv` |

The NASA temporal fill (`nasa30`) and the strict 30-night prior (`prior`) need no outside
code: both are a lookup in `data_products/` and are implemented in full in the registry.

## Licence

`cmvit/` and `crystal/` come from the CMViT authors' code release (REU-2025-Orry-main), released
under **CC BY-NC 4.0** (`LICENSE`, copied alongside), and stay under that licence: non-commercial
use, with attribution to the CMViT authors. The publication repository (CMVIT-Publication) ships no
licence file; the model, inference script and README copied from it are kept under the same terms.
`senseiver_none/code/senseiver/` is the official Senseiver code under its BSD-3-Clause licence
(`LICENSE.md` there). [LICENSE-NOTICE.md](LICENSE-NOTICE.md) lists every CMViT-derived file,
including the ones outside this folder, with the credits and the full licence text.

## Headline numbers (CMViT's test, 171 nights x 50 masks, median over 8,550 cases)

| row | R²_COD | MAE | RMSE | Bias |
|---|---|---|---|---|
| ANCHOR, the paper model (3 seeds; checkpoints/paper/) | 0.8560 ± 0.0007 | 1.962 | 6.180 | −0.089 |
| ANCHOR-B01, the earlier model (3 seeds; checkpoints/anchor/) | 0.8540 ± 0.0004 | 1.995 | 6.219 | −0.084 |
| CMViT, checkpoint 924 | 0.8447 | 2.268 | 6.421 | +0.096 |
| CRYSTAL, as published | 0.8230 | 2.243 | 6.965 | −0.123 |
| NASA temporal fill | 0.8130 | 2.319 | 6.990 | +0.196 |
| plain Senseiver, no prior (3 seeds; this folder, 120 epochs) | 0.7197 ± 0.0049 | 2.655 | 8.492 | −0.600 |
| Senseiver retrained under ANCHOR's protocol (3 seeds; the paper's Senseiver row) | 0.7684 ± 0.0038 | 2.417 | 7.700 | −0.587 |
