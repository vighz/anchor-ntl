# Data

## Getting the data

The derived arrays are not in git (about 24 GB). They are archived, with the paper's weights,
in one Zenodo record (DOI to be added; the planned archives are listed below). Each archive unpacks to repository-relative paths, so download it
into a clone of this repository, unzip it, and check the checksums:

```bash
cd anchor-ntl
for z in A_checkpoints B_benchmark_masks C_test_indices D_prior_banks_columbus F_input_fields_columbus; do
    unzip -n "$z.zip" && sha256sum -c "$z.SHA256SUMS"
done
```

| archive | what the paper model needs it for |
|---|---|
| A checkpoints | `checkpoints/paper/` (also in git) |
| B benchmark masks | `frozen/`: Benchmark A masks (`track_a/`), Benchmark B sets (`evalset_*`) |
| C test indices | `data_products/fields/<city>/{split_idx.json, frame_dates.txt}` |
| D prior banks, per city | `data_products/priors/<city>__columbus/p_mean30_strict.npy` (P30) and `ANCHOR_improved/cache/priors/<city>_last30.npy` (the same-input variant's prior) |
| F input fields, per city | `data_products/fields/<city>/{data,mask}.npy`, `meta.json`, `city_norm.json`, `last30_test.npy`, `data_products/qf_<city>.npz` |
| G optional | `p_std30_strict.npy` and fallback tiers; read only by the earlier B01 model |

For Columbus only, A + B + C + Columbus's D and F are 3.27 GB.

## Rebuilding from the raw tiles (optional)

The raw product is NASA's VNP46A2 Collection 1 (DOI 10.5067/VIIRS/VNP46A2.001), downloaded per
city with the CMViT team's script `third_party/cmvit/download/Download Template.R`. It needs a
free NASA Earthdata Login, read from the environment; no credential is stored anywhere in this
repository:

```bash
export EARTHDATA_USER=<your Earthdata username>     # free account at https://urs.earthdata.nasa.gov
export EARTHDATA_PASS=<your Earthdata password>
Rscript "third_party/cmvit/download/Download Template.R"
```

`configs/global.yaml: data_roots` then points at the downloaded GeoTIFFs, and the builders in
the table below write `data_products/`. Never commit a `.netrc`, `.Renviron` or token file
(`.gitignore` blocks the usual names).

## What is in `data_products/`

Both ANCHOR models (the paper model and B01) read only `data_products/` (git-ignored, about
20 GB) and, for the same-input variant, `ANCHOR_improved/cache/priors/`.

| path | content | built by |
|---|---|---|
| `fields/<city>/data.npy` | (T, 224, 224) float32: radiance -> log1p -> min-max to [0, 1] (Columbus constants) | `python -m anchor_ntl.eval.track_a_zeroshot build-fields --cities <city>` |
| `fields/<city>/mask.npy` | (T, 224, 224) bool: valid (finite, clear) radiance | same |
| `fields/<city>/meta.json` | `log_lmin`, `log_lmax` of the normalisation | same |
| `fields/<city>/frame_dates.txt` | one date per frame | same |
| `fields/<city>/split_idx.json` | train / val / test frame indices (CMViT-window split) | same |
| `fields/<city>/last30_test.npy` | NASA's shipped 30-night mean for the test frames (CMViT's second input, the NASA baseline) | same |
| `priors/<city>__columbus/p_mean30_strict.npy` | (T, 224, 224) float32: mean of each pixel's last 30 clear nights strictly before t | `python -m anchor_ntl.priors.strict_bank --cities <city> --meta columbus` |
| `priors/<city>__columbus/p_std30_strict.npy` | their standard deviation | same |
| `qf_<city>.npz` | quality-flag layers (cloud, snow, lunar) | `python -m anchor_ntl.data.extract_qf` |
| `crystal/columbus_stack.npz` | CRYSTAL's inputs for the Columbus test window: daily radiance, quality flag, gap-filled layer and class maps, 2023-03-01 .. 2025-01-31 | copied from `fusion-prior-ablation-ntl/data/crystal_stack.npz` (built by its `scripts/build_crystal_stack.py`) |

For Columbus, `fields/columbus/{data,mask}.npy`, both prior arrays and the split indices were
verified bit-identical (2026-10-21) to the files the published ANCHOR checkpoints were trained
on (`columbus_ntl/cache/`, `dual-encoder-senseiver-ntl/data/`,
`fusion-prior-ablation-ntl/data/cmvit_split.json`).

The test masks are frozen: `frozen/track_a/masks_test_<city>.npz` (packed 112 x 112 patch masks,
CMViT's generator, seeds 33..82). Never regenerate them in place.

## Paper-model extras

| path | content | built by |
|---|---|---|
| `ANCHOR_improved/cache/priors/<city>_last30.npy`, `_frames.npy`, `_last30.json` | NASA's 30-observation composite (linear mean of the last 30 nights with `Mandatory_Quality_Flag` = 0 strictly before t) for every frame, in the transformed space; equals `fields/<city>/last30_test.npy` exactly on the test frames | `python ANCHOR_improved/scripts/build_last30_prior.py --city <city>` (needs rasterio and the raw GeoTIFFs) |

Set `ANCHOR_IMPROVED_CACHE=/some/path` to keep that cache outside the repository.
