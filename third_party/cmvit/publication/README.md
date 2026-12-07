# CMVIT-Publication

CMViT research code for reconstructing cloud-obscured nighttime lights (NTL) imagery with a masked autoencoder vision transformer. The included model uses current NTL imagery and an auxiliary temporal reference to reconstruct a single NTL channel.

## Repository contents

| File | Purpose |
| --- | --- |
| [`models_CMViT_final.py`](models_CMViT_final.py) | CMViT architecture, simulated cloud masking, reconstruction loss, and model factories. |
| [`main_train_scratch_CloudMask_ViT.py`](main_train_scratch_CloudMask_ViT.py) | Argument defaults, TIFF data loaders, training orchestration, loss logging, and checkpoint saving. |
| [`engine_train_scratch_CloudMask_ViT.py`](engine_train_scratch_CloudMask_ViT.py) | Per-epoch training and evaluation loops. |
| [`inference_CMViT.py`](inference_CMViT.py) | Shared checkpoint loading and two-channel reconstruction helpers used by both notebooks. |
| [`download_blackmarble.R`](download_blackmarble.R) | Configurable Black Marble downloads for a bounding box, date range, product, and variables. |
| [`util/`](util/) | Positional embeddings, learning-rate scheduling, gradient scaling, and checkpoint utilities. |
| [`TrainTest_mae.ipynb`](TrainTest_mae.ipynb) | Experimental data selection, training, checkpoint evaluation, and reconstruction visualization cells. |
| [`GetTestMetrics.ipynb`](GetTestMetrics.ipynb) | Model-loading and reconstruction helpers, plus a precomputed 30-day clear-average gap-filling baseline. |
| [`CMViT_NTL_final/checkpoint-924.pth`](CMViT_NTL_final/checkpoint-924.pth) | Included model checkpoint. |

## Model

The default factory, `models_CMViT_final.CMViT_NTL()`, accepts tensors shaped `(N, 2, 224, 224)`:

- Channel 0: current `DNB_BRDF-Corrected_NTL` imagery, with missing observations represented by `NaN`.
- Channel 1: auxiliary imagery, typically `Last_30_Clear_Average`. The decoder's auxiliary path assumes this channel has no missing values.

Both channels enter the encoder patch embedding. The auxiliary channel also has a separate embedding that is added directly to the decoder's patch tokens. The model masks patches containing missing primary observations and adds spatially smoothed random masking toward the requested mask ratio.

The default configuration uses 2 × 2 patches, an eight-layer encoder with embedding dimension 8, and a four-layer decoder with embedding dimension 32. Reconstruction loss combines brightness-weighted MSE on observed pixels in masked and unmasked regions, with weights of 0.9 and 0.1 respectively; missing target pixels are excluded.

Additional factories are `CMViT_NTL_wide` (decoder dimension 64, four layers), `CMViT_NTL_deep` (dimension 32, six layers), and `CMViT_NTL_wide_deep` (dimension 64, four layers). These configurations retain the original model implementation.

```python
loss, predictions, mask = model(images, mask_ratio=0.75, seed=33)
reconstruction = model.unpatchify(predictions)  # (N, 1, 224, 224)
```

The original model accepts `pixel_coord` and `norm_pix_loss`, but their corresponding optional logic is commented out; they do not change masking or loss.

## Environment

The Python modules require PyTorch, timm, NumPy, Matplotlib, and tifffile, with a torchvision version compatible with PyTorch for timm's imports. The notebooks additionally use Jupyter, pandas, and Matplotlib. Regression tests use pytest.

The original model uses a custom scaled-dot-product attention override and passes `qk_scale` to timm's `Block`. Use the model's original compatible timm environment; the locally installed timm 1.0.15 does not accept that argument. The surrounding training utilities use PyTorch's `torch.amp.GradScaler` and safe checkpoint-loading APIs. Supporting utilities are included in this repository.

Training uses automatic mixed precision on CUDA and full precision on CPU. An explicit CPU selection is respected; a CUDA request falls back to CPU when CUDA is unavailable. CUDA execution has not been validated by the CPU regression suite.

## Downloading Black Marble data

[`download_blackmarble.R`](download_blackmarble.R) uses the R package [`blackmarbler`](https://worldbank.github.io/blackmarbler/reference/bm_raster.html). It builds a rectangular WGS84 region directly from coordinates; no city name, country boundary, date range, credentials, or storage location is hardcoded.

Install the R dependencies once:

```sh
Rscript -e 'install.packages(c("blackmarbler", "sf", "terra"), repos="https://cloud.r-project.org")'
```

Obtain a NASA bearer token using the [package's authentication instructions](https://worldbank.github.io/blackmarbler/#bearer-token), and set `NASA_BEARER_TOKEN` in your environment or your user-level `~/.Renviron`. Keep credentials out of source files.

Set the shell variables below to your own values, then run:

```sh
Rscript download_blackmarble.R \
  --bbox "$WEST,$SOUTH,$EAST,$NORTH" \
  --start-date "$START_DATE" \
  --end-date "$END_DATE" \
  --product "$PRODUCT" \
  --variables "$VARIABLES" \
  --output-dir "$OUTPUT_DIR" \
  --region "$REGION_NAME"
```

| Input | Meaning |
| --- | --- |
| `WEST`, `SOUTH`, `EAST`, `NORTH` | Bounding coordinates in longitude/latitude degrees (EPSG:4326), with west < east and south < north. Split a region crossing the antimeridian into two requests. |
| `START_DATE`, `END_DATE` | Inclusive range in `YYYY-MM-DD` format. |
| `PRODUCT` | `VNP46A1` or `VNP46A2` for daily data, `VNP46A3` for monthly data, or `VNP46A4` for annual data. Monthly and annual downloads include every period touched by the date range. |
| `VARIABLES` | Comma-separated layer names for the selected product. For `VNP46A2`, choices include `DNB_BRDF-Corrected_NTL`, `Gap_Filled_DNB_BRDF-Corrected_NTL`, `Latest_High_Quality_Retrieval`, and `Mandatory_Quality_Flag`. |
| `OUTPUT_DIR`, `REGION_NAME` | Destination directory and a filesystem-safe label for this region. |

Add `--dry-run` to print the requested files without downloading, authenticating, or loading R packages. `Rscript download_blackmarble.R --help` lists all options.

Optional `--quality-flags "$FLAGS_TO_REMOVE"` passes comma-separated quality flags to `blackmarbler`; by default, no additional quality filtering is requested. Select flags appropriate to the product and collection you use. The [package reference](https://worldbank.github.io/blackmarbler/reference/bm_raster.html) documents product-specific flags. The same filter is applied to every requested variable, so download quality layers separately without this option if you need their original flag values. Temporal interpolation is disabled.

Output layout:

```text
OUTPUT_DIR/REGION_NAME/YEAR/VARIABLE/PRODUCT_VARIABLE_qflagFLAGS_tDATE.tif
OUTPUT_DIR/REGION_NAME/download_log.csv
OUTPUT_DIR/REGION_NAME/region_config.rds
```

Daily filenames use `YYYY_MM_DD`; monthly and annual filenames use `YYYY_MM` and `YYYY`. With no quality filtering, `FLAGS` is empty, giving `_qflag_t` as in the existing data layout. HDF5 tiles are cached under `OUTPUT_DIR/h5_tiles/PRODUCT/YEAR`, or a directory selected with `--cache-dir`.

Rerunning the same request checks each output file, skips readable GeoTIFFs, and retries missing or failed files. An existing year or variable directory does not skip its unfinished downloads. Each request has three wrapper attempts by default, with exponential delays; adjust `--max-attempts` and `--retry-delay` as needed. Failed requests are recorded in `download_log.csv`, and the command exits with a nonzero status if any remain. Output is written to a temporary file before being moved into place.

Complete tile coverage is required by default; `--allow-partial-tiles` permits incomplete coverage. A region's coordinates and tile policy are saved to prevent accidentally reusing its output for a different region. Use a new region label or output directory when those settings change.

The downloader exports geographic rasters at the package's output grid. Preparing aligned 224 × 224 training images and computing the auxiliary `Last_30_Clear_Average` layer are separate preprocessing steps; that temporal average is not a downloadable Black Marble product variable. Downloaded values are not normalized for the model by this script.

Validation covers argument parsing, date planning, retries, output handling, and resuming through offline tests. A live authenticated download has not been tested in the local environment, which lacks the R geospatial packages.

## Input data

Training data and preprocessing outputs are not included. Prepare a text file containing one primary TIFF path per line. The two-channel loader, `get_multilayer_dataloader`, locates the matching auxiliary image by replacing both the directory and filename layer name:

```text
/data/Columbus/2020/DNB_BRDF-Corrected_NTL/VNP46A2_DNB_BRDF-Corrected_NTL_qflag_t2020_01_01.tif
/data/Columbus/2020/Last_30_Clear_Average/VNP46A2_Last_30_Clear_Average_qflag_t2020_01_01.tif
```

Only the primary path belongs in the input list. Each pair must contain matching 224 × 224 rasters. Missing files and incompatible shapes are skipped. Both channels are normalized using `(image - global_mean) / global_std`, preserving NaNs. The notebook uses:

```python
global_mean = 7.006749153137207
global_std = 17.97350311279297
```

The loader places the first `args.num_train` valid pairs in the training set and the remainder in the test set, without shuffling. Choose the list order and split deliberately; empty splits are rejected. All images are loaded into memory, and both loaders use `args.batch_size`. Auxiliary images must be finite; primary images may contain NaNs but not infinities.

`get_dataloader` is a compatibility entry point for the same two-channel loader. `TrainTest_mae.ipynb` references an external `masked_patch_summary_Columbus.csv` with `file_path` and `num_masked_patches` columns to prepare its file list. Set notebook data paths and the training split before running.

## Training workflow

Use the two-channel loader and pass the model module to `main`, or omit that argument to use `args.model_source` (default: `models_CMViT_final`). The training module provides functions rather than a standalone command-line entry point.

```python
import models_CMViT_final
from main_train_scratch_CloudMask_ViT import (
    get_args_parser,
    get_multilayer_dataloader,
    main,
)

args = get_args_parser().parse_args([])
args.model = "CMViT_NTL"
args.num_train = 2176  # Adjust to your dataset; leave samples for testing.
args.global_mean = 7.006749153137207
args.global_std = 17.97350311279297
args.output_dir = "./CMViT_NTL_results"
args.device = "cuda:0"

train_loader, test_loader = get_multilayer_dataloader(args, "file_paths.txt")
loss_history = main(args, train_loader, test_loader, models_CMViT_final)
```

Parser defaults include 5,000 epochs, batch size 32, mask ratio 0.75, AdamW learning rate `1e-4`, weight decay 0.05, and 15 warmup epochs. Adjust these before starting an experiment. The parser also provides the normalization defaults shown above. Model factories passed to `main` must accept `img_size` and `norm_pix_loss` keyword arguments.

Training writes `losses.txt` with epoch, training loss, test loss, and learning rate, and saves checkpoints every 25 epochs and at the final epoch. New runs overwrite `losses.txt`. Setting `args.resume` restores model, optimizer, and scaler state, continues from the next epoch, and appends to an existing log. Evaluation runs without gradients, and gradient accumulation includes the final partial group.

## Checkpoint evaluation

The included checkpoint is located at `CMViT_NTL_final/checkpoint-924.pth`. Its weights and positional embeddings are compatible with the default model, and checkpoint loading is strict.

```python
from inference_CMViT import prepare_model, run_one_image

model = prepare_model(chkpt_dir="CMViT_NTL_final/checkpoint-924.pth")
# image: normalized (224, 224, 2) array or tensor; primary NaNs are preserved.
original, masked, prediction, filled = run_one_image(image, model, mask_ratio=0.75)
```

`run_one_image` always expects two input channels; there are no `twoin` or `twoOut` switches. All four returned images are CPU tensors shaped `(H, W, 1)`. `filled` replaces only missing primary pixels, preserving every observed primary value. `reconstruct_image` additionally returns the scalar loss. Inference uses the model's device, disables gradients, and temporarily switches to evaluation mode.

`GetTestMetrics.ipynb` provides these reconstruction helpers and a 30-day clear-average baseline; it does not contain a complete aggregate metrics pipeline. `TrainTest_mae.ipynb` provides training, visualization, and checkpoint loss evaluation using the shared helpers.

Run the regression suite from the repository root:

```sh
python -m pytest -q tests
```

Model integration tests skip with an explicit reason when the installed timm API is incompatible with the original model. Tests of the surrounding loaders, training loops, and baseline helpers run independently.
