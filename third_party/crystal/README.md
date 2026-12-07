# CRYSTAL reference copy

Source: `REU-2025-Orry-main/CRYSTAL_Code/` (CC BY-NC 4.0, `LICENSE`), unmodified except that the
example data paths in `apply_crystal.py` are placeholders in the public copy, plus our
runner from `fusion-prior-ablation-ntl/`. sha256 in `PROVENANCE.json`. Not imported:
`anchor_ntl/methods/registry.py::_crystal` loads the workspace original.

| file | what it is |
|---|---|
| `crystal.py` | the CRYSTAL algorithm (class map, similar-pixel search, temporal smoothing) |
| `apply_crystal.py` | the authors' driver; its parameters are the ones we use: `input_imgs_n=5`, `similar_pix_num_min=7`, `max_windowsize=0.3`, class map `ts_cluster=3`, `NTL_cluster=4` |
| `Instruction_CRYSTAL.docx` | the authors' instructions |
| `our_runner/build_crystal_stack.py` | builds `data_products/crystal/columbus_stack.npz` (radiance, quality flags, brightness) from the Columbus data |
| `our_runner/crystal_cmvit_pub.py` | scored the reference rows on OSC (8 CPU jobs): CMViT's 171 nights x 50 masks, withheld pixels set to NaN and marked "to estimate" |

Two variants, identical except for which nights CRYSTAL may draw on:

* `published`: the authors' setup, a calendar-year stack around the target night, so the
  reference images may be **later** nights (`uses_future`). R²_COD 0.8230.
* `pastonly`: the 365 days ending at the target night; same information as CMViT and ANCHOR.

CRYSTAL leaves pixels it cannot match unfilled, so it is scored on the pixels it fills
(`coverage` column), with no fallback. About 86 CPU-seconds per case. Requirements:
`rasterio`, `scikit-learn`, `tsmoothie`, `tqdm` (`earthpy` only for the driver's plots).
