# Raw VNP46A2 download (CMViT team's script)

`Download Template.R` is the R script the CMViT team used to download the daily VNP46A2 tiles
with the `blackmarbler` package (variables `DNB_BRDF-Corrected_NTL`,
`Gap_Filled_DNB_BRDF-Corrected_NTL`, `Latest_High_Quality_Retrieval`, `Mandatory_Quality_Flag`)
for a city's bounding box, 2012–2025. Our `data_products/` were built from the tiles it
produced (docs/DATA.md). Most readers do not need it: the derived arrays are in the Zenodo
record.

**Credentials.** The script reads a NASA Earthdata Login from the environment and stops if it
is missing. No credential is stored in this repository:

```bash
export EARTHDATA_USER=<your Earthdata username>   # free account at https://urs.earthdata.nasa.gov
export EARTHDATA_PASS=<your Earthdata password>
Rscript "third_party/cmvit/download/Download Template.R"
```

or put `EARTHDATA_USER=...` and `EARTHDATA_PASS=...` lines in `~/.Renviron`. Edit `tmp_dir`,
`dirname_base`, `city` and `coords` near the top and bottom of the script for your machine and
city.

**Provenance.** The script is copied from the CMViT repository (REU-2025-Orry-main, CC BY-NC 4.0).
The plain-text Earthdata username and password in the original were replaced by the two
environment variables (`../PROVENANCE.json`). In the public copy the two lab folders `tmp_dir` and
`dirname_base` are the placeholders `<TMP_DIR>` and `<NTL_ROOT>`, and the sign-up link in the
comment points to the Earthdata Login page.
