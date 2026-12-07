# CMViT manuscript — check of the plan's page references and protocol claims

Source: the CMViT manuscript PDF (`configs/global.yaml: cmvit_manuscript`, `<CMVIT_MANUSCRIPT_PDF>`)
(read-only; 58 PDF pages; page numbers below are the manuscript's own printed page numbers,
which equal the PDF page index). Text layer extracted with `pdftotext -layout` to
`reports/_src/cmvit_manuscript.txt` (gitignored); every claim below was located by search
and read in context.

| # | Plan claim (as cited) | Manuscript says | Page(s) | Verdict |
|---|---|---|---|---|
| 1 | Three ablations vs three external baselines, p.19–23 | spatial-only, random-mask, unweighted-loss; NASA temporal, Hao et al. two-step, CRYSTAL | 19–23 | match |
| 2 | Paired Columbus protocol: 171 dates × 50 masks @ 75 % (p.20–27) | "171 test dates from 2024–2025, each evaluated under 50 synthesized cloud patterns" | 20, 22 (Fig. 5 caption), 24 | match |
| 3 | CRYSTAL: 156 dates, one mask, single seed, ~74–78 % filled (p.20–27) | "single seed across 156 test set days in 2024", one pattern per date; median 77.6 % per date, 74.07 % of all withheld pixels | 23 | match |
| 4 | Six-scene protocol scored on shared pixels, "% Rec." (p.20–27) | Table 2: six scenes, metrics on the intersection of pixels all three methods reconstructed, "% Rec." column | **33–34** | **page mismatch** (cited 20–27) |
| 5 | Columbus only, seed 42, 5,000 epochs, ~48 h on an RTX 4090 (p.13–18) | seed 42, 5,000 epochs, ~48 h: p.18; hardware (i9-10980XE + RTX 4090, inference on CPU): p.47 | 18, **47** | **partial** — hardware is on p.47 |
| 6 | Other cities zero-shot; Paris/Phoenix/Xi'an fine-tuned (p.13–18) | stated | 13, 14, 16 | match |
| 7 | R² = 1 − SSE/SST, NRMSE = RMSE/µ city mean | eq. 13–14; µ = city mean over scenes with < 80 % missing | 19 | match (page 19; the plan's adjacent citation is p.18–19) |
| 8 | Synthetic masking is an "optimistic estimate" (p.18–19) | "Reported accuracy should accordingly be read as an optimistic estimate" | 19 | match |
| 9 | Headline Columbus medians 0.845 / 0.814 / 0.808 (p.20–21) | CMViT 0.845, NASA 0.814, Hao 0.808 (Fig. 5 protocol, R² = COD) | 20–21 | match |
| 10 | Table 4 zero-shot medians 0.81–0.86 (p.45) | DFW 0.81 … Phoenix/Xi'an 0.86 | 45 | match |
| 11 | NASA fill = mean of 30 most recent HQ observations (p.14–15) | stated on p.3 and p.14 (cites the Black Marble UG [27]) | 3, 14 | match (also p.3) |
| 12 | Hao Bi-LSTM stage "rarely invoked" (p.21) | "the Bi-LSTM refinement stage is rarely invoked"; Hao uses dates before AND after t; re-implemented, no public code | 21 | match |
| 13 | CMViT X(2) is a strict < t 30-observation mean | "30 most recent high-quality, clear-sky observations prior to the target date"; dates with < 30 prior clear obs excluded | 14 | match |
| 14 | Masks: smoothed-noise patch masks re-seeded per epoch; "kernel and noise distribution unreported" | re-seeded each epoch (p.18); noise field "convolved with a uniform averaging kernel" (p.10) — kernel TYPE is reported, kernel SIZE (11 in code) and the noise distribution (uniform in code) are not | 10, 18 | **partial** — kernel type is reported |
| 15 | Split chronological near the 2023/24 boundary, tuned to batch size | stated; counts Columbus 2,176/171, Phoenix 3,072/283, Xi'an 2,144/205, Paris 1,792/135 | 16 | match |
| 16 | Forward pass on 6 scenes, CPU, mean 0.185 s (p.46) | 0.173–0.207 s, mean 0.185 s; "inference was performed on the CPU" | 46–47 | match (CPU statement on p.47) |
| 17 | 55/65/75 % sweep on Columbus 13 Oct 2024 | Fig. 9 | 29 | match |
| 18 | 115-scene "< 20 % originally missing" filter, 10 realizations per level | Table 1, "115 Columbus test scenes … (12 March 2024 to 30 January 2025)" | 27–28 | match — and this table fixes the Columbus test window start at **2024-03-12** |
| 19 | Fig. 10 dates: Cairo 10 May, Columbus 17 Aug, Paris 20 Aug, Xi'an 7 Feb, DFW 13 Aug, Phoenix 2 Oct 2024 | Fig. 10 labels 2024-230 (Columbus), 2024-233 (Paris), 2024-38 (Xi'an), 2024-226 (DFW), 2024-276 (Phoenix); Table 2 Cairo 10 May 2024 | 32, 34 | match |
| 20 | Fig. 8 native-cloud dates | Fig. 8 shows day-of-year labels 2024-232, -353, -360, -333 (and others); the text layer does not preserve the city ↔ date mapping | 26 | **unverifiable from text** — exclude every Fig. 8 day-of-year in every city when choosing figure scenes |
| 21 | Landmarks Bell Tower / OSU stadium; Xi'an CNY 2023; Columbus derecho 2022 | present | 38–44, 48 | match |

**Additional manuscript facts that matter for this protocol (not in the plan):**

* p.16 + p.28: the released checkpoints' training sets extend into early 2024 (see
  `CMVIT_CHECKPOINTS.md`).
* p.16: "scenes with more than 75 % missing 2 × 2 patches are excluded from the training set".
* p.13: ~0.47° boxes per city; the GeoTIFFs on disk are 224 × 224 px at 15″ = 0.933°,
  i.e. the tiles are ~0.93° on a side, not 0.47°. (Either the manuscript's 0.47° is a
  half-width or it is wrong; the released model's 224 × 224 input fixes the grid.)
