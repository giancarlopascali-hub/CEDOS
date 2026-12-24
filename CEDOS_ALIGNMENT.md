# CEDOS local source alignment

CEDOS is a new app in this project folder. Its base was copied from committed TransEDOS revision `0af60b40885e3ad78d87c8157625677e8762a5ba`, aligned to EDOS foundation `6af1c9e5ea48ac4ca08799c83d5ab72c5748a7b7`. The Auto-owned layer comes from AutoEDOS revision `4aabb13bbbc474092d0774e07f660667334f4ec1`. No original EDOS-family checkout is modified by this local build.

The six shared numerical and parser files in `alignment/cedos_core.sha256` retain their upstream baselines. The same manifest pins the CEDOS builds of BO, TransBO and SA plus the common Global Success calculation. Run `python alignment/check_cedos_core.py` to verify all ten files.

CEDOS adds scoring extensions to the BO and SA files from the locked EDOS foundation. They are listed under `shared_with_extensions` so an upstream sync preserves the CEDOS changes. The BO changes cover optional Global Success validation after suggestion selection and the outcome estimator. The CEDOS TransBO change for Global Success is confined to estimation. The SA analysis uses complete experiments for the combined response, and SA estimation preserves numeric objectives with missing cells. BO acquisition, proposal generation, prior weighting and objective constraints retain their existing implementations.

The starting point for earlier TransBO acquisition changes is CEDOS commit `cc618f9`, with normalized SHA-256 `e2e9406889e31cf1384e244af59fe0be3085258bcffadc6a0fe43769977c53c7`. The standard BO acquisition policy and browser recommendation helper match [EDOS revision 5601e39](https://github.com/giancarlopascali-hub/EDOS_opt/blob/5601e3946f1df585241fae877067e414801f9607/src/core/bo_policy.py).

## CEDOS-owned changes

| Area | Local change |
|---|---|
| Application entry | Register one Auto bridge beside the TransEDOS API; use CEDOS identity and a local port. |
| Module shell | Add Auto and TransBO visibility toggles, one active optimizer, and revision-based invalidation of stale suggestions. Only TransBO displays P. SA treats Prior columns as ordinary features with independent analysis settings. Turning TransBO off converts P columns to F for BO. Turning it back on restores untouched Prior roles and targets. |
| Setup CSV browser flow | Keep the common parser and schema; add preview, cross-module/prior guards, campaign timing guards, and cache invalidation. |
| Auto orchestration | Support DoE start or direct active-optimizer start; dispatch BO/TransBO through their existing background-job APIs; merge identified measured results. |
| IMEX exchange | CEDOS-IMEX sends selected features and accepts measured objectives in proposal order over folders, serial, network and USB. Batch acknowledgements make retries safe. Measurements are matched in file order and blank cells are retained. |
| BO and TransBO UI | Offer EI/LCB consistently. The transfer route translates LCB to the source UCB utility path when Priors are active. With No Re-evaluation enabled, CEDOS checks proposals against the current dataset and the proposed batch. TransBO reports partial batches and supports per-objective fit statistics for partially measured datasets. Numerical feature constraints require standard BO. |
| TransBO proposal scoring | TransBO uses the EDOS BO method-selection policy for Auto, qLogNEHVI, qLogNParEGO and Scalarized qLogEI, with the same restrictions on objective importance. Its transfer models use prior-weighted observations. Weighted improvement uses a measured baseline when available and a noisy baseline for disjoint observations. Hypervolume uses each objective’s observed range. Run diagnostics record how proposals were generated. |
| TransBO predictive validation | An optional five-fold refit uses each objective's measured training rows and their original observation-noise estimates. The results panel shows held-out and in-sample statistics separately. |
| BO visualization | Clear completed progress graphics before rendering contour and 3D plots, and keep visualization selections out of setup invalidation. |
| BO and TransBO trends | Show measured points and best-so-far steps following each goal; offer a weighted global trend against a fixed, inspectable reference. TransBO can display all history or current Prior matches using the optimizer eligibility functions before the GP training cap. The same reference applies to estimators, SA and Auto stopping. Reset is available between campaigns. |
| Local operation | Add a Python environment, launcher, source metadata and CEDOS guide. HF and standalone packaging follow local acceptance. |

`TRANSEDOS_SOURCE_README.md` preserves the original base app's README for reference. It describes TransEDOS, while `README.md` describes this CEDOS build.
