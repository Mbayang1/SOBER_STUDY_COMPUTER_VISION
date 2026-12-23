# Thermal Facial Regions Under a Drinking Protocol (Patras SOBER-DRUNK Re-Evaluation)

Strictly subject-independent, control-benchmarked re-evaluation of the University of Patras **SOBER-DRUNK** thermal facial database (`649` TIFF stacks, `41` participants).

## Key Findings
- **Data & Pixel Audit:** Identified duplicate/misfiled stacks (`S10`, `S13/S14`), bottom zero-padding (`rows 122–127`), a shifted `~8083–8384` sensor band (`S11–S14`), pervasive per-frame auto-ranging (`0–247`), and monotonic whole-image drift across sessions (`p < 0.001`).
- **Blinded Segmentation Validation (`24` subjects, `72` unique stacks):** Frozen Otsu segmentation achieved `0.896` median Dice (`5th percentile = 0.835`) with **`100%` (`72/72`) containment** of all manual eye, nose, and mouth polygons across development and held-out test splits.
- **Non-Overlapping Parcellation:** Replaced overlapping fixed-frame boxes (`33.6%` overlap) with mask-relative `0%`-overlap anatomical regions (`anat_4_classic`, `anat_5`, `anat_6_jaw`).
- **Out-of-Sample Classification & Controls:** Under Leave-One-Subject-Out CV, `anat_4_classic` reaches `0.702–0.722` ROC AUC across `Primary (N=35)`, `SensA (N=39)`, and `SensB (N=34)`, exceeding `CONTROL_whole_image` (`0.604` LOSO; `ΔAUC +0.106 to +0.114`), whereas intensity clustering without spatial anatomy collapses to chance (`0.538` GKF5, `p = 0.248`). Note that on the 5-fold split, `ΔAUC` vs. `CONTROL_whole_image` crosses zero (`-0.04..+0.16`), and fixed session timing remains confounded with drift.
- **Region Localization:** Signal is carried exclusively by the **eyes** (`0.707` alone) and **nose** (`+6.41` relative warming, `p = 0.0051`; relative dispersion `-0.205`, `p = 0.0001`), while the `0–247` ceiling induces a mathematical downward relative shift in the periorbital region (`-5.34`, `p = 0.0002`).

## Repository Structure
- `scripts/01_inventory.py` – `05_make_face_manifest.py`: SHA-256 inventory, manifest parsing, visual contact sheet, and cohort rules.
- `scripts/06_pixel_audit.py` – `09_make_temporal_means.py`: Zero-padding map, auto-range audit, and cropped `122×160` temporal means.
- `scripts/10_prepare_annotation.py` – `15_polygons_to_masks.py`: Blinded dev/test split, polygon normalization, QA checks, and mask rasterization.
- `scripts/regions_lib.py`, `16_score_segmentation.py`, `17_build_and_compare_regions.py`, `17b_frozen_test_check.py`: Segmentation evaluation and parcellation alignment.
- `scripts/11_baseline_with_controls.py`, `18_final_classification.py`, `19_region_importance.py`: Participant-grouped CV, controls, bootstrap CIs, permutation tests, and region importance.
- `scripts/20_make_figures.py`, `21_demo_app.py`, `22_live_walkthrough_demo.py`, `scripts/md_to_pdf.py`: Non-biometric figures, local FastAPI demo, standalone CLI walkthrough demo, and PDF generator.
- `figures/fig1`–`fig4`: Non-biometric summary figures.
- `REPORT.md` / `REPORT_PROFESSOR.md`: Full technical and academic reports.

## Biometric Privacy & Data Access
Original thermal TIFFs, temporal mean arrays, manual masks, and filename manifests are excluded from this repository to protect participant privacy. To reproduce from a local copy of the SOBER-DRUNK archive, place the extracted TIFFs under `data/working/original/` and run scripts `01` through `20` in sequence.