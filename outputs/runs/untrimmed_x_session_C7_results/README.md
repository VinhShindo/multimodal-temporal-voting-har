# C7 MMAct organized results

Metric conventions:
- `trainer_*`: per-valid-token metrics from `09_train_feature_fusion.py` summary.json.
- `evaluator_*`: window/clip-level metrics from `11_eval_feature_fusion_robustness.py`.
- All runs are seed 42 and use the MMAct `x_session_untrimmed_boundary_v2` validation split.

Folders:
1. `01_C7_original`: C7 baseline.
2. `02_C7_modality_dropout`: C7-MD with 20% one-modality-per-sample dropout.
3. `03_C7_pairwise_RGB_Skeleton_RS`: RGB + Skeleton pairwise C7.
4. `04_C7_pairwise_RGB_IMU_RI`: RGB + IMU pairwise C7.
5. `05_C7_pairwise_Skeleton_IMU_SI`: Skeleton + IMU pairwise C7.

Aggregate CSV:
- `00_C7_run_summary.csv`: trainer and clean evaluator metrics for all five runs.
- `01_Unimodal_multimodal_C7.csv`: RGB/Skeleton/IMU-only and C7 full-model performance.
- `02_C7_MD_vs_original.csv`: C7 vs C7-MD robustness comparison with percentage-point improvement.
- `06_C7_pairwise_robustness.csv`: combined RS/RI/SI robustness evaluator conditions.

Each run subfolder contains `run/summary.json`, `run/robustness_results.csv`, `run/config.yaml`, `run/log.txt`, and `run/best.pt`. The original C7 source folders have been left with no result files outside this archive.
