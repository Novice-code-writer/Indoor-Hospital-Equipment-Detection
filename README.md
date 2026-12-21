# Code File Index

| Relative Code Path | Function | Purpose |
| --- | --- | --- |
| `experiment.py` | Project command entry point | Run data preparation, training, evaluation, tracking, and supplementary table workflows |
| `experiments/scripts/prepare_data.py` | Prepare datasets and annotations | Build training inputs and handle zero-area annotations |
| `experiments/scripts/prepare_half_dataset.py` | Select a half-size training subset with a fixed seed | Create image lists for training-size comparisons |
| `experiments/scripts/audit_dataset.py` | Audit datasets and labels | Report classes, annotations, and split checks |
| `experiments/scripts/hospital_models.py` | Define modified detectors and trainers | Implement additional detection layers, feature fusion, attention, and loss modules |
| `experiments/scripts/train.py` | Train the baseline detector | Save training configurations, weights, and logs |
| `experiments/scripts/ablation_worker.py` | Train a specified ablation configuration | Produce training and validation outputs for one architecture variant |
| `experiments/scripts/matched_detection_worker.py` | Compare detectors under matched data conditions | Train the baseline and evaluate on a fixed test set |
| `experiments/scripts/evaluate.py` | Evaluate detector checkpoints | Export aggregate and per-class detection metrics |
| `experiments/scripts/torch_path_compat.py` | Support checkpoint paths containing Chinese characters | Read and write checkpoints through Unicode paths on Windows |
| `experiments/scripts/data_processing/area_weights.py` | Compute weights from annotation areas | Examine area-weight allocation across target scales |
| `experiments/scripts/losses/area_difficulty.py` | Compute joint area and difficulty weights | Compare loss-weighting rules |
| `experiments/scripts/losses/numerical_head.py` | Define a numerical prediction head | Compute weighting and gradient comparison records |
| `experiments/scripts/response_models/weighting_controls.py` | Generate numerical weighting comparisons | Analyze area weights, sample difficulty, and gradient contributions |
| `experiments/scripts/response_models/background_controls.py` | Compute background-weighting comparisons | Analyze background terms and local weighting effects |
| `experiments/scripts/response_models/augmentation_controls.py` | Record image and annotation transformations | Check target-area and weight changes after augmentation |
| `experiments/scripts/response_models/detector_responses.py` | Generate parameterized detector responses and evaluate box records | Provide shared computations for candidate-box comparisons |
| `experiments/scripts/response_models/component_ablation.py` | Build candidate-box comparisons for component combinations | Analyze response differences across detector component configurations |
| `experiments/scripts/response_models/external_methods.py` | Build parameterized comparison inputs for different methods | Compare method configurations and candidate-box responses |
| `experiments/scripts/response_models/training_budget.py` | Compute training-size and seed responses | Analyze sensitivity to training size and seed settings |
| `experiments/scripts/response_models/video_conditions.py` | Generate trajectories and candidate-quality conditions | Analyze tracking outputs under different video conditions |
| `experiments/scripts/response_models/revision_scenarios.py` | Assemble supplementary analysis inputs and records | Organize response, timing, and precision computations for supplementary tables |
| `experiments/scripts/tracking/candidate_replay.py` | Replay candidate-box association | Compute tracking and region metrics from fixed inputs |
| `experiments/scripts/tracking/holdout.py` | Build source-image holdout comparisons | Examine source separation and candidate-quality effects |
| `experiments/scripts/tracking/diversity.py` | Compute geometry and observation variations | Analyze input-diversity effects on association |
| `experiments/scripts/tracking/thresholds.py` | Evaluate threshold combinations | Analyze detection and track-initialization threshold sensitivity |
| `experiments/scripts/tracking/attribution.py` | Collect tracking-stage counts and HOTA components | Analyze detection coverage, association, and stage losses |
| `experiments/scripts/tracking/region_boundaries.py` | Perturb region boundaries and reassess events | Analyze region-assignment and event-count sensitivity |
| `experiments/scripts/tracking/precision_sensitivity.py` | Perturb scores and coordinates before replay | Analyze numerical-precision effects on tracking outputs |
| `experiments/scripts/evaluation/dataset_reliability.py` | Audit splits and perform paired bootstrap analysis | Quantify uncertainty in fixed prediction results |
| `experiments/scripts/analysis/resource_budgets.py` | Compute parameter, computation, and weight-storage budgets | Summarize resource-cost comparisons |
| `experiments/scripts/analysis/revision_tables.py` | Consolidate supplementary analysis results | Organize computations into consistent table data |
| `experiments/scripts/reporting/weighting_results.py` | Summarize weighting comparison records | Export weight, gradient, and metric tables and figures |
| `experiments/scripts/reporting/background_results.py` | Summarize background-weighting records | Export background comparison tables and figures |
| `experiments/scripts/reporting/augmentation_results.py` | Summarize image and annotation augmentation records | Export augmentation comparison results |
| `experiments/scripts/reporting/component_results.py` | Summarize component-ablation records | Export aggregate, per-class, and per-scale comparisons |
| `experiments/scripts/reporting/external_results.py` | Summarize candidate-box comparisons across methods | Export comparison metrics and validation results |
| `experiments/scripts/reporting/tracking_comparison.py` | Summarize tracking comparisons | Export tracking figures, result tables, and statistical descriptions |
| `experiments/scripts/reporting/export_tables.py` | Invoke the Excel export workflow | Export existing table data to workbooks |
| `experiments/scripts/reporting/export_revision_tables.mjs` | Generate supplementary Excel tables | Write table data and apply workbook formatting |
| `experiments/scripts/reporting/repair_source_workbooks.mjs` | Update workbook cells using a predefined plan | Apply source and metadata corrections |
| `experiments/scripts/reporting/complete_material_metadata.mjs` | Complete materials-workbook metadata | Update designated cells and formatting |
| `experiments/scripts/shared/revision_paths.py` | Define shared file paths | Provide consistent input and output locations |
| `experiments/scripts/shared/table_io.py` | Provide CSV and JSON input/output utilities | Standardize table records and descriptors |
| `experiments/scripts/shared/table_registry.py` | Register table, code, and record mappings | Locate files for consolidation, export, and verification |
| `experiments/scripts/workflows/revision_tables.py` | Coordinate supplementary table construction and verification | Run the data workflows for Tables 14-26 |
| `experiments/scripts/workflows/additional_tables.py` | Coordinate calculations for Tables 24-26 | Organize resource, video-condition, and precision analyses |
| `experiments/scripts/verification/revision_tables.py` | Verify supplementary table data | Check consistency among CSV records, export data, and Excel values |
| `experiments/scripts/verification/finalize_tables.py` | Invoke read-only table verification | Preserve the original table-check command entry point |
| `experiments/scripts/verification/weighting_example.py` | Verify weighting comparison records | Check vectors, metrics, and pairing relationships |
| `experiments/scripts/verification/layout_integrity.py` | Check code layout and protected files | Verify module imports and file integrity |
| `experiments/scripts/verification/completion_integrity.py` | Verify a predefined revision batch | Check citation order, edit scope, and experimental-content integrity |
| `experiments/closed_loop_20261026/common_local.py` | Provide shared controlled-workflow utilities | Standardize inputs, paths, and record handling |
| `experiments/closed_loop_20261026/audit_inputs.py` | Audit controlled-experiment inputs | Check datasets, checkpoints, and input files |
| `experiments/closed_loop_20261026/inspect_assets.py` | Inspect existing experiment assets | Locate available checkpoints, datasets, and records |
| `experiments/closed_loop_20261026/prepare_controlled.py` | Prepare and freeze controlled evaluation conditions | Record samples and protocols before inference |
| `experiments/closed_loop_20261026/check_protocol.py` | Check the experiment protocol | Verify controlled-workflow settings and constraints |
| `experiments/closed_loop_20261026/run_controlled.py` | Run controlled detection and association | Export inference results under fixed conditions |
| `experiments/closed_loop_20261026/run_deployment.py` | Run deployment-configuration comparisons | Collect records for different deployment settings |
| `experiments/closed_loop_20261026/build_reports.py` | Summarize controlled-experiment records | Generate result reports and summary tables |
| `experiments/closed_loop_20261026/plot_evidence.py` | Plot controlled-experiment results | Display metrics, condition differences, and run results |
| `experiments/openrobocare_tracking/camera2_prepare.py` | Prepare Camera2 clips and regions | Freeze video windows and region polygons |
| `experiments/openrobocare_tracking/camera2_run.py` | Run Camera2 inference and timing | Record CPU, GPU, and configuration-specific outputs |
| `experiments/openrobocare_tracking/camera2_reports.py` | Summarize Camera2 run records | Export clip-screening and device-timing reports |
| `experiments/openrobocare_tracking/experiment_20261020_A4/common.py` | Provide shared video-tracking utilities | Standardize video, detection, and result-file handling |
| `experiments/openrobocare_tracking/experiment_20261020_A4/run_tracking.py` | Run A4 detection and class-specific ByteTrack tracking | Export video detections and trajectory records |
| `experiments/openrobocare_tracking/experiment_20261020_A4/functional_tracking.py` | Analyze region-tracking functionality | Summarize trajectories, regions, and equipment events |
| `experiments/openrobocare_tracking/experiment_20261020_A4/trackeval_bridge.py` | Convert tracking evaluation formats | Adapt class-specific equipment records for TrackEval |
| `experiments/paper_chapter4/plot_results.py` | Plot archived results | Reproduce manuscript result figures |
| `experiments/scripts/documentation/reference_sources.py` | Retrieve primary bibliographic records | Verify references and source information |
| `experiments/scripts/documentation/complete_source_metadata.py` | Prepare source and metadata correction plans | Specify source records and fields to complete |
| `experiments/scripts/documentation/apply_source_metadata.py` | Apply predefined source corrections | Update designated workbook cells and Word passages |
| `experiments/scripts/documentation/prepare_final_completion.py` | Prepare hardware, source, and dataset records | Generate update plans for a designated revision batch |
| `experiments/scripts/documentation/apply_final_completion.py` | Apply predefined metadata completion plans | Update primary-source and host-configuration descriptions |
| `experiments/scripts/documentation/correct_hardware_replies.py` | Correct two-stage hardware descriptions in responses | Align initial debugging and subsequent workstation configurations |
| `experiments/scripts/documentation/synchronize_word_corrections.py` | Synchronize designated edits in two Word documents | Align relevant manuscript and reviewer-response wording |
| `experiments/scripts/documentation/update_rebuttal.py` | Update designated reviewer-response paragraphs | Apply a predefined response-edit list |
| `experiments/scripts/documentation/finish_rebuttal_scope.py` | Consolidate responses within a designated scope | Update the corresponding reviewer replies |
| `experiments/scripts/documentation/project_readme.py` | Generate the original comprehensive navigation document | Rebuild the original manuscript, materials, and file index |
| `experiments/scripts/documentation/revision_readme.py` | Invoke the original navigation generator | Preserve compatibility with the original README generation command |
| `experiments/scripts/maintenance/migrate_revision_layout.py` | Move supplementary code into functional directories | Organize the layout and record migration mappings |
| `experiments/scripts/maintenance/consolidate_root_directories.py` | Consolidate legacy root-level resources | Move files into functional storage directories |
| `experiments/scripts/maintenance/split_table_calculations.py` | Separate table calculations into modules | Assign existing calculations to functional modules |
| `experiments/scripts/maintenance/clean_obsolete_files.py` | Remove obsolete files using a predefined list | Delete approved obsolete content and retain audit records |
| `experiments/scripts/maintenance/finalize_layout.py` | Update layout-migration verification records | Record file hashes after code and directory changes |
