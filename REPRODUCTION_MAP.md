# Reproduction map

All workflow names below refer to files under `workflows/`.

| Manuscript item | Generating workflow | Generated output | Archived numerical reference |
|---|---|---|---|
| Figure 1, Models 1--2 designs | `build_paper_figures.py` | `paper_outputs/figures/classification_models.png` | -- |
| Table 1, Models 1--2 accuracy | `run_post_jasa_models12_full.py` | `results/post_jasa_definitive_full/models12/summary.csv` | `models12_summary.csv` |
| Figure 2, Model 3 perturbations | `build_paper_figures.py` | `paper_outputs/figures/model3_perturbations.png` | -- |
| Table 2, Model 3 robustness | `run_post_jasa_model3_full.py`, `summarize_post_jasa_definitive_full.py` | Model 3 condition and aggregate summaries | `model3_condition_summary.csv`, `model3_aggregate_summary.csv` |
| Figure 3, Model 4 signals | `build_paper_figures.py` | `paper_outputs/figures/model4_signal_design.png` | -- |
| Figure 4 and Table 3, explanations | `run_post_jasa_model4_full.py`, summary and figure workflows | Model 4 scenario, level, and figure outputs | `model4_scenario_summary.csv`, `model4_level_summary.csv` |
| Table 4, Fashion-MNIST | `run_fashion_upper_body_full.py` | `results/post_jasa_fashion_upper_body_full/task_summary.csv` | `fashion_task_summary.csv` |
| Figure 5, Fashion decomposition | `generate_fashion_figure5.py`, `build_paper_figures.py` | `paper_outputs/figures/fashion_decomposition.png` | -- |
| Appendix decomposition gallery | Model 4 and figure workflows | `paper_outputs/figures/controlled_decomposition.png` | -- |

The archived CSV files are stored under `reference_outputs/results/`. Figures
are regenerated deterministically and therefore are not duplicated in the
release archive.
