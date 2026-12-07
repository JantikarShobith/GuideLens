# GuideLens PRISMA 2020 — Phase 4 Evaluation Results

- **Benchmark Size:** 8 PDFs (336 labeled PRISMA 2020 item instances across 42 sub-items/paper)
- **Ground Truth Construction:** Controlled PyMuPDF text redactions (`Not Reported` certainties) + strict full-context reference audit

## V1–V4 Ablation Metrics Summary

| Version | Evaluated_Items | Accuracy_% | Macro_Precision_% | Macro_Recall_% | Macro_F1_% | Cohens_Kappa | Not_Reported_Recall_% | Check_Manually_% | Auto_Answered_Accuracy_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | 336 | 45.24 | 45.05 | 50.0 | 42.07 | 0.2589 | 50.0 | 0.0 | 45.24 |
| V2 | 336 | 48.81 | 64.57 | 51.1 | 48.37 | 0.2941 | 61.61 | 0.0 | 48.81 |
| V3 | 336 | 50.6 | 62.41 | 54.85 | 55.86 | 0.2856 | 77.68 | 0.0 | 50.6 |
| V4 | 336 | 52.98 | 70.57 | 56.69 | 60.17 | 0.3302 | 76.79 | 4.76 | 55.62 |

## Verdict Distribution (V1 vs. V4 vs. Ground Truth)

| Verdict | V1 (Plain LLM) | V4 (Full GuideLens) | Ground Truth |
| --- | ---: | ---: | ---: |
| Reported | 254 | 51 | 86 |
| Partly Reported | 1 | 68 | 118 |
| Not Reported | 64 | 187 | 112 |
| Check Manually | 0 | 16 | 0 |
| Not Applicable | 17 | 14 | 20 |

## Charts

1. **Accuracy & Not-Reported Recall:** `evaluation/charts/v1_v4_accuracy_and_not_reported_recall.png`
2. **Verdict Distribution:** `evaluation/charts/v1_vs_v4_verdict_distribution.png`
