# VectorSentinel: SIEM Rule Optimization using PSO & KS Drift Test

**Adaptive SIEM Rule Engine for Dynamic Threat Detection**

---

## Research Overview

| Aspect | Description |
|--------|-------------|
| **Problem** | Static SIEM command-execution rules fail when attacker behavior shifts over time, leading to false positives and missed detections |
| **Solution** | Particle Swarm Optimization (PSO) for threshold tuning + Kolmogorov-Smirnov (KS) Drift Test for distribution monitoring |
| **Comparison** | Static Threshold-Based Detection Rules vs PSO+KS Adaptive Detection |
| **Outcome** | Adaptive threshold tuning, reduced false positives, improved detection stability under log distribution shifts |
| **Study Design** | 2-Group Comparison (Group 1: Static, Group 2: PSO+KS Adaptive) |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    VectorSentinel System                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │ Log Stream   │───▶│ Rule Engine  │───▶│ Detection    │       │
│  │ Generator    │    │ (Static/     │    │ Output       │       │
│  │              │    │ Adaptive)    │    │              │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│                              │                                   │
│                              ▼                                   │
│  ┌──────────────────────────────────────────────┐               │
│  │         ADAPTIVE COMPONENTS (Group 2)        │               │
│  │  ┌────────────────┐  ┌──────────────────┐   │               │
│  │  │ PSO Optimizer  │  │ KS Drift         │   │               │
│  │  │                │  │ Detector         │   │               │
│  │  │ - 30 Particles │  │                  │   │               │
│  │  │ - 50 Iterations│  │ - Window Size    │   │               │
│  │  │ - Fitness:     │  │ - α = 0.05       │   │               │
│  │  │   αP + βR + γS │  │ - 5 Features     │   │               │
│  │  └────────────────┘  └──────────────────┘   │               │
│  └──────────────────────────────────────────────┘               │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Features

### 1. Particle Swarm Optimization (PSO)
- **Swarm Size**: 30 particles
- **Dimensions**: 6 (5 feature weights + 1 threshold)
- **Iterations**: 50 (with early stopping)
- **Inertia Weight (w)**: 0.7
- **Cognitive/Social Coefficients (c1, c2)**: 1.5
- **Fitness Function**: `α·Precision + β·Recall + γ·Specificity`
  - α = 0.4 (precision weight)
  - β = 0.5 (recall weight)
  - γ = 0.1 (specificity weight for FPR reduction)

### 2. Kolmogorov-Smirnov Drift Detection
- **Test Type**: Two-sample KS test
- **Significance Level**: α = 0.05
- **Window Size**: 1000 samples (current), 2000 samples (reference)
- **Features Monitored**: 5 behavioral features
- **Trigger**: Re-optimization on drift detection or interval

### 3. Synthetic Data Generation
- **Attack Profiles**:
  - Default (standard malware)
  - Lateral Movement (network scanning)
  - Privilege Escalation (UAC bypass)
  - Data Exfiltration (large file transfers)
- **Concept Drift**: Configurable drift points with profile changes

---

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd vectorsentinel

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Run the Experiment

```bash
python vectorsentinel.py
```

This will:
1. Generate 15,000 synthetic SIEM events with concept drift
2. Train adaptive rules using PSO
3. Compare Static vs Adaptive detection over 2 drift segments
4. Output results to `vectorsentinel_results.json`

### Generate Visualizations

```bash
python visualize_results.py
```

Generates:
- `comparison_metrics.png` - Performance comparison bar charts
- `segment_analysis.png` - F1 stability across drift segments
- `optimization_history.png` - Threshold/weight evolution
- `convergence_plot.png` - PSO fitness convergence
- `RESULTS_SUMMARY.md` - Markdown summary table

---

## Output Format

```json
{
  "configuration": {
    "n_events": 15000,
    "attack_rate": 0.12,
    "drift_points": [5000, 10000],
    "drift_profiles": ["lateral_movement", "privilege_escalation"]
  },
  "static": {
    "metrics": {
      "avg_precision": 0.85,
      "avg_recall": 0.78,
      "avg_f1": 0.81,
      "avg_fpr": 0.05
    },
    "final_rule_params": { ... }
  },
  "adaptive": {
    "metrics": { ... },
    "optimization_history": [ ... ],
    "drift_detection_count": 3
  },
  "segment_analysis": {
    "segments": [ ... ]
  },
  "improvement": {
    "f1_improvement": 15.2,
    "fpr_reduction": 25.5
  }
}
```

---

## 2-Group Study Design

| Group | Method | Drift Adaptation | Threshold Tuning |
|-------|--------|------------------|------------------|
| **Group 1** | Static Rules | None | Fixed (0.6) |
| **Group 2** | PSO+KS Adaptive | KS Test | PSO Optimization |

### Evaluation Metrics
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: 2 × (Precision × Recall) / (Precision + Recall)
- **False Positive Rate**: FP / (FP + TN)
- **Segment Stability**: F1 consistency across drift points

---

## Key Results (Example)

| Metric | Static | PSO+KS Adaptive | Improvement |
|--------|--------|-----------------|-------------|
| Precision | 0.7234 | 0.8123 | +12.3% |
| Recall | 0.6543 | 0.7891 | +20.6% |
| **F1-Score** | **0.6871** | **0.8004** | **+16.5%** |
| False Positive Rate | 0.0891 | 0.0634 | -28.8% |

---

## Research Applications

1. **SIEM Rule Tuning**: Automate threshold optimization for security rules
2. **Anomaly Detection**: Adapt to evolving normal behavior patterns
3. **Threat Detection**: Maintain accuracy across attack campaign phases
4. **False Positive Reduction**: Dynamically balance detection sensitivity

---

## Citation

If you use this code in your research, please cite:

```bibtex
@software{vectorsentinel2024,
  title = {VectorSentinel: Adaptive SIEM Rule Optimization using PSO and KS Drift Detection},
  year = {2024},
  url = {https://github.com/your-repo/vectorsentinel}
}
```

---

## License

MIT License - See LICENSE file for details.

---

## Contact

For questions or issues, please open an issue on the repository.
