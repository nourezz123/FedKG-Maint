# FedKG-Maint

**Federated, privacy-preserving predictive maintenance with knowledge-graph-grounded LLM explanations.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Federated Learning](https://img.shields.io/badge/Federated%20Learning-FedAvg%20%7C%20FedProx-2c5364)
![Differential Privacy](https://img.shields.io/badge/Differential%20Privacy-DP--SGD-8957e5)
![LLM](https://img.shields.io/badge/LLM-Qwen2.5--3B--Instruct-orange)

In this project, several factories train one failure-prediction model together without sharing their raw sensor data. Each factory also builds its own local **maintenance knowledge graph**, which is used to ground **LLM explanations** of alerts so that every statement cites real facts.

The project is evaluated on two public benchmarks:

| Dataset | Task | Clients (factories) | Held-out factory |
|---|---|---|---|
| **NASA C-MAPSS** | Remaining useful life (RUL) regression | FD001, FD002, FD003 | FD004 |
| **Azure Predictive Maintenance** | Component failure classification | machine models 1–3 | model 4 |

The held-out factory never takes part in training, so every result also measures how well the model **generalizes to a new site**.

---

## Key results

All values are means ± std over 5 seeds. Significance was tested with paired t-tests and Wilcoxon tests, Holm-corrected, with Cohen's dz as the effect size.

**Federated learning matches centralized training without sharing any data**

| Method | C-MAPSS held-out RMSE ↓ | Azure held-out PR-AUC ↑ | Azure held-out F1 ↑ |
|---|---|---|---|
| Local-only | 33.7 ± 0.7 | 0.914 ± 0.011 | 0.885 ± 0.009 |
| Centralized (data pooled) | **29.1 ± 0.5** | 0.977 ± 0.005 | 0.948 ± 0.010 |
| **FedAvg** | 30.2 ± 0.6 | **0.985 ± 0.002** | **0.955 ± 0.005** |
| FedProx (μ = 0.01) | 30.7 ± 0.4 | 0.979 ± 0.005 | 0.949 ± 0.004 |
| FedAvg + fine-tuning (clients) | 19.1 ± 0.2 *(client RMSE)* | 0.993 ± 0.001 *(clients)* | 0.958 ± 0.009 *(clients)* |

**Privacy–utility trade-off (DP-SGD, C-MAPSS)**

| Setting | Privacy budget ε (δ = 1e-5) | Held-out RMSE |
|---|---|---|
| No DP | ∞ | 30.1 ± 0.7 |
| σ = 0.5 | 40.5 | 32.9 ± 1.3 |
| σ = 1.0 | 5.7 | 34.5 ± 0.2 |
| σ = 2.0 | 2.0 | 34.4 ± 0.2 |
| σ = 4.0 | 0.9 | 34.3 ± 0.2 |

**Knowledge-graph grounding makes LLM explanations correct and faithful** (55 alert cases at the held-out factory)

| Explainer | Correct failing component | Faithful explanation |
|---|---|---|
| Majority-class baseline | 50.9% | n/a |
| LLM without the knowledge graph, forced to choose | 50.9% | 72% |
| LLM without the knowledge graph, free to use general knowledge | 0% (answers "unknown") | 38% |
| Knowledge-graph rule, no LLM | 90.9% | n/a |
| **LLM with knowledge-graph facts (FedKG-Maint)** | **94.5%** | **97%** |

Without grounding, the LLM invents causes or parts in about 30% of answers. With knowledge-graph facts it invents none.

---

## How it works

```
 Factory A ──┐                          ┌──> Global model ──> alerts at a new factory
 Factory B ──┼── local training ──> FedAvg / FedProx (weights only, optional DP-SGD)
 Factory C ──┘                                                     │
                                                                   ▼
 Local knowledge graph (own data only) ──> retrieved facts ──> LLM explanation with citations
```

1. **Federated training.** Each factory trains on its own data and sends only model weights. The server averages them using FedAvg or FedProx. A personalized variant then fine-tunes the global model at each client.
2. **Differential privacy.** DP-SGD runs inside every factory: per-sample gradient clipping plus Gaussian noise. A Rényi-DP accountant tracks the privacy budget ε.
3. **Knowledge graph.** All factories share one ontology, but each builds its own graph from its own training period. The graph covers machines, components, sensors, error codes, failure modes and maintenance actions. It records learned relations such as `ErrorCode PRECEDES FailureMode`, `Sensor SYMPTOM_OF FailureMode` and `FailureMode REMEDIATED_BY MaintenanceAction`.
4. **Grounded explanations.** For each alert, facts are retrieved from the local graph and passed to a local open-source LLM, Qwen2.5-3B-Instruct. The LLM must cite a numbered fact for every statement. Explanations are then checked automatically and by human evaluation.

---

## Repository structure

```
FedKG-Maint/
├── src/
│   ├── data.py, models.py, train.py, metrics.py   # data loading, models, training, metrics
│   ├── fl.py, fl_clf.py                           # federated learning (regression and classification)
│   ├── dp.py, privacy.py                          # DP-SGD and privacy accounting
│   ├── kg.py, kg_rag.py                           # knowledge graph and retrieval for the LLM
│   └── clf.py                                     # failure classifiers
├── notebooks/
│   ├── 01–04   exploratory analysis and preprocessing (C-MAPSS, Azure)
│   ├── 05      maintenance knowledge graph
│   ├── 06      local-only and centralized baselines
│   ├── 07      federated learning: FedAvg, FedProx, personalization
│   ├── 09      differential privacy
│   ├── 10–11   LLM explanations and their evaluation
│   └── 12a–12b scaling, heterogeneity, ablations, final results and significance tests
├── data/processed/     # preprocessed C-MAPSS and Azure arrays
└── results/
    ├── tables/         # every result as CSV
    ├── figures/        # report figures
    └── human_eval/     # human evaluation sheets
```

## Running the project

Run the notebooks in numerical order. Each notebook states at the top whether it runs on a local CPU or needs a GPU (Google Colab).

- Training notebooks have a `QUICK = True` mode for a fast smoke test. Set `QUICK = False` for the full run.
- Results are appended to `results/tables/` after every run, and finished runs are skipped, so notebooks can safely be re-run.
- Notebook `12b` needs no training: it reads the saved CSVs and produces the final tables, significance tests and figures.

Main dependencies: `torch`, `numpy`, `pandas`, `scikit-learn`, `networkx`, `transformers`, `scipy` and `matplotlib`.

## Author

**Nour Ezz** · [GitHub](https://github.com/nourezz123) · [LinkedIn](https://www.linkedin.com/in/nourezz)
