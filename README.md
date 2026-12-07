# DMCV-RAG

**Dynamic Multi-Agent Coordination and Verification for Retrieval-Augmented Generation**

Research implementation accompanying *Dynamic Multi-Agent Evidence Assessment and Claim Verification for Trustworthy Scientific Knowledge Generation*.

## Framework
Four specialized agents (Evidence, Counterfactual, Verification, Challenge) provide assessments to a Dynamic Coordination Controller. The controller selects Accept, Retrieve, Verify, Regenerate, or Abstain.

## Model stack
- Generator: Qwen2.5-7B-Instruct with QLoRA
- Dense retrieval: BAAI/bge-large-en-v1.5
- Reranker: BAAI/bge-reranker-large
- Claim verification: DeBERTa-v3-large-MNLI
- Vector index: FAISS

## Repository
- `configs/`: model, data, retrieval, controller, experiment settings
- `data/`: source data and prepared benchmark staging
- `docs/`: architecture, methodology, reproducibility
- `experiments/`: baseline comparisons, logs, results, ablations
- `notebooks/`: exploratory analysis
- `outputs/`: generated figures, tables, reports
- `paper/`: manuscript figures, tables, supplementary material
- `scripts/`: data preparation, training, evaluation, analysis
- `src/dmcv_rag/`: implementation
- `tests/`: unit and integration tests
- `checkpoints/`: local model adapters/checkpoints (not committed)

## Benchmark source distribution
| Dataset | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| FEVER | 145,449 | 9,999 | 9,999 | 165,447 |
| HotpotQA | 90,447 | 7,405 | 7,405 | 105,257 |
| MuSiQue | 39,876 | 4,834 | 4,918 | 49,628 |
| QASPER | 2,593 | 1,005 | 1,451 | 5,049 |
| RAGTruth | 13,578 | 1,512 | 2,700 | 17,790 |
| **Total** | **291,943** | **24,755** | **26,473** | **343,171** |

The manuscript describes DMCV-v1 and DMCV-v2, each with 1,200 held-out test queries. DMCV-v1 emphasizes evidence-grounded QA and lower contradiction intensity; DMCV-v2 emphasizes competing evidence, ambiguity, contradiction, and abstention. Follow original dataset licenses; do not commit restricted corpora.

## Manuscript-reported results
Means transcribed from the submitted manuscript, not independently reproduced by this scaffold.

| Architecture | Dataset | EM | F1 | Faithfulness | Abstention | Latency (s/query) |
|---|---|---:|---:|---:|---:|---:|
| Standard RAG | DMCV-v1 | 0.582 | 0.674 | 0.791 | 0.0% | 0.42 |
| Fixed Verification | DMCV-v1 | 0.665 | 0.748 | 0.864 | 0.0% | 1.68 |
| Self-RAG | DMCV-v1 | 0.712 | 0.793 | 0.889 | 6.4% | 1.34 |
| DMCV-RAG | DMCV-v1 | 0.758 | 0.831 | 0.924 | 8.2% | 0.86 |
| Standard RAG | DMCV-v2 | 0.514 | 0.612 | 0.742 | 0.0% | 0.44 |
| Fixed Verification | DMCV-v2 | 0.608 | 0.697 | 0.835 | 0.0% | 1.79 |
| Self-RAG | DMCV-v2 | 0.661 | 0.746 | 0.862 | 9.1% | 1.42 |
| DMCV-RAG | DMCV-v2 | 0.724 | 0.802 | 0.911 | 12.5% | 0.91 |

## Reproducibility
Five seeds: 42, 100, 202, 303, 404. The manuscript reports Python 3.11.17, NVIDIA RTX A5000 (24 GB), AMD EPYC 9124, 123 GiB RAM, Ubuntu 20.04.6, CUDA 13.0, PyTorch 2.14.1+cu130, Transformers 5.24.1, PEFT 0.21.2, and FAISS 1.15.1. These are manuscript-reported values, not a tested dependency lock file.

QLoRA settings: 4-bit NF4, rank 16, alpha 32, dropout 0.05, 20 epochs, learning rate 0.0002, batch size 16.

Planned commands (scripts are scaffolds until implemented):
```bash
python scripts/data/prepare_datasets.py --config configs/data/default.yaml
python scripts/training/train_qlora.py --config configs/model/qlora.yaml
python scripts/evaluation/evaluate.py --config configs/experiments/dmcv_v2.yaml
```

Keep manuscript-transcribed values separate from newly reproduced results. Add a LICENSE only after the authors approve one; complete CITATION.cff after publication metadata are final.
