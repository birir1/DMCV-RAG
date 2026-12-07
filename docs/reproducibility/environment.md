# Manuscript-Reported Environment

| Component | Specification |
|---|---|
| GPU | NVIDIA RTX A5000 (24 GB) |
| CPU | AMD EPYC 9124 (32 cores) |
| RAM | 123 GiB |
| OS | Ubuntu 20.04.6 LTS |
| Python | 3.11.17 |
| CUDA | 13.0 |
| PyTorch | 2.14.1+cu130 |
| Transformers | 5.24.1 |
| PEFT | 0.21.2 |
| FAISS | 1.15.1 |

QLoRA: 4-bit NF4, rank 16, alpha 32, dropout 0.05, 20 epochs, learning rate 2e-4, batch size 16. Retrieval: BAAI/bge-large-en-v1.5 and BAAI/bge-reranker-large. Verification: DeBERTa-v3-large-MNLI. These are manuscript-reported values, not a tested dependency lock file.
