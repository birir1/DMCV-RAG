# DMCV-RAG
## Dynamic Multi-Agent Evidence Assessment and Claim Verification for Trustworthy Retrieval-Augmented Generation

DMCV-RAG is a dynamic multi-agent framework for improving the reliability of large language model generation through evidence assessment, claim-level verification, counterfactual analysis, and adaptive coordination.

This repository accompanies our research, *Dynamic Multi-Agent Evidence Assessment and Claim Verification for Trustworthy Scientific Knowledge Generation*. Our work addresses a central limitation of conventional retrieval-augmented generation (RAG): retrieving relevant information does not necessarily establish that generated claims are adequately supported, that contradictory evidence has been considered, or that the available context is sufficient to justify a response.

To address this limitation, we introduce a framework in which specialized agents independently assess different aspects of the evidence and generated response. A Dynamic Coordination Controller integrates their assessments and determines the appropriate next action. This enables the system to allocate retrieval and verification effort according to the evidence available for each query, including the option to abstain when a reliable answer cannot be established.

This repository provides the research implementation, benchmark evaluation pipeline, configuration files, and analysis scripts used in our study.

---

## 1. Proposed Framework

DMCV-RAG combines four specialized assessment agents with a Dynamic Coordination Controller. Each agent contributes a complementary assessment, allowing the system to examine retrieved evidence and generated claims from multiple perspectives.

| Component | Role in the framework |
|---|---|
| Evidence Agent | Assesses the relevance, quality, and evidential support of retrieved information. |
| Counterfactual Agent | Examines alternative evidence, competing interpretations, and potential contradictions. |
| Verification Agent | Evaluates generated claims against available evidence through natural language inference. |
| Challenge Agent | Challenges unsupported claims, inconsistencies, and weaknesses in the proposed response. |
| Dynamic Coordination Controller | Integrates agent assessments and determines the next system action. |

The agents operate within a coordinated verification process rather than functioning as independent answer generators. Their assessments inform the controller, which selects among five possible actions:

- **Accept:** Accept the response when the available evidence and verification assessments provide sufficient support.
- **Retrieve:** Obtain additional evidence when the current context is insufficient.
- **Verify:** Perform further claim-level verification.
- **Regenerate:** Revise the response using available evidence and assessment feedback.
- **Abstain:** Withhold an answer when sufficient evidential support cannot be established.

The controller adapts its decisions according to the assessment signals and configured execution constraints, including retrieval depth, iteration limits, and retrieval or regeneration attempts. This provides a mechanism for balancing answer quality, evidence reliability, and computational cost.

The overall operation can be understood as a continuous process of retrieval, assessment, coordination, and response refinement. Retrieved evidence is used to support generation and claim evaluation; agent assessments inform the controller; and the controller determines whether additional retrieval, verification, or regeneration is necessary before accepting a response or abstaining.

### Model architecture

Our implementation integrates the following models and technologies:

| Function | Model or technology |
|---|---|
| Language generation | Qwen2.5-7B-Instruct |
| Generator adaptation | Quantized Low-Rank Adaptation (QLoRA) |
| Dense evidence retrieval | BAAI/bge-large-en-v1.5 |
| Evidence reranking | BAAI/bge-reranker-large |
| Claim verification | DeBERTa-v3-large-MNLI |
| Vector similarity search | FAISS |

Dense retrieval identifies candidate evidence passages, while neural reranking prioritizes the retrieved candidates. The verification component evaluates claim-evidence relationships, and the specialized agents provide complementary assessments to the Dynamic Coordination Controller.

---

## 2. Experimental Methodology

### 2.1 Benchmark datasets

We evaluate DMCV-RAG using five established benchmarks covering factual verification, multi-hop question answering, scientific literature question answering, and hallucination assessment in retrieval-augmented generation.

| Dataset | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| FEVER | 145,449 | 9,999 | 9,999 | 165,447 |
| HotpotQA | 90,447 | 7,405 | 7,405 | 105,257 |
| MuSiQue | 39,876 | 4,834 | 4,918 | 49,628 |
| QASPER | 2,593 | 1,005 | 1,451 | 5,049 |
| RAGTruth | 13,578 | 1,512 | 2,700 | 17,790 |
| **Total** | **291,943** | **24,755** | **26,473** | **343,171** |

In addition to these benchmark datasets, our experimental study considers two DMCV evaluation collections, each containing 1,200 held-out test queries:

- **DMCV-v1** emphasizes evidence-grounded question answering under lower contradiction intensity.
- **DMCV-v2** emphasizes competing evidence, ambiguity, contradiction, and abstention.

These collections allow us to examine system behavior under different evidence conditions, complementing evaluation on established benchmarks.

The original benchmark datasets are not redistributed in this repository. Researchers should obtain them from their respective sources and comply with the applicable licenses and usage restrictions.

### 2.2 Evaluation criteria

We examine the framework from complementary perspectives:

| Metric | Evaluation objective |
|---|---|
| Exact Match (EM) | Measures exact agreement between generated and reference answers. |
| Token-level F1 | Measures token-level precision and recall through their harmonic mean. |
| Faithfulness | Measures the extent to which generated content is supported by available evidence. |
| Abstention rate | Measures the proportion of queries for which the system declines to answer. |
| Latency | Measures the processing time per query. |

These measures are considered jointly. Answer accuracy alone does not fully characterize the reliability of a RAG system, particularly when evidence is incomplete or contradictory. Faithfulness and abstention provide additional information about evidential support and the system's response to uncertainty, while latency captures the computational implications of verification.

### 2.3 Training and controller configuration

The generator uses QLoRA with the following reported configuration:

| Parameter | Setting |
|---|---:|
| Quantization | 4-bit NF4 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Training epochs | 20 |
| Learning rate | 0.0002 |
| Batch size | 16 |

The reported controller and retrieval configuration includes an initial retrieval depth of \(k_0=5\), configurable retrieval depths \(K=\{5,8,11,15\}\), a maximum of three iterations, and an initial action budget of \(B_0=1.0\).

The corresponding settings are maintained in the configuration files under `configs/`, including the model, retrieval, controller, dataset, and experiment configurations.

---

## 3. Experimental Results and Discussion

We compare DMCV-RAG against Standard RAG, Fixed Verification, and Self-RAG on both DMCV evaluation collections.

### 3.1 Results on DMCV-v1

| Architecture | EM | F1 | Faithfulness | Abstention | Latency (s/query) |
|---|---:|---:|---:|---:|---:|
| Standard RAG | 0.582 | 0.674 | 0.791 | 0.0% | 0.42 |
| Fixed Verification | 0.665 | 0.748 | 0.864 | 0.0% | 1.68 |
| Self-RAG | 0.712 | 0.793 | 0.889 | 6.4% | 1.34 |
| **DMCV-RAG** | **0.758** | **0.831** | **0.924** | **8.2%** | **0.86** |

### 3.2 Results on DMCV-v2

| Architecture | EM | F1 | Faithfulness | Abstention | Latency (s/query) |
|---|---:|---:|---:|---:|---:|
| Standard RAG | 0.514 | 0.612 | 0.742 | 0.0% | 0.44 |
| Fixed Verification | 0.608 | 0.697 | 0.835 | 0.0% | 1.79 |
| Self-RAG | 0.661 | 0.746 | 0.862 | 9.1% | 1.42 |
| **DMCV-RAG** | **0.724** | **0.802** | **0.911** | **12.5%** | **0.91** |

### 3.3 Discussion

DMCV-RAG achieves the highest reported EM, F1, and faithfulness values among the evaluated architectures on both collections. On DMCV-v1, it obtains an EM of 0.758 and an F1 of 0.831, together with a faithfulness score of 0.924. On DMCV-v2, it achieves an EM of 0.724, an F1 of 0.802, and a faithfulness score of 0.911.

Compared with Self-RAG on DMCV-v2, DMCV-RAG improves EM by 6.3 percentage points and F1 by 5.6 percentage points. Its latency is also lower than that of both Fixed Verification and Self-RAG. The reported results indicate that dynamic coordination can improve answer quality and evidence grounding without requiring the same verification effort for every query.

The abstention results are also relevant to the framework's reliability objective. DMCV-RAG exhibits higher abstention rates than the compared systems on both collections, reflecting the inclusion of an explicit mechanism for withholding responses when evidential support is insufficient. This behavior should be interpreted alongside answer quality and faithfulness rather than as an isolated measure.

---

## 4. Implementation and Reproducibility

### 4.1 Repository organization

The implementation is organized into modular components that correspond to the framework and experimental workflow.

```text
DMCV-RAG/
 configs/
   ├── controller/
   ├── data/
   ├── experiments/
   ├── model/
   └── retrieval/
 data/
   ├── raw/
   ├── interim/
   ├── processed/
   ├── external/
   └── indexes/
 docs/
   ├── architecture/
   ├── methodology/
   └── reproducibility/
 experiments/
   ├── ablations/
   ├── evaluation/
   ├── results/
   └── runs/
 outputs/
   ├── figures/
   ├── tables/
   └── reports/
 paper/
   ├── figures/
   ├── tables/
   └── supplementary/
 scripts/
   ├── analysis/
   ├── data/
   ├── evaluation/
   └── training/
 src/
   └── dmcv_rag/
 tests/
```

The principal implementation is located in `src/dmcv_rag/`:

- `agents/` implements the Evidence, Counterfactual, Verification, and Challenge agents.
- `controller/` contains dynamic coordination, risk estimation, and action selection.
- `retrieval/` provides dense retrieval, FAISS indexing, and reranking.
- `generation/` contains language generation and response refinement components.
- `verification/` implements claim extraction and natural language inference verification.
- `evaluation/` provides evaluation metrics and experiment execution components.
- `benchmarking/` contains benchmark adapters and data integrity checks.
- `utils/` provides configuration, logging, reproducibility, and validation utilities.

### 4.2 Software environment

The reported experimental environment is:

| Component | Specification |
|---|---|
| Python | 3.11.17 |
| GPU | NVIDIA RTX A5000, 24 GB |
| CPU | AMD EPYC 9124 |
| System memory | 123 GiB |
| Operating system | Ubuntu 20.04.6 |
| CUDA | 13.0 |
| PyTorch | 2.14.1+cu130 |
| Transformers | 5.24.1 |
| PEFT | 0.21.2 |
| FAISS | 1.15.1 |

Five random seeds were used in the reported experimental setup:

`42, 100, 202, 303, 404`

### 4.3 Installation

Clone the repository and create the Python environment:

```bash
git clone https://github.com/birir1/DMCV-RAG.git
cd DMCV-RAG

conda create -n dmcv python=3.11 -y
conda activate dmcv

python -m pip install --upgrade pip
pip install -r requirements.txt

export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

A compatible NVIDIA GPU environment is recommended for full model execution. The pretrained generator, embedding model, reranker, and verification model must be accessible through their configured model identifiers or local paths.

### 4.4 Preparing and validating benchmark data

Place the prepared benchmark JSONL files in `data/processed/`. The dataset validation utility checks the prepared files and generates a reproducibility manifest.

Validate all supported datasets:

```bash
python scripts/data/prepare_datasets.py
```

Validate selected datasets:

```bash
python scripts/data/prepare_datasets.py \
    --datasets fever hotpotqa musique
```

The command-line options are available through:

```bash
python scripts/data/prepare_datasets.py --help
```

### 4.5 Building retrieval indexes

After preparing the corpus data, construct the corresponding FAISS indexes:

```bash
python scripts/data/build_faiss_indexes.py
```

For selected datasets:

```bash
python scripts/data/build_faiss_indexes.py \
    --datasets fever hotpotqa ragtruth
```

The embedding batch size can be configured with `--batch-size`. The generated index artifacts are stored under `data/indexes/`.

### 4.6 Running fresh evaluations

The evaluation pipeline supports FEVER, HotpotQA, MuSiQue, QASPER, and RAGTruth. Before running model inference, validate the availability of the required data and indexes:

```bash
python scripts/evaluation/run_experiments.py \
    --datasets fever \
    --split test \
    --dry-run
```

A limited evaluation can be used to examine the execution pipeline:

```bash
python scripts/evaluation/run_experiments.py \
    --datasets fever \
    --split test \
    --limit 100 \
    --device cuda \
    --seed 42 \
    --run-id fever_test_100
```

For a complete selected test split:

```bash
python scripts/evaluation/run_experiments.py \
    --datasets fever hotpotqa musique qasper ragtruth \
    --split test \
    --limit 0 \
    --device cuda \
    --seed 42 \
    --run-id full_benchmark_seed42
```

The evaluation script supports additional controls for the generator, maximum generation length, retrieval depth, reranking depth, counterfactual retrieval, controller iterations, and retrieval and regeneration attempt limits.

The complete interface is available through:

```bash
python scripts/evaluation/run_experiments.py --help
```

Each execution is recorded under `experiments/runs/` using its run identifier. This keeps newly generated evaluation outputs separate from the manuscript reference results.

Answer-based metrics require reference answers in the selected dataset split. When a split is intended for inference without reference answers, answer-based EM and F1 cannot be computed for that split.

### 4.7 Figure generation and analysis

The analysis scripts generate figures from the available experimental outputs:

```bash
python scripts/analysis/generate_figures.py
```

To specify the destination directory:

```bash
python scripts/analysis/generate_figures.py \
    --output-dir outputs/figures
```

The `--skip-missing` option allows figure generation to continue when an individual figure's input is unavailable:

```bash
python scripts/analysis/generate_figures.py \
    --output-dir outputs/figures \
    --skip-missing
```

Result-dependent figures require the corresponding experiment outputs to be present.

### 4.8 Software validation

The source package and scripts can be checked using:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"

python -m compileall -q src/dmcv_rag scripts
python -m pytest -q tests
git diff --check
```

For independent experiments, we recommend recording the dataset split, seed, model identifiers, retrieval parameters, controller settings, and execution environment for every run. Repeating evaluations with the five reported seeds enables examination of variability across runs.

Large benchmark files, FAISS indexes, model checkpoints, runtime logs, and temporary experiment outputs are maintained separately from the source repository. This keeps the implementation repository focused on the framework while allowing researchers to generate and examine their own experimental outputs.

---

## 5. Research Contribution

Our work investigates how dynamic multi-agent coordination can improve the reliability of retrieval-augmented generation under varying evidence conditions. By combining evidence assessment, counterfactual analysis, claim verification, and adversarial challenge within a shared coordination mechanism, DMCV-RAG moves beyond retrieval relevance as the sole basis for response generation.

The framework explicitly considers whether the available evidence is sufficient to support a response and provides mechanisms for additional retrieval, verification, regeneration, and abstention. The experimental results across DMCV-v1 and DMCV-v2 demonstrate the effectiveness of this coordinated approach in improving answer quality and faithfulness while reducing latency relative to the compared verification architectures.

**Associated research:** *Dynamic Multi-Agent Evidence Assessment and Claim Verification for Trustworthy Scientific Knowledge Generation.*

**Authors:** Birir Sospeter Kipchirchir, HyoungJu Kim, and Pankoo Kim.
