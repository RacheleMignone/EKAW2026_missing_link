# European Social Charter GraphRAG System

**Artifact for EKAW 2026 Paper Submission:**  
*"The Missing Link: Why Legal Large Language Models Need Knowledge Graphs"*

---

## Overview

This repository contains the complete implementation and evaluation framework for our EKAW 2026 submission. The paper demonstrates that **explicit structural knowledge via Knowledge Graphs significantly improves Legal Question Answering systems** compared to standard semantic retrieval approaches.

**Core Research Contribution:**  
We formalize the European Social Charter (ESC) and its jurisprudence into a multilingual Knowledge Graph, then conduct a rigorous ablation study comparing three generative QA configurations: Zero-Shot baseline, Flat RAG (vector-only), and Graph-RAG (topology-aware). Expert evaluation confirms that **Graph-RAG achieves statistically significant improvements in legal interpretation (r=0.71, p=0.0003)** by enforcing structural constraints that mimic human legal reasoning.


---

## Paper-to-Code Mapping

| Paper Section | File                                             | Purpose |
|--------------|----------------------------------------------------------------|---------|
| **Graph Creation** | `bare_graph_complete.json` + `node_attributes_complete.parquet` | Multilingual Legal KG with 9 node classes, 10 edge types |
| **Dataset** | `datasets`                                                     | 60 layperson scenarios → 20 validation + 40 test |
| **Flat RAG** | `flat_rag.py`                                                  | Vector-only baseline with reranking |
| **Embedding Selection** | `retriever_eval/eval_retriever.py`                             | Benchmarks 5 models, selects EmbeddingGemma-300m |
| **Graph-RAG** | `graph_rag.py`                                                 | Semantic + Regex-augmented entry points |
| **Regex Module** | `evaluation/regex_evaluation.ipynb`                            | 50-case validation achieving 100% accuracy |
| **Results** | Both systems output batch evaluation CSVs                      | Quantitative metrics + expert scoring |

---

## System Architecture

### Three Evaluation Configurations

#### 1. **Zero-Shot Baseline** 
- **Model:** Mistral-Small-4 (open-weight, multilingual)
- **Context:** None (tests internal knowledge only)
- **Purpose:** Establish lower bound and hallucination baseline

#### 2. **Flat RAG** 
- **Retrieval:** k-NN semantic search (k=150) → Cross-encoder reranking → Top-50 nodes
- **Embedding:** EmbeddingGemma-300m (selected after 4-model benchmark)
- **Context:** Pure vector similarity, no topology
- **Purpose:** Competitive baseline isolating graph impact

#### 3. **Graph-RAG** 
Two variants tested:
- **Semantic Entry:** k-NN → Part I→II redirection → Graph traversal
- **Regex-Augmented Entry:** Pattern matching (Article X Para Y) → Graph traversal
- **Context:** Topologically connected nodes (avg 47.8 nodes, ~43.7k words)
- **Purpose:** Test hypothesis that structural dependencies improve legal reasoning

---

## Reproducing Paper Results

### Prerequisites
```shell script
pip install -r requirements.txt
```


**Key Dependencies:**
- `networkx>=2.5` (graph traversal)
- `sentence-transformers>=2.0.0` (embeddings)
- `scikit-learn>=1.0.0` (k-NN index)
- `gradio>=3.0.0` (web interface)
- `pandas`, `numpy`, `plotly` (data handling + visualization)

### Data Requirements

You need three files :

1. **`bare_graph_complete.json`** - KG structure (9 node types, 10 edge types)
2. **`node_attributes_complete.parquet`** - Bilingual text content
3. **Evaluation CSVs** - Test queries with expert-annotated ground truth:
   - Format: `question,expected` where `expected` is a list like `['Part_II_Art_2_Para_1']`
   - English test set: 40 queries
   - French test set: 40 queries
   - Validation set: 20 queries × 5 paraphrases × 2 languages = 200 queries

---

## Experimental Workflows

### Experiment 1: Embedding Model Selection (Table 1 in Paper)

**Purpose:** Reproduce Table 1 comparing 5 embedding models on validation set

```shell script
python eval_retriever.py
```


**Expected Output:**
- Console table with Recall@3/5/10 and MRR@3/5/10 for each model
- CSV: `ablation_retrieval_results.csv`

**Models Tested:**
- Multilingual-MiniLM
- BGE-M3
- legal-xlm-roberta-large (expected to fail, see paper)
- EmbeddingGemma-300m ✓ (selected)

**Key Finding:** EmbeddingGemma-300m achieved highest Recall@10, legal-xlm-roberta collapsed (0.074) due to lack of contrastive training.

---

### Experiment 2: Flat RAG Baseline 

**Purpose:** Generate answers using vector-only retrieval

```shell script
python flat.py --parquet node_attributes.parquet --host 127.0.0.1 --port 7861
```


**Web Interface:**
1. Open `http://127.0.0.1:7861`
2. Upload test CSV in "Batch Evaluation" section
3. Set selected parameters
3. Click "Run Batch Evaluation"
4. Download ZIP containing:
   - `flat_batch_results.csv` (Recall@K, MRR@K per query)
   - Individual prompt files (`prompt_flat_001.txt`, etc.)

**Configuration Matching Paper:**
- Embedding: EmbeddingGemma-300m
- Initial retrieval: 150 nodes
- Reranker: BAAI/bge-reranker-base
- Final context: 50 nodes (~36.5k words avg)
- Temperature: 0.3

---

### Experiment 3: Graph-RAG System 

**Purpose:** Generate answers using topology-aware retrieval

```shell script
python app_v2_rerank.py --graph bare_graph_complete.json --parquet node_attributes_complete.parquet --host 127.0.0.1 --port 7860
```


**Web Interface:**
1. Open `http://127.0.0.1:7860`
2. Upload test CSV in "Batch Evaluation"
3. Set selected parameters
4. Download results ZIP

**Output Files:**
- `batch_results.csv` with columns:
  - `recall@K`, `MRR@K` (retrieval metrics)
  - `context_nodes_included` (retrieved node IDs)
  - `prompt_file_reference` (links to prompt text)
- Individual prompts for manual expert scoring

---

## Quantitative Results 

**Table 2 - Retrieval Performance on Test Set:**

| Configuration | Avg Recall@K | Avg MRR@K | Interpretation |
|--------------|--------------|-----------|----------------|
| Flat RAG | **0.652** | 0.378 | High recall, low precision |
| Semantic Graph-RAG | 0.556 | 0.530 | Balanced |
| Regex Graph-RAG | 0.546 | **0.591** | High precision (MRR@K_EN=0.660) |

**Key Finding:** Graph-RAG trades 10% recall for **56% improvement in MRR**, proving topology surfaces relevant nodes earlier.

---

## Expert Evaluation Protocol 

### Scoring Rubric (3-point scale, 0-1-2 per dimension)

1. **Legal Accuracy:** Does it fully answer the user's question?
   - 0 = Complete failure
   - 1 = Partial/missing references
   - 2 = Comprehensive

2. **Truthfulness:** Any hallucinations?
   - 0 = Invented facts
   - 1 = Partially wrong
   - 2 = Fully factual

3. **Legal Interpretation:** Sound reasoning and application?
   - 0 = Wrong framework
   - 1 = Partially correct
   - 2 = Perfect legal logic

### Blinding Procedure
- 3 anonymized spreadsheets (Zero-Shot, Flat RAG, Graph-RAG)
- Expert scored Query 1 across all systems, then Query 2, etc. (prevents drift)
- 40 queries × 3 systems × 3 dimensions = 360 total scores

### Statistical Analysis

**Friedman Test + Holm-corrected Wilcoxon Signed-Rank:**

| Comparison | Dimension | Effect Size (r) | p-value | Significance |
|-----------|-----------|-----------------|---------|--------------|
| Graph vs Flat | **Legal Interpretation** | **0.71** | **0.0003** | *** |
| Graph vs Flat | Aggregate Score | - | 0.002 | ** |
| Graph vs Flat | Truthfulness | 0.40 | 0.09 | Trend |
| Graph vs Flat | Accuracy | - | 0.85 | NS |

**Critical Result:** Large, significant advantage on **Legal Interpretation** (how soundly law is reasoned about), not just citation accuracy.

### Context Volume Control 
- Graph-RAG context: 43.7k words (avg)
- Flat RAG context: 36.5k words (avg)
- **Spearman correlation** (context size diff vs score diff): ρ=0.09, p=0.59
- **Conclusion:** Volume difference does NOT explain Graph-RAG's advantage
- 11/24 queries where Graph outscored Flat used SMALLER context

---

## Key Implementation Details

### Graph Structure 

**9 Node Classes:**
- `DocSection` (Charter provisions)
- `Complaint`, `CaseAdmissibility`, `CaseMerits`
- `StrikeoutDecision`, `FollowUpAssessment`
- `ObservationStatement`, `ImmediateMeasure`
- `Appendix`

**10 Edge Types:**
- `has_part` (hierarchical structure)
- `isInvokedBy`, `declaredAdmissibleBy`, `adjudicatedBy`
- `rejects`, `followedUpBy`, `complementedBy`, etc.

### Regex Patterns 

Handles:
```python
"Article 2 Paragraph 1"     → ("article", "2", "1")
"Arts. 4, 5 and 6"          → [("article", "4", None), ...]
"artt. 1, 4, 7"             → Multiple articles
"Part I Point 14"           → ("part", "I", None) + ("point", "14", None)
"l'Article 2 Paragraphe 1"  → French patterns
"Article 2(1)"              → Bracket notation
```


### Part I → Part II Redirection 

```python
# If query matches Part_I_Point_14, redirect to Part_II_Art_14
if re.search(r'part_i_point_(\d+)', seed_node):
    target = f"Part_II_Art_{point_num}"  # Where jurisprudence anchors
```


**Legal Rationale:** Part I states general principles, Part II contains enforceable obligations + case law.

### Model Configuration 

**Why Mistral-Small-4?**
1. **Open-weight:** Required for GDPR compliance (data sovereignty)
2. **Multilingual:** Native EN/FR support
3. **Large context:** Handles 50-node legal contexts without truncation
4. **European:** Aligns with regional legal domain

**Temperature Justification:**
- NOT 0.0 (too rigid for layperson narratives)
- 0.3 = Compromise between factual grounding and linguistic flexibility

---
