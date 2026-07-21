import pandas as pd
import numpy as np
import ast
import math
import json
import requests
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
import torch
from sentence_transformers import SentenceTransformer
import vectorstackai



# =========================================================
# 1. GRAPH NAVIGATION (Context Expansion)
# =========================================================
class GraphNavigator:
    def __init__(self, json_path):
        self.adjacency_list = defaultdict(set)
        self._load_graph(json_path)

    def _load_graph(self, json_path):
        print(f"Loading knowledge graph from {json_path}...")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        edges = data.get('links', data.get('edges', []))
        for edge in edges:
            src = edge['source']
            tgt = edge['target']
            self.adjacency_list[src].add(tgt)
            self.adjacency_list[tgt].add(src)

        print(f"Graph loaded: {len(data.get('nodes', []))} nodes, {len(edges)} edges.\n")

    def expand_context(self, anchor_nodes, max_hops=1):
        expanded_nodes = []
        visited = set()

        for node in anchor_nodes:
            if node not in visited:
                expanded_nodes.append(node)
                visited.add(node)

        current_layer = anchor_nodes
        for hop in range(max_hops):
            next_layer = []
            for node in current_layer:
                neighbors = self.adjacency_list.get(node, set())
                for neighbor in neighbors:
                    if neighbor not in visited:
                        expanded_nodes.append(neighbor)
                        visited.add(neighbor)
                        next_layer.append(neighbor)
            current_layer = next_layer

        return expanded_nodes


# =========================================================
# 2. DENSE RETRIEVAL (Bilingual Embeddings)
# =========================================================
class DenseRetriever:
    def __init__(self, graph_json_path):
        self.node_ids = []
        self.corpus_texts = {"en": [], "fr": []}
        self.corpus_embeddings = {"en": None, "fr": None}
        self.model = None
        self.model_type = None

        with open(graph_json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        for node in data.get('nodes', []):
            self.node_ids.append(node['id'])
            # Formatting as Title + Content for better semantic overlap
            self.corpus_texts["en"].append(f"Title: {node.get('label_en', '')}\nContent: {node.get('text_en', '')}")
            self.corpus_texts["fr"].append(f"Titre: {node.get('label_fr', '')}\nContenu: {node.get('text_fr', '')}")

    def load_local_model(self, model_name):
        print(f"\nLoading model: {model_name}...")
        self.model_type = "local"
        self.model = SentenceTransformer(model_name, trust_remote_code=True)

        for lang in ["en", "fr"]:
            print(f"Encoding {lang.upper()} corpus...")
            self.corpus_embeddings[lang] = self.model.encode(self.corpus_texts[lang], show_progress_bar=False)

    def retrieve(self, query, lang="en", top_k=10):
        query_embedding = self.model.encode([query])
        similarities = cosine_similarity(query_embedding, self.corpus_embeddings[lang])[0]
        top_k_indices = np.argsort(similarities)[-top_k:][::-1]
        return [self.node_ids[i] for i in top_k_indices]


# =========================================================
# 3. METRICS
# =========================================================
def calculate_recall_at_k(retrieved, expected, k):
    hits = len(set(retrieved[:k]).intersection(set(expected)))
    return hits / len(expected) if len(expected) > 0 else 0.0


def calculate_mrr_at_k(retrieved, expected, k):
    for i, doc in enumerate(retrieved[:k]):
        if doc in expected:
            return 1.0 / (i + 1)
    return 0.0


def calculate_ndcg_at_k(retrieved, expected, k):
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k]):
        if doc in expected:
            dcg += 1.0 / math.log2((i + 1) + 1)

    idcg = 0.0
    ideal_hits = min(k, len(expected))
    for i in range(ideal_hits):
        idcg += 1.0 / math.log2((i + 1) + 1)
    return dcg / idcg if idcg > 0 else 0.0


# =========================================================
# 4. BENCHMARKING PIPELINE
# =========================================================
def benchmark_retrieval(datasets_dict, graph_path, models_dict, k_values=[3, 5, 10], hops=0):
    navigator = GraphNavigator(graph_path)
    all_results = {m: {l: {f"{met}@{k}": [] for k in k_values for met in ["Recall", "NDCG", "MRR"]}
                       for l in datasets_dict.keys()} for m in models_dict.keys()}

    for lang, csv_path in datasets_dict.items():
        print(f"Benchmarking {lang.upper()}...")
        df = pd.read_csv(csv_path)

        for _, row in df.iterrows():
            query = row['question']
            try:
                expected = ast.literal_eval(row['expected'])
                if not isinstance(expected, list): expected = [expected]
            except:
                continue

            for model_name, retrieve_fn in models_dict.items():
                # 1. Semantic Retrieval (returns MAX_K nodes)
                anchor_nodes = retrieve_fn(query, lang)

                # 2. Topology Expansion (only if hops > 0)
                final_nodes = navigator.expand_context(anchor_nodes, max_hops=hops)

                # 3. Metric calculation
                for k in k_values:
                    all_results[model_name][lang][f"Recall@{k}"].append(calculate_recall_at_k(final_nodes, expected, k))
                    all_results[model_name][lang][f"NDCG@{k}"].append(calculate_ndcg_at_k(final_nodes, expected, k))
                    all_results[model_name][lang][f"MRR@{k}"].append(calculate_mrr_at_k(final_nodes, expected, k))

    # Compile Summary
    summary_data = []
    for model_name, langs_data in all_results.items():
        row = {"Model": model_name}
        for k in k_values:
            for metric in ["Recall", "NDCG", "MRR"]:
                key = f"{metric}@{k}"
                scores = []
                for l in datasets_dict.keys():
                    m = np.mean(langs_data[l][key])
                    row[f"{key} ({l.upper()})"] = m
                    scores.extend(langs_data[l][key])
                row[f"{key} (Avg)"] = np.mean(scores)
        summary_data.append(row)

    final_df = pd.DataFrame(summary_data)
    final_df.to_csv("ablation_retrieval_resultsvstack.csv", index=False)
    print(final_df.to_markdown(index=False, floatfmt=".4f"))
    return final_df


# =========================================================
# 5. EXECUTION
# =========================================================
if __name__ == "__main__":
    GRAPH_FILE = 'graph_only_charter.json'
    DATASETS = {"en": "../datasets/validation-set-en.csv", "fr": "../datasets/validation-set-fr.csv"}

    # CRITICAL: Set this to your maximum k-value for testing
    MAX_K = 10

    # Initialize retrievers
    models_to_test = {}

    config = {
        "Multilingual BERT": "BSC-LT/MrBERT-legal",
        "roberta": 'joelito/legal-xlm-roberta-large',
        "BGE-M3": "BAAI/bge-m3",
        "Multilingual-MiniLM": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "EmbeddingGemma-300m": "google/embeddinggemma-300m"

    }

    for name, path in config.items():
        dr = DenseRetriever(GRAPH_FILE)
        dr.load_local_model(path)
        # We wrap the retrieval call to use our MAX_K
        models_to_test[name] = (lambda r: lambda q, l: r.retrieve(q, lang=l, top_k=MAX_K))(dr)

    # Run 0-hop ablation (Flat RAG baseline)
    benchmark_retrieval(DATASETS, GRAPH_FILE, models_to_test, k_values=[3, 5, 10], hops=0)