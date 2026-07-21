#!/usr/bin/env python3
"""Flat + Heuristic RAG Baseline (Regex ON, Graph OFF)
Run:
  python flat_rag.py --parquet node_attributes.parquet
"""

from __future__ import annotations

import argparse
import ast
import binascii
import json
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import sys
from tqdm import tqdm

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError("numpy is required. pip install numpy") from exc

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sentence_transformers import SentenceTransformer, CrossEncoder
import gradio as gr
import requests


# -----------------------------
# Evaluation & Metric Helpers
# -----------------------------

def parse_expected(val) -> List[str]:
    if val is None:
        return []
    if isinstance(val, (float, int)) and pd.isna(val):
        return []
    val_str = str(val).strip()
    if not val_str:
        return []
    try:
        parsed = ast.literal_eval(val_str)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return [x.strip().strip("'\"[] ") for x in val_str.split(",") if x.strip()]


def compute_metrics(retrieved_seeds: List[str], expected_nodes: List[str], method: str) -> Tuple[float, float]:
    if not expected_nodes:
        return 0.0, 0.0

    def relax_id(nid: str) -> str:
        m = re.match(r'(.*?(?:Art|Article)_\d+)', str(nid), flags=re.IGNORECASE)
        if m:
            return m.group(1).lower()
        return str(nid).lower()

    if "Relaxed" in method:
        eval_retrieved = [relax_id(x) for x in retrieved_seeds]
        eval_expected = set(relax_id(x) for x in expected_nodes)
    else:
        eval_retrieved = [str(x).lower() for x in retrieved_seeds]
        eval_expected = set(str(x).lower() for x in expected_nodes)

    recall, mrr = 0.0, 0.0
    if eval_expected and eval_retrieved:
        hits = set(eval_retrieved) & eval_expected
        recall = len(hits) / len(eval_expected)
        for i, r in enumerate(eval_retrieved):
            if r in eval_expected:
                mrr = 1.0 / (i + 1)
                break
    return recall, mrr


# -----------------------------
# Shared helpers
# -----------------------------

def safe_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, (float, int)) and pd.isna(x):
        return ""
    return str(x)


def node_text(n: dict, out_lang: str = "en") -> str:
    t_en = safe_str(n.get("short_text_en")).strip() or safe_str(n.get("text_en")).strip()
    t_fr = safe_str(n.get("short_text_fr")).strip() or safe_str(n.get("text_fr")).strip()

    if out_lang == "fr":
        return t_fr or t_en
    return t_en or t_fr


def node_title(n: dict, out_lang: str = "en") -> str:
    if out_lang == "fr":
        return safe_str(n.get("label_fr") or n.get("label_en") or n.get("title_fr") or n.get("title_en")).strip()
    return safe_str(n.get("label_en") or n.get("label_fr") or n.get("title_en") or n.get("title_fr")).strip()


def node_kind(n: dict) -> str:
    return safe_str(n.get("type") or n.get("metadata_type")).strip() or "node"


def node_to_block(nid: str, n: dict, out_lang: str) -> str:
    head = f"[{node_kind(n)}] {nid}"
    title = node_title(n, out_lang=out_lang)
    body = node_text(n, out_lang=out_lang)
    if title:
        head = f"{head} — {title}"
    return (head + "\n" + body).strip()


def truncate_for_embedding(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars]


def is_jina_v5_model(model_name: str) -> bool:
    return "jina-embeddings-v5" in (model_name or "").lower()


def st_encode(
        encoder: SentenceTransformer,
        texts: List[str],
        *,
        model_name: str,
        is_query: bool,
        batch_size: int,
        show_progress_bar: bool,
) -> np.ndarray:
    kwargs = dict(
        normalize_embeddings=True,
        show_progress_bar=bool(show_progress_bar),
        batch_size=int(batch_size),
    )
    if is_jina_v5_model(model_name):
        kwargs["task"] = "retrieval"
        kwargs["prompt_name"] = "query" if is_query else "document"
    try:
        emb = encoder.encode(texts, **kwargs)
    except TypeError:
        kwargs.pop("task", None)
        kwargs.pop("prompt_name", None)
        emb = encoder.encode(texts, **kwargs)
    return np.asarray(emb, dtype=np.float32)


# -----------------------------
# Reranker Singleton
# -----------------------------
_RERANKER_CACHE = None


def get_reranker(device: str) -> CrossEncoder:
    global _RERANKER_CACHE
    if _RERANKER_CACHE is None:
        dev = "cpu" if device in ("auto", "mps") else device
        _RERANKER_CACHE = CrossEncoder("BAAI/bge-reranker-base", max_length=512, device=dev)
    return _RERANKER_CACHE

# -----------------------------
# Regex Structural Matcher (Adapted for Flat Data)
# -----------------------------

def find_charter_reference_in_query(q: str) -> List[Tuple[str, str, Optional[str]]]:
    references: List[Tuple[str, str, Optional[str]]] = []
    seen = set()

    def add_ref(node_type: str, primary: str, secondary: Optional[str] = None):
        key = (node_type, str(primary), str(secondary) if secondary else None)
        if key not in seen:
            seen.add(key)
            references.append(key)

    _NUMLIST_RE = r'(\d+(?:[\s,]+(?:and\s+)?\d+)*)'

    def _to_articles(m: re.Match) -> str:
        nums = re.findall(r'\d+', m.group(1))
        return ' and '.join(f'Article {n}' for n in nums)

    q_norm = re.sub(r'\bartt\.*?\s+' + _NUMLIST_RE, _to_articles, q, flags=re.IGNORECASE)
    q_norm = re.sub(r'\b(?:Articles?|Arts?\.?)\s+' + _NUMLIST_RE, _to_articles, q_norm, flags=re.IGNORECASE)

    for m in re.finditer(r'\b(?:Article|Art\.?)\s+(\d+)(?:\s+(?:Paragraph|Para\.?)\s+(\d+))?', q_norm,
                         flags=re.IGNORECASE):
        add_ref("article", m.group(1), m.group(2))
    for m in re.finditer(r'\b(?:Part|Partie)\s+([IVXivx]+|\d+)\b', q_norm, flags=re.IGNORECASE):
        add_ref("part", m.group(1), None)
    for m in re.finditer(r'\b(?:Paragraph|Para\.?|Paragraphe)\s+(\d+)\b', q_norm, flags=re.IGNORECASE):
        add_ref("paragraph", m.group(1), None)
    for m in re.finditer(r'\bPoint\s+(\d+)\b', q_norm, flags=re.IGNORECASE):
        add_ref("point", m.group(1), None)

    return references


def candidate_exact_nodes_flat(node_map: Dict[str, dict], node_type: str, primary_id: str,
                               secondary_id: Optional[str] = None) -> List[str]:
    """Finds exact structural nodes without relying on nx.MultiDiGraph."""
    cands = []

    for nid, n in node_map.items():
        lbl_en = safe_str(n.get("label_en")).strip().lower()
        lbl_fr = safe_str(n.get("label_fr")).strip().lower()
        nid_lower = nid.lower()

        if node_type == "part":
            pid = primary_id.upper()
            if lbl_en == f"part {pid}".lower() or lbl_fr == f"partie {pid}".lower():
                cands.append(nid)

        elif node_type == "article":
            if secondary_id:
                # Look for Paragraph explicitly in ID or Label
                t_para_en = f"paragraph {secondary_id}".lower()
                if (f"art_{primary_id}_para_{secondary_id}" in nid_lower or
                        f"article_{primary_id}_paragraph_{secondary_id}" in nid_lower or
                        (f"article {primary_id}" in lbl_en and t_para_en in lbl_en)):
                    cands.append(nid)
            else:
                if lbl_en == f"article {primary_id}".lower() or lbl_fr == f"article {primary_id}".lower():
                    cands.append(nid)

        elif node_type == "paragraph":
            if lbl_en == f"paragraph {primary_id}".lower() or lbl_fr == f"paragraphe {primary_id}".lower():
                cands.append(nid)

        elif node_type == "point":
            if lbl_en == f"point {primary_id}".lower():
                cands.append(nid)

    return cands


def pick_best_candidate_by_similarity(
        candidates: List[str], node_map: Dict[str, dict], encoder: SentenceTransformer,
        out_lang: str, model_name: str, batch_size: int, q_emb: np.ndarray
) -> Optional[str]:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    texts = [(node_title(node_map[c], out_lang=out_lang) + "\n" + node_text(node_map[c], out_lang=out_lang)).strip() for
             c in candidates]
    c_emb = st_encode(encoder, texts, model_name=model_name, is_query=False, batch_size=max(1, int(batch_size)),
                      show_progress_bar=False)
    sims = (c_emb @ q_emb).reshape(-1)
    return candidates[int(np.argmax(sims))]


# -----------------------------
# Data loading & Cache
# -----------------------------

def load_nodes(parquet_path: Path) -> Dict[str, dict]:
    df = pd.read_parquet(parquet_path)
    node_map = {}
    for record in df.to_dict(orient="records"):
        if record.get("node_type") in ['DOC_SECTION', 'ADMISSIBILITY;IMMEDIATE_MEASURE',  'MERITS',  'OBSERVATION/STATEMENT', 'ADMISSIBILITY;MERITS', 'IMMEDIATE_MEASURE']:
            nid = safe_str(record.get("node_id") or record.get("id")).strip()
            if not nid: continue
            clean = {k: v for k, v in record.items() if not (isinstance(v, (float, int)) and pd.isna(v))}
            clean["id"] = nid
            node_map[nid] = clean
    return node_map


def cache_key(parquet_path: Path, model_name: str, out_lang: str,
              max_seq_length: int, trunc_chars: int,
              trust_remote_code: bool, revision: str) -> str:
    stat = parquet_path.stat()
    raw = (f"{parquet_path.name}|{stat.st_size}|{int(stat.st_mtime)}|"
           f"{model_name}|{out_lang}|{max_seq_length}|{trunc_chars}|"
           f"{int(trust_remote_code)}|{revision}")
    crc = binascii.crc32(raw.encode()) & 0xFFFFFFFF
    return f"{crc:08x}"


class FlatIndexCache:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem = {}

    def load(self, parquet_path: Path, model_name: str, out_lang: str,
             device: str, embed_batch_size: int, max_seq_length: int,
             trunc_chars: int, trust_remote_code: bool, revision: str):

        key = cache_key(parquet_path, model_name, out_lang, int(max_seq_length), int(trunc_chars),
                        bool(trust_remote_code), revision or "")
        if key in self._mem: return self._mem[key]

        node_map = load_nodes(parquet_path)
        ids = [nid for nid, n in node_map.items() if node_text(n, out_lang=out_lang).strip()]
        corpus = [truncate_for_embedding(node_text(node_map[nid], out_lang=out_lang).strip(), int(trunc_chars)) for nid
                  in ids]

        emb_path = self.cache_dir / f"emb_{key}.npz"
        ids_path = self.cache_dir / f"ids_{key}.json"

        _device = "cpu" if is_jina_v5_model(model_name) and device in ("auto", "mps") else device
        encoder_kwargs = {"trust_remote_code": bool(trust_remote_code), "revision": (revision or None)}
        if _device != "auto": encoder_kwargs["device"] = _device

        encoder = SentenceTransformer(model_name, **encoder_kwargs)
        try:
            encoder.max_seq_length = int(max_seq_length)
        except:
            pass

        if emb_path.exists() and ids_path.exists():
            saved_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            if saved_ids == ids:
                emb = np.load(emb_path)["emb"]
            else:
                emb = st_encode(encoder, corpus, model_name=model_name, is_query=False,
                                batch_size=int(embed_batch_size), show_progress_bar=True)
                np.savez_compressed(emb_path, emb=emb)
                ids_path.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
        else:
            emb = st_encode(encoder, corpus, model_name=model_name, is_query=False, batch_size=int(embed_batch_size),
                            show_progress_bar=True)
            np.savez_compressed(emb_path, emb=emb)
            ids_path.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")

        nn = NearestNeighbors(metric="cosine")
        nn.fit(emb)

        self._mem[key] = (ids, nn, encoder, node_map)
        return self._mem[key]


INDEX_CACHE = FlatIndexCache(cache_dir=Path(".cache_flat_rag_v2"))


# -----------------------------
# Prompting & LLM
# -----------------------------

def build_prompt(question: str, blocks: List[str], out_lang: str) -> str:
    context = "\n\n---\n\n".join(blocks).strip()
    return (
        "You are a legal expert specializing in the European Social Charter. "
        "Answer the question using ONLY the context below.\n"
        "When building your answer, be aware of the following hierarchy of sources: \n"
        "1. top level: sections of the Revised Charter, their appendix, and their interpretations;\n"
        "2. less relevant: immediate measures and decisions on the merits.\n "
        "Include every relevant piece of information present in the context, do not add useless information. "
        "If the answer is not supported by the context, say so. "
        "When you use information from the context, cite the node IDs and their label.\n "
        "Your target user is a layperson. Adapt the language accordingly. "
        f"Answer in {out_lang}.\n\n"
        f"Question:\n{question}\n\n"
        f"Context:\n{context}\n\n"
        "Answer:"
    )


def ollama_chat(base_url: str, model: str, system_prompt: str, user_prompt: str,
                temperature: float, num_predict: int, top_p: float,
                keep_alive: str, timeout_s: float = 600.0) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt or "You are a helpful assistant."},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False, "keep_alive": keep_alive,
        "options": {"temperature": float(temperature), "top_p": float(top_p), "num_predict": int(num_predict)},
    }
    try:
        r = requests.post(url, json=payload, timeout=timeout_s)
        r.raise_for_status()
        return safe_str(r.json().get("message", {}).get("content") or r.json().get("response", "")).strip()
    except Exception as e:
        raise gr.Error(f"Ollama error: {e}")


# -----------------------------
# Main Retrieval Functions (With Regex)
# -----------------------------

def execute_retrieval(
        question: str, ids: List[str], nn: NearestNeighbors, encoder: SentenceTransformer, node_map: dict,
        model_name: str, out_lang: str, device: str, batch_size: int, retrieve_top_k: int, final_top_k: int,
        enable_reranker: bool, focus_article_query: bool
) -> List[Tuple[str, float]]:
    q_emb = st_encode(encoder, [question], model_name=model_name, is_query=True, batch_size=max(1, int(batch_size)),
                      show_progress_bar=False).reshape(-1)

    pinned_nodes = []

    # 1. Regex Match Module
    # if focus_article_query:
    #     references = find_charter_reference_in_query(question)
    #     if references:
    #         for node_type, primary_id, secondary_id in references:
    #             cands = candidate_exact_nodes_flat(node_map, node_type, primary_id, secondary_id)
    #             focused_node = pick_best_candidate_by_similarity(cands, node_map, encoder, out_lang, model_name,
    #                                                              int(batch_size), q_emb)
    #             if focused_node and focused_node not in pinned_nodes:
    #                 pinned_nodes.append(focused_node)

    # 2. Semantic K-NN Search
    k_to_fetch = int(retrieve_top_k) if enable_reranker else int(final_top_k)
    distances, indices = nn.kneighbors(q_emb.reshape(1, -1), n_neighbors=min(k_to_fetch + len(pinned_nodes), len(ids)))

    knn_candidates = []
    for dist, idx in zip(distances[0].tolist(), indices[0].tolist()):
        nid = ids[idx]
        if nid not in pinned_nodes:
            knn_candidates.append((nid, round(1.0 - float(dist), 4)))

    results = [(nid, 1.0) for nid in pinned_nodes]  # Pinned nodes get max score

    # 3. Optional Reranking
    if enable_reranker:
        reranker = get_reranker(device)
        pairs = []
        valid_candidates = []

        for nid, _ in knn_candidates:
            t = node_text(node_map.get(nid, {}), out_lang=out_lang).strip()
            if t:
                pairs.append((question, truncate_for_embedding(t, 1000)))
                valid_candidates.append(nid)

        if pairs:
            scores = reranker.predict(pairs, batch_size=16)
            ranked_indices = np.argsort(scores)[::-1]
            for idx in ranked_indices:
                if len(results) >= int(final_top_k):
                    break
                nid = valid_candidates[idx]
                results.append((nid, round(float(scores[idx]), 4)))
    else:
        for nid, sim in knn_candidates:
            if len(results) >= int(final_top_k):
                break
            results.append((nid, sim))

    return results


def run_flat_rag(parquet_path_str: str, question: str, expected_nodes_str: str, eval_method: str,
                 model_name: str, out_lang: str, device: str, embed_batch_size: int,
                 max_seq_length: int, trunc_chars: int, trust_remote_code: bool, revision: str,
                 focus_article_query: bool, retrieve_top_k: int, top_k: int, enable_reranker: bool,
                 run_ollama: bool, ollama_base_url: str, ollama_model: str,
                 ollama_system: str, ollama_temp: float, ollama_top_p: float,
                 ollama_num_predict: int, ollama_keep_alive: str):
    parquet_path = Path(parquet_path_str).expanduser()
    ids, nn, encoder, node_map = INDEX_CACHE.load(parquet_path, model_name, out_lang, device, int(embed_batch_size),
                                                  int(max_seq_length), int(trunc_chars), bool(trust_remote_code),
                                                  revision)

    results_tuples = execute_retrieval(
        question, ids, nn, encoder, node_map, model_name, out_lang, device, int(embed_batch_size),
        int(retrieve_top_k), int(top_k), enable_reranker, focus_article_query
    )

    retrieved_ids = [row[0] for row in results_tuples]
    results_table = [[row[0], row[1]] for row in results_tuples]

    expected_list = parse_expected(expected_nodes_str)
    recall, mrr = compute_metrics(retrieved_ids, expected_list, eval_method)
    metrics_str = f"Recall@{top_k}: {recall:.4f} | MRR@{top_k}: {mrr:.4f}\n(Evaluated on {len(retrieved_ids)} flat chunks)"

    blocks = [node_to_block(nid, node_map.get(nid, {"id": nid}), out_lang) for nid in retrieved_ids]
    context_blocks_str = "\n\n---\n\n".join(blocks)
    prompt = build_prompt(question, blocks, out_lang)
    context_pack = "\n".join(retrieved_ids)

    answer = ""
    if run_ollama:
        answer = ollama_chat(ollama_base_url, ollama_model, ollama_system, prompt, float(ollama_temp),
                             int(ollama_num_predict), float(ollama_top_p), ollama_keep_alive)

    return results_table, context_pack, context_blocks_str, prompt, answer, metrics_str


# -----------------------------
# Batch Evaluation Runner
# -----------------------------

def run_flat_batch_evaluation(
        csv_file, parquet_path_str, model_name, out_lang, device, embed_batch_size,
        max_seq_length, trunc_chars, trust_remote_code, revision, focus_article_query,
        retrieve_top_k, top_k, enable_reranker, eval_method
):
    parquet_path = Path(parquet_path_str).expanduser()
    ids, nn, encoder, node_map = INDEX_CACHE.load(parquet_path, model_name, out_lang, device, int(embed_batch_size),
                                                  int(max_seq_length), int(trunc_chars), bool(trust_remote_code),
                                                  revision)

    try:
        csv_path_to_read = csv_file if isinstance(csv_file, str) else csv_file.name
        df = pd.read_csv(csv_path_to_read)
        if 'question' not in df.columns.str.lower():
            df = pd.read_csv(csv_path_to_read, header=None)
            df.columns = ['question', 'Expected answer'] + list(df.columns[2:])
        else:
            df.columns = [c.lower() for c in df.columns]
    except Exception as e:
        raise gr.Error(f"Error parsing CSV: {e}")

    results, prompts_to_zip = [], []

    for idx, row in tqdm(df.iterrows()):
        st_time= time.time()
        question = str(row['question'])
        expected_str = str(row.get('expected', ''))
        if not expected_str or expected_str == 'nan':
            expected_str = str(row.iloc[1]) if len(row) > 1 else ""

        expected_list = parse_expected(expected_str)

        results_tuples = execute_retrieval(
            question, ids, nn, encoder, node_map, model_name, out_lang, device, int(embed_batch_size),
            int(retrieve_top_k), int(top_k), enable_reranker, focus_article_query
        )

        retrieved_ids = [row[0] for row in results_tuples]
        recall, mrr = compute_metrics(retrieved_ids, expected_list, eval_method)
        relaxed_recall, relaxed_mrr = compute_metrics(retrieved_ids, expected_list, 'Relaxed Match (Ignore Paragraphs/Points)')

        context_pack = "\n".join(retrieved_ids)
        blocks = [node_to_block(nid, node_map.get(nid, {"id": nid}), out_lang) for nid in retrieved_ids]
        prompt = build_prompt(question, blocks, out_lang)

        prompt_filename = f"prompt_flat_{idx + 1:03d}.txt"
        end_time= time.time()
        results.append({
            'row_id': idx + 1, 'question': question, 'expected': expected_str,
            f'recall@{top_k}': str(recall), f'MRR@{top_k}': str(mrr),
            f'recall_relaxed@{top_k}': str(relaxed_recall), f'MRR_relaxed@{top_k}': str(relaxed_mrr),
            'context_nodes_included': context_pack, 'prompt_file_reference': prompt_filename,
            'time_taken': str(end_time-st_time),
        })
        prompts_to_zip.append((prompt_filename, prompt))

    out_df = pd.DataFrame(results)
    csv_path = "flat_batch_results.csv"
    out_df.to_csv(csv_path, index=False)

    zip_path = os.path.abspath("flat_batch_evaluation_results.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="flat_batch_results.csv")
        for fname, p_text in prompts_to_zip: zf.writestr(fname, p_text)

    if os.path.exists(csv_path): os.remove(csv_path)
    return zip_path


# -----------------------------
# UI
# -----------------------------

def build_ui(default_parquet: str) -> gr.Blocks:
    with gr.Blocks(title="Heuristic Flat RAG Baseline") as demo:
        gr.Markdown(
            """# Heuristic Flat RAG Baseline
Vector similarity retrieval with **Regex Structural Matching** pinned to the top. **No graph traversal**.
Use this as "Run 2" in your ablation study to isolate the impact of Graph topology."""
        )

        parquet_path = gr.Textbox(label="Node attributes Parquet path", value=default_parquet)

        with gr.Row():
            emb_model = gr.Textbox(label="Embedding model (HF id)", value="google/embeddinggemma-300m")
            out_lang = gr.Dropdown(label="Context language", choices=["both", "en", "fr"], value="fr")

        with gr.Row():
            question = gr.Textbox(label="Question",
                                  placeholder="What does Article 1 Paragraph 2 say about the right to work?", lines=3)
            with gr.Column():
                expected_nodes = gr.Textbox(label="Expected Nodes (Optional - For Evaluation)",
                                            placeholder="['Part_II_Art_2_Para_1']", lines=1)
                eval_method = gr.Radio(choices=["Exact Match", "Relaxed Match (Ignore Paragraphs/Points)"],
                                       value="Exact Match", label="Evaluation Method")

        with gr.Accordion("Retrieval controls", open=False):
            focus_article_query = gr.Checkbox(value=True,
                                              label="focus_article_query — Stage 1: detect 'Article N Paragraph M' (Regex)")
            with gr.Row():
                retrieve_top_k = gr.Slider(0, 200, value=100, step=5,
                                           label="retrieve_top_k (Initial pool fetched by k-NN)")
                top_k = gr.Slider(1, 100, value=50, step=1, label="final_top_k (Context size given to LLM)")
            enable_reranker = gr.Checkbox(value=False, label="Enable Cross-Encoder Reranker")

        with gr.Accordion("Embedding controls", open=False):
            device = gr.Dropdown(label="Embedding device", choices=["auto", "cpu", "mps", "cuda"], value="auto")
            with gr.Row():
                embed_batch_size = gr.Slider(1, 64, value=8, step=1, label="embed_batch_size")
                max_seq_length = gr.Slider(64, 2048, value=512, step=64, label="max_seq_length (tokens)")
            trunc_chars = gr.Slider(0, 20000, value=0, step=500, label="trunc_chars (0 = no truncation)")
            trust_remote_code = gr.Checkbox(value=False, label="trust_remote_code")
            revision = gr.Textbox(value="", label="revision (optional)")

        with gr.Accordion("Batch Evaluation", open=False):
            with gr.Row():
                batch_csv_in = gr.File(label="Input CSV")
                batch_run_btn = gr.Button("Run Batch Evaluation")
            batch_csv_out = gr.File(label="Output Results (ZIP)")

            batch_run_btn.click(
                fn=run_flat_batch_evaluation,
                inputs=[
                    batch_csv_in, parquet_path, emb_model, out_lang,
                    device, embed_batch_size, max_seq_length, trunc_chars,
                    trust_remote_code, revision, focus_article_query, retrieve_top_k, top_k, enable_reranker,
                    eval_method
                ],
                outputs=[batch_csv_out]
            )

        with gr.Accordion("Ollama answering (optional)", open=False):
            run_ollama = gr.Checkbox(value=False, label="Run prompt on Ollama")
            with gr.Row():
                ollama_base_url = gr.Textbox(label="Ollama base URL", value="http://localhost:11434")
                ollama_model = gr.Textbox(label="Ollama model", value="qwen2.5:14b-instruct")
            with gr.Row():
                ollama_temp = gr.Slider(0.0, 1.5, value=0.2, step=0.05, label="temperature")
                ollama_top_p = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="top_p")
            with gr.Row():
                ollama_num_predict = gr.Slider(32, 2048, value=512, step=32, label="num_predict (max tokens)")
                ollama_keep_alive = gr.Textbox(label="keep_alive", value="5m")
            ollama_system = gr.Textbox(label="System prompt",
                                       value="You answer questions using only the provided context and always cite the node IDs you used.",
                                       lines=2)

        run_btn = gr.Button("Run Flat RAG")

        with gr.Row():
            results_table = gr.Dataframe(headers=["node_id", "score"], label="Retrieved nodes (ranked by score)",
                                         interactive=False)
            eval_metrics = gr.Textbox(label="Evaluation Metrics", lines=4, interactive=False)

        context_pack = gr.Textbox(label="Context pack (node IDs)", lines=10)

        with gr.Accordion("Text outputs", open=False):
            context_blocks = gr.Textbox(label="Context blocks", lines=18)
            prompt_box = gr.Textbox(label="Prompt", lines=14)
            answer_box = gr.Textbox(label="Answer (Ollama)", lines=14)

        run_btn.click(
            fn=run_flat_rag,
            inputs=[
                parquet_path, question, expected_nodes, eval_method, emb_model, out_lang,
                device, embed_batch_size, max_seq_length, trunc_chars,
                trust_remote_code, revision, focus_article_query, retrieve_top_k, top_k, enable_reranker,
                run_ollama, ollama_base_url, ollama_model, ollama_system,
                ollama_temp, ollama_top_p, ollama_num_predict, ollama_keep_alive,
            ],
            outputs=[results_table, context_pack, context_blocks, prompt_box, answer_box, eval_metrics],
        )

    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=str, default="node_attributes_complete.parquet")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()

    demo = build_ui(default_parquet=args.parquet)
    demo.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()