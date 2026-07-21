#!/usr/bin/env python3
"""
ESC GraphRAG Demo UI (Gradio) + Ollama + Graph Visualization + Reranker

Retrieval pipeline
------------------
Stage 1 — Regex match  : detect an explicit structural reference in the query
                          (e.g. "Article 1 Paragraph 2", "Part I", "Point 3").
Stage 2 — Semantic fall : k-NN over charter-section text embeddings; only
                          reached when Stage 1 finds nothing.
Stage 3 — Redirection   : Reroute Part I Points to Part II Articles.
Stage 4 — Graph Traversal: Pull surrounding sub-graphs and related nodes.
Stage 5 — Reranking     : Cross-Encoder evaluates query + node pairs to surface top context.

Run:
  pip install -r requirements.txt
  python app3.py --graph bare_graph.json --parquet node_attributes.parquet
"""

from __future__ import annotations

import argparse
import ast
import binascii
import json
import re
import zipfile
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
import sys

from langdetect import DetectorFactory

DetectorFactory.seed = 0  # reproducible language detection (unused in pipeline)

try:
    import networkx as nx
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "The 'networkx' package is required but not installed.\n"
        f"Active interpreter: {sys.executable}\n"
        "Fix: activate the project venv and run:  python -m pip install -r requirements.txt"
    ) from exc

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import gradio as gr
import requests
import plotly.graph_objects as go
from sentence_transformers import SentenceTransformer, CrossEncoder


# =============================================================================
# SECTION 1 — Node classification & field helpers
# =============================================================================

def is_charter_node(n: dict) -> bool:
    """True when the node represents a structural section of the ESC document."""
    node_type = safe_str(n.get("metadata_type")).strip()
    return node_type == "'DOC_SECTION'"


def is_interp_node(n: dict) -> bool:
    node_type = safe_str(n.get("metadata_type")).strip()
    res= node_type in ['COMPLAINT', 'ADMISSIBILITY;IMMEDIATE_MEASURE',  'MERITS',  'OBSERVATION/STATEMENT', 'ADMISSIBILITY;MERITS', 'IMMEDIATE_MEASURE']
    return res


def get_rel(e: dict) -> Optional[str]:
    """Extract a relationship label from an edge dict, trying several key names."""
    return e.get("relationship") or e.get("name") or e.get("rel")


def safe_str(x) -> str:
    """Convert any value to str, treating None and NaN as empty string."""
    if x is None:
        return ""
    if isinstance(x, (float, int)) and pd.isna(x):
        return ""
    return str(x)


def node_title(n: dict, out_lang: str = "en") -> str:
    """Return the best available human-readable title for a node."""
    if is_charter_node(n):
        if out_lang == "fr":
            return safe_str(n.get("label_fr") or n.get("label_en") or n.get("label")).strip()
        return safe_str(n.get("label_en") or n.get("label_fr") or n.get("label")).strip()

    if is_interp_node(n):
        if out_lang == "fr":
            return safe_str(n.get("title_fr") or n.get("title_en")).strip() or "Déclaration interprétative"
        return safe_str(n.get("title_en") or n.get("title_fr")).strip() or "Interpretative statement"

    # Fallback: use the node ID as a display title
    return safe_str(n.get("id", ""))


def node_text(n: dict, out_lang: str = "en") -> str:
    """
    Return the body text for a node in the requested language.

    NOTE: out_lang == "both" falls through to the English-first branch;
    combined bilingual rendering is handled at the LLM prompt stage.
    """
    if 'short_text_en' in n and 'short_text_en' != None:
        t_en = safe_str(n.get("short_text_en")).strip()
    else:
        t_en = safe_str(n.get("text_en")).strip()
    if 'short_text_fr' in n and 'short_text_fr' != None:
        t_fr = safe_str(n.get("short_text_fr")).strip()
    else:
        t_fr = safe_str(n.get("text_fr")).strip()
    if out_lang == "fr":
        return t_fr or t_en  # prefer French, fall back to English
    return t_en or t_fr  # prefer English (covers "en" and "both")


def node_kind(n: dict) -> str:
    """Short type tag used in context blocks and graph hover tooltips."""
    if is_charter_node(n):
        return f"Charter Section"
    return safe_str(n.get("metadata_type")).strip()


def node_to_block(nid: str, n: dict, out_lang: str) -> str:
    """Format a node as a plain-text context block for the LLM prompt."""
    head = f"[{node_kind(n)}] {nid}"
    title = node_title(n, out_lang=out_lang)
    body = node_text(n, out_lang=out_lang)
    state_party = safe_str(n.get("metadata_state_party")).strip()

    if title:
        head = f"{head} — {title}"

    if state_party:
        head = f"{head}\nState Party: {state_party}"

    return (head + "\n" + body).strip()


def _is_part_node(n: dict) -> bool:
    """True when the charter node represents a top-level Part (e.g. 'Part I')."""
    return is_charter_node(n) and safe_str(n.get("label_en")).strip().lower().startswith("part ")


# =============================================================================
# SECTION 2 — Graph loading & structural traversal helpers
# =============================================================================

def load_graph_data(graph_path: Path, parquet_path: Path) -> Tuple[Dict[str, dict], nx.MultiDiGraph]:
    """
    Merge the structural JSON graph with the attribute Parquet file.
    """
    data = json.loads(graph_path.read_text(encoding="utf-8"))
    graph_nodes = data.get("nodes", [])
    edges = data.get("links", data.get("edges", []))

    df_nodes = pd.read_parquet(parquet_path)
    if "id" not in df_nodes.columns:
        raise gr.Error(f"Parquet file must contain a 'id' column: {parquet_path}")

    attributes_by_id: Dict[str, dict] = {}
    for record in df_nodes.to_dict(orient="records"):
        nid = safe_str(record.get("id")).strip()
        if not nid:
            continue
        clean = {k: v for k, v in record.items()
                 if not (isinstance(v, (float, int)) and pd.isna(v))}
        clean["id"] = nid
        attributes_by_id[nid] = clean

    node_map: Dict[str, dict] = {}
    G = nx.MultiDiGraph()

    for graph_node in graph_nodes:
        nid = safe_str(graph_node.get("id")).strip()
        if not nid:
            continue
        attrs = dict(attributes_by_id.get(nid, {}))
        attrs["id"] = nid
        node_map[nid] = attrs
        G.add_node(nid, **{k: v for k, v in attrs.items() if k not in ("id", "node_id")})

    for nid, attrs in attributes_by_id.items():
        if nid not in node_map:
            node_map[nid] = attrs
            G.add_node(nid, **{k: v for k, v in attrs.items() if k not in ("id", "node_id")})

    for e in edges:
        rel = get_rel(e)
        source = safe_str(e.get("source")).strip()
        target = safe_str(e.get("target")).strip()
        if not rel or not source or not target:
            continue
        for dangling in (source, target):
            if dangling not in node_map:
                node_map[dangling] = {"id": dangling}
                G.add_node(dangling)
        G.add_edge(source, target, relationship=rel)

    return node_map, G


def build_parent_map(G: nx.MultiDiGraph) -> Dict[str, str]:
    parent: Dict[str, str] = {}
    for u, v, _k, d in G.edges(keys=True, data=True):
        if d.get("relationship") == "has_part" and v not in parent:
            parent[v] = u
    return parent


def children_of(G: nx.MultiDiGraph, nid: str) -> List[str]:
    return [v for _, v, _k, d in G.out_edges(nid, keys=True, data=True)
            if d.get("relationship") == "has_part"]


def part_ancestor(node_map: Dict[str, dict], parent_map: Dict[str, str],
                  nid: str) -> Optional[str]:
    if _is_part_node(node_map.get(nid, {})):
        return nid
    cur = nid
    for _ in range(30):
        cur = parent_map.get(cur)
        if cur is None:
            break
        if _is_part_node(node_map.get(cur, {})):
            return cur
    return None


def collect_descendants(G: nx.MultiDiGraph, start: str, depth_down: int,
                        max_children_per_node: int) -> List[str]:
    out: List[str] = []
    seen: Set[str] = {start}
    frontier: List[str] = [start]

    for _ in range(depth_down):
        nxt: List[str] = []
        for nid in frontier:
            for k in children_of(G, nid)[:max_children_per_node]:
                if k not in seen:
                    seen.add(k)
                    out.append(k)
                    nxt.append(k)
        frontier = nxt
        if not frontier:
            break
    return out


def include_ancestors(selected: List[str], seen: Set[str],
                      parent_map: Dict[str, str], nid: str,
                      max_steps: int, stop_at_part: bool,
                      node_map: Dict[str, dict]) -> None:
    cur = nid
    for _ in range(max_steps):
        cur = parent_map.get(cur)
        if cur is None:
            break
        if cur not in seen:
            seen.add(cur)
            selected.append(cur)
        if stop_at_part and _is_part_node(node_map.get(cur, {})):
            break


def related_non_charter_nodes(G: nx.MultiDiGraph, node_map: Dict[str, dict],
                              target: str) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()

    def _add(nid: str) -> None:
        if nid not in seen:
            seen.add(nid)
            out.append(nid)

    direct_neighbors = set()
    for u, _, _k, d in G.in_edges(target, keys=True, data=True):
        if d.get("relationship") != "has_part":
            direct_neighbors.add(u)
    for _, v, _k, d in G.out_edges(target, keys=True, data=True):
        if d.get("relationship") != "has_part":
            direct_neighbors.add(v)

    for nid in direct_neighbors:
        n_attrs = node_map.get(nid, {})
        if is_charter_node(n_attrs):
            continue

        nid_lower = str(nid).lower()
        ntype = safe_str(n_attrs.get("metadata_type")).strip().lower()
        is_complaint = "complaint" in ntype

        if not is_complaint:
            _add(nid)

        if "dimmed" in nid_lower:
            _add(nid)

        if is_complaint:
            complaint_neighbors = set()
            for u in G.predecessors(nid):
                complaint_neighbors.add(u)
            for v in G.successors(nid):
                complaint_neighbors.add(v)

            for cnid in complaint_neighbors:
                if "dmerits" in str(cnid).lower():
                    _add(cnid)

    return out


# =============================================================================
# SECTION 3 — Embedding & Reranking utilities
# =============================================================================

def truncate_for_embedding(text: str, max_chars: int) -> str:
    return text if max_chars <= 0 or len(text) <= max_chars else text[:max_chars]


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
    kwargs: dict = dict(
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


_RERANKER_CACHE = None


def get_reranker(device: str) -> CrossEncoder:
    """Singleton initialization of the CrossEncoder model."""
    global _RERANKER_CACHE
    if _RERANKER_CACHE is None:
        if device == "auto" or device == "mps":
            dev = "cpu"
        else:
            dev = device
        # Using a faster base model
        _RERANKER_CACHE = CrossEncoder("BAAI/bge-reranker-base", max_length=512, device=dev)
    return _RERANKER_CACHE


# =============================================================================
# SECTION 4 — Index cache  (embeddings + graph layout, memory + disk)
# =============================================================================

def _cache_key(graph_path: Path, parquet_path: Path, model_name: str,
               out_lang: str, max_seq_length: int, trunc_chars: int,
               trust_remote_code: bool, revision: str) -> str:
    gs = graph_path.stat()
    ps = parquet_path.stat()
    raw = (
        f"{graph_path.name}|{gs.st_size}|{int(gs.st_mtime)}|"
        f"{parquet_path.name}|{ps.st_size}|{int(ps.st_mtime)}|"
        f"{model_name}|{out_lang}|{max_seq_length}|{trunc_chars}|"
        f"{int(trust_remote_code)}|{revision}"
    )
    return f"{binascii.crc32(raw.encode()) & 0xFFFFFFFF:08x}"


def _layout_key(graph_path: Path) -> str:
    s = graph_path.stat()
    raw = f"{graph_path.name}|{s.st_size}|{int(s.st_mtime)}"
    return f"{binascii.crc32(raw.encode()) & 0xFFFFFFFF:08x}"


class IndexCache:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict = {}
        self._layout_mem: dict = {}

    def load(self, graph_path: Path, parquet_path: Path, model_name: str,
             out_lang: str, device: str, embed_batch_size: int,
             max_seq_length: int, trunc_chars: int,
             trust_remote_code: bool, revision: str):
        key = _cache_key(graph_path, parquet_path, model_name, out_lang,
                         int(max_seq_length), int(trunc_chars),
                         bool(trust_remote_code), revision or "")

        if key in self._mem:
            return self._mem[key]

        node_map, G = load_graph_data(graph_path, parquet_path)
        parent_map = build_parent_map(G)

        if not node_map:
            raise gr.Error("No nodes were loaded.")

        ids = [
            nid for nid, n in node_map.items()
            if is_charter_node(n) and (safe_str(n.get("text_en")) or safe_str(n.get("text_fr")))
        ]

        corpus = [
            truncate_for_embedding(node_text(node_map[nid], out_lang=out_lang).strip(),
                                   int(trunc_chars))
            for nid in ids
        ]

        corpus_with_ids = [(nid, text) for nid, text in zip(ids, corpus) if text]

        ids = [nid for nid, _ in corpus_with_ids]
        corpus = [text for _, text in corpus_with_ids]

        encoder_kwargs = dict(trust_remote_code=bool(trust_remote_code),
                              revision=(revision or None))
        if device != "auto":
            encoder_kwargs["device"] = device
        encoder = SentenceTransformer(model_name, **encoder_kwargs)
        try:
            encoder.max_seq_length = int(max_seq_length)
        except Exception:
            pass

        emb_path = self.cache_dir / f"emb_{key}.npz"
        ids_path = self.cache_dir / f"ids_{key}.json"

        if emb_path.exists() and ids_path.exists():
            saved_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            if saved_ids == ids:
                emb = np.load(emb_path)["emb"]
            else:
                emb = self._encode_corpus(encoder, corpus, model_name, embed_batch_size)
                self._save_emb(emb, ids, emb_path, ids_path)
        else:
            emb = self._encode_corpus(encoder, corpus, model_name, embed_batch_size)
            self._save_emb(emb, ids, emb_path, ids_path)

        nn = NearestNeighbors(metric="cosine")
        nn.fit(emb)

        result = (ids, nn, encoder, node_map, G, parent_map)
        self._mem[key] = result
        return result

    def get_layout(self, graph_path: Path,
                   G: nx.MultiDiGraph) -> Dict[str, Tuple[float, float]]:
        lk = _layout_key(graph_path)
        if lk in self._layout_mem:
            return self._layout_mem[lk]

        layout_path = self.cache_dir / f"layout_{lk}.json"
        if layout_path.exists():
            raw = json.loads(layout_path.read_text(encoding="utf-8"))
            pos = {nid: (float(xy[0]), float(xy[1])) for nid, xy in raw.items()}
        else:
            pos = nx.spring_layout(G.to_undirected(), seed=42, iterations=200)
            raw = {nid: [float(pos[nid][0]), float(pos[nid][1])] for nid in pos}
            layout_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

        self._layout_mem[lk] = pos
        return pos

    @staticmethod
    def _encode_corpus(encoder: SentenceTransformer, corpus: List[str],
                       model_name: str, batch_size: int) -> np.ndarray:
        emb = np.asarray(
            st_encode(encoder, corpus, model_name=model_name, is_query=False,
                      batch_size=int(batch_size), show_progress_bar=True),
            dtype=np.float32,
        )

        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        return emb

    @staticmethod
    def _save_emb(emb: np.ndarray, ids: List[str],
                  emb_path: Path, ids_path: Path) -> None:
        np.savez_compressed(emb_path, emb=emb)
        ids_path.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")


INDEX_CACHE = IndexCache(cache_dir=Path(".cache_graphrag_charter_v9"))


# =============================================================================
# SECTION 5 — Retrieval pipeline
# =============================================================================

def find_charter_reference_in_query(q: str) -> List[Tuple[str, str, Optional[str]]]:
    references: List[Tuple[str, str, Optional[str]]] = []
    seen: Set[Tuple] = set()

    def add_ref(node_type: str, primary: str,
                secondary: Optional[str] = None) -> None:
        key = (node_type, str(primary), str(secondary) if secondary else None)
        if key not in seen:
            seen.add(key)
            references.append(key)

    _NUMLIST_RE = r'(\d+(?:[\s,]+(?:and\s+|et\s+)?\d+)*)'

    def _to_articles(m: re.Match) -> str:
        nums = re.findall(r'\d+', m.group(1))
        return ' and '.join(f'Article {n}' for n in nums)

    q_norm: str = re.sub(
        r'\bartt\.*?\s+' + _NUMLIST_RE,
        _to_articles,
        q,
        flags=re.IGNORECASE
    )

    q_norm = re.sub(
        r'\b(?:Articles?|Arts?\.?)\s+' + _NUMLIST_RE,
        _to_articles,
        q_norm,
        flags=re.IGNORECASE
    )
    for m in re.finditer(r'\b(?:Article|Art\.?)\s*(\d+)(?:(?:\s+(?:Paragraph|Para\.?|Paragraphe)\s*|\()(\d+)\)?)?', q_norm, flags=re.IGNORECASE):
        add_ref("article", m.group(1), m.group(2))
    for m in re.finditer(r'\b(?:Part|Partie)\s+([IVXivx]+|\d+)\b', q_norm, flags=re.IGNORECASE):
        add_ref("part", m.group(1), None)
    for m in re.finditer(r'\b(?:Paragraph|Para\.?|Paragraphe)\s*(\d+)| \((\d+)\)\b', q_norm, flags=re.IGNORECASE):
        add_ref("paragraph", m.group(1), None)
    for m in re.finditer(r'\bPoint\s+(\d+)\b', q_norm, flags=re.IGNORECASE):
        add_ref("point", m.group(1), None)

    return references


def candidate_exact_nodes(
        node_map: Dict[str, dict], G: nx.MultiDiGraph,
        node_type: str, primary_id: str,
        secondary_id: Optional[str] = None,
) -> List[str]:
    cands: List[str] = []

    if node_type == "part":
        pid = primary_id.upper()
        t_en = f"part {pid}".lower()
        t_fr = f"partie {pid}".lower()
        for nid, n in node_map.items():
            if not is_charter_node(n):
                continue
            if (safe_str(n.get("label_en")).strip().lower() == t_en or
                    safe_str(n.get("label_fr")).strip().lower() == t_fr):
                cands.append(nid)
        return cands

    if node_type == "article":
        t_art = f"article {primary_id}".lower()
        art_cands = [
            nid for nid, n in node_map.items()
            if is_charter_node(n) and (
                    safe_str(n.get("label_en")).strip().lower() == t_art or
                    safe_str(n.get("label_fr")).strip().lower() == t_art
            )
        ]
        if not secondary_id or not art_cands:
            return art_cands

        t_para_en = f"paragraph {secondary_id}".lower()
        t_para_fr = f"paragraphe {secondary_id}".lower()
        para_cands = [
            kid
            for art_id in art_cands
            for kid in children_of(G, art_id)
            if is_charter_node(node_map.get(kid, {})) and (
                    safe_str(node_map[kid].get("label_en")).strip().lower() == t_para_en or
                    safe_str(node_map[kid].get("label_fr")).strip().lower() == t_para_fr
            )
        ]
        return para_cands if para_cands else art_cands

    if node_type == "paragraph":
        t_en = f"paragraph {primary_id}".lower()
        t_fr = f"paragraphe {primary_id}".lower()
        for nid, n in node_map.items():
            if not is_charter_node(n):
                continue
            if (safe_str(n.get("label_en")).strip().lower() == t_en or
                    safe_str(n.get("label_fr")).strip().lower() == t_fr):
                cands.append(nid)
        return cands

    if node_type == "point":
        t_val = f"point {primary_id}".lower()
        for nid, n in node_map.items():
            if not is_charter_node(n):
                continue
            # UPDATED: Now checks both English and French labels
            if (safe_str(n.get("label_en")).strip().lower() == t_val or
                    safe_str(n.get("label_fr")).strip().lower() == t_val):
                cands.append(nid)
        return cands

    return cands


def pick_best_candidate_by_similarity(
        candidates: List[str],
        node_map: Dict[str, dict],
        encoder: SentenceTransformer,
        out_lang: str,
        model_name: str,
        batch_size: int,
        q_emb: np.ndarray,
) -> Optional[str]:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    texts = [
        (node_title(node_map[c], out_lang=out_lang) + "\n"
         + node_text(node_map[c], out_lang=out_lang)).strip()
        for c in candidates
    ]
    c_emb = st_encode(encoder, texts, model_name=model_name, is_query=False,
                      batch_size=max(1, int(batch_size)), show_progress_bar=False)
    sims = (c_emb @ q_emb).reshape(-1)
    return candidates[int(np.argmax(sims))]


def retrieve_seed_nodes(
        q_emb: np.ndarray,
        ids: List[str],
        nn: NearestNeighbors,
        top_k: int,
) -> Tuple[List[List], List[str], Dict[str, float]]:
    distances, indices = nn.kneighbors(
        q_emb.reshape(1, -1), n_neighbors=min(top_k, len(ids))
    )
    rows: List[List] = []
    seed_ids: List[str] = []
    seed_sims: Dict[str, float] = {}

    for dist, idx in zip(distances[0].tolist(), indices[0].tolist()):
        nid = ids[idx]
        sim = round(1.0 - float(dist), 3)
        rows.append([nid, sim])
        seed_ids.append(nid)
        seed_sims[nid] = float(sim)

    return rows, seed_ids, seed_sims


# =============================================================================
# SECTION 6 — LLM prompt & Ollama integration
# =============================================================================

def build_prompt(question: str, blocks: List[str], out_lang: str) -> str:
    context = "\n\n---\n\n".join(blocks).strip()
    lang_instruction = "English and French" if out_lang == "both" else out_lang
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
        f"Answer in {lang_instruction}.\n\n"
        f"Question:\n{question}\n\n"
        f"Context:\n{context}\n\n"
        "Answer:"
    )


def ollama_chat(base_url: str, model: str, system_prompt: str, user_prompt: str,
                temperature: float, num_predict: int, top_p: float, keep_alive: str,
                timeout_s: float = 600.0) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt or "You are a helpful assistant."},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": float(temperature),
                    "top_p": float(top_p),
                    "num_predict": int(num_predict)},
    }
    try:
        r = requests.post(url, json=payload, timeout=timeout_s)
        r.raise_for_status()
        data = r.json()
    except requests.exceptions.ConnectionError as e:
        raise gr.Error(f"Could not connect to Ollama at {url}. Is `ollama serve` running? {e}")
    except requests.exceptions.HTTPError as e:
        raise gr.Error(f"Ollama returned HTTP error: {e}\nResponse: {r.text[:500]}")
    except Exception as e:
        raise gr.Error(f"Unexpected error calling Ollama: {e}")

    return safe_str(
        data.get("message", {}).get("content") or data.get("response", "")
    ).strip()


# =============================================================================
# SECTION 7 — Graph visualisation
# =============================================================================

def make_graph_figure(
        node_map: Dict[str, dict],
        G: nx.MultiDiGraph,
        pos: Dict[str, Tuple[float, float]],
        selected_ids: List[str],
        seed_sims: Dict[str, float],
        per_node_sims: Dict[str, float],
) -> go.Figure:
    selected_set = set(selected_ids)

    def edge_xy(keep) -> Tuple[list, list]:
        xs, ys = [], []
        for u, v in G.edges():
            if keep(u, v):
                x0, y0 = pos.get(u, (0.0, 0.0))
                x1, y1 = pos.get(v, (0.0, 0.0))
                xs += [x0, x1, None]
                ys += [y0, y1, None]
        return xs, ys

    xe_all, ye_all = edge_xy(lambda u, v: True)
    xe_sel, ye_sel = edge_xy(lambda u, v: u in selected_set and v in selected_set)

    edge_all = go.Scatter(x=xe_all, y=ye_all, mode="lines",
                          line=dict(width=1, color="rgba(180,180,180,0.25)"),
                          hoverinfo="skip")
    edge_sel = go.Scatter(x=xe_sel, y=ye_sel, mode="lines",
                          line=dict(width=3, color="rgba(80,80,80,0.6)"),
                          hoverinfo="skip")

    x_ns, y_ns, text_ns = [], [], []
    for nid in G.nodes():
        if nid in selected_set:
            continue
        x, y = pos.get(nid, (0.0, 0.0))
        x_ns.append(x);
        y_ns.append(y)
        n = node_map.get(nid, {"id": nid})
        text_ns.append(f"{nid}<br>{node_kind(n)}<br>{node_title(n)}")

    nodes_ns = go.Scatter(x=x_ns, y=y_ns, mode="markers",
                          marker=dict(size=4, color="rgba(180,180,180,0.35)"),
                          hovertemplate="%{text}<extra></extra>", text=text_ns)

    x_s, y_s, text_s, sizes_s, colors_s, symbols_s = [], [], [], [], [], []
    for nid in selected_ids:
        x, y = pos.get(nid, (0.0, 0.0))
        x_s.append(x);
        y_s.append(y)
        n = node_map.get(nid, {"id": nid})
        sim = float(np.clip(per_node_sims.get(nid, seed_sims.get(nid, 0.0)), 0.0, 1.0))
        is_seed = nid in seed_sims
        sizes_s.append((10 if is_seed else 8) + 24.0 * sim)
        colors_s.append(sim)
        symbols_s.append("circle" if is_charter_node(n) else "diamond")
        text_s.append(
            f"{nid}<br>{node_kind(n)}<br>{node_title(n)}<br>sim={sim:.3f}"
            + ("<br><b>seed</b>" if is_seed else "")
        )

    nodes_sel = go.Scatter(
        x=x_s, y=y_s, mode="markers",
        marker=dict(
            size=sizes_s, color=colors_s, colorscale="YlOrRd",
            cmin=0.0, cmax=1.0,
            line=dict(width=1, color="rgba(40,40,40,0.6)"),
            symbol=symbols_s,
            colorbar=dict(title="similarity", thickness=12),
        ),
        hovertemplate="%{text}<extra></extra>", text=text_s,
    )

    fig = go.Figure(data=[edge_all, edge_sel, nodes_ns, nodes_sel])
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False, hovermode="closest",
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


# =============================================================================
# SECTION 8 — Main query handler & Batch Execution Tools
# =============================================================================

def parse_expected(val) -> List[str]:
    """Helper to safely parse an expected nodes string or representation into a List of strings."""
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
    """Computes Recall and MRR based on exact or relaxed matching rules."""
    if not expected_nodes:
        return 0.0, 0.0

    def relax_id(nid: str) -> str:
        # If relaxed matching is chosen, truncate string at the Article level to ignore Paras/Points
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


def run_query(
        graph_path_str: str, parquet_path_str: str,
        question: str, expected_nodes_str: str, eval_method: str, model_name: str, out_lang: str,
        device: str, embed_batch_size: int, max_seq_length: int,
        trunc_chars: int, trust_remote_code: bool, revision: str,
        top_k: int, seed_same_part: bool, focus_article_query: bool,
        focus_top1: bool, ancestors: int, stop_at_part: bool,
        down: int, max_children: int, max_nodes: int,
        include_interpretations: bool, enable_reranker: bool,
        run_ollama: bool, ollama_base_url: str, ollama_model: str,
        ollama_system: str, ollama_temp: float, ollama_top_p: float,
        ollama_num_predict: int, ollama_keep_alive: str,
):
    graph_path = Path(graph_path_str).expanduser()
    parquet_path = Path(parquet_path_str).expanduser()

    ids, nn, encoder, node_map, G, parent_map = INDEX_CACHE.load(
        graph_path, parquet_path, model_name, out_lang, device,
        int(embed_batch_size), int(max_seq_length), int(trunc_chars),
        bool(trust_remote_code), revision,
    )
    pos = INDEX_CACHE.get_layout(graph_path, G)

    q_emb: np.ndarray = st_encode(
        encoder, [question], model_name=model_name, is_query=True,
        batch_size=max(1, int(embed_batch_size)), show_progress_bar=False,
    ).reshape(-1)

    focused_nodes: List[str] = []
    seed_ids_filtered: List[str] = []
    seed_sims: Dict[str, float] = {}
    seeds_table: List[List] = []

    if focus_article_query:
        references = find_charter_reference_in_query(question)

        if references:
            for node_type, primary_id, secondary_id in references:
                cands = candidate_exact_nodes(node_map, G, node_type, primary_id, secondary_id)
                focused_node = pick_best_candidate_by_similarity(
                    cands, node_map, encoder, out_lang,
                    model_name=model_name, batch_size=int(embed_batch_size),
                    q_emb=q_emb)

                if focused_node and focused_node not in focused_nodes:
                    focused_nodes.append(focused_node)
                    seed_sims[focused_node] = 1.0
                if focused_nodes:
                    seed_ids_filtered = focused_nodes
                    seeds_table = [[nid, 1.0] for nid in focused_nodes]

    if not seed_ids_filtered:
        seeds_table, seed_ids, seed_sims = retrieve_seed_nodes(
            q_emb, ids, nn, int(top_k),
        )
        seed_ids_filtered = list(seed_ids)

        if seed_same_part and seed_ids_filtered:
            best_part = part_ancestor(node_map, parent_map, seed_ids_filtered[0])
            if best_part is not None:
                seed_ids_filtered = [
                    nid for nid in seed_ids_filtered
                    if part_ancestor(node_map, parent_map, nid) == best_part
                ]

        if focus_top1 and seed_ids_filtered:
            seed_ids_filtered = [seed_ids_filtered[0]]

    # =========================================================================
    # Redirection: Redirect Part_I_Point_[X] to Part_II_Art_[X]
    # =========================================================================
    redirected_seeds = []
    for sid in seed_ids_filtered:
        m = re.search(r'part_i_point_(\d+)', sid, flags=re.IGNORECASE)
        if m:
            point_num = m.group(1)
            target = f"Part_II_Art_{point_num}"
            if target not in node_map:
                for nid in node_map:
                    if nid.lower() == f"part_ii_art_{point_num}".lower():
                        target = nid
                        break
            if target in node_map:
                redirected_seeds.append(target)
            else:
                redirected_seeds.append(sid)
        else:
            redirected_seeds.append(sid)

    seen_seeds = set()
    seed_ids_filtered = []
    for sid in redirected_seeds:
        if sid not in seen_seeds:
            seen_seeds.add(sid)
            seed_ids_filtered.append(sid)
    # =========================================================================

    # retrieved_seeds_for_metrics = list(seed_ids_filtered)
    # expected_list = parse_expected(expected_nodes_str)
    #
    # recall, mrr = compute_metrics(retrieved_seeds_for_metrics, expected_list, eval_method)
    #
    # k_val = len(retrieved_seeds_for_metrics)
    # metrics_str = f"Recall@{k_val}: {recall:.4f} | MRR@{k_val}: {mrr:.4f}\n(Evaluated on {k_val} entry charter nodes before expansion)"

    ordered_context_nodes: List[str] = []
    seen_context: Set[str] = set()

    def is_complaint_node(nid: str) -> bool:
        n = node_map.get(nid, {})
        ntype = safe_str(n.get("metadata_type")).strip().lower()
        return "complaint" in ntype

    def _add_node(nid: str) -> None:
        if nid not in seen_context and not is_complaint_node(nid):
            seen_context.add(nid)
            ordered_context_nodes.append(nid)

    for sid in seed_ids_filtered:
        _add_node(sid)

        frontier = [sid]
        while frontier:
            nxt = []
            for curr in frontier:
                for _, v, _k, d in G.out_edges(curr, keys=True, data=True):
                    if v not in seen_context and not is_complaint_node(v):
                        _add_node(v)
                        nxt.append(v)
            frontier = nxt

    # =========================================================================
    # RERANKER INTEGRATION (Toggleable)
    # =========================================================================
    selected: List[str] = []
    chosen_related_nodes: List[str] = []

    if enable_reranker:
        candidate_pool: List[str] = []
        seen_in_pool: Set[str] = set()
        pool_limit = int(max_nodes) * 1.5

        for cid in ordered_context_nodes:
            if len(candidate_pool) >= pool_limit:
                break
            if cid not in seen_in_pool:
                seen_in_pool.add(cid)
                candidate_pool.append(cid)

            if include_interpretations:
                for rid in related_non_charter_nodes(G, node_map, cid):
                    if rid not in seen_in_pool:
                        if len(candidate_pool) < pool_limit:
                            seen_in_pool.add(rid)
                            candidate_pool.append(rid)

        reranker = get_reranker(device)
        pairs = []
        valid_candidates = []

        for nid in candidate_pool:
            t = node_text(node_map.get(nid, {}), out_lang=out_lang).strip()
            if t:
                pairs.append((question, truncate_for_embedding(t, 1000)))
                valid_candidates.append(nid)

        if pairs:
            scores = reranker.predict(pairs, batch_size=16)
            ranked_indices = np.argsort(scores)[::-1]

            for idx in ranked_indices:
                if len(selected) >= int(max_nodes):
                    break
                nid = valid_candidates[idx]
                selected.append(nid)
                if nid not in ordered_context_nodes:
                    chosen_related_nodes.append(nid)
        else:
            selected = candidate_pool[:int(max_nodes)]
            chosen_related_nodes = [nid for nid in selected if nid not in ordered_context_nodes]

    else:
        for cid in ordered_context_nodes:
            if len(selected) >= int(max_nodes):
                break
            selected.append(cid)

            if include_interpretations:
                for rid in related_non_charter_nodes(G, node_map, cid):
                    if rid not in seen_context:
                        if len(selected) < int(max_nodes):
                            seen_context.add(rid)
                            selected.append(rid)
                            chosen_related_nodes.append(rid)
    # =========================================================================

    expected_list = parse_expected(expected_nodes_str)
    recall, mrr = compute_metrics(selected, expected_list, eval_method)

    k_val = len(selected)
    metrics_str = f"Recall@{k_val}: {recall:.4f} | MRR@{k_val}: {mrr:.4f}\n(Evaluated on {k_val} final context nodes)"

    per_node_sims: Dict[str, float] = {}
    sel_texts: List[str] = []
    sel_ids_for_sim: List[str] = []

    for nid in selected:
        t = truncate_for_embedding(
            node_text(node_map.get(nid, {}), out_lang=out_lang).strip(), int(trunc_chars)
        )
        if t:
            sel_texts.append(t)
            sel_ids_for_sim.append(nid)

    if sel_texts:
        batch = max(1, min(16, int(embed_batch_size)))
        emb_sel = np.asarray(
            st_encode(encoder, sel_texts, model_name=model_name, is_query=False,
                      batch_size=batch, show_progress_bar=False),
            dtype=np.float32,
        )
        sims_vec = (emb_sel @ q_emb).reshape(-1)
        for nid, s in zip(sel_ids_for_sim, sims_vec.tolist()):
            per_node_sims[nid] = float(s)

    fig = make_graph_figure(node_map, G, pos, selected, seed_sims, per_node_sims)
    context_pack = "\n".join(selected)
    blocks = [node_to_block(nid, node_map.get(nid, {"id": nid}), out_lang)
              for nid in selected]
    context_blocks = "\n\n---\n\n".join(blocks)
    prompt = build_prompt(question, blocks, out_lang)

    seeds_used_str = "\n".join(seed_ids_filtered)
    related_nodes_str = "\n".join(chosen_related_nodes) if chosen_related_nodes else "(none)"

    answer = ""
    if run_ollama:
        answer = ollama_chat(
            ollama_base_url, ollama_model, ollama_system, prompt,
            float(ollama_temp), int(ollama_num_predict),
            float(ollama_top_p), ollama_keep_alive,
        )

    return (seeds_table, seeds_used_str, context_pack, related_nodes_str,
            fig, context_blocks, prompt, answer, metrics_str)


def run_batch_evaluation(
        csv_file, graph_path_str, parquet_path_str, model_name, out_lang,
        device, embed_batch_size, max_seq_length, trunc_chars,
        trust_remote_code, revision, top_k, seed_same_part,
        focus_article_query, focus_top1, ancestors, stop_at_part,
        down, max_children, max_nodes, include_interpretations, enable_reranker, eval_method
):
    """
    Headless batch evaluator taking a CSV of questions and expected nodes.
    Outputs a ZIP file containing the metrics CSV and individual text files for the prompts.
    """
    if csv_file is None:
        raise gr.Error("Please upload a CSV file.")

    graph_path = Path(graph_path_str).expanduser()
    parquet_path = Path(parquet_path_str).expanduser()

    ids, nn, encoder, node_map, G, parent_map = INDEX_CACHE.load(
        graph_path, parquet_path, model_name, out_lang, device,
        int(embed_batch_size), int(max_seq_length), int(trunc_chars),
        bool(trust_remote_code), revision,
    )

    try:
        # Handle string path from Gradio 4 or file object from Gradio 3
        csv_path_to_read = csv_file if isinstance(csv_file, str) else csv_file.name
        df = pd.read_csv(csv_path_to_read)
        if 'question' not in df.columns.str.lower():
            df = pd.read_csv(csv_path_to_read, header=None)
            if df.shape[1] < 2:
                raise gr.Error("CSV must have at least 2 columns: question, expected")
            df.columns = ['question', 'Expected answer'] + list(df.columns[2:])
        else:
            df.columns = [c.lower() for c in df.columns]
    except Exception as e:
        raise gr.Error(f"Error parsing CSV: {e}")

    results = []
    prompts_to_zip = []

    for idx, row in df.iterrows():
        question = str(row['question'])
        expected_str = str(row.get('expected', ''))
        if not expected_str or expected_str == 'nan':
            expected_str = str(row.iloc[1]) if len(row) > 1 else ""

        expected_list = parse_expected(expected_str)

        q_emb = st_encode(
            encoder, [question], model_name=model_name, is_query=True,
            batch_size=1, show_progress_bar=False,
        ).reshape(-1)

        focused_nodes = []
        seed_ids_filtered = []
        if focus_article_query:
            references = find_charter_reference_in_query(question)
            if references:
                for node_type, primary_id, secondary_id in references:
                    cands = candidate_exact_nodes(node_map, G, node_type, primary_id, secondary_id)
                    focused_node = pick_best_candidate_by_similarity(
                        cands, node_map, encoder, out_lang, model_name, 1, q_emb)
                    if focused_node and focused_node not in focused_nodes:
                        focused_nodes.append(focused_node)
            if focused_nodes:
                seed_ids_filtered = focused_nodes

        if not focused_nodes:
            _, seed_ids, _ = retrieve_seed_nodes(q_emb, ids, nn, int(top_k))
            seed_ids_filtered = list(seed_ids)

            if seed_same_part and seed_ids_filtered:
                best_part = part_ancestor(node_map, parent_map, seed_ids_filtered[0])
                if best_part is not None:
                    seed_ids_filtered = [
                        nid for nid in seed_ids_filtered
                        if part_ancestor(node_map, parent_map, nid) == best_part
                    ]
            if focus_top1 and seed_ids_filtered:
                seed_ids_filtered = [seed_ids_filtered[0]]

        redirected_seeds = []
        for sid in seed_ids_filtered:
            m = re.search(r'part_i_point_(\d+)', sid, flags=re.IGNORECASE)
            if m:
                point_num = m.group(1)
                target = f"Part_II_Art_{point_num}"
                if target not in node_map:
                    for nid in node_map:
                        if nid.lower() == f"part_ii_art_{point_num}".lower():
                            target = nid
                            break
                if target in node_map:
                    redirected_seeds.append(target)
                else:
                    redirected_seeds.append(sid)
            else:
                redirected_seeds.append(sid)

        seen_seeds = set()
        seed_ids_filtered = []
        for sid in redirected_seeds:
            if sid not in seen_seeds:
                seen_seeds.add(sid)
                seed_ids_filtered.append(sid)

        retrieved_seeds = list(seed_ids_filtered)

        ordered_context_nodes = []
        seen_context = set()

        def is_complaint_node(nid):
            n = node_map.get(nid, {})
            ntype = safe_str(n.get("metadata_type")).strip().lower()
            return "complaint" in ntype

        def _add_node(nid):
            if nid not in seen_context and not is_complaint_node(nid):
                seen_context.add(nid)
                ordered_context_nodes.append(nid)

        for sid in seed_ids_filtered:
            _add_node(sid)
            frontier = [sid]
            while frontier:
                nxt = []
                for curr in frontier:
                    for _, v, _k, d in G.out_edges(curr, keys=True, data=True):
                        if v not in seen_context and not is_complaint_node(v):
                            _add_node(v)
                            nxt.append(v)
                frontier = nxt

        selected = []
        if enable_reranker:
            candidate_pool = []
            seen_in_pool = set()
            pool_limit = int(max_nodes) * 1.5

            for cid in ordered_context_nodes:
                if len(candidate_pool) >= pool_limit:
                    break
                if cid not in seen_in_pool:
                    seen_in_pool.add(cid)
                    candidate_pool.append(cid)

                if include_interpretations:
                    for rid in related_non_charter_nodes(G, node_map, cid):
                        if rid not in seen_in_pool:
                            if len(candidate_pool) < pool_limit:
                                seen_in_pool.add(rid)
                                candidate_pool.append(rid)

            reranker = get_reranker(device)
            pairs = []
            valid_candidates = []

            for nid in candidate_pool:
                t = node_text(node_map.get(nid, {}), out_lang=out_lang).strip()
                if t:
                    pairs.append((question, truncate_for_embedding(t, 1000)))
                    valid_candidates.append(nid)

            if pairs:
                scores = reranker.predict(pairs, batch_size=16)
                ranked_indices = np.argsort(scores)[::-1]
                for rank_idx in ranked_indices:
                    if len(selected) >= int(max_nodes):
                        break
                    selected.append(valid_candidates[rank_idx])
            else:
                selected = candidate_pool[:int(max_nodes)]
        else:
            for cid in ordered_context_nodes:
                if len(selected) >= int(max_nodes):
                    break
                selected.append(cid)

                if include_interpretations:
                    for rid in related_non_charter_nodes(G, node_map, cid):
                        if rid not in seen_context:
                            if len(selected) < int(max_nodes):
                                seen_context.add(rid)
                                selected.append(rid)

        recall, mrr = compute_metrics(retrieved_seeds, expected_list, eval_method)
        context_pack = "\n".join(selected)
        blocks = [node_to_block(nid, node_map.get(nid, {"id": nid}), out_lang) for nid in selected]
        prompt = build_prompt(question, blocks, out_lang)

        k_val = len(retrieved_seeds)
        try:
            prompt_filename = f"prompt_{idx + 1:03d}.txt"
        except:
            prompt_filename = f"prompt_{idx + 1:03d}b.txt"
        results.append({
            'row_id': idx + 1,
            'question': question,
            'expected': expected_str,
            f'recall@{top_k}': str(recall),  # <-- Changed to use the slider value
            f'MRR@{top_k}': str(mrr),  # <-- Changed to use the slider value
            'context_nodes_included': context_pack,
            'prompt_file_reference': prompt_filename
        })

        prompts_to_zip.append((prompt_filename, prompt))

    out_df = pd.DataFrame(results)
    csv_path = "batch_results.csv"
    out_df.to_csv(csv_path, index=False)

    # NEW: Ensure the Zip file is saved as an absolute path for Gradio File downloads
    zip_path = os.path.abspath("batch_evaluation_results.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="batch_results.csv")
        for fname, p_text in prompts_to_zip:
            zf.writestr(fname, p_text)

    if os.path.exists(csv_path):
        os.remove(csv_path)

    return zip_path


# =============================================================================
# SECTION 9 — Gradio UI
# =============================================================================

def build_ui(default_graph: str, default_parquet: str) -> gr.Blocks:
    with gr.Blocks(title="ESC GraphRAG Demo (Ollama + Graph) — v9") as demo:
        gr.Markdown(
            """# ESC GraphRAG Demo (Ollama + Graph)
**Retrieval pipeline:** Stage 1 — regex structural match → Stage 2 (fallback) — semantic k-NN.

Embedding safety controls included for large models (e.g. `BAAI/bge-m3`).

- `Invalid buffer size` on Mac MPS → set device=cpu, max_seq_length=512, batch_size=1–4, trunc_chars=2000–4000
- `No module named 'custom_st'` → enable **trust_remote_code** (only for repositories you trust)"""
        )
        with gr.Row():
            graph_path = gr.Textbox(label="Graph JSON path", value=default_graph)
            parquet_path = gr.Textbox(label="Node attributes Parquet path", value=default_parquet)

        with gr.Row():
            emb_model = gr.Textbox(
                label="Embedding model (HF id)",
                value="google/embeddinggemma-300m"
            )
            out_lang = gr.Dropdown(label="Context language",
                                   choices=["both", "en", "fr"], value="en")

        with gr.Row():
            question = gr.Textbox(
                label="Question",
                placeholder="I am an intensive care nurse at a hospital in Hamburg, Germany. During the COVID-19 pandemic in 2020 and 2021, I was regularly scheduled for over 60 hours a week... Does the European Social Charter set a maximum on weekly working hours?",
                lines=3, value="",
            )
            with gr.Column():
                expected_nodes = gr.Textbox(
                    label="Expected Nodes (Optional - For Evaluation Metric Display)",
                    placeholder="['Part_II_Art_2_Para_1', 'Part_II_Art_2_Para_5', 'Part_II_Art_4']",
                    lines=1, value="",
                )
                eval_method = gr.Radio(
                    choices=["Exact Match", "Relaxed Match (Ignore Paragraphs/Points)"],
                    value="Exact Match",
                    label="Evaluation Method"
                )

        with gr.Accordion("Embedding controls (important for bge-m3)", open=False):
            device = gr.Dropdown(label="Embedding device",
                                 choices=["auto", "cpu", "mps", "cuda"], value="auto")
            with gr.Row():
                embed_batch_size = gr.Slider(1, 64, value=8, step=1, label="embed_batch_size")
                max_seq_length = gr.Slider(64, 2048, value=2048, step=64, label="max_seq_length (tokens)")
            trunc_chars = gr.Slider(0, 20000, value=4000, step=500,
                                    label="trunc_chars (characters, 0 = no truncation)")
            trust_remote_code = gr.Checkbox(value=True,
                                            label="trust_remote_code (load custom ST modules)")
            revision = gr.Textbox(value="",
                                  label="revision (optional, e.g. refs/pr/130)")

        with gr.Accordion("Retrieval controls", open=False):
            with gr.Row():
                top_k = gr.Slider(1, 30, value=5, step=1, label="top_k (Stage 2 semantic seeds)")
                seed_same_part = gr.Checkbox(value=False, label="seed_same_part")
            with gr.Row():
                focus_article_query = gr.Checkbox(
                    value=True,
                    label="focus_article_query — Stage 1: detect 'Article N Paragraph M'",
                )
                focus_top1 = gr.Checkbox(value=False,
                                         label="focus_top1 (expand only from top-1 seed)")
            with gr.Row():
                ancestors = gr.Slider(0, 5, value=1, step=1,
                                      label="ancestors (has_part parents per seed)")
                stop_at_part = gr.Checkbox(value=False,
                                           label="stop_at_part (avoid climbing to Charter root)")

        with gr.Accordion("Expansion controls", open=False):
            with gr.Row():
                down = gr.Slider(0, 5, value=3, step=1, label="down (has_part depth)")
                max_children = gr.Slider(5, 200, value=60, step=5, label="max_children per node")
                max_nodes = gr.Slider(10, 300, value=80, step=5, label="max_nodes in context pack")
            enable_reranker = gr.Checkbox(
                value=False,
                label="Enable Cross-Encoder Reranker (Slower, but more accurate)",
            )

        with gr.Accordion("Related node controls", open=False):
            include_interpretations = gr.Checkbox(
                value=True,
                label="include_related_nodes (append non-charter nodes connected to each charter node)",
            )

        with gr.Accordion("Batch Evaluation", open=False):
            gr.Markdown(
                "Upload a CSV file with `question` and `expected` columns. The output will be a ZIP file containing your metrics and individual text files for every generated prompt.")
            with gr.Row():
                batch_csv_in = gr.File(label="Input CSV")
                batch_run_btn = gr.Button("Run Batch Evaluation")
            batch_csv_out = gr.File(label="Output Results (ZIP)")

            batch_run_btn.click(
                fn=run_batch_evaluation,
                inputs=[
                    batch_csv_in, graph_path, parquet_path, emb_model, out_lang,
                    device, embed_batch_size, max_seq_length, trunc_chars,
                    trust_remote_code, revision,
                    top_k, seed_same_part, focus_article_query, focus_top1,
                    ancestors, stop_at_part, down, max_children, max_nodes,
                    include_interpretations, enable_reranker, eval_method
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
            ollama_system = gr.Textbox(
                label="System prompt (Ollama)",
                value="You answer questions using only the provided context "
                      "and always cite the node IDs you used.",
                lines=2,
            )

        run_btn = gr.Button("Run GraphRAG (and optionally Ollama)")

        with gr.Row():
            seeds_table = gr.Dataframe(headers=["node_id", "similarity"],
                                       label="Top semantic seeds (Stage 2)", interactive=False)
            seeds_used = gr.Textbox(label="Seeds used (after filters/focus)", lines=10)
            eval_metrics = gr.Textbox(label="Evaluation Metrics (Entry Nodes)", lines=4, interactive=False)

        with gr.Row():
            context_pack = gr.Textbox(label="Context pack (node IDs)", lines=14)
            chosen_interps = gr.Textbox(label="Related nodes included (IDs)", lines=14)

        gr.Markdown("## Graph view\nSelected nodes highlighted — size ≈ similarity; diamonds = non-charter nodes.")
        graph_plot = gr.Plot(label="Graph visualization (zoom & pan)")

        with gr.Accordion("Text outputs", open=False):
            context_blocks = gr.Textbox(label="Context blocks", lines=18)
            prompt_box = gr.Textbox(label="Prompt (copy/paste into your LLM)", lines=14)
            answer = gr.Textbox(label="Answer (from Ollama, if enabled)", lines=14)

        run_btn.click(
            fn=run_query,
            inputs=[
                graph_path, parquet_path, question, expected_nodes, eval_method, emb_model, out_lang,
                device, embed_batch_size, max_seq_length, trunc_chars,
                trust_remote_code, revision,
                top_k, seed_same_part, focus_article_query, focus_top1,
                ancestors, stop_at_part, down, max_children, max_nodes,
                include_interpretations, enable_reranker,
                run_ollama, ollama_base_url, ollama_model, ollama_system,
                ollama_temp, ollama_top_p, ollama_num_predict, ollama_keep_alive,
            ],
            outputs=[seeds_table, seeds_used, context_pack, chosen_interps,
                     graph_plot, context_blocks, prompt_box, answer, eval_metrics],
        )
    return demo


# =============================================================================
# SECTION 10 — Entry point
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="ESC GraphRAG Demo — Gradio UI with Ollama and graph visualisation"
    )
    ap.add_argument("--graph", type=str, default="bare_graph_complete.json")
    ap.add_argument("--parquet", type=str, default="node_attributes_complete.parquet")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build_ui(default_graph=args.graph, default_parquet=args.parquet).launch(
        server_name=args.host, server_port=args.port,
    )


if __name__ == "__main__":
    main()