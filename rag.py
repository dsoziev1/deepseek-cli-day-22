#!/usr/bin/env python3
"""Ядро RAG (День 22): вопрос → поиск чанков → контекст → ответ LLM.

Два режима:
  * norag — вопрос напрямую в DeepSeek (ответ из «памяти» модели);
  * rag   — top-k чанков из индекса помечаются [S1..Sk], собираются в контекст,
            модель обязана отвечать ТОЛЬКО по ним и ставить inline-цитаты [Sn].

Источники цитирования (из метаданных чанка): source (книга), section (глава),
page_start/end (страница PDF), chunk_id (машинная трассируемость), сам текст.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict

import numpy as np

from embeddings import Embedder
from index_io import load, LoadedIndex
from llm_client import chat

# --- кэш эмбеддеров и индексов (грузим один раз на процесс) ------------------
_EMBEDDERS: dict[str, Embedder] = {}
_INDEXES: dict[str, LoadedIndex] = {}


def get_index(name: str) -> LoadedIndex:
    if name not in _INDEXES:
        _INDEXES[name] = load(name)
    return _INDEXES[name]


def get_embedder(name: str) -> Embedder:
    if name not in _EMBEDDERS:
        _EMBEDDERS[name] = Embedder(name)
    return _EMBEDDERS[name]


@dataclass
class Source:
    label: str          # "S1"
    chunk_id: str
    source: str
    section: str | None
    page_start: int
    page_end: int
    score: float
    text: str

    def citation(self) -> str:
        """Короткая ссылка: CISSP · Chapter 16 · с.806."""
        sec = self.section or "—"
        pg = (f"с.{self.page_start}" if self.page_start == self.page_end
              else f"с.{self.page_start}-{self.page_end}")
        return f"{self.source} · {sec} · {pg}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["citation"] = self.citation()
        return d


# --- поиск -----------------------------------------------------------------

def _match_scope(section: str | None, scope: str) -> bool:
    """Попадает ли раздел чанка в область поиска (глава). Пусто = вся книга."""
    if not scope:
        return True
    sec = (section or "").lower()
    sc = scope.strip().lower()
    m_scope = re.findall(r"chapter\s*(\d+)", sc)
    m_sec = re.findall(r"chapter\s*(\d+)", sec)
    if m_scope and m_sec and m_scope[0] == m_sec[0]:
        return True
    return sc in sec


def retrieve(index_name: str, question: str, k: int = 5,
             scope: str = "") -> tuple[list[Source], dict]:
    """Вернуть (источники, meta). scope — область поиска: имя главы/раздела
    (pre-filter по метаданным) или пусто = поиск по всему индексу.

    meta = {scope, scope_applied, n_candidates} — применился ли фильтр
    (на индексах без разделов, напр. fixed, section=null → фильтр невозможен,
    тихо ищем по всему и ставим scope_applied=False)."""
    idx = get_index(index_name)
    embedder = get_embedder(idx.manifest["embedder"])
    qv = embedder.embed_query(question)
    scope = (scope or "").strip()

    cand = None
    scope_applied = False
    if scope:
        cand = [i for i, r in enumerate(idx.rows)
                if _match_scope(r.get("section"), scope)]
        if cand:
            scope_applied = True
        else:
            cand = None  # ничего не подошло -> ищем по всему

    if cand is not None:                       # поиск ВНУТРИ выбранного раздела
        sub = idx.vectors[cand]
        sc = sub @ qv
        order = np.argsort(-sc)[:k]
        pairs = [(float(sc[j]), cand[int(j)]) for j in order]
    elif idx.faiss_index is not None:          # весь индекс через FAISS
        D, I = idx.faiss_index.search(qv.reshape(1, -1).astype(np.float32), k)
        pairs = [(float(D[0][j]), int(I[0][j]))
                 for j in range(len(I[0])) if I[0][j] != -1]
    else:                                       # весь индекс numpy-перебором
        scores = idx.vectors @ qv
        top = np.argsort(-scores)[:k]
        pairs = [(float(scores[i]), int(i)) for i in top]

    sources = []
    for n, (score, ridx) in enumerate(pairs, 1):
        r = idx.rows[ridx]
        sources.append(Source(
            label=f"S{n}", chunk_id=r["chunk_id"], source=r["source"],
            section=r.get("section"), page_start=r["page_start"],
            page_end=r["page_end"], score=round(score, 3), text=r["text"]))
    meta = {"scope": scope, "scope_applied": scope_applied,
            "n_candidates": len(cand) if cand is not None else len(idx.rows)}
    return sources, meta


def build_context(sources: list[Source]) -> str:
    """Контекст для LLM: каждый чанк с меткой [Sn] и краткой ссылкой."""
    blocks = []
    for s in sources:
        blocks.append(f"[{s.label}] ({s.citation()})\n{s.text}")
    return "\n\n".join(blocks)


# --- промпты ---------------------------------------------------------------

_NORAG_SYS = ("You are an information security (CISSP) expert. Answer the "
              "question concisely and to the point, using your own knowledge.")

_RAG_SYS = (
    "You answer the question STRICTLY from the provided sources. Rules:\n"
    "1) Use only facts from the blocks [S1], [S2], … — do not add anything.\n"
    "2) After each statement, add an inline citation of the source label, e.g. [S1].\n"
    "3) If the sources do not contain the answer, say honestly: "
    "\"The sources do not contain the answer.\"\n"
    "4) Answer in the language of the question, concisely and precisely."
)


# --- ответы ----------------------------------------------------------------

def answer_norag(question: str) -> str:
    return chat([{"role": "system", "content": _NORAG_SYS},
                 {"role": "user", "content": question}], label="norag")


def answer_rag(question: str, index_name: str, k: int = 5,
               scope: str = "") -> dict:
    sources, meta = retrieve(index_name, question, k, scope)
    context = build_context(sources)
    user = (f"Sources:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer per the rules, with [Sn] citations.")
    ans = chat([{"role": "system", "content": _RAG_SYS},
                {"role": "user", "content": user}], label="rag")
    # context/prompt/system — для панели «RAG-данные» (что нашли и что отправили)
    return {"answer": ans, "sources": [s.to_dict() for s in sources],
            "context": context, "prompt": user, "system": _RAG_SYS,
            "scope": meta["scope"], "scope_applied": meta["scope_applied"],
            "n_candidates": meta["n_candidates"]}


def ask(index_name: str, question: str, mode: str, k: int = 5,
        scope: str = "") -> dict:
    """Единая точка: mode in {norag, rag, both}. scope — область поиска."""
    out = {"question": question, "mode": mode, "index": index_name}
    if mode in ("norag", "both"):
        out["norag"] = answer_norag(question)
    if mode in ("rag", "both"):
        out["rag"] = answer_rag(question, index_name, k, scope)
    return out
