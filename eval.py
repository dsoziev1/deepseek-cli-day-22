#!/usr/bin/env python3
"""Автоматический анализ качества (День 22): no-RAG vs RAG на наборе вопросов.

Для каждого вопроса:
  1) получаем ответ без RAG и с RAG (поиск в заданной области scope);
  2) DeepSeek-судья оценивает КАЖДЫЙ ответ по двум осям 0–100 относительно
     эталонного ответа: КОРРЕКТНОСТЬ (фактическая верность) и ПОЛНОТА
     (охват ключевых пунктов), и выносит понятный вердикт: RAG / без RAG /
     одинаково;
  3) фиксируем, применился ли фильтр области (scope) и из каких разделов
     реально пришли чанки.

Любой вопрос — dict: question / expected_answer / scope.
"""

from __future__ import annotations

import json

from rag import ask
from llm_client import chat
from config import has_deepseek

_JUDGE_SYS = (
    "You are a strict examiner. You are given a question, the EXPECTED ANSWER, "
    "and two candidate answers (NO-RAG and RAG). Rate EACH candidate on two "
    "axes from 0 to 100:\n"
    " - correctness: how factually correct it is vs the expected answer;\n"
    " - completeness: how fully it covers the key points of the expected answer.\n"
    "Then give a verdict on which mode answered better overall. Respond STRICTLY "
    'as JSON: {"norag_correct":int,"norag_complete":int,"rag_correct":int,'
    '"rag_complete":int,"verdict":"rag|norag|equal","comment":"short reason"}.'
)


def _grade(question, expected, norag, rag_answer) -> dict:
    user = (f"Question: {question}\n\nExpected answer: {expected}\n\n"
            f"NO-RAG answer:\n{norag[:1200]}\n\nRAG answer:\n{rag_answer[:1200]}")
    raw = chat([{"role": "system", "content": _JUDGE_SYS},
                {"role": "user", "content": user}], label="judge").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):raw.rfind("}") + 1]
    try:
        g = json.loads(raw)
        for kk in ("norag_correct", "norag_complete", "rag_correct", "rag_complete"):
            g[kk] = int(g.get(kk, 0))
        return g
    except (json.JSONDecodeError, ValueError, TypeError):
        return {"norag_correct": 0, "norag_complete": 0, "rag_correct": 0,
                "rag_complete": 0, "verdict": "equal",
                "comment": f"unparsed: {raw[:80]}"}


def evaluate_one(q: dict, index_name: str, k: int = 5) -> dict:
    scope = q.get("scope", "")
    res = ask(index_name, q["question"], "both", k, scope)
    norag = res.get("norag", "")
    rag = res.get("rag", {})
    rag_answer = rag.get("answer", "")
    sources = rag.get("sources", [])
    out = {
        "id": q.get("id"),
        "question": q["question"],
        "expected_answer": q.get("expected_answer", ""),
        "scope": scope,
        "scope_applied": rag.get("scope_applied", False),
        "retrieved_sections": [s.get("section") for s in sources],
        "norag_answer": norag,
        "rag_answer": rag_answer,
        "sources": sources,
        "rag_context": rag.get("context", ""),
        "rag_prompt": rag.get("prompt", ""),
        "rag_system": rag.get("system", ""),
    }
    if has_deepseek() and q.get("expected_answer"):
        out["grade"] = _grade(q["question"], q["expected_answer"], norag, rag_answer)
    return out


def evaluate_all(questions: list[dict], index_name: str, k: int = 5) -> dict:
    rows = [evaluate_one(q, index_name, k) for q in questions]
    agg = {"norag_correct": 0, "norag_complete": 0,
           "rag_correct": 0, "rag_complete": 0,
           "verdict": {"rag": 0, "norag": 0, "equal": 0}, "n_graded": 0}
    for r in rows:
        g = r.get("grade")
        if not g:
            continue
        agg["n_graded"] += 1
        for kk in ("norag_correct", "norag_complete", "rag_correct", "rag_complete"):
            agg[kk] += g.get(kk, 0)
        v = g.get("verdict", "equal")
        if v in agg["verdict"]:
            agg["verdict"][v] += 1
    n = max(agg["n_graded"], 1)
    avg = {kk: round(agg[kk] / n) for kk in
           ("norag_correct", "norag_complete", "rag_correct", "rag_complete")}
    return {"index": index_name, "k": k, "rows": rows,
            "avg": avg, "verdict": agg["verdict"], "n_graded": agg["n_graded"],
            "total": len(rows)}


if __name__ == "__main__":
    import argparse
    from questions import all_questions
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="cissp__structure__fastembed__p1-1361")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()
    rep = evaluate_all(all_questions(), args.index, args.k)
    print(json.dumps({"avg": rep["avg"], "verdict": rep["verdict"]},
                     ensure_ascii=False, indent=2))
