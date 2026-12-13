"""
Оценка RAG-пайплайна Dify до и после реранкинга.
Метрики: Recall@K, MRR, nDCG@K, Faithfulness.
Релевантность чанков и faithfulness: LLM-as-Judge (Ollama).

Режимы (EVAL_MODE): before | after | aggregate
"""

import os
import sys
import json
import time
import re
import html
import math
import requests
from typing import List, Dict, Optional
from difflib import SequenceMatcher

# --- автозагрузка .env (чтобы ключ не терялся в новых окнах) ---
def _load_env(path=".env"):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
_load_env()

# =============================================================================
# КОНФИГУРАЦИЯ
# =============================================================================
DIFY_BASE_URL = os.getenv("DIFY_BASE_URL", "http://localhost/v1")
APP_API_KEY = os.getenv("APP_API_KEY", "")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemma3:4b")

GOLD_STANDARD_FILE = os.getenv("GOLD_STANDARD_FILE", "gold_standard1.txt")
RESULTS_BEFORE_FILE = "results_before.json"
RESULTS_AFTER_FILE = "results_after.json"
AGGREGATE_FILE = "evaluation_results.json"

TOP_K = 5
USE_LLM_JUDGE = os.getenv("USE_LLM_JUDGE", "true").lower() == "true"
EVAL_MODE = os.getenv("EVAL_MODE", "before")

# === FAITHFULNESS ===
FAITHFULNESS_ENABLED = os.getenv("EVAL_FAITHFULNESS", "true").lower() == "true"
MAX_CLAIMS = int(os.getenv("FAITHFULNESS_MAX_CLAIMS", "8"))
JUDGE_NUM_CTX = int(os.getenv("JUDGE_NUM_CTX", "8192"))

# =============================================================================
# ЗАГРУЗКА ЭТАЛОННОГО НАБОРА
# =============================================================================
def load_gold_standard(filepath: str) -> List[Dict]:
    questions = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    item = json.loads(line)
                    questions.append({
                        "question": item.get("question", ""),
                        "answer": item.get("answer", ""),
                        "context": item.get("context", "")
                    })
                except json.JSONDecodeError:
                    print(f"  ⚠ Пропущена строка: {line[:50]}...")
    return questions

# =============================================================================
# ОЧИСТКА ОТВЕТА
# =============================================================================
def clean_model_answer(text: str) -> str:
    """Удаляет reasoning-теги и маркеры цитат Dify."""
    if not text:
        return ""
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'', '', cleaned)
    cleaned = re.sub(r'\[фрагмент[^\]]*\]', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'\[[^\]]*\.md\]', '', cleaned)
    cleaned = re.sub(r'\n\s*\n', '\n', cleaned).strip()
    return cleaned

# =============================================================================
# ЗАПРОС К DIFY
# =============================================================================
def query_dify_app(query: str, user_id: str = "eval-user") -> Optional[Dict]:
    if not APP_API_KEY:
        print("  ✗ ОШИБКА: APP_API_KEY не установлен")
        return None
    endpoint = f"{DIFY_BASE_URL}/chat-messages"
    headers = {"Authorization": f"Bearer {APP_API_KEY}", "Content-Type": "application/json"}
    payload = {"inputs": {}, "query": query, "response_mode": "blocking", "user": user_id}
    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=180)
        if response.status_code == 200:
            return response.json()
        print(f"  ✗ Ошибка HTTP {response.status_code}: {response.text[:150]}")
        return None
    except requests.exceptions.Timeout:
        print("  ✗ Таймаут (180с)")
        return None
    except requests.exceptions.ConnectionError:
        print(f"  ✗ Ошибка соединения с {DIFY_BASE_URL}")
        return None
    except Exception as e:
        print(f"  ✗ Ошибка: {str(e)[:100]}")
        return None


def extract_chunks_from_response(response: Dict) -> List[Dict]:
    if not response:
        return []
    metadata = response.get("metadata", {})
    resources = metadata.get("retriever_resources", [])
    chunks = []
    for i, resource in enumerate(resources):
        content = (resource.get("content") or resource.get("text")
                   or resource.get("segment_content", ""))
        if content:
            chunks.append({
                "content": content,
                "score": float(resource.get("score", 0.0)),
                "position": i + 1,
                "document_name": resource.get("document_name", ""),
                "dataset_name": resource.get("dataset_name", "")
            })
    return chunks

# =============================================================================
# ПРОВЕРКА OLLAMA
# =============================================================================
def check_ollama_available() -> bool:
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            names = [m.get("name", "") for m in response.json().get("models", [])]
            if any(JUDGE_MODEL in n for n in names):
                return True
            print(f"  ⚠ Модель {JUDGE_MODEL} не найдена. Доступные: {names[:5]}")
        return False
    except Exception as e:
        print(f"  ⚠ Ollama недоступна: {e}")
        return False

# =============================================================================
# LLM-AS-JUDGE: РЕЛЕВАНТНОСТЬ ЧАНКА
# =============================================================================
LLM_JUDGE_PROMPT = """Ты — эксперт по оценке качества поиска медицинской информации.

ВОПРОС: {question}
ЭТАЛОННЫЙ ОТВЕТ (правильный ответ на вопрос):
{gold_answer}
НАЙДЕННЫЙ ФРАГМЕНТ ДОКУМЕНТА:
{chunk_content}

Содержит ли фрагмент информацию, необходимую для получения эталонного ответа?
YES — содержит ключевые факты (определения, цифры, показания, противопоказания).
NO — не содержит, даже если тема похожая.
Правила: чанк про ретикулярные вены не релевантен вопросу про телеангиэктазии,
если в нём нет определения ТАЭ; числа из эталона должны присутствовать в чанке.
Ответь ТОЛЬКО: YES или NO"""


def is_chunk_relevant_llm(chunk_content: str, gold_answer: str, question: str) -> bool:
    if not chunk_content or not gold_answer:
        return False
    prompt = LLM_JUDGE_PROMPT.format(question=question, gold_answer=gold_answer,
                                     chunk_content=chunk_content[:800])
    try:
        r = requests.post(f"{OLLAMA_BASE_URL}/api/generate",
                          json={"model": JUDGE_MODEL, "prompt": prompt, "stream": False,
                                "options": {"temperature": 0.0, "num_predict": 5,
                                            "num_ctx": JUDGE_NUM_CTX}},
                          timeout=30)
        if r.status_code == 200:
            return "YES" in r.json().get("response", "").strip().upper()
        return False
    except Exception:
        return False


def is_chunk_relevant_heuristic(chunk_content: str, gold_answer: str, threshold: float = 0.6) -> bool:
    if not chunk_content or not gold_answer:
        return False
    chunk_clean = re.sub(r'\s+', ' ', html.unescape(chunk_content)).strip().lower()
    gold_clean = re.sub(r'\s+', ' ', html.unescape(gold_answer)).strip().lower()
    gold_clean = re.sub(r'\s*\.\.\.\s*', ' ', gold_clean)
    gold_clean = re.sub(r'[\[\]\(\)]', '', gold_clean)
    if gold_clean in chunk_clean:
        return True
    stop = {'и','в','на','не','с','по','для','из','от','до','является','это','как','что',
            'при','без','через','между','the','and','or','is','are','of','to','in','a','an'}
    gw = set(gold_clean.split()) - stop
    cw = set(chunk_clean.split())
    if not gw:
        return False
    if len(gw & cw) / len(gw) >= threshold:
        return True
    return SequenceMatcher(None, chunk_clean, gold_clean).ratio() >= 0.5


def is_chunk_relevant(chunk_content: str, gold_answer: str, question: str, use_llm: bool) -> bool:
    if use_llm:
        return is_chunk_relevant_llm(chunk_content, gold_answer, question)
    return is_chunk_relevant_heuristic(chunk_content, gold_answer)


def find_relevant_positions(chunks, gold_answer, question, use_llm) -> List[int]:
    return [c["position"] for c in chunks
            if is_chunk_relevant(c["content"], gold_answer, question, use_llm)]

# =============================================================================
# === FAITHFULNESS ===
# =============================================================================
CLAIM_EXTRACT_PROMPT = """Разбей медицинский ответ на атомарные фактические утверждения.
Каждое утверждение — одно проверяемое事实 (определение, число, показание, противопоказание).
Не включай вводные фразы, ссылки на источники и общие рассуждения.
Верни ТОЛЬКО JSON-массив строк на русском языке.

ОТВЕТ:
{answer}

JSON:"""


def extract_claims(answer: str) -> List[str]:
    """Извлекает атомарные утверждения через LLM (format=json)."""
    if not answer:
        return []
    try:
        r = requests.post(f"{OLLAMA_BASE_URL}/api/generate",
                          json={"model": JUDGE_MODEL,
                                "prompt": CLAIM_EXTRACT_PROMPT.format(answer=answer[:2500]),
                                "stream": False, "format": "json",
                                "options": {"temperature": 0.0, "num_predict": 400,
                                            "num_ctx": JUDGE_NUM_CTX}},
                          timeout=60)
        if r.status_code != 200:
            return []
        data = json.loads(r.json().get("response", ""))
        if isinstance(data, dict):
            data = data.get("claims") or data.get("statements") or []
        return [str(c).strip() for c in data if str(c).strip()][:MAX_CLAIMS]
    except Exception:
        return []


def split_sentences(answer: str) -> List[str]:
    """Fallback: разбиение на предложения, если LLM не вернул JSON."""
    parts = re.split(r'(?<=[.!?])\s+', answer)
    return [p.strip() for p in parts if len(p.strip()) > 15][:MAX_CLAIMS]


def build_context_text(chunks: List[Dict], max_chunks: int = 4, per_chunk: int = 700) -> str:
    return "\n---\n".join(
        f"[{i+1}] {html.unescape(c['content'])[:per_chunk]}"
        for i, c in enumerate(chunks[:max_chunks])
    )


CLAIM_VERIFY_PROMPT = """Ты проверяешь, подтверждается ли утверждение предоставленным контекстом.

КОНТЕКСТ (извлечённые фрагменты документов):
{context}

УТВЕРЖДЕНИЕ: {claim}

YES — утверждение прямо следует из контекста (допускается перефразирование).
NO — утверждение не подтверждается контекстом или противоречит ему.
Используй ТОЛЬКО контекст, не общие знания.
Ответь ТОЛЬКО: YES или NO"""


def verify_claim(claim: str, context_text: str) -> bool:
    try:
        r = requests.post(f"{OLLAMA_BASE_URL}/api/generate",
                          json={"model": JUDGE_MODEL,
                                "prompt": CLAIM_VERIFY_PROMPT.format(context=context_text, claim=claim),
                                "stream": False,
                                "options": {"temperature": 0.0, "num_predict": 5,
                                            "num_ctx": JUDGE_NUM_CTX}},
                          timeout=45)
        if r.status_code == 200:
            return "YES" in r.json().get("response", "").strip().upper()
        return False
    except Exception:
        return False


def evaluate_faithfulness(answer: str, chunks: List[Dict]) -> Dict:
    """
    Faithfulness = доля атомарных утверждений ответа, подтверждённых контекстом.
    Возвращает score=None, если оценка невозможна (нет ответа/чанков/судьи).
    """
    if not answer or not chunks:
        return {"score": None, "claims": [], "supported": 0, "total": 0}
    context_text = build_context_text(chunks)
    claims = extract_claims(answer) or split_sentences(answer)
    if not claims:
        return {"score": None, "claims": [], "supported": 0, "total": 0}
    verdicts = [{"claim": c, "supported": verify_claim(c, context_text)} for c in claims]
    supported = sum(1 for v in verdicts if v["supported"])
    return {"score": supported / len(verdicts), "claims": verdicts,
            "supported": supported, "total": len(verdicts)}

# =============================================================================
# IR-МЕТРИКИ
# =============================================================================
def recall_at_k(relevant_positions: List[int], k: int, total_relevant: int = 1) -> float:
    if total_relevant == 0:
        return 0.0
    hits = sum(1 for p in relevant_positions if p <= k)
    return min(1.0, hits / total_relevant)


def mrr(relevant_positions: List[int]) -> float:
    if not relevant_positions:
        return 0.0
    return 1.0 / min(relevant_positions)


def ndcg_at_k(relevant_positions: List[int], k: int) -> float:
    if not relevant_positions:
        return 0.0
    dcg = sum(1.0 / math.log2(p + 1) for p in relevant_positions if p <= k)
    n_rel = len([p for p in relevant_positions if p <= k])
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_rel))
    return dcg / idcg if idcg > 0 else 0.0


def calculate_ir_metrics(chunks, gold_answer, question, use_llm, k=TOP_K) -> Dict:
    pos = find_relevant_positions(chunks, gold_answer, question, use_llm)
    return {"recall_at_k": recall_at_k(pos, k), "mrr": mrr(pos),
            "ndcg_at_k": ndcg_at_k(pos, k), "relevant_positions": pos,
            "total_chunks": len(chunks)}

# =============================================================================
# СБОР ДАННЫХ
# =============================================================================
def run_evaluation(mode: str):
    mode_label = "БЕЗ реранкинга" if mode == "before" else "С реранкингом"
    output_file = RESULTS_BEFORE_FILE if mode == "before" else RESULTS_AFTER_FILE

    print("=" * 80)
    print(f"ОЦЕНКА: {mode_label.upper()}")
    print("=" * 80)
    print(f"Режим: {mode} | Top K: {TOP_K}")
    print(f"App API Key: {APP_API_KEY[:10]}...{APP_API_KEY[-5:]}" if APP_API_KEY else "Key: НЕ УСТАНОВЛЕН")

    if not APP_API_KEY:
        print("✗ Установите: $env:APP_API_KEY = 'app-...'")
        sys.exit(1)

    use_llm = USE_LLM_JUDGE
    if use_llm:
        print(f"\n[0/4] Проверка Ollama ({OLLAMA_BASE_URL})...")
        if not check_ollama_available():
            print("  ⚠ LLM-judge недоступен → эвристика; faithfulness будет пропущен.")
            use_llm = False

    do_faith = FAITHFULNESS_ENABLED and use_llm
    print(f"Faithfulness: {'ВКЛ' if do_faith else 'ВЫКЛ'} (max claims={MAX_CLAIMS})")

    print(f"\n[1/4] Загрузка {GOLD_STANDARD_FILE}...")
    if not os.path.exists(GOLD_STANDARD_FILE):
        print(f"  ✗ Файл не найден. Папка: {os.getcwd()}")
        sys.exit(1)
    questions = load_gold_standard(GOLD_STANDARD_FILE)
    print(f"    Вопросов: {len(questions)}")

    print(f"\n[2/4] Hit Testing {mode_label} (таймаут 180с, пауза 3с)...")
    results, failed = [], 0

    for i, q in enumerate(questions, 1):
        print(f"\n  Вопрос #{i}/{len(questions)}: \"{q['question'][:60]}...\"")
        response = query_dify_app(q["question"])

        if not response:
            failed += 1
            print("    ✗ Ответ не получен")
            results.append({"question": q["question"], "answer": q["answer"],
                            "context": q["context"], "chunks": [], "model_answer": "",
                            "metrics": {"recall_at_k": 0, "mrr": 0, "ndcg_at_k": 0,
                                        "relevant_positions": []},
                            "faithfulness": {"score": None, "claims": [], "supported": 0, "total": 0}})
            time.sleep(3)
            continue

        chunks = extract_chunks_from_response(response)
        clean_answer = clean_model_answer(response.get("answer", ""))

        print(f"    Чанков: {len(chunks)}")
        for c in chunks[:3]:
            print(f"      pos={c['position']}, score={c['score']:.3f}, text='{c['content'][:50]}...'")

        metrics = calculate_ir_metrics(chunks, q["answer"], q["question"], use_llm, TOP_K)
        print(f"    R@{TOP_K}={metrics['recall_at_k']:.2f}, MRR={metrics['mrr']:.2f}, "
              f"nDCG={metrics['ndcg_at_k']:.2f} | релевантные позиции: {metrics['relevant_positions']}")

        faith = {"score": None, "claims": [], "supported": 0, "total": 0}
        if do_faith:
            faith = evaluate_faithfulness(clean_answer, chunks)
            if faith["score"] is not None:
                print(f"    Faithfulness={faith['score']:.2f} "
                      f"({faith['supported']}/{faith['total']} утверждений подтверждено)")
            else:
                print("    Faithfulness: оценка невозможна (пустой ответ/утверждения)")

        results.append({"question": q["question"], "answer": q["answer"], "context": q["context"],
                        "chunks": chunks, "model_answer": clean_answer,
                        "raw_answer": response.get("answer", ""),
                        "metrics": metrics, "faithfulness": faith})
        time.sleep(3)

    print(f"\n[3/4] Сохранение → {output_file}")
    valid = [r for r in results if r["chunks"]]
    avg = {
        "recall_at_k": sum(r["metrics"]["recall_at_k"] for r in valid) / len(valid) if valid else 0,
        "mrr": sum(r["metrics"]["mrr"] for r in valid) / len(valid) if valid else 0,
        "ndcg_at_k": sum(r["metrics"]["ndcg_at_k"] for r in valid) / len(valid) if valid else 0,
    }
    faith_scores = [r["faithfulness"]["score"] for r in valid
                    if r.get("faithfulness", {}).get("score") is not None]
    avg["faithfulness"] = sum(faith_scores) / len(faith_scores) if faith_scores else 0.0

    report = {"evaluation_date": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode,
              "mode_label": mode_label, "use_llm_judge": use_llm,
              "judge_model": JUDGE_MODEL if use_llm else None,
              "faithfulness_enabled": do_faith, "max_claims": MAX_CLAIMS,
              "total_questions": len(questions), "successful_queries": len(results) - failed,
              "failed_queries": failed, "top_k": TOP_K,
              "average_metrics": avg, "detailed_results": results}
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n[4/4] Итог: успешно {len(results)-failed}/{len(results)}")
    for k, v in avg.items():
        print(f"  {k:<14}: {v:.4f}")
    print(f"\nСохранено: {output_file}")
    if mode == "before":
        print("→ Далее: включите реранкер, опубликуйте, $env:EVAL_MODE='after'")
    else:
        print("→ Далее: $env:EVAL_MODE='aggregate'")

# =============================================================================
# АГРЕГАЦИЯ
# =============================================================================
def aggregate_results():
    print("=" * 80)
    print("СРАВНЕНИЕ ДО / ПОСЛЕ РЕРАНКИНГА")
    print("=" * 80)
    for fn in (RESULTS_BEFORE_FILE, RESULTS_AFTER_FILE):
        if not os.path.exists(fn):
            print(f"✗ Нет {fn}. Сначала выполните оба прогона.")
            return
    with open(RESULTS_BEFORE_FILE, encoding="utf-8") as f:
        rb = json.load(f)
    with open(RESULTS_AFTER_FILE, encoding="utf-8") as f:
        ra = json.load(f)
    ab, aa = rb["average_metrics"], ra["average_metrics"]

    improvement = {}
    for metric in sorted(set(ab) | set(aa)):
        b, a = ab.get(metric, 0.0), aa.get(metric, 0.0)
        delta = a - b
        improvement[metric] = {"before": b, "after": a, "delta": delta,
                               "delta_percent": (delta / b * 100) if b > 0 else 0.0}

    final = {"evaluation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
             "total_questions": rb["total_questions"], "top_k": TOP_K,
             "use_llm_judge": rb.get("use_llm_judge", False),
             "metrics_before_reranking": ab, "metrics_after_reranking": aa,
             "improvement": improvement,
             "detailed_before": rb["detailed_results"], "detailed_after": ra["detailed_results"]}
    with open(AGGREGATE_FILE, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)

    print(f"\n{'Метрика':<16} | {'До':<8} | {'После':<8} | {'Δ':<9} | {'Δ%':<8}")
    print("-" * 64)
    for m, imp in improvement.items():
        print(f"{m:<16} | {imp['before']:<8.4f} | {imp['after']:<8.4f} | "
              f"{imp['delta']:<+9.4f} | {imp['delta_percent']:<+7.1f}%")
    print(f"\n✓ Сохранено: {AGGREGATE_FILE}")

    bb = {r["question"]: r for r in rb["detailed_results"]}
    aa_map = {r["question"]: r for r in ra["detailed_results"]}
    imp_n = unc_n = wor_n = 0
    for q, r in bb.items():
        m2 = aa_map.get(q, {}).get("metrics", {})
        if not m2:
            continue
        d = m2["ndcg_at_k"] - r["metrics"]["ndcg_at_k"]
        if d > 0.01: imp_n += 1
        elif d < -0.01: wor_n += 1
        else: unc_n += 1
    print(f"\nПо вопросам (nDCG): улучшилось {imp_n}, без изменений {unc_n}, ухудшилось {wor_n}")

# =============================================================================
def main():
    if EVAL_MODE == "before":
        run_evaluation("before")
    elif EVAL_MODE == "after":
        run_evaluation("after")
    elif EVAL_MODE == "aggregate":
        aggregate_results()
    else:
        print(f"✗ Неизвестный EVAL_MODE: {EVAL_MODE} (before|after|aggregate)")
        sys.exit(1)


if __name__ == "__main__":
    main()