"""Владелец: Денис Иртуганов. Индексация и поисковые инструменты."""
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from pypdf import PdfReader
from ..llm import system_prompt
from ..html_document import extract_main
from ..ocr import apply_cached_ocr

STOP = set("как какой какие сколько когда можно нужно что это для или при если мне меня мой быть есть чем после чтобы также его нее она они на по от до из за не ли во со об то и а в с у к о я".split())
SEARCH_STOP = {"нияу", "мифи", "универ", "каких", "какая", "какую", "каком", "может", "могут",
               "вправе", "проход", "провод"}
FORM_INFLECTIONS = {"форма", "формы", "форме", "форму", "формой", "формах", "формам"}
ADMISSION_LEVELS = {
    "vocational": r"\bспо\b|\bсредн\w*\s+профессиональн\w*\s+образован",
    "undergraduate": r"\bбакалавриат\w*|\bспециалитет\w*",
    "masters": r"\bмагистратур\w*",
    "postgraduate": r"\bаспирантур\w*",
    "residency": r"\bординатур\w*",
}


def tokens(text):
    return [w[:6] for w in re.findall(r"[а-яёa-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP]


def search_tokens(text):
    return ["форм" if word in FORM_INFLECTIONS else word for word in tokens(text) if word not in SEARCH_STOP]


def local_vector(text):
    vector = [0.0] * 384
    for token in tokens(text):
        value = int(hashlib.sha256(token.encode()).hexdigest(), 16)
        vector[value % len(vector)] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def cosine(left, right):
    if len(left) != len(right):
        raise ValueError("Embedding dimension changed; reindex documents")
    norm = math.sqrt(sum(v*v for v in left) * sum(v*v for v in right))
    return sum(a*b for a, b in zip(left, right)) / norm if norm else 0.0


def split_chunks(text, limit=1200):
    """Разбивает текст по предложениям с перекрытием."""
    sentences = re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z«0-9])", text)
    current = ""
    previous = ""
    for sentence in sentences:
        if len(sentence) > limit:
            if current:
                yield current
                current = ""
            words = sentence.split()
            for word in words:
                if len(current) + len(word) + 1 > limit and current:
                    yield current
                    current = ""
                current = (current + " " + word).strip()
            previous = ""
            continue
        if current and len(current) + len(sentence) + 1 > limit:
            yield current
            current = previous if len(previous) < limit // 3 else ""
        current = (current + " " + sentence).strip()
        previous = sentence
    if current:
        yield current


class RetrievalAgent:
    def __init__(self, store, llm, settings):
        self.store, self.llm, self.settings = store, llm, settings
        self.embedding_id = settings.embedding_model or "local-hash-384-v1"

    def vectors(self, texts):
        return self.llm.embed(texts) if self.settings.embedding_model else [local_vector(t) for t in texts]

    def ingest(self, path, source=None, metadata=None):
        path = Path(path)
        if path.suffix.lower() == ".pdf":
            pages = [(i, page.extract_text() or "") for i, page in enumerate(PdfReader(path).pages, 1)]
            pages, ocr_metadata = apply_cached_ocr(path, pages)
            metadata = {**(metadata or {}), **ocr_metadata}
        elif path.suffix.lower() in {".md", ".txt"}:
            pages = [(1, path.read_text(encoding="utf-8"))]
        elif path.suffix.lower() in {".html", ".htm"}:
            document = extract_main(path.read_text(encoding="utf-8"), source or str(path))
            pages = [(1, document.title + "\n" + document.text)]
            metadata = {**(metadata or {}), "source_type": "html"}
        else:
            raise ValueError("Supported documents: PDF, TXT, MD, MEPhI HTML")
        if not any(len(text.strip()) > 40 for _, text in pages):
            raise ValueError(f"No text layer in {path.name}; OCR required before indexing")
        source = source or str(path.resolve())
        metadata = {**(metadata or {}), "embedding_model": self.embedding_id}
        records = []
        for page, text in pages:
            text = re.sub(r"\s+", " ", text).strip()
            for start, chunk in enumerate(split_chunks(text)):
                if len(chunk) < 40:
                    continue
                identifier = hashlib.sha256(f"{source}:{page}:{start}:{chunk}".encode()).hexdigest()[:20]
                records.append((identifier, source, page, chunk))
        if not records:
            raise ValueError("No indexable text")
        vectors = self.vectors([r[3] for r in records])
        if len(vectors) != len(records):
            raise ValueError("Embedding response count mismatch")
        with self.store.connect() as db:
            db.execute("DELETE FROM chunks WHERE source=?", (source,))
            db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?)",
                           [(*r, json.dumps(v), json.dumps(metadata, ensure_ascii=False)) for r, v in zip(records, vectors)])
        return len(records)

    def search(self, query, method="hybrid", limit=6, *, reference_date=None, document_hint="", admission_level=None):
        if method not in {"hybrid", "keyword", "vector"}:
            raise ValueError("Unknown search method")
        query_words = search_tokens(query)
        query_terms = set(query_words)
        document_terms = set(search_tokens(document_hint)) - {"положе", "правил", "приказ", "реглам"}
        query_pairs = set(zip(query_words, query_words[1:]))
        vector = self.vectors([query])[0] if method != "keyword" else None
        candidates = []
        document_frequency = Counter()
        for row in self.store.chunks():
            metadata = row["metadata"]
            if metadata.get("embedding_model") != self.embedding_id:
                raise ValueError("Embedding model changed; reindex the corpus")
            if (admission_level and metadata.get("category") == "admissions"
                    and metadata.get("education_level") not in {None, admission_level}):
                continue
            if reference_date and metadata.get("category") == "scholarships":
                start, end = metadata.get("valid_from"), metadata.get("valid_until")
                if (start and start > reference_date) or (end and end < reference_date):
                    continue
            words = search_tokens(row["text"])
            counts = Counter(words)
            document_frequency.update(query_terms.intersection(counts))
            candidates.append((row, words, counts))

        if not candidates:
            return []
        average_length = max(1, sum(len(words) for _, words, _ in candidates) / len(candidates))
        # BM25: редкое слово даёт больше сигнала, длинный фрагмент не выигрывает только за счёт длины.
        weights = {term: math.log1p((len(candidates) - count + .5) / (count + .5))
                   for term, count in document_frequency.items()}
        normalizer = 2.2 * sum(weights.values()) or 1
        results = []
        for row, words, counts in candidates:
            matching_terms = query_terms.intersection(counts)
            if not matching_terms and (method == "keyword" or not self.settings.embedding_model):
                continue
            length_penalty = 1.2 * (.35 + .65 * len(words) / average_length)
            lexical = sum(weights[term] * 2.2 * counts[term] / (counts[term] + length_penalty)
                          for term in sorted(matching_terms)) / normalizer
            if query_pairs:
                # Соседние термины помогают отличить прямую норму от случайных упоминаний.
                phrase = len(query_pairs.intersection(zip(words, words[1:]))) / len(query_pairs)
                lexical = .8 * lexical + .2 * phrase
            semantic = cosine(vector, row["vector"]) if vector else 0.0
            score = lexical if method == "keyword" else semantic if method == "vector" else .75 * lexical + .25 * semantic
            if document_terms and matching_terms:
                title_terms = set(search_tokens(row["metadata"].get("title", "")))
                score += .25 * len(document_terms & title_terms) / len(document_terms)
            if score < .12:
                continue
            results.append({k: v for k, v in row.items() if k != "vector"} | {"score": round(score, 4)})
        return sorted(results, key=lambda r: (-r["score"], r["id"]))[:limit]

    def run(self, state):
        evaluation = state.get("evaluation") or {}
        verification = state.get("verification", {})
        queries = evaluation.get("retry_queries") or verification.get("retry_queries") or state["queries"]
        methods = {"hybrid_search": "hybrid", "keyword_search": "keyword", "vector_search": "vector"}
        searches, events = {}, []
        levels = [level for level, pattern in ADMISSION_LEVELS.items() if re.search(pattern, state["question"], re.IGNORECASE)]
        admission_level = levels[0] if len(levels) == 1 else None

        def find(query, method, document_hint=""):
            key = (method, query.strip(), document_hint)
            if key not in searches:
                searches[key] = self.search(key[1], method, limit=5, reference_date=state.get("reference_date"),
                                            document_hint=document_hint, admission_level=admission_level)
            return searches[key]

        tools = [{"type": "function", "function": {"name": name, "description": description,
                 "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False}}}
                 for name, description in [("hybrid_search", "Гибридный поиск норм"), ("keyword_search", "Точное совпадение терминов и номеров"), ("vector_search", "Поиск по сходству векторов")]]
        messages = [{"role": "system", "content": system_prompt() + f"\nТы Retrieval Agent. Найди прямую норму, затем условия и исключения по каждой подзадаче. Подавай короткие запросы терминами регламента. Для разных аспектов используй разные запросы; не добавляй близкие темы, которых нет в вопросе. Объединяй независимые запросы в один раунд вызовов инструментов. При достаточных источниках сразу завершай поиск. Максимум {self.settings.retrieval_rounds} раунда инструментов."},
                    {"role": "user", "content": json.dumps({"question": state["question"], "queries": queries,
                                                          "question_parts": state.get("question_parts", []),
                                                          "profile": state["profile"], "verification": verification,
                                                          "evaluation": evaluation}, ensure_ascii=False)}]
        budget = 12
        for _ in range(self.settings.retrieval_rounds):
            message = self.llm.chat(messages, tools)
            calls = message.get("tool_calls", [])
            if not calls:
                break
            if len(calls) > budget:
                raise ValueError("Retrieval tool budget exceeded")
            budget -= len(calls)
            messages.append({k: message[k] for k in ("role", "content", "tool_calls") if k in message})
            for call in calls:
                function = call["function"]
                name = function["name"]
                try:
                    arguments = json.loads(function.get("arguments", ""))
                except (TypeError, json.JSONDecodeError):
                    arguments = None
                query = arguments.get("query") if isinstance(arguments, dict) else None
                if name not in methods or not isinstance(query, str) or not 1 <= len(query.strip()) <= 6000:
                    messages.append({"role": "tool", "tool_call_id": call["id"],
                                     "content": '{"error":"Укажите допустимый инструмент и непустую строку query."}'})
                    events.append({"agent": "retrieval", "event": "invalid_tool_call", "tool": name})
                    continue
                rows = find(query, methods[name])
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(rows, ensure_ascii=False)})
                events.append({"agent": "retrieval", "event": "tool_call", "tool": name, "query": query, "hits": len(rows)})
        question = state["question"].strip()
        parts = [part.strip() for part in state.get("question_parts", []) if part.strip()]
        parts = parts or re.split(r"(?<=\?)\s+", question, maxsplit=4)
        direct_queries = dict.fromkeys([*parts, question])
        direct = [find(part, "keyword") for part in direct_queries]
        named_document = re.split(r"\s+(?=по\s+(?:положению|приказу|правилам|регламенту)\b|согласно\b)",
                                  question, maxsplit=1, flags=re.IGNORECASE)
        if len(named_document) == 2 and len(search_tokens(named_document[0])) >= 2:
            topic, hint = named_document
            direct.insert(0, find(topic, "keyword", hint))
        followup_queries = dict.fromkeys(query.strip() for query in queries if query.strip())
        followups = [find(query, "keyword") for query in followup_queries if query not in direct_queries]
        # Сначала по одному источнику на каждую часть, затем новые направления поиска.
        first_hits = [rows[0] for rows in direct if rows]
        first_hits += [rows[0] for rows in followups if rows][:2]
        first_hits += [rows[1] for rows in direct if len(rows) > 1]

        previous = state.get("evidence", [])
        if verification.get("supported"):
            cited = {claim["source_id"] for claim in state.get("draft", {}).get("claims", [])}
            first_hits += [row for row in previous if row["id"] in cited][:4]
        first_hits += previous[:2]

        # Баллы разных запросов и инструментов напрямую несопоставимы.
        candidates = {}
        ranks = Counter()
        for ranking in [*searches.values(), previous]:
            for position, row in enumerate(ranking, 1):
                identifier = row["id"]
                candidates.setdefault(identifier, row)
                ranks[identifier] += 1 / (5 + position)
        fused = sorted(candidates.values(), key=lambda row: -ranks[row["id"]])
        question = question.lower()
        if (re.search(r"академическ\w*\s+задолженност", question)
                and re.search(r"ликвидир|ликвидац|сколько\s+раз|число\s+попыток|количество\s+(?:попыток|пересдач)",
                              question)):
            limits = find("академическая задолженность вправе пройти промежуточную аттестацию не более раз", "keyword")[:2]
            first_hits = limits[:1] + first_hits + limits[1:]
        evidence = self.with_clause_continuations(first_hits + fused, limit=24)
        return {"evidence": evidence, "trace": state["trace"] + events + [{"agent": "retrieval", "event": "evidence_ready", "count": len(evidence)}]}

    def with_clause_continuations(self, ranked, limit):
        evidence = {}
        with self.store.connect() as db:
            for row in ranked:
                if len(evidence) >= limit:
                    break
                if row["id"] in evidence:
                    continue
                evidence[row["id"]] = row
                marker = re.search(r"(?:^|\s)(\d+(?:\.\d+)+\.)$", row["text"])
                if not marker or len(evidence) >= limit:
                    continue
                # После разбиения номер пункта может остаться на конце предыдущего фрагмента.
                continuation = db.execute(
                    "SELECT id, source, page, text, metadata FROM chunks "
                    "WHERE source=? AND page=? AND id!=? AND text LIKE ? ORDER BY id LIMIT 1",
                    (row["source"], row["page"], row["id"], marker[1] + " %"),
                ).fetchone()
                if continuation:
                    item = dict(continuation)
                    item["metadata"] = json.loads(item["metadata"])
                    item["score"] = row["score"]
                    evidence.setdefault(item["id"], item)
        return list(evidence.values())
