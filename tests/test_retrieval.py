import json
import pytest
from intem.config import Settings
from intem.agents.retrieval import RetrievalAgent
from intem.corpus import Links, fetch
import httpx


def test_reindex_replaces_old_chunks(indexed, tmp_path):
    path = tmp_path / "new.txt"
    path.write_text("Измененные правила перевода обучающихся. Перевод возможен только при наличии свободных мест.", encoding="utf-8")
    indexed.retrieval.ingest(path, source="https://mephi.ru/test-fixture.pdf")
    assert len(indexed.store.chunks()) == 1
    assert not indexed.retrieval.search("академическая задолженность")
    assert indexed.retrieval.search("перевод")


def test_embedding_model_mismatch_requires_reindex(indexed):
    retrieval = RetrievalAgent(indexed.store, None, Settings(embedding_model="different"))
    with pytest.raises(ValueError, match="reindex"):
        retrieval.search("перевод", method="keyword")


def test_llm_autonomously_selects_tools(indexed):
    class ToolLLM:
        count = 0
        def chat(self, messages, tools):
            self.count += 1
            if self.count == 1:
                return {"role": "assistant", "content": None, "tool_calls": [{"id": "call1", "type": "function", "function": {"name": "keyword_search", "arguments": json.dumps({"query": "перевод"})}}]}
            assert messages[-1]["role"] == "tool"
            assert json.loads(messages[-1]["content"])
            return {"role": "assistant", "content": "Достаточно источников"}
    retrieval = RetrievalAgent(indexed.store, ToolLLM(), Settings())
    result = retrieval.run({"question": "Как перевестись?", "queries": ["перевод"], "profile": {}, "trace": []})
    assert result["evidence"]
    assert result["trace"][0]["tool"] == "keyword_search"


def test_official_link_parser():
    parser = Links()
    parser.feed('<a href="/doc.pdf">Положение <b>о переводе</b></a>')
    assert parser.links == [("Положение о переводе", "https://mephi.ru/doc.pdf")]


def test_download_rejects_redirect_outside_official_site():
    def handler(request):
        return httpx.Response(302, headers={"Location": "https://example.com/doc.pdf"})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="main mephi.ru"):
            fetch(client, "https://mephi.ru/doc.pdf")


def test_scholarship_search_respects_requested_date(app, tmp_path):
    path = tmp_path / "rates.txt"
    path.write_text("Минимальный размер государственной академической стипендии для бакалавров.", encoding="utf-8")
    old, current = "https://mephi.ru/rates-2025.pdf", "https://mephi.ru/rates-2026.pdf"
    for url, start, end in [(old, "2025-02-01", "2026-01-31"), (current, "2026-02-01", "2027-01-31")]:
        app.retrieval.ingest(path, source=url, metadata={
            "category": "scholarships", "valid_from": start, "valid_until": end,
        })

    query = "минимальный размер академической стипендии"
    for date, expected in [(None, {old, current}), ("2026-01-31", {old}), ("2026-12-01", {current})]:
        rows = app.retrieval.search(query, method="keyword", reference_date=date)
        assert {row["source"] for row in rows} == expected


def test_retrieval_keeps_continuation_of_split_numbered_clause(app, tmp_path):
    path = tmp_path / "regulation.txt"
    path.write_text(
        "Правила пересдачи " + "устанавливаются университетом " * 37
        + ". 1.7. Обучающиеся вправе пройти промежуточную аттестацию по дисциплине не более двух раз.",
        encoding="utf-8",
    )
    source = "https://mephi.ru/rules.txt"
    assert app.retrieval.ingest(path, source=source) == 2
    selected = app.retrieval.search("правила пересдачи", method="keyword", limit=1)
    assert selected[0]["text"].endswith("1.7.")

    evidence = app.retrieval.with_clause_continuations(selected, limit=2)
    assert evidence[1]["source"] == source and evidence[1]["page"] == selected[0]["page"]
    assert "не более двух раз" in evidence[1]["text"]


def test_retrieval_searches_for_the_limit_when_question_asks_for_attempt_count(app, tmp_path):
    class NoToolsProvider:
        def chat(self, messages, tools):
            return {"role": "assistant", "content": "Поиск завершён"}

    path = tmp_path / "attempts.txt"
    path.write_text(
        "В случае академической задолженности пройти повторную промежуточную аттестацию "
        "по дисциплине можно не более двух раз.",
        encoding="utf-8",
    )
    app.retrieval.ingest(path)
    app.retrieval.llm = NoToolsProvider()
    result = app.retrieval.run({
        "question": "При академической задолженности сколько раз можно сдать аттестацию?",
        "queries": ["аттестация"],
        "profile": {},
        "trace": [],
    })
    assert "не более двух раз" in result["evidence"][0]["text"]


def test_retry_retains_previously_cited_evidence(indexed, tmp_path, monkeypatch):
    previous = indexed.retrieval.search("перевод")
    assert previous
    path = tmp_path / "commission.txt"
    path.write_text("Решение выносит аттестационная комиссия в течение пяти рабочих дней после заседания.",
                    encoding="utf-8")
    indexed.retrieval.ingest(path)
    monkeypatch.setattr(indexed.retrieval.llm, "chat",
                        lambda _messages, _tools: {"role": "assistant", "content": "Поиск завершён"})

    result = indexed.retrieval.run({
        "question": "Кто выносит решение?",
        "queries": ["решение комиссии"],
        "profile": {},
        "trace": [],
        "evaluation": {"retry_queries": ["аттестационная комиссия"]},
        "verification": {"supported": True},
        "draft": {"claims": [{"source_id": previous[0]["id"]}]},
        "evidence": previous,
    })

    assert result["evidence"][0]["source"] == str(path)
    assert previous[0]["id"] in {row["id"] for row in result["evidence"]}


def test_missing_tool_query_uses_the_direct_search(indexed, monkeypatch):
    def incomplete_call(messages, _tools):
        if messages[-1]["role"] == "tool":
            assert "error" in json.loads(messages[-1]["content"])
            return {"role": "assistant", "content": "Поиск завершён"}
        return {"role": "assistant", "tool_calls": [
            {"id": "tool-1", "type": "function",
             "function": {"name": "keyword_search", "arguments": "{}"}}]}

    monkeypatch.setattr(indexed.retrieval.llm, "chat", incomplete_call)
    result = indexed.retrieval.run({"question": "Каковы условия перевода?", "queries": ["перевод"],
                                    "profile": {}, "trace": []})

    assert result["evidence"]
    assert result["trace"][0]["event"] == "invalid_tool_call"


def test_admissions_search_uses_the_program_level_asked_for(app, tmp_path, monkeypatch):
    path = tmp_path / "admission.txt"
    path.write_text("Заявление о приёме и необходимые документы можно подать через оператора почтовой связи.",
                    encoding="utf-8")
    for level in ("vocational", "postgraduate"):
        app.retrieval.ingest(path, source=level, metadata={"category": "admissions", "education_level": level})
    monkeypatch.setattr(app.retrieval.llm, "chat",
                        lambda _messages, _tools: {"role": "assistant", "content": "Поиск завершён"})
    result = app.retrieval.run({"question": "Как подать заявление на СПО по почте?",
                                "queries": ["заявление почта"], "profile": {}, "trace": []})

    assert {row["source"] for row in result["evidence"]} == {"vocational"}
