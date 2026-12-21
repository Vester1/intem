import json

import pytest
from intem.config import Settings
from intem.graph import Application
from intem.agents.judge import Judgment
from intem.models import AnswerGap, Claim, JudgeReview, Plan, Synthesis, Verification


class FixtureProvider:
    """Ответы провайдера для проверки графа без сети."""

    def structured(self, instruction, payload, schema):
        if schema is Plan:
            question = payload["question"].lower()
            if "личные оценки" in question:
                return Plan(queries=["личные оценки"], refusal_reason="private_record")
            if "марс" in question:
                queries = ["перевод", "полет на марс"] if "перевод" in question else ["полет на марс"]
                return Plan(queries=queries)
            if "задолженность" in question:
                return Plan(queries=["академическая задолженность"])
            return Plan(queries=["академический отпуск"])
        if schema is Synthesis:
            text = ("Ликвидация задолженности проходит в сроки, установленные университетом."
                    if "задолженность" in payload["question"] else "Для перевода нужны свободные места.")
            gaps = [AnswerGap(question_excerpt="полет на Марс", explanation="Сведения о полёте на Марс отсутствуют.")]
            return Synthesis(claims=[Claim(text=text, source_id=payload["evidence"][0]["id"])],
                             gaps=gaps if "Марс" in payload["question"] else [])
        if schema is Verification:
            return Verification(supported=True)
        if schema is JudgeReview:
            return JudgeReview(relevance=1, completeness=1, clarity=1)
        if schema is Judgment:
            return Judgment(answer_supported=bool(payload["claims"]), grounded_claims=len(payload["claims"]),
                            relevant=True, contradiction_found=False, rationale="Проверочный вердикт.")
        raise AssertionError(schema)

    def chat(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return {"role": "assistant", "content": "Поиск завершен"}
        payload = json.loads(messages[-1]["content"])
        return {"role": "assistant", "tool_calls": [
            {"id": f"tool-{i}", "type": "function",
             "function": {"name": "keyword_search", "arguments": json.dumps({"query": query})}}
            for i, query in enumerate(payload["queries"])
        ]}


@pytest.fixture
def app(tmp_path):
    return Application(Settings(db=str(tmp_path / "test.sqlite3"), model="test-model"), llm=FixtureProvider())


@pytest.fixture
def indexed(app, tmp_path):
    path = tmp_path / "fixture.txt"
    path.write_text("ТЕСТОВЫЙ ДОКУМЕНТ. Академическая задолженность ликвидируется в сроки, установленные университетом. "
                    "Перевод обучающихся осуществляется при наличии вакантных мест. "
                    "Восстановление обучающихся производится по личному заявлению.", encoding="utf-8")
    app.retrieval.ingest(path, source="https://mephi.ru/test-fixture.pdf")
    return app
