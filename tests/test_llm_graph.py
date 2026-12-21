"""Проверка графа с подставным провайдером."""
import json
from intem.graph import Application
from intem.models import Plan, Synthesis, Claim, Verification, Question, JudgeBlocker, JudgeReview
from intem.agents.judge import Judgment


class ReflectingProvider:
    def __init__(self):
        self.checks = 0
        self.search_queries = []

    def structured(self, instruction, payload, schema):
        if schema is Plan:
            return Plan(queries=["перевод"])
        if schema is Synthesis:
            evidence = payload["evidence"][0]
            quote = "Перевод обучающихся осуществляется при наличии вакантных мест."
            return Synthesis(claims=[Claim(text="Перевод возможен при наличии свободных мест.",
                                           source_id=evidence["id"], quote=quote)])
        if schema is Verification:
            self.checks += 1
            if self.checks == 1:
                return Verification(supported=False, issues=["Нужно уточнить наличие мест"], retry_queries=["вакантных мест"])
            return Verification(supported=True)
        if schema is JudgeReview:
            return JudgeReview(relevance=1, completeness=1, clarity=1)
        if schema is Judgment:
            return Judgment(answer_supported=True, grounded_claims=1, relevant=True, contradiction_found=False, rationale="Вывод подтвержден")
        raise AssertionError(schema)

    def chat(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return {"role": "assistant", "content": "Поиск завершен"}
        payload = json.loads(messages[-1]["content"])
        query = payload["queries"][0]
        self.search_queries.append(query)
        return {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1", "type": "function", "function": {
            "name": "keyword_search", "arguments": json.dumps({"query": query})}}]}


def test_llm_reflection_changes_retrieval_queries(indexed):
    provider = ReflectingProvider()
    app = Application(indexed.settings, llm=provider)
    result = app.ask(Question(question="Каковы условия перевода?"))
    assert not result["refused"]
    assert result["reflections"] == 1
    assert provider.search_queries == ["перевод", "вакантных мест"]
    assert result["verification"]["supported"]
    assert result["answer"].startswith("Перевод возможен при наличии свободных мест [1](")
    assert result["answer_status"] == "complete"
    with app.store.connect() as db:
        stored = json.loads(db.execute("SELECT result FROM runs").fetchone()["result"])
    assert stored["trace"] == result["trace"]


def test_llm_provider_failure_is_not_saved_as_an_answer(indexed):
    import pytest
    class BrokenProvider:
        def structured(self, *args):
            raise ValueError("Invalid provider output")
    app = Application(indexed.settings, llm=BrokenProvider())
    with pytest.raises(ValueError, match="Invalid provider"):
        app.ask(Question(question="Каковы условия перевода?"))
    with app.store.connect() as db:
        assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == 0


def test_judge_feedback_revises_draft_without_repeat_search(indexed):
    class RevisingProvider(ReflectingProvider):
        def structured(self, instruction, payload, schema):
            if schema is JudgeReview and self.checks == 1:
                blocker = JudgeBlocker(kind="missing_answer", question_excerpt="условия перевода",
                                       reason="В ответе пропущено основное условие перевода.",
                                       evidence_id=payload["evidence"][0]["id"],
                                       evidence_excerpt="при наличии вакантных мест")
                return JudgeReview(relevance=0.9, completeness=0.9, clarity=0.9, blockers=[blocker])
            if schema is Synthesis:
                draft = super().structured(instruction, payload, schema)
                if self.checks:
                    assert payload["previous_evaluation"]["issues"]
                else:
                    draft.claims[0].text = "В университете действует положение о переводе."
                return draft
            if schema is Verification:
                self.checks += 1
                return Verification(supported=True)
            return super().structured(instruction, payload, schema)

    provider = RevisingProvider()
    app = Application(indexed.settings, llm=provider)
    result = app.ask(Question(question="Каковы условия перевода?"))

    assert result["reflections"] == 1 and not result["refused"]
    assert provider.search_queries == ["перевод"]
    assert [entry["event"] for entry in result["trace"] if entry["agent"] == "judge"] == [
        "needs_revision", "accepted",
    ]


def test_judge_can_request_more_sources_and_block_publication(indexed):
    class StrictProvider(ReflectingProvider):
        def structured(self, instruction, payload, schema):
            if schema is JudgeReview:
                blocker = JudgeBlocker(kind="wrong_subject", question_excerpt="восстановиться после отчисления",
                                       reason="Черновик описывает перевод вместо восстановления.",
                                       answer_excerpt="Перевод возможен при наличии свободных мест")
                return JudgeReview(relevance=0.4, completeness=0.3, clarity=0.9,
                                   blockers=[blocker], retry_queries=["восстановление после отчисления"])
            if schema is Verification:
                return Verification(supported=True)
            return super().structured(instruction, payload, schema)

    provider = StrictProvider()
    app = Application(indexed.settings, llm=provider)
    result = app.ask(Question(question="Как восстановиться после отчисления?"))

    assert result["reflections"] == indexed.settings.max_reflections
    assert provider.search_queries == ["перевод", "восстановление после отчисления", "восстановление после отчисления"]
    assert result["verification"]["supported"] and not result["evaluation"]["passed"]
    assert result["refused"] and "https://" not in result["answer"]


def test_judge_low_scores_and_unsupported_blockers_do_not_delay_a_good_answer(indexed):
    class AdvisoryProvider(ReflectingProvider):
        def structured(self, instruction, payload, schema):
            if schema is JudgeReview:
                extra_scope = JudgeBlocker(kind="missing_answer", question_excerpt="какие документы нужны",
                                           reason="Добавить список документов.",
                                           evidence_id=payload["evidence"][0]["id"],
                                           evidence_excerpt="при наличии вакантных мест")
                no_evidence = JudgeBlocker(kind="missing_answer", question_excerpt="условия перевода",
                                            reason="Указать точный срок рассмотрения.",
                                            evidence_id=payload["evidence"][0]["id"], evidence_excerpt="пять дней")
                return JudgeReview(relevance=0.4, completeness=0.4, clarity=0.4,
                                   issues=["Можно дополнительно указать номер пункта положения."],
                                   blockers=[extra_scope, no_evidence])
            if schema is Verification:
                return Verification(supported=True)
            return super().structured(instruction, payload, schema)

    app = Application(indexed.settings, llm=AdvisoryProvider())
    result = app.ask(Question(question="Каковы условия перевода?"))
    assert not result["refused"] and result["reflections"] == 0
    assert result["evaluation"]["issues"] == []
    assert result["evaluation"]["warnings"] == [
        "Можно дополнительно указать номер пункта положения.", "Добавить список документов.",
        "Указать точный срок рассмотрения.",
    ]


def test_yes_no_question_does_not_inherit_extra_parts_from_plan(indexed):
    class ExpansiveProvider(ReflectingProvider):
        def structured(self, instruction, payload, schema):
            assert schema is Plan
            return Plan(queries=["условия перевода"], question_parts=["Условия", "Документы и сроки"])

    app = Application(indexed.settings, llm=ExpansiveProvider())
    base = {"history": [], "profile": {}, "trace": []}
    narrow = "Можно ли перевестись?"
    plan = app.supervisor.plan({**base, "question": narrow})
    assert plan["yes_no_question"] and plan["question_parts"] == [narrow]
    broader = app.supervisor.plan({**base, "question": "Можно ли перевестись и какие документы понадобятся?"})
    assert not broader["yes_no_question"]
    assert broader["question_parts"] == ["Условия", "Документы и сроки"]
