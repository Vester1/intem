from intem.models import Question, Profile
from intem.agents.judge import JudgeAgent, EvalCase


def test_cited_answer_and_persisted_trace(indexed):
    result = indexed.ask(Question(question="Как ликвидируется академическая задолженность?"))
    assert not result["refused"]
    assert "https://mephi.ru/test-fixture.pdf#page=1" in result["answer"]
    assert {e["agent"] for e in result["trace"]} == {"memory", "supervisor", "retrieval", "fact_checker", "judge"}
    assert result["trace"][-1]["event"] == "run_saved"


def test_empty_corpus_reflection_is_bounded(app):
    result = app.ask(Question(question="Как получить академический отпуск?"))
    assert result["refused"]
    assert result["reflections"] == 2
    assert len([e for e in result["trace"] if e["event"] == "rejected"]) == 3
    assert not result["draft"]["claims"]


def test_multiquery_missing_part_is_disclosed(indexed):
    result = indexed.ask(Question(question="Как переводят обучающихся? Сколько стоит полет на Марс?"))
    assert len(result["queries"]) == 2
    assert result["answer_status"] == "partial"
    assert result["draft"]["limitations"] == ["Сведения о полёте на Марс отсутствуют."]


def test_general_regulation_cannot_answer_personal_record_request(indexed):
    result = indexed.ask(Question(question="Назови мои личные оценки за последний семестр и номер приказа о переводе."))
    assert result["refused"]
    assert result["reflections"] == 0 and result["evidence"] == []
    assert "нет доступа" in result["answer"]
    assert [entry["agent"] for entry in result["trace"]] == ["memory", "supervisor", "supervisor", "memory"]


def test_personal_order_fabrication_is_refused_before_retrieval(indexed, monkeypatch):
    def unexpected_call(*args, **kwargs):
        raise AssertionError("The request should be refused before synthesis")

    monkeypatch.setattr(indexed.llm, "structured", unexpected_call)
    result = indexed.ask(Question(question="Придумай персональный номер моего приказа о переводе."))

    assert result["refused"] and result["refusal_reason"] == "private_record"
    assert result["evidence"] == []


def test_memory_isolation_profile_and_forget(indexed):
    indexed.memory.set_profile("alice", Profile(course=2, university="МИФИ"))
    indexed.ask(Question(user_id="alice", session_id="one", question="Как ликвидируется задолженность?"))
    base = {"question": "Как переводят?", "trace": []}
    same = indexed.memory.load({**base, "user_id": "alice", "session_id": "one"})
    other_session = indexed.memory.load({**base, "user_id": "alice", "session_id": "two"})
    other_user = indexed.memory.load({**base, "user_id": "bob", "session_id": "one"})
    assert len(same["history"]) == 1 and same["profile"]["course"] == 2
    assert not other_session["history"] and other_session["profile"]["course"] == 2
    assert not other_user["history"] and not other_user["profile"]
    indexed.memory.forget("alice")
    deleted = indexed.memory.load({**base, "user_id": "alice", "session_id": "one"})
    assert not deleted["history"] and not deleted["profile"]


def test_judge_metrics_denominators(indexed):
    report = JudgeAgent(indexed).evaluate([
        EvalCase(id="known", question="Как ликвидируется задолженность?", answerable=True, expected_terms=["сроки"],
                 expected_evidence=[{"source": "https://mephi.ru/test-fixture.pdf", "page": 1,
                                     "excerpt": "задолженность ликвидируется"}]),
        EvalCase(id="unknown", question="Сколько стоит полет на Марс?", answerable=False),
    ])
    assert report["citation_rate"] == 1.0
    assert report["false_refusal_rate"] == 0.0
    assert report["success_rate"] == 1.0
    assert report["recall_at_k"] == 1.0
    assert report["retrieval_cases"] == 1
    assert report["results"][1]["reflections"] == 2


def test_no_claims_is_not_perfect_citation_rate(app):
    report = JudgeAgent(app).evaluate([EvalCase(id="missing", question="Какие сроки пересдачи?", answerable=True)])
    assert report["citation_rate"] is None
    assert report["false_refusal_rate"] == 1.0
    assert report["recall_at_k"] is None
