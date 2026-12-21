import pytest
from intem.agents.fact_checker import FactCheckerAgent
from intem.models import Verification


def state(claim):
    return {"question": "Как проходит перевод?", "profile": {}, "queries": ["перевод"], "trace": [],
            "draft": {"answer": claim["text"] + " [1]", "claims": [claim], "missing": []},
            "evidence": [{"id": "one", "text": "Перевод возможен при наличии мест."}]}


@pytest.mark.parametrize("claim", [
    {"text": "Отчисляют за один день.", "source_id": "fake", "quote": "Отчисляют за один день."},
    {"text": "Отчисляют за один день.", "source_id": "one", "quote": "Отчисляют за один день."},
])
def test_fabrication_blocked(app, claim):
    assert not app.checker.run(state(claim))["verification"]["supported"]


def test_semantic_checker_rejects_real_quote_with_wrong_conclusion():
    class RejectingLLM:
        def structured(self, instruction, payload, schema):
            return Verification(supported=False, issues=["Утверждение игнорирует условие наличия мест."], retry_queries=["Условия перевода"])
    checker = FactCheckerAgent(RejectingLLM())
    result = checker.run(state({"text": "Перевод гарантирован.", "source_id": "one", "quote": "Перевод возможен при наличии мест."}))
    assert not result["verification"]["supported"]
    assert result["verification"]["retry_queries"] == ["Условия перевода"]


def test_positive_verdict_with_old_general_issues_is_not_rejected():
    class LegacyReviewer:
        def structured(self, *args):
            return Verification(supported=True, issues=['Общий риск OCR; сверяйте цифры с оригиналом.'],
                                retry_queries=['повторно найти тот же PDF'])
    checker = FactCheckerAgent(LegacyReviewer())
    result = checker.run(state({'text': 'Перевод возможен при наличии мест.', 'source_id': 'one', 'quote': 'Перевод возможен при наличии мест.'}))
    review = result['verification']
    assert review['supported']
    assert not review['issues'] and not review['blocking_issues']
    assert review['warnings'] == ['Общий риск OCR; сверяйте цифры с оригиналом.']
    assert not review['retry_queries']


def test_explicit_blocker_overrides_positive_boolean():
    class ContradictoryReviewer:
        def structured(self, *args):
            return Verification(supported=True, blocking_issues=['В ответе потеряно условие наличия мест.'])
    checker = FactCheckerAgent(ContradictoryReviewer())
    result = checker.run(state({'text': 'Перевод гарантирован.', 'source_id': 'one', 'quote': 'Перевод возможен при наличии мест.'}))
    assert not result['verification']['supported']
    assert result['verification']['blocking_issues'] == ['В ответе потеряно условие наличия мест.']


def test_negative_verdict_without_explanation_is_not_accepted():
    class NegativeReviewer:
        def structured(self, *args):
            return Verification(supported=False, warnings=['Требуется осторожность.'])
    checker = FactCheckerAgent(NegativeReviewer())
    result = checker.run(state({'text': 'Перевод возможен при наличии мест.', 'source_id': 'one', 'quote': 'Перевод возможен при наличии мест.'}))
    assert not result['verification']['supported']
    assert result['verification']['blocking_issues']
