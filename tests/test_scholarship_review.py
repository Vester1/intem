"""Проверка ответа о стипендии за указанный период."""
from intem.graph import Application
from intem.models import AnswerGap, Claim, Synthesis, Question, Verification, Plan
from test_llm_graph import ReflectingProvider


class ScholarshipReviewer(ReflectingProvider):
    def __init__(self, unsafe=False):
        super().__init__()
        self.unsafe = unsafe

    def structured(self, instruction, payload, schema):
        if schema is Plan:
            return Plan(queries=['300 баллов ЕГЭ стипендия'])
        if schema is Synthesis:
            evidence = payload['evidence'][0]
            text = ('В опубликованном приказе за 01.02.2025–31.01.2026 указан размер 20 000 рублей '
                    'для указанной категории первокурсников с 300 баллами ЕГЭ. '
                    'Условия относятся к очному бюджетному обучению в Москве.')
            if self.unsafe:
                text = 'Вам гарантированно будут платить 20 000 рублей сейчас при любой форме обучения.'
            gaps = [AnswerGap(question_excerpt='Какая стипендия будет',
                              explanation='Актуальный размер выплаты на сегодня не подтвержден найденным приказом.')]
            return Synthesis(claims=[Claim(text=text, source_id=evidence['id'])], gaps=[] if self.unsafe else gaps)
        if schema is Verification:
            if self.unsafe:
                return Verification(supported=False, blocking_issues=['Сумма за прошлый период выдана за текущую гарантию; условия категории потеряны.'], retry_target='draft')
            return Verification(supported=True, warnings=['Источник распознан OCR; сумма и условия требуют сверки с оригиналом.'])
        return super().structured(instruction, payload, schema)


def build_scholarship_app(app, tmp_path, unsafe=False):
    fixture = tmp_path / 'scholarship.txt'
    fixture.write_text('ТЕСТОВАЯ ФИКСТУРА. Стипендия первокурсникам с 300 баллами ЕГЭ — 20 000 рублей. '
                       'Период 01.02.2025–31.01.2026; очное бюджетное обучение, бакалавриат и специалитет, Москва.')
    app.retrieval.ingest(fixture, source='https://mephi.ru/test-scholarship-fixture.pdf',
                         metadata={'valid_from': '2025-02-01', 'valid_until': '2026-01-31'})
    provider = ScholarshipReviewer(unsafe=unsafe)
    return Application(app.settings, llm=provider)


def test_dated_scholarship_answer_is_accepted_without_research(app, tmp_path):
    app = build_scholarship_app(app, tmp_path)
    result = app.ask(Question(question='Какая стипендия будет у первокурсника с 300 баллами ЕГЭ?'))
    assert not result['refused'] and result['answer_status'] == 'partial'
    assert result['reflections'] == 0
    assert result['verification']['warnings']
    assert not result['verification']['blocking_issues']
    assert '2025' in result['answer'] and '20 000' in result['answer']


def test_current_unconditional_promise_is_still_rejected(app, tmp_path):
    app = build_scholarship_app(app, tmp_path, unsafe=True)
    result = app.ask(Question(question='Какая стипендия будет у первокурсника с 300 баллами ЕГЭ?'))
    assert result['refused']
    assert result['verification']['blocking_issues']
    assert 'Вам гарантированно' not in result['answer']
