import pytest
from intem.agents.fact_checker import FactCheckerAgent
from intem.models import AnswerGap, Draft, Claim, Synthesis, Verification, Question
from intem.graph import Application
from test_llm_graph import ReflectingProvider


class NarrativeProvider(ReflectingProvider):
    def __init__(self, *, partial=False, reject_extra=False):
        super().__init__()
        self.partial, self.reject_extra = partial, reject_extra
        self.saw_answer = False

    def structured(self, instruction, payload, schema):
        if schema is Synthesis:
            evidence = payload['evidence'][0]
            answer = 'Перевестись можно при наличии свободных мест.'
            if self.reject_extra:
                answer += ' За перевод обязательно нужно заплатить 500 рублей.'
            gaps = [AnswerGap(question_excerpt='срок рассмотрения заявления',
                              explanation='По найденным документам не удалось установить срок рассмотрения заявления.')]
            return Synthesis(claims=[Claim(text=answer, source_id=evidence['id'])], gaps=gaps if self.partial else [])
        if schema is Verification:
            assert payload['draft']['answer']
            self.saw_answer = True
            if self.reject_extra:
                return Verification(supported=False, issues=['В тексте ответа выдумана стоимость перевода.'])
            return Verification(supported=True)
        return super().structured(instruction, payload, schema)


def test_paraphrased_answer_with_real_source_is_published(indexed):
    provider = NarrativeProvider()
    app = Application(indexed.settings, llm=provider)
    result = app.ask(Question(question='Можно ли перевестись?'))
    assert provider.saw_answer
    assert not result['refused']
    assert result['answer'].startswith('Перевестись можно при наличии свободных мест [1](https://mephi.ru/test-fixture.pdf#page=1)')
    assert result['draft']['claims'][0]['quote'] not in result['answer']
    assert result['answer_status'] == 'complete'


def test_partial_answer_discloses_missing_data(indexed):
    provider = NarrativeProvider(partial=True)
    app = Application(indexed.settings, llm=provider)
    result = app.ask(Question(question='Каковы условия перевода и срок рассмотрения заявления?'))
    assert result['answer_status'] == 'partial'
    assert not result['refused']
    assert 'Ограничения ответа:' in result['answer']
    assert 'не удалось установить срок' in result['answer']


def test_real_quote_does_not_license_extra_unverified_prose(indexed):
    provider = NarrativeProvider(reject_extra=True)
    app = Application(indexed.settings, llm=provider)
    result = app.ask(Question(question='Каковы условия перевода?'))
    assert result['refused'] and provider.saw_answer
    assert result['answer_status'] == 'refused'
    assert '500 рублей' not in result['answer']


@pytest.mark.parametrize('answer', [
    'Можно перевестись [2].',
    'Можно перевестись [0].',
    'Можно перевестись [fake].',
    'Можно перевестись.',
    'Можно перевестись [1](https://fabricated.example/rule).',
])
def test_invalid_or_fabricated_citations_rejected_before_llm(indexed, answer):
    class MustNotBeCalled:
        def structured(self, *args):
            raise AssertionError('Invalid citations must be rejected locally')
    evidence = indexed.store.chunks()[0]
    state = {'question': 'Как перевестись?', 'profile': {}, 'queries': ['перевод'], 'trace': [],
             'evidence': [evidence], 'draft': Draft(answer=answer, claims=[Claim(text='Нужны места.', source_id=evidence['id'],
                               quote='Перевод обучающихся осуществляется при наличии вакантных мест.')]).model_dump()}
    checker = FactCheckerAgent(MustNotBeCalled())
    assert not checker.run(state)['verification']['supported']


def test_judge_can_reject_prose_even_when_all_claims_are_grounded(indexed):
    from intem.agents.judge import Judgment, JudgeAgent, EvalCase
    class SkepticalJudge(NarrativeProvider):
        def structured(self, instruction, payload, schema):
            if schema is Judgment:
                return Judgment(answer_supported=False, grounded_claims=1, relevant=True,
                                contradiction_found=False, rationale='Связный ответ содержит неподтвержденный вывод.')
            return super().structured(instruction, payload, schema)
    app = Application(indexed.settings, llm=SkepticalJudge())
    report = JudgeAgent(app).evaluate([EvalCase(id='prose', question='Каковы условия перевода?', answerable=True)])
    assert report['citation_rate'] == 1.0
    assert report['success_rate'] == 0.0


def test_partial_answer_is_not_counted_as_full_success(indexed):
    from intem.agents.judge import JudgeAgent, EvalCase
    app = Application(indexed.settings, llm=NarrativeProvider(partial=True))
    report = JudgeAgent(app).evaluate([
        EvalCase(id='partial', question='Каковы условия перевода и срок рассмотрения заявления?', answerable=True)])
    assert report['partial_answer_rate'] == 1.0
    assert report['false_refusal_rate'] == 0.0
    assert report['success_rate'] == 0.0


def test_broken_citation_is_repaired_without_searching_again(indexed):
    class RepairingProvider(NarrativeProvider):
        drafts = 0
        def structured(self, instruction, payload, schema):
            result = super().structured(instruction, payload, schema)
            if schema is Synthesis:
                self.drafts += 1
                if self.drafts == 1:
                    result.claims[0].source_id = 'E999'
            return result
    provider = RepairingProvider()
    app = Application(indexed.settings, llm=provider)
    result = app.ask(Question(question='Каковы условия перевода?'))
    assert not result['refused'] and result['reflections'] == 1
    assert len(provider.search_queries) == 1
    assert provider.drafts == 2


def test_source_quote_is_owned_by_index_not_model(indexed):
    class FakeQuotationProvider(NarrativeProvider):
        def structured(self, instruction, payload, schema):
            result = super().structured(instruction, payload, schema)
            if schema is Synthesis:
                result.claims[0].quote = 'Подделанный моделью текст цитаты.'
            return result
    app = Application(indexed.settings, llm=FakeQuotationProvider())
    result = app.ask(Question(question='Каковы условия перевода?'))
    assert not result['refused']
    claim = result['draft']['claims'][0]
    source = next(e for e in result['evidence'] if e['id'] == claim['source_id'])
    assert claim['quote'] == source['text']
    assert 'Подделанный' not in claim['quote']


def test_source_links_and_missing_parts_are_added_before_semantic_check(indexed):
    class PlainAnswerProvider(NarrativeProvider):
        def structured(self, instruction, payload, schema):
            if schema is Verification:
                assert '[1]' in payload['draft']['answer']
                assert payload['draft']['limitations'] == ['Срок рассмотрения не установлен по найденным материалам.']
            result = super().structured(instruction, payload, schema)
            if schema is Synthesis:
                result.gaps = [
                    AnswerGap(question_excerpt='сроки перевода',
                              explanation='Срок рассмотрения не установлен по найденным материалам.'),
                    AnswerGap(question_excerpt='номер и редакция приказа',
                              explanation='Номер и редакция требуют сверки.'),
                ]
            return result
    app = Application(indexed.settings, llm=PlainAnswerProvider())
    result = app.ask(Question(question='Каковы условия и сроки перевода?'))
    assert not result['refused'] and result['answer_status'] == 'partial'
    assert '[1](https://mephi.ru/' in result['answer']
    assert 'Ограничения ответа:' in result['answer']


def test_multiple_claims_from_one_passage_share_the_published_citation(indexed):
    class SourceMarkProvider(NarrativeProvider):
        def structured(self, instruction, payload, schema):
            if schema is Synthesis:
                source_id = payload["evidence"][0]["id"]
                return Synthesis(claims=[Claim(text="Для перевода нужны вакантные места.", source_id=source_id),
                                         Claim(text="Для восстановления подают личное заявление.", source_id=source_id)])
            if schema is Verification:
                assert "[1]" in payload["draft"]["answer"] and "[2]" in payload["draft"]["answer"]
                assert "[E1]" not in payload["draft"]["answer"]
            return super().structured(instruction, payload, schema)

    app = Application(indexed.settings, llm=SourceMarkProvider())
    result = app.ask(Question(question="Каковы условия перевода и восстановления?"))

    assert not result["refused"] and result["reflections"] == 0
    assert result["answer"].count("[1](https://mephi.ru/test-fixture.pdf#page=1)") == 2
    assert "\n2." not in result["answer"]


def test_fact_check_removes_only_incidental_limitations(indexed):
    class GapReviewProvider(NarrativeProvider):
        incidental = "Номер и редакция приказа могут уточняться."

        def structured(self, instruction, payload, schema):
            if schema is Verification:
                return Verification(supported=True, incidental_limitations=[self.incidental])
            result = super().structured(instruction, payload, schema)
            if schema is Synthesis:
                result.gaps.append(AnswerGap(question_excerpt="условия перевода", explanation=self.incidental))
            return result

    app = Application(indexed.settings, llm=GapReviewProvider(partial=True))
    result = app.ask(Question(question="Каковы условия перевода и срок рассмотрения заявления?"))

    assert result["answer_status"] == "partial"
    assert "не удалось установить срок рассмотрения" in result["answer"]
    assert GapReviewProvider.incidental not in result["answer"]
