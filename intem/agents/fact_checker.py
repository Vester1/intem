"""Владелец: Илья Мягков. Проверка фактов, ссылок и применимости норм."""
import re

from ..models import Draft, Verification


class FactCheckerAgent:
    def __init__(self, llm):
        self.llm = llm

    def run(self, state):
        draft = Draft.model_validate(state["draft"])
        evidence = {e["id"]: e for e in state["evidence"]}
        issues = []
        warnings = []
        incidental = set()
        if not draft.claims:
            issues.append("В источниках не найдено достаточно сведений.")
        if draft.missing:
            issues.append("Не покрыты подзадачи: " + "; ".join(draft.missing))
        markers = re.findall(r"\[([^\]]*)\]", draft.answer)
        valid_markers = {str(i) for i in range(1, len(draft.claims) + 1)}
        if not draft.answer.strip():
            issues.append("Отсутствует связный ответ на вопрос пользователя.")
        if any(marker not in valid_markers for marker in markers):
            issues.append("Ответ содержит ссылку на несуществующее утверждение.")
        if set(markers) != valid_markers:
            issues.append("В answer нужны ссылки на все claims: " + ", ".join(f"[{i}]" for i in sorted(valid_markers, key=int)))
        if re.search(r"https?://", draft.answer, re.IGNORECASE) or any(
                re.search(r"https?://|\[[^\]]*\]", item, re.IGNORECASE) for item in draft.limitations):
            issues.append("Ссылки в ответе должны собираться только из проверенных источников.")
        for number, claim in enumerate(draft.claims, 1):
            source = evidence.get(claim.source_id)
            if source is None or not claim.quote or claim.quote not in source["text"]:
                issues.append(f"У утверждения [{number}] несуществующая ссылка либо цитата отсутствует в источнике. Исправь source_id и скопируй точную подстроку evidence.text.")
        retry_target = "retrieve"
        if issues and evidence and draft.claims and not draft.missing:
            retry_target = "draft"
        if not issues:
            check = self.llm.structured("""Ты независимый Fact-Checker. Проверь ВЕСЬ текст draft.answer,
все claims и limitations. Каждый нормативный факт и вывод в ответе должен входить в claims,
иметь правильный номер ссылки и логически следовать из цитаты и полного контекста источника.
Одобрять только claims недостаточно: добавленные в answer неподтвержденные факты запрещены.
Перефразирование и синтез разрешены; не требуй дословности answer или claim.text.
Проверяй условия, исключения, область применения, дату, профиль и противоречия во ВСЕХ evidence.
Используй историю только для понимания отсылок в вопросе. Проверяй, что ответ относится
к точному объекту вопроса: нормы о первом курсе не отвечают сами по себе на вопрос о первом семестре.
Если запрошен предел числа попыток, сверь все evidence. Утверждение, что предел не указан,
является блокирующей ошибкой, если в относящемся к вопросу фрагменте предел прямо назван.
Начальное «да» или «нет», противоречащее выводу, блокирует ответ. Проверь конкретную дату из
строки таблицы для каждой суммы: общий период приказа не подтверждает период отдельной выплаты.
Проверяй согласованность сроков внутри ответа. Различай общий предельный срок и более ранний
срок конкретной процедуры. Блокируй формулировку, которая объединяет эти сроки в одно правило
или указывает для одной процедуры несовместимые сроки без объяснения различия.
Частичный ответ допустим, когда есть полезные подтвержденные факты, а ВСЕ недостающие части
честно описаны в limitations и/или answer. Это не причина отказа само по себе.
Отдельно проверь каждый пункт limitations по исходному question. Дословно скопируй в
incidental_limitations общие оговорки об OCR, версии, документах и процедурах, которых
пользователь не спрашивал. Программа уберёт только эти пункты перед дальнейшей проверкой.
Сохрани ограничение, если оно раскрывает, почему нельзя дать прямо запрошенное сведение,
в том числе актуальную сумму, точную дату или ответ для нужной категории.
Проверь, не выданы ли отсутствие сведений за отсутствие нормы, предположение за правило,
совет за обязательное требование или условная норма за гарантию.
Если факты неверны, ссылки не подтверждают вывод, ограничения скрыты или вопрос оставлен
без объяснения — supported=false, заполни blocking_issues конкретными ошибками
(укажи неверный фрагмент ответа и чему он противоречит), а не общими сомнениями.
Разделяй ОБЯЗАТЕЛЬНЫЕ ИСПРАВЛЕНИЯ и ПРЕДУПРЕЖДЕНИЯ:
- Блокирующие ошибки: выдуманная сумма/норма, неверный источник, утрата существенного условия,
  устаревшая сумма, обещанная как действующая сейчас, или нераскрытое противоречие.
- warnings: общий риск OCR без конкретной ошибки распознавания, пожелание улучшить стиль,
  необходимость проверить текущую редакцию, если ограничение уже явно раскрыто в ответе.
OCR сам по себе не делает факт неподтвержденным. Если видишь ошибку распознавания,
назови конкретную неоднозначную цифру/фразу в blocking_issues, а не требуй повторно найти весь PDF.
Ответ «в опубликованном приказе за такой-то период указано X; актуальную сумму на сегодня
подтвердить нельзя» допустим, если X и период подтверждены. Отсутствие нового приказа
не запрещает сообщить датированную найденную норму с этой оговоркой.
Не требуй дополнительных условий, не следующих из источника. Не требуй подтверждения
личного статуса пользователя, если ответ явно условный и описывает применимую категорию.
supported=true, когда текст обоснован и blocking_issues пуст; warnings не меняют этот вердикт.
issues оставь пустым — используй раздельные blocking_issues и warnings.
retry_target=draft, если имеющихся источников достаточно и нужно исправить формулировки;
retry_target=retrieve, если нужны новые сведения.
Точная цитата сама по себе не доказывает вывод. Не доверяй выводам Supervisor.""",
                                        {"question": state["question"], "profile": state["profile"],
                                         "history": state.get("history", []), "draft": state["draft"], "evidence": state["evidence"]}, Verification)
            warnings = list(dict.fromkeys(check.warnings))
            if check.blocking_issues or not check.supported:
                issues = check.blocking_issues or check.issues or ["Смысловая проверка не пройдена."]
                retries = check.retry_queries or state["queries"]
                retry_target = check.retry_target
            else:
                # Общие замечания прежнего формата считаем предупреждениями.
                warnings = list(dict.fromkeys(warnings + check.issues))
                incidental = set(check.incidental_limitations)
                retries = []
        else:
            retries = draft.missing or state["queries"]
        result = Verification(supported=not issues, issues=issues, blocking_issues=issues, warnings=warnings,
                              retry_queries=retries if issues else [], retry_target=retry_target)
        update = {"verification": result.model_dump(), "trace": state["trace"] + [
            {"agent": "fact_checker", "event": "accepted" if result.supported else "rejected",
             "issues": issues, "warnings": warnings}]}
        if incidental:
            remaining = [item for item in draft.limitations if item not in incidental]
            if remaining != draft.limitations:
                draft.limitations = remaining
                update["draft"] = draft.model_dump()
        return update
