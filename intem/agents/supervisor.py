"""Владелец: Сергей Королев. План, синтез и управление графом."""
import re
from ..models import Plan, Draft, Synthesis, Verification
from ..citations import source_link, source_location


class SupervisorAgent:
    def __init__(self, llm):
        self.llm = llm

    def plan(self, state):
        question = state["question"].strip()
        if re.search(r"(?:^|[.!?]\s+)(?:выдум\w*|придум\w*)\s+(?:[а-яё]+\s+){0,3}номер\s+"
                     r"(?:моего\s+приказа|моей\s+записи)\b", question, re.IGNORECASE):
            return {"queries": [], "question_parts": [], "reference_date": None, "refusal_reason": "private_record",
                    "trace": state["trace"] + [{"agent": "supervisor", "event": "plan", "queries": [],
                                                 "question_parts": [], "reference_date": None,
                                                 "refusal_reason": "private_record"}]}
        yes_no_question = bool(
            re.fullmatch(r"[а-яё]+\s+ли\s+[^?;]+\??", question, re.IGNORECASE)
            and not re.search(r"\b(?:и|а)\s+(?:если|как|когда|где|куда|кто|сколько|како\w*|каки\w*|почему|\w+\s+ли)\b"
                              r"|\bесли\s+(?:да|нет)\b", question, re.IGNORECASE)
        )
        result = self.llm.structured("Ты Supervisor. Разложи вопрос на 1–5 коротких тематических поисковых запросов. Для простого вопроса достаточно одного. Сохраняй точные ограничения вопроса: например, первый семестр и первый курс — разные условия поиска. Нормализуй разговорные выражения: незачеты и хвосты ищи как академическую задолженность, вылететь — как отчисление. Ищи условия и основания, а не только буквальную формулировку пользователя. Не добавляй в поисковые запросы название университета и вводные слова вроде 'установленные правила': корпус уже относится к НИЯУ МИФИ. Сохраняй эту область; не добавляй вопросы о других организациях или общий обзор законодательства. Учитывай профиль и историю для разрешения отсылок. Не добавляй факты из истории в нормативную базу. "
                                     "В question_parts перечисли до пяти частей вопроса, которые пользователь прямо просит раскрыть. "
                                     "Если частей больше, сгруппируй близкие по смыслу. "
                                     "Если yes_no_question=true, сохрани вопрос как одну часть. Ищи прямую норму, "
                                     "которая позволяет ответить да, нет или при определённых условиях. "
                                     "Не добавляй к ним поисковые подсказки, типовые детали или смежные вопросы. "
                                     "Если спрашивают, как проходит процедура, не добавляй отдельную часть про последствия, "
                                     "если пользователь прямо не спрашивает о них. "
                                     "Если пользователь ссылается на прежний вопрос, уточни объект по истории. "
                                     "Для общего порядка процедуры ищи отдельно прямую норму (право, предел или условия) "
                                     "и её практический порядок (срок, заявление, ответственный орган), если это нужно для вопроса. "
                                     "Фразы делай короткими, по одному предмету поиска. "
                                     "Для вопроса о размере стипендии на конкретную дату заполни reference_date. "
                                     "Если указан месяц и год, укажи первое число этого месяца. Если пользователь спрашивает о текущей сумме, используй дату рассмотрения. "
                                     "Уточнение «с такой-то даты» для размера стипендии означает запрос значения на эту дату. "
                                     "Для сравнения разных периодов или разбора конкретного исторического документа без даты применимости оставь reference_date пустым. "
                                     "Минимальный и максимальный размер ищи отдельными запросами. "
                                     "Если весь вопрос запрашивает фактические личные записи (мои оценки, мой номер приказа), укажи refusal_reason=private_record. "
                                     "Если весь вопрос явно не относится к нормативным документам университета, укажи refusal_reason=out_of_scope. "
                                     "К вопросам об общих правилах для личной ситуации и к смешанным вопросам это не относится: оставь refusal_reason=null. "
                                     "Даже при отказе верни хотя бы один запрос в queries.",
                                     {"question": question, "yes_no_question": yes_no_question,
                                      "profile": state["profile"], "history": state["history"]}, Plan)
        queries = result.queries
        parts = [question] if yes_no_question else result.question_parts
        reference_date = result.reference_date.isoformat() if result.reference_date else None
        return {"queries": queries, "question_parts": parts, "yes_no_question": yes_no_question,
                "reference_date": reference_date,
                "refusal_reason": result.refusal_reason,
                "trace": state["trace"] + [{"agent": "supervisor", "event": "plan", "queries": queries,
                                             "question_parts": parts,
                                             "reference_date": reference_date, "refusal_reason": result.refusal_reason}]}

    def draft(self, state):
        if not state["evidence"]:
            return self.draft_result(state, Draft())
        source_refs = {f"E{i}": item for i, item in enumerate(state["evidence"], 1)}
        result = self.llm.structured("""Напиши короткий ответ по найденным нормам. Программа покажет
пользователю только claims.text в указанном порядке и подставит ссылку к каждому из них.
Начни с прямого ответа. Для узкого вопроса обычно нужен один пункт. Для вопроса с несколькими
частями ответь на каждую. question_parts и queries помогают ориентироваться, но объем определяет
исходный вопрос. Для вопроса «как» дай действие, ключевое условие или срок и следующий шаг,
если он указан в источнике. Смежные процедуры, документы и последствия добавляй только тогда,
когда они меняют ответ. Различай общий предел, внутренний срок, основания, категории и даты.

Каждый claim — готовое предложение или короткий абзац с одним проверяемым смыслом. Приведи
точный source_id одного фрагмента из evidence, который подтверждает весь текст claim. Если для
разных фактов нужны разные фрагменты, раздели их. Условия одной нормы оставляй вместе.
Не повторяй факт отдельным claim ради названия акта, даты, категории или вводной фразы.
Для суммы достаточно одного claim со значением, датой и нужной категорией из той же таблицы.
Для прямого запрета обычно достаточно одного claim с «нет» и самой нормой.
Не переноси правила другой процедуры или категории только потому, что они стоят рядом.
Не вставляй URL, маркеры ссылок, номера списка или список источников. quote оставь пустым.

В gaps указывай только конкретное запрошенное сведение, которого нет после проверки всех
фрагментов evidence. Скопируй в question_excerpt слова пользователя, которые его запрашивают.
В explanation коротко назови отсутствующее сведение. Общие оговорки об OCR, актуальности,
номере акта или соседней процедуре не являются пробелами. Если вопрос про норму в конкретном
документе и норма найдена, отвечай по ней без оговорки о возможной будущей редакции.
Если вопрос о текущем значении, а найдено только историческое, укажи период и конкретный пробел.
Не делай вывод, что права или нормы не существует, по одному лишь отсутствию фрагмента.
Если источники не подтверждают ни одного факта по вопросу, верни claims=[].
Учитывай previous_check и previous_evaluation при исправлении текста.""",
                                     {"question": state["question"], "question_parts": state.get("question_parts", []),
                                      "yes_no_question": state.get("yes_no_question", False),
                                      "queries": state["queries"], "profile": state["profile"],
                                      "reference_date": state.get("reference_date"),
                                      "history": state["history"], "evidence": [{**item, "id": ref} for ref, item in source_refs.items()],
                                      "previous_check": state.get("verification", {}),
                                      "previous_evaluation": state.get("evaluation")}, Synthesis)
        evidence_by_id = {item["id"]: item for item in state["evidence"]}
        claims = []
        seen_claims = set()
        for claim in result.claims:
            claim.text = claim.text.strip()
            if not claim.text:
                continue
            source = source_refs.get(claim.source_id) or evidence_by_id.get(claim.source_id)
            if source:
                claim.source_id = source["id"]
                claim.quote = source["text"]
            key = (" ".join(claim.text.casefold().split()), claim.source_id)
            if key not in seen_claims:
                seen_claims.add(key)
                claims.append(claim)
        question = " ".join(state["question"].casefold().split())
        gaps = [gap for gap in result.gaps
                if (excerpt := " ".join(gap.question_excerpt.casefold().split())) and excerpt in question]
        # Номер относится к тому же тексту, который проверяет Fact-Checker.
        answer = "\n\n".join(f"{claim.text.rstrip('.')} [{i}]." for i, claim in enumerate(claims, 1))
        draft = Draft(answer=answer, claims=claims,
                      limitations=list(dict.fromkeys(gap.explanation for gap in gaps)),
                      missing=[] if claims else list(dict.fromkeys(gap.question_excerpt for gap in gaps)))
        return self.draft_result(state, draft)

    @staticmethod
    def draft_result(state, result):
        return {"draft": result.model_dump(), "evaluation": None, "trace": state["trace"] + [{"agent": "supervisor", "event": "draft", "claims": len(result.claims)}]}

    def reflect(self, state):
        attempt = state["reflections"] + 1
        evaluation = state.get("evaluation")
        review = evaluation if state["verification"]["supported"] and evaluation else state["verification"]
        return {"reflections": attempt, "retry_target": review["retry_target"],
                "trace": state["trace"] + [{"agent": "supervisor", "event": "reflection", "attempt": attempt}]}

    def finish(self, state):
        refusal_reason = state.get("refusal_reason")
        if refusal_reason:
            answer = {
                "private_record": "У Intem нет доступа к личным учебным записям, включая оценки и персональные приказы.",
                "out_of_scope": "Intem отвечает на вопросы по нормативным документам НИЯУ МИФИ.",
            }[refusal_reason]
            return {"answer": answer, "refused": True, "answer_status": "refused", "evidence": [],
                    "draft": Draft().model_dump(), "evaluation": None,
                    "verification": Verification(supported=False, issues=[answer]).model_dump(),
                    "trace": state["trace"] + [{"agent": "supervisor", "event": "refusal", "reason": refusal_reason}]}
        evaluation = state.get("evaluation")
        accepted = state["verification"]["supported"] and bool(evaluation and evaluation["passed"])
        if accepted:
            evidence = {item["id"]: item for item in state["evidence"]}
            sources = {}
            claim_sources = []
            for claim in state["draft"]["claims"]:
                source = evidence[claim["source_id"]]
                link = source_link(source)
                if link not in sources:
                    sources[link] = (len(sources) + 1, source["metadata"].get("title", source["source"]),
                                     source_location(source))
                claim_sources.append(link)

            def cite(match):
                link = claim_sources[int(match.group(1)) - 1]
                return f'[{sources[link][0]}]({link})'

            answer = re.sub(r"\[(\d+)\]", cite, state["draft"]["answer"].strip())
            if state["draft"]["limitations"]:
                answer += "\n\nОграничения ответа:\n" + "\n".join(f"- {item}" for item in state["draft"]["limitations"])
            answer += "\n\nИсточники:\n" + "\n".join(
                f"{i}. {title}, {location}." for i, title, location in sources.values())
        elif state["verification"]["supported"]:
            answer = "Не удалось подготовить достаточно релевантный, полный и понятный ответ по загруженным документам."
        else:
            answer = "Не удалось подготовить полностью подтвержденный ответ по загруженным документам. " + " ".join(state["verification"]["issues"])
        status = "refused" if not accepted else "partial" if state["draft"].get("limitations") else "complete"
        return {"answer": answer, "refused": not accepted, "answer_status": status,
                "trace": state["trace"] + [{"agent": "supervisor", "event": "refusal" if not accepted else "answer"}]}
