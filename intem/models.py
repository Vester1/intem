from datetime import date
from typing import Any, TypedDict, Literal
from pydantic import BaseModel, Field


class Claim(BaseModel):
    text: str = Field(min_length=1)
    source_id: str
    quote: str = Field(default="", description="Подлинный фрагмент источника; программа заполняет его по source_id, модель может оставить пустым.")


class Draft(BaseModel):
    answer: str = Field(default="", max_length=12000,
                        description="Связный ответ своими словами. Ссылки [1], [2] указывают на claims по порядку. Без URL.")
    claims: list[Claim] = Field(default_factory=list, max_length=15)
    limitations: list[str] = Field(default_factory=list, max_length=10,
                                  description="Явные ограничения: какие сведения нельзя установить по найденным документам.")
    missing: list[str] = Field(default_factory=list)


class AnswerGap(BaseModel):
    question_excerpt: str = Field(min_length=1, description="Дословная запрошенная часть вопроса без ответа в источниках.")
    explanation: str = Field(min_length=1, description="Какого конкретного сведения не хватает.")


class Synthesis(BaseModel):
    claims: list[Claim] = Field(default_factory=list, max_length=10)
    gaps: list[AnswerGap] = Field(default_factory=list, max_length=5)


class Plan(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=5)
    question_parts: list[str] = Field(default_factory=list, max_length=5,
                                     description="Отдельные пункты, которые пользователь явно просит раскрыть.")
    reference_date: date | None = Field(default=None, description="Дата, на которую нужны нормы, в формате ГГГГ-ММ-ДД.")
    refusal_reason: Literal["private_record", "out_of_scope"] | None = None


class Verification(BaseModel):
    supported: bool
    issues: list[str] = Field(default_factory=list, description="Совместимость: замечания прежнего формата; при supported=true трактуются как предупреждения.")
    blocking_issues: list[str] = Field(default_factory=list, description="Конкретные ошибки фактов, ссылок или существенных условий; блокируют ответ даже при supported=true.")
    warnings: list[str] = Field(default_factory=list, description="Неблокирующие оговорки, ограничения актуальности, замечания к OCR или стилю.")
    incidental_limitations: list[str] = Field(default_factory=list, max_length=10,
                                             description="Дословные пункты limitations, которые не относятся к запрошенным сведениям.")
    retry_queries: list[str] = Field(default_factory=list, max_length=5)
    retry_target: Literal["retrieve", "draft"] = "retrieve"


class JudgeBlocker(BaseModel):
    kind: Literal["missing_answer", "wrong_subject"]
    question_excerpt: str = Field(min_length=1, description="Дословный фрагмент вопроса с явно выраженным требованием.")
    reason: str = Field(min_length=1, description="Что именно не отвечает этому фрагменту вопроса.")
    evidence_id: str = Field(default="", description="ID фрагмента с прямым ответом на пропущенную часть.")
    evidence_excerpt: str = Field(default="", description="Дословная цитата из этого фрагмента для missing_answer.")
    answer_excerpt: str = Field(default="", description="Дословный отрывок черновика о другом объекте для wrong_subject.")


class JudgeReview(BaseModel):
    relevance: float = Field(ge=0, le=1)
    completeness: float = Field(ge=0, le=1)
    clarity: float = Field(ge=0, le=1)
    issues: list[str] = Field(default_factory=list, max_length=10, description="Необязательные улучшения или пояснения к оценке.")
    blockers: list[JudgeBlocker] = Field(default_factory=list, max_length=5)
    retry_queries: list[str] = Field(default_factory=list, max_length=5)


class ChatMessage(BaseModel):
    question: str = Field(min_length=3, max_length=6000)


class Question(ChatMessage):
    user_id: str = Field(default="local-cli", min_length=1, max_length=100)
    session_id: str = Field(default="default", min_length=1, max_length=100)


class Profile(BaseModel):
    university: str = Field(default="", max_length=200)
    faculty: str = Field(default="", max_length=200)
    course: int | None = Field(default=None, ge=1, le=8)
    study_form: str = Field(default="", max_length=100)


class State(TypedDict, total=False):
    timings: list[dict]
    user_id: str
    session_id: str
    question: str
    profile: dict
    history: list
    queries: list[str]
    question_parts: list[str]
    yes_no_question: bool
    reference_date: str | None
    refusal_reason: Literal["private_record", "out_of_scope"] | None
    evidence: list[dict]
    draft: dict
    verification: dict
    evaluation: dict | None
    retry_target: Literal["retrieve", "draft"]
    reflections: int
    answer: str
    refused: bool
    answer_status: str
    trace: list[dict[str, Any]]
