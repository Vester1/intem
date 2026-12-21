from langgraph.graph import StateGraph, START, END
from .agents.supervisor import SupervisorAgent
from .agents.retrieval import RetrievalAgent
from .agents.fact_checker import FactCheckerAgent
from .agents.judge import JudgeAgent
from .agents.memory import MemoryAgent
from .config import Settings
from .llm import LLM
from .models import State, Question
from .storage import Store
from .runtime import request_budget, CURRENT_BUDGET
import time


class Application:
    def __init__(self, settings=None, llm=None):
        self.settings = settings or Settings.from_env()
        self.store = Store(self.settings.db)
        self.llm = llm if llm is not None else LLM(self.settings)
        self.memory = MemoryAgent(self.store)
        self.retrieval = RetrievalAgent(self.store, self.llm, self.settings)
        self.supervisor = SupervisorAgent(self.llm)
        self.checker = FactCheckerAgent(self.llm)
        self.judge = JudgeAgent(self)
        builder = StateGraph(State)
        for name, node in [("memory_load", self.memory.load), ("plan", self.supervisor.plan),
                           ("retrieve", self.retrieval.run), ("draft", self.supervisor.draft),
                           ("check", self.checker.run), ("judge", self.judge.run),
                           ("reflect", self.supervisor.reflect),
                           ("finish", self.supervisor.finish), ("memory_save", self.memory.save)]:
            builder.add_node(name, self.observed(name, node))
        builder.add_edge(START, "memory_load")
        builder.add_edge("memory_load", "plan")
        builder.add_conditional_edges("plan", self.after_plan, {"retrieve": "retrieve", "finish": "finish"})
        builder.add_edge("retrieve", "draft")
        builder.add_edge("draft", "check")
        builder.add_conditional_edges("check", self.after_check,
                                      {"judge": "judge", "reflect": "reflect", "finish": "finish"})
        builder.add_conditional_edges("judge", self.after_judge, {"reflect": "reflect", "finish": "finish"})
        builder.add_conditional_edges("reflect", lambda state: state["retry_target"],
                                      {"draft": "draft", "retrieve": "retrieve"})
        builder.add_edge("finish", "memory_save")
        builder.add_edge("memory_save", END)
        self.graph = builder.compile()

    @staticmethod
    def after_plan(state):
        return "finish" if state.get("refusal_reason") else "retrieve"

    def after_check(self, state):
        if state["verification"]["supported"]:
            return "judge"
        return self.retry_or_finish(state)

    def after_judge(self, state):
        return "finish" if state["evaluation"]["passed"] else self.retry_or_finish(state)

    def retry_or_finish(self, state):
        return "reflect" if state["reflections"] < self.settings.max_reflections else "finish"

    @staticmethod
    def observed(name, node):
        def run(state):
            budget = CURRENT_BUDGET.get()
            if budget:
                budget.remaining()
                if budget.notify:
                    budget.notify({"event": "stage_start", "stage": name})
            started = time.monotonic()
            result = node(state)
            if budget:
                budget.remaining()
            result["timings"] = state.get("timings", []) + [
                {"stage": name, "duration_seconds": round(time.monotonic()-started, 3)}]
            return result
        return run

    def ask(self, question: Question, on_progress=None):
        with request_budget(self.settings.request_timeout, self.settings.max_llm_calls, on_progress) as budget:
            result = self.graph.invoke({**question.model_dump(), "trace": [], "reflections": 0},
                                       config={"recursion_limit": 40})
            if on_progress:
                on_progress({"event": "completed", "elapsed": time.monotonic()-budget.started})
            return result
