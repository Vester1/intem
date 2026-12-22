"""Локальный API Intem."""
from functools import lru_cache
import httpx
from fastapi import FastAPI, HTTPException
from .graph import Application
from .llm import LLMConfigurationError
from .models import Question, Profile
from .runtime import RequestDeadlineExceeded, ProviderTimedOut, CallBudgetExceeded

api = FastAPI(title="Project Intem · Команда 36", version="0.1.0")


@lru_cache
def get_app():
    return Application()


@api.get("/health")
def health():
    app = get_app()
    with app.store.connect() as db:
        counts = db.execute('SELECT COUNT(*) AS chunks, COUNT(DISTINCT source) AS sources FROM chunks').fetchone()
    return {"status": "ok", "model": app.settings.model or None,
            "chunks": counts['chunks'], "sources": counts['sources']}


@api.post("/ask")
def ask(question: Question):
    try:
        return get_app().ask(question)
    except (RequestDeadlineExceeded, ProviderTimedOut) as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except CallBudgetExceeded as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=502, detail="Provider or agent response failed validation; no unverified answer returned") from exc


@api.put("/users/{user_id}/profile")
def profile(user_id: str, profile: Profile):
    get_app().memory.set_profile(user_id, profile)
    return profile


@api.delete("/users/{user_id}/memory")
def forget(user_id: str):
    get_app().memory.forget(user_id)
    return {"deleted": True}


from .web_api import install_web_routes
install_web_routes(api, lambda: get_app())
