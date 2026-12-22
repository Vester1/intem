"""Маршруты чата и события выполнения запроса."""
import json
import logging
from pathlib import Path
from queue import Queue, Empty
from threading import Event, Thread
import time
from uuid import uuid4, UUID
from fastapi import Path as RoutePath, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from .llm import LLMConfigurationError
from .models import ChatMessage, Question
from .runtime import RequestDeadlineExceeded, ProviderTimedOut, CallBudgetExceeded
import httpx

WEB = Path(__file__).resolve().parent / 'web'
BROWSER_COOKIE = 'intem_browser'
logger = logging.getLogger(__name__)
CHAT_ERROR_STATUS = {'configuration': 503, 'timeout': 504, 'budget': 503}


def browser_user(request):
    value = request.cookies.get(BROWSER_COOKIE, '')
    try:
        if UUID(value).hex == value:
            return f'web-{value}', None
    except ValueError:
        pass
    value = uuid4().hex
    return f'web-{value}', value


def set_browser_cookie(response, request, value):
    if value:
        response.set_cookie(BROWSER_COOKIE, value, httponly=True, samesite='strict',
                            secure=request.url.scheme == 'https', max_age=365 * 24 * 60 * 60)
    return response


class RequestCancelled(Exception):
    pass


def public_sources(app):
    with app.store.connect() as db:
        rows = db.execute('SELECT source, metadata, COUNT(*) AS chunks FROM chunks GROUP BY source ORDER BY source').fetchall()
    fields = ('title', 'category', 'academic_year', 'valid_from', 'valid_until', 'source_type', 'extraction_method', 'document_role')
    sources = []
    for row in rows:
        metadata = json.loads(row['metadata'])
        sources.append({'url': row['source'], 'chunks': row['chunks'], **{k: metadata[k] for k in fields if k in metadata}})
    return sources


def friendly_error(exc):
    if isinstance(exc, LLMConfigurationError):
        return {'code': 'configuration', 'message': str(exc)}
    if isinstance(exc, (RequestDeadlineExceeded, ProviderTimedOut)):
        return {'code': 'timeout', 'message': str(exc)}
    if isinstance(exc, CallBudgetExceeded):
        return {'code': 'budget', 'message': str(exc)}
    if isinstance(exc, httpx.HTTPStatusError):
        return {'code': 'provider', 'message': f'Провайдер вернул ошибку HTTP {exc.response.status_code}. Попробуйте повторить запрос позже.'}
    if isinstance(exc, httpx.RequestError):
        return {'code': 'connection', 'message': 'Не удалось связаться с моделью. Проверьте соединение и повторите запрос.'}
    return {'code': 'validation', 'message': 'Ответ не прошёл проверку формата. Непроверенный результат не опубликован.'}


def answer_stream(app, question):
    queue = Queue()
    cancelled = Event()
    started = time.monotonic()

    def notify(event):
        if cancelled.is_set():
            raise RequestCancelled()
        queue.put(('progress', {**event, 'elapsed': round(time.monotonic() - started, 1)}))

    def work():
        try:
            result = app.ask(question, on_progress=notify)
            if not cancelled.is_set():
                queue.put(('result', result))
        except RequestCancelled:
            pass
        except Exception as exc:
            if not cancelled.is_set():
                queue.put(('error', friendly_error(exc)))
        finally:
            queue.put(('done', {}))

    def stream():
        worker = Thread(target=work, daemon=True, name='intem-web-request')
        worker.start()
        try:
            yield 'event: connected\ndata: {}\n\n'
            while True:
                try:
                    event, data = queue.get(timeout=2)
                except Empty:
                    yield 'event: heartbeat\ndata: ' + json.dumps({'elapsed': round(time.monotonic() - started, 1)}) + '\n\n'
                    continue
                if event == 'done':
                    break
                yield f'event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'
        finally:
            # Граф замечает отключение при следующем событии прогресса.
            cancelled.set()

    return StreamingResponse(stream(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


def install_web_routes(api, get_app):
    @api.get('/', include_in_schema=False)
    def home(request: Request):
        _, cookie = browser_user(request)
        response = FileResponse(WEB / 'index.html', headers={'Cache-Control': 'no-cache'})
        return set_browser_cookie(response, request, cookie)

    @api.get('/chat/{session_id}', include_in_schema=False)
    def conversation(session_id: str, request: Request, response: Response):
        response.headers["Cache-Control"] = "no-store"
        user_id, new_cookie = browser_user(request)
        return [] if new_cookie else get_app().memory.conversation(user_id, session_id)

    @api.post('/chat/{session_id}', include_in_schema=False)
    def send_message(message: ChatMessage, request: Request,
                     session_id: str = RoutePath(min_length=1, max_length=100)):
        user_id, cookie = browser_user(request)
        try:
            question = Question(question=message.question, session_id=session_id, user_id=user_id)
            result = get_app().ask(question)
            response = JSONResponse({'answer': result['answer']}, headers={'Cache-Control': 'no-store'})
        except Exception as exc:
            error = friendly_error(exc)
            logger.warning("Chat request failed (%s)", type(exc).__name__)
            response = JSONResponse(error, status_code=CHAT_ERROR_STATUS.get(error['code'], 502),
                                    headers={'Cache-Control': 'no-store'})
        return set_browser_cookie(response, request, cookie)

    @api.get('/sources')
    def sources():
        items = public_sources(get_app())
        return {'count': len(items), 'sources': items}

    @api.post('/ask/stream')
    def stream(question: Question, request: Request):
        user_id, cookie = browser_user(request)
        response = answer_stream(get_app(), question.model_copy(update={"user_id": user_id}))
        return set_browser_cookie(response, request, cookie)

    @api.get('/users/{user_id}/profile')
    def get_profile(user_id: str):
        return get_app().memory.get_profile(user_id)

    api.mount('/assets', StaticFiles(directory=WEB), name='assets')
