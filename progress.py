"""Индикатор выполнения команд в stderr."""
from contextlib import contextmanager
import signal
import sys
import threading
import time
from .runtime import RequestDeadlineExceeded

STAGES = {"memory_load": "Загрузка профиля и истории", "plan": "Планирование поиска",
          "retrieve": "Поиск по документам МИФИ", "draft": "Подготовка ответа с цитатами",
          "check": "Проверка фактов", "judge": "Оценка ответа", "reflect": "Доработка ответа",
          "finish": "Формирование результата", "memory_save": "Сохранение результата"}


class Progress:
    def __init__(self, stream=None, interval=10):
        self.stream = stream if stream is not None else sys.stderr
        self.interval = interval
        self.started = time.monotonic()
        self.stage = "Запуск"
        self.lock = threading.Lock()
        self.stopped = threading.Event()

    def write(self, text):
        print(f"[{time.monotonic()-self.started:.0f} с] {text}", file=self.stream, flush=True)

    def __call__(self, event):
        with self.lock:
            if event["event"] == "stage_start":
                self.stage = STAGES[event["stage"]]
                self.write(self.stage)
            elif event["event"] == "llm_call":
                self.write(f"Обращение к модели №{event['call']}")

    def heartbeat(self):
        while not self.stopped.wait(self.interval):
            with self.lock:
                self.write(f"Ожидание: {self.stage.lower()}…")

    def __enter__(self):
        self.worker = threading.Thread(target=self.heartbeat, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.stopped.set()
        self.worker.join(timeout=1)


@contextmanager
def cli_deadline(seconds):
    """Ограничивает время команды в POSIX, включая HTTP-вызов."""
    if not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread():
        yield  # Без сигнала общий лимит контролируют граф и HTTP-клиент.
        return
    def expired(signum, frame):
        raise RequestDeadlineExceeded(f"Истёк общий лимит {seconds:g} с. Подтверждённый ответ не получен.")
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    started = time.monotonic()
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, max(.001, previous_timer[0] - (time.monotonic()-started)), previous_timer[1])
