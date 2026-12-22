import argparse
import json
import sys
import httpx
from dataclasses import replace
from contextlib import nullcontext
from pathlib import Path
from .graph import Application
from .models import Question
from .llm import LLMConfigurationError
from .corpus import sync_mephi, index_downloaded
from .progress import Progress, cli_deadline
from .runtime import RequestDeadlineExceeded, ProviderTimedOut, CallBudgetExceeded
from .ocr import ocr_downloaded


def main():
    parser = argparse.ArgumentParser(description="Intem · нормативный анализ")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sync-mephi", help="Download and index core rules, latest admission rules and scholarship sources")
    commands.add_parser("index-mephi", help="Index already downloaded official PDFs without network access")
    commands.add_parser("ocr-mephi", help="Recognize downloaded PDF scans locally and index them")
    ingest = commands.add_parser("ingest")
    ingest.add_argument("path")
    ingest.add_argument("--source", help="Original URL for citations")
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--user", default=Question.model_fields["user_id"].default)
    ask.add_argument("--session", default="default")
    ask.add_argument("--json", action="store_true")
    ask.add_argument("--timeout", type=float, help="Общий лимит времени запроса, секунды (по умолчанию 120)")
    ask.add_argument("--quiet", action="store_true", help="Скрыть индикатор этапов в stderr")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("dataset")
    evaluate.add_argument("--k", type=int, default=5, help="Сколько первых фрагментов учитывать в Recall@k")
    evaluate.add_argument("--output", default="var/evaluation.json")
    generate = commands.add_parser("generate-dataset")
    generate.add_argument("--output", default="var/synthetic.jsonl")
    commands.add_parser("graph")
    args = parser.parse_args()
    if args.command == "evaluate" and args.k < 1:
        evaluate.error("--k должен быть больше нуля")
    app = Application()
    if args.command == "sync-mephi":
        print(json.dumps(sync_mephi(app), ensure_ascii=False, indent=2))
    elif args.command == "index-mephi":
        print(json.dumps(index_downloaded(app), ensure_ascii=False, indent=2))
    elif args.command == "ocr-mephi":
        print(json.dumps(ocr_downloaded(app), ensure_ascii=False, indent=2))
    elif args.command == "ingest":
        print("Indexed chunks:", app.retrieval.ingest(args.path, source=args.source))
    elif args.command == "ask":
        if args.timeout is not None:
            if args.timeout <= 0:
                parser.error("--timeout должен быть больше нуля")
            app.settings = replace(app.settings, request_timeout=args.timeout)
        try:
            with (nullcontext() if args.quiet else Progress()) as progress, cli_deadline(app.settings.request_timeout):
                result = app.ask(Question(question=args.question, user_id=args.user, session_id=args.session),
                                 on_progress=None if args.quiet else progress)
        except (RequestDeadlineExceeded, ProviderTimedOut, CallBudgetExceeded) as exc:
            print(f"Ошибка: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(2) from None
        except httpx.HTTPStatusError as exc:
            print(f"Ошибка провайдера: HTTP {exc.response.status_code}. Ответ не получен.", file=sys.stderr)
            raise SystemExit(2) from None
        except httpx.RequestError:
            print("Ошибка соединения с провайдером. Проверьте доступ к сети.", file=sys.stderr)
            raise SystemExit(2) from None
        except LLMConfigurationError as exc:
            print(f"Ошибка: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        except ValueError:
            print("Ошибка проверки ответа модели. Неподтверждённый результат не опубликован.", file=sys.stderr)
            raise SystemExit(2) from None
        except KeyboardInterrupt:
            print("Запрос остановлен пользователем.", file=sys.stderr)
            raise SystemExit(130) from None
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else result["answer"])
    elif args.command == "evaluate":
        report = app.judge.evaluate_file(args.dataset, k=args.k)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "results"}, ensure_ascii=False, indent=2))
    elif args.command == "generate-dataset":
        dataset = app.judge.generate()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text("\n".join(c.model_dump_json() for c in dataset.cases) + "\n", encoding="utf-8")
        print(args.output)
    elif args.command == "graph":
        print(app.graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
