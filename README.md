# Воспроизведение оценки Intem

В отчётах сохранены ответы, решения модели-судьи, ранги эталонных фрагментов и трассы. Все прогоны выполнены через GenAPI на `gpt-5-nano`. Для сравнения версий используйте строки одной выборки.

| Сценарии | Этап | Результат |
|---|---|---|
| 7 основных | До улучшения поиска | [evaluation-before.json](evaluation-before.json) |
| 7 основных | После улучшения поиска | [evaluation-after.json](evaluation-after.json) |
| 15 дополнительных | После улучшения поиска | [evaluation-expanded.json](evaluation-expanded.json) |
| 22 (7 + 15) | После доработки судьи | [evaluation-judge.json](evaluation-judge.json) |
| 22 (7 + 15) | После доработки генерации | [evaluation-generation-final.json](evaluation-generation-final.json) |
| 8 эталонных | До правки подачи заявления на СПО по почте | [evaluation-golden-before.json](evaluation-golden-before.json) |
| 8 эталонных | После этой правки | [evaluation-golden-after.json](evaluation-golden-after.json) |

После локальной установки и индексации по [README проекта](../../README.md) выполните из корня:

```bash
intem evaluate data/evaluation.jsonl --k 5 --output var/recheck-main.json
intem evaluate data/evaluation-expanded.jsonl --k 5 --output var/recheck-expanded.json
intem evaluate data/evaluation-golden.jsonl --k 5 --output var/recheck-golden.json
```

Для нового прогона нужны ключ и доступ к модели. Ответы и вердикты могут измениться между запусками. Копии файлов выше фиксируют исторические результаты. При проверке текущей версии используйте отдельные выходные файлы в `var/`.

В [коде оценки](../../intem/agents/judge.py) функция `measure_recall` сопоставляет URL, физическую страницу PDF и нормализованный текст эталона с первыми `k` фрагментами итогового контекста. Recall@k усредняется только по ответимым вопросам с разметкой фрагментов. Citation Rate суммирует подтверждённые утверждения по всем выданным ответам и делит на число утверждений. False Refusal Rate делит число отказов на ответимых вопросах на количество таких вопросов. Complete Answer Rate отражает долю статусов `complete` среди ответимых вопросов. Success Rate дополнительно учитывает независимый вердикт, ожидаемые термины и эталоны там, где они заданы. Частичный ответ не засчитывается как успешный на ответимом вопросе.

Для исторического среза из 22 вопросов до доработки судьи объедините строки двух непересекающихся отчётов `evaluation-after.json` и `evaluation-expanded.json`. Для пересчёта используйте `summarize_evaluation` на объединённом массиве `results`; показатели нужно считать от общего массива, поскольку у выборок разный размер.
