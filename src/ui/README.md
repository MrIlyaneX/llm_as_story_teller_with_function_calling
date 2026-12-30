## UI

Интерфейс игры на Streamlit работает через API. Отдельно можно использовать его для просмотра сохраненных партий

- "Игра" - чат с моделью
- "Состояние мира - дебаг" - граф мира и перемотка по событиям
- "История LLM" - запросы, ответы модели и результаты вызовов функций

### Запуск

При запуске через Docker Compose UI доступен по адресу http://127.0.0.1:8501

Если API уже запущен, UI можно запустить отдельно из корня проекта

```sh
uv run --isolated --only-group ui \
  python -m streamlit run src/ui/app.py --server.address 127.0.0.1 \
  -- --config configs/ui.yaml
```

Адрес API задается в `configs/ui.yaml` или через `API_URL`

### Просмотр JSON без API

```sh
uv run --isolated --only-group ui \
  python -m streamlit run src/ui/app.py --server.address 127.0.0.1 \
  -- --offline
```

Файлы берутся из каталога `trajectories_dir` в `configs/ui.yaml`. В нем уже есть `tavern.json` - пример траектории. Можно загрузить другой JSON через UI или указать путь через `--run-file`

Формат файла - `RunFile` из `src.engine_v2.storage.run_file`
