## UI

Пока UI нужен, чтобы проверять работу движка, смотреть состояние мира и журнал попыток (trace). Чат-игра с моделью пока не готовы (есть только заглушка)

### Запуск

Запускаем из корня проекта

```sh
uv run --isolated --only-group ui \
  python -m streamlit run src/ui/app.py --server.address 127.0.0.1 \
  -- --config configs/ui.yaml
```

Открывается http://127.0.0.1:8501 и выбираем файл в списке "Траектория"
Список берется из каталога `trajectories_dir` в `configs/ui.yaml`. Чтобы добавить
траекторию, кладем туда JSON. `tavern.json` уже есть в каталоге - это демо траектория для того, 
чтоб показать работу UI

### Просмотр JSON

Выбираем "Файл JSON" в списке "Траектория" и загружаем файл или запускаем UI сразу с нужной траекторией

```sh
uv run --isolated --only-group ui \
  python -m streamlit run src/ui/app.py --server.address 127.0.0.1 \
  -- --run-file worlds/engine_v2/trajectories/tavern.json
```

Раннер получает JSON из готовой сессии через
`RunFile.from_session(session).model_dump_json()` (`src.engine_v2.storage.run_file`).
