"""Исключения, которые возникают при обработке запросов и настройке сервиса."""


class ApiError(Exception):
    """Сообщение об этой ошибке можно передать клиенту."""

    status_code: int
    headers: dict[str, str] | None = None


class InvalidTurn(ApiError):
    """Сцена или персонаж не подходят для этого хода."""

    status_code = 400


class Unauthorized(ApiError):
    """Пользователь не прошёл аутентификацию."""

    status_code = 401
    headers = {"WWW-Authenticate": "Bearer"}


class WorldNotFound(ApiError):
    """Запрошенный мир или сценарий не найден."""

    status_code = 404


class InferenceDisabled(ApiError):
    """Сервис запущен с отключённой генерацией."""

    status_code = 503

    def __init__(
        self, detail: str = "Inference disabled. Use compose.yaml on a GPU host."
    ) -> None:
        super().__init__(detail)


class AuthConfigError(RuntimeError):
    """Настройки аутентификации отсутствуют или заданы неверно."""


class InvalidWorldData(ValueError):
    """Файл с описанием мира имеет неверную структуру."""


class InvalidWorldId(ValueError):
    """Идентификатор мира нельзя использовать в имени файла базы данных."""
