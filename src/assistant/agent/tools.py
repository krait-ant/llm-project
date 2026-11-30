"""Инструменты агента. Требование FR-6."""
import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# TODO: заполните список. У параметра warehouse четыре склада задаются перечислением.
WAREHOUSES = ("Москва", "Санкт-Петербург", "Казань", "Новосибирск")
_PART_ID_PATTERN = r"^P-[0-9]{4}[A-Z]?$"
_MODEL_PATTERN = r"^(?:AR|BZ|GS)-[0-9]{3}$"

def _object_parameters(properties: dict, required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _string(description: str, *, pattern: str | None = None, enum: tuple[str, ...] | None = None) -> dict:
    schema = {"type": "string", "description": description}
    if pattern is not None:
        schema["pattern"] = pattern
    if enum is not None:
        schema["enum"] = list(enum)
    return schema

def _validated_part_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = normalize_code(value)
    if normalized is None or code_type(normalized) != "Part":
        return None
    if not re.fullmatch(_PART_ID_PATTERN, normalized):
        return None
    return normalized


def _validated_model(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = normalize_code(value)
    if normalized is None or code_type(normalized) != "Model":
        return None
    if not re.fullmatch(_MODEL_PATTERN, normalized):
        return None
    return normalized


def _erp_error(exc: ErpNotFound | ErpRejected) -> dict:
    if isinstance(exc, ErpNotFound):
        return {"error": f"Данные не найдены в ERP: {exc}"}
    return {"error": f"ERP отклонила запрос: {exc}"}


def _call_erp(operation: Callable[[], dict]) -> dict:
    try:
        return operation()
    except (ErpNotFound, ErpRejected) as exc:
        return _erp_error(exc)

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "Найти конкретные факты в графе знаний о моделях, деталях, кодах ошибок, "
                "компонентах и процедурах. Используйте для вопросов о конкретном оборудовании "
                "или связи между сущностями. Возвращает ответ, факты, источники и признак отказа."
            ),
            "parameters": _object_parameters(
                {"question": _string("Вопрос на естественном языке для поиска по графу знаний.")},
                ["question"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_topic",
            "description": (
                "Получить обзорный ответ по сводкам сообществ всего графа знаний. "
                "Используйте для вопросов о частых неисправностях, тенденциях и общих закономерностях."
            ),
            "parameters": _object_parameters(
                {"question": _string("Обзорный вопрос на естественном языке.")},
                ["question"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": (
                "Проверить остаток существующей детали на указанном складе. "
                "Нулевой остаток является корректным результатом, а не ошибкой."
            ),
            "parameters": _object_parameters(
                {
                    "part_id": _string(
                        "Канонический номер детали, например P-1042 или P-1042B.", pattern=_PART_ID_PATTERN
                    ),
                    "warehouse": _string("Склад, на котором нужно проверить остаток.", enum=WAREHOUSES),
                },
                ["part_id", "warehouse"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Получить текущую цену детали в рублях и признак снятия с производства.",
            "parameters": _object_parameters(
                {
                    "part_id": _string(
                        "Канонический номер детали, например P-1042 или P-1042B.", pattern=_PART_ID_PATTERN
                    )
                },
                ["part_id"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_order",
            "description": (
                "Создать заказ на деталь в ERP. Вызывайте только после того, как пользователь "
                "явно указал деталь, положительное количество, модель и склад, а агент получил "
                "необходимое подтверждение пользователя."
            ),
            "parameters": _object_parameters(
                {
                    "part_id": _string(
                        "Канонический номер детали, например P-1042 или P-1042B.", pattern=_PART_ID_PATTERN
                    ),
                    "warehouse": _string("Склад доставки или выдачи.", enum=WAREHOUSES),
                    "qty": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Положительное количество деталей для заказа.",
                    },
                    "model": _string("Код модели оборудования, например AR-210.", pattern=_MODEL_PATTERN),
                },
                ["part_id", "warehouse", "qty", "model"],
            ),
        },
    },
]


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """
    # TODO: пять функций поверх local_search, global_search и клиента ERP
    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Вопрос для поиска по базе знаний должен быть непустой строкой."}
        answer = local_search(question, kb, llm)
        return {
            "answer": answer.text,
            "facts": list(answer.facts),
            "sources": list(answer.sources),
            "refused": answer.refused,
        }

    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Вопрос для обзора должен быть непустой строкой."}
        answer = global_search(question, kb, llm)
        return {
            "answer": answer.text,
            "sources": list(answer.sources),
            "refused": answer.refused,
        }

    def check_stock(part_id: str, warehouse: str) -> dict:
        normalized_part = _validated_part_id(part_id)
        if normalized_part is None:
            return {"error": "Некорректный номер детали: ожидается P-1042 или P-1042B."}
        if not isinstance(warehouse, str) or warehouse not in WAREHOUSES:
            return {"error": f"Неизвестный склад. Допустимые склады: {', '.join(WAREHOUSES)}."}
        return _call_erp(lambda: erp.get_stock(normalized_part, warehouse))

    def get_price(part_id: str) -> dict:
        normalized_part = _validated_part_id(part_id)
        if normalized_part is None:
            return {"error": "Некорректный номер детали: ожидается P-1042 или P-1042B."}
        return _call_erp(lambda: erp.get_price(normalized_part))

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        normalized_part = _validated_part_id(part_id)
        if normalized_part is None:
            return {"error": "Некорректный номер детали: ожидается P-1042 или P-1042B."}
        if not isinstance(warehouse, str) or warehouse not in WAREHOUSES:
            return {"error": f"Неизвестный склад. Допустимые склады: {', '.join(WAREHOUSES)}."}
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return {"error": "Количество должно быть положительным целым числом."}
        normalized_model = _validated_model(model)
        if normalized_model is None:
            return {"error": "Некорректная модель: ожидается код вида AR-210, BZ-110 или GS-410."}
        return _call_erp(lambda: erp.create_order(normalized_part, warehouse, qty, normalized_model))

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
