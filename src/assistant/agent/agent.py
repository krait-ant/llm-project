"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""
import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes, normalize_code
from assistant.infra.llm import LLMClient, LLMResponse, tool_message
from assistant.infra.schemas import AgentResult, ToolStep


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    # TODO: цикл, проверки аргументов, повторы, подтверждение, проверка итогового ответа
    if not isinstance(question, str) or not question.strip():
        return AgentResult(answer="Пожалуйста, сформулируйте вопрос.", refused=True)
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 0:
        raise ValueError("max_steps должен быть неотрицательным целым числом")

    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    steps: list[ToolStep] = []
    sources: list[str] = []
    tool_results: list[dict[str, Any]] = []
    call_cache: dict[tuple[str, str], tuple[dict[str, Any], str | None]] = {}
    attempted_calls = 0

    def finish(answer: str, *, refused: bool = False) -> AgentResult:
        return AgentResult(
            answer=answer,
            steps=steps,
            sources=sources,
            refused=refused,
        )

    while True:
        response = llm.chat(messages, tools=TOOL_SCHEMAS)
        if not isinstance(response, LLMResponse):
            content = getattr(response, "content", "")
            tool_calls = getattr(response, "tool_calls", [])
        else:
            content = response.content
            tool_calls = response.tool_calls

        if isinstance(response, LLMResponse):
            messages.append(response.as_message())
        else:
            assistant_message: dict[str, Any] = {"role": "assistant", "content": content or ""}
            messages.append(assistant_message)

        if not tool_calls:
            answer = content.strip() if isinstance(content, str) else ""
            if not answer:
                return finish("В базе знаний не найдено.", refused=True)

            validation_error = _validate_final_answer(answer, question, tool_results)
            if validation_error:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Исправьте предыдущий ответ. В нём обнаружено "
                            f"неподтверждённое утверждение: {validation_error} "
                            "Используйте только исходный вопрос и результаты "
                            "инструментов. Не добавляйте неподтверждённые "
                            "коды, цены или остатки. Верните только "
                            "исправленный ответ."
                        ),
                    }
                )
                correction = llm.chat(messages)
                corrected = getattr(correction, "content", "")
                corrected = corrected.strip() if isinstance(corrected, str) else ""
                if getattr(correction, "tool_calls", []):
                    corrected = ""
                second_error = (
                    _validate_final_answer(corrected, question, tool_results)
                    if corrected
                    else "empty"
                )
                if second_error:
                    return finish("В базе знаний не найдено.", refused=True)
                answer = corrected

            return finish(answer, refused=_is_refusal(answer, tool_results))

        for call in tool_calls:
            if attempted_calls >= max_steps:
                break
            attempted_calls += 1

            name = getattr(call, "name", "")
            raw_arguments = getattr(call, "arguments", None)
            arguments, parse_error = _jsonable_arguments(raw_arguments)
            error: str | None = parse_error
            result: dict[str, Any] = {}

            if not isinstance(name, str) or not name:
                name = "<unknown>"
                error = error or "Не указано имя инструмента."
            elif name not in tools:
                error = error or f"Неизвестный инструмент: {name}."

            if error is None:
                error = _validate_arguments(name, arguments or {})

            if error is None and "part_id" in (arguments or {}):
                raw_part_id = arguments["part_id"].strip()
                canonical_part_id = normalize_code(raw_part_id)
                grounded_codes = _collect_codes(question, tool_results)
                if canonical_part_id not in grounded_codes:
                    error = (
                        f"Номер детали {canonical_part_id} не найден в вопросе "
                        "или результатах предыдущих инструментов. "
                        "Сначала "
                        "вызовите search_knowledge, чтобы установить "
                        "правильный номер."
                    )
                else:
                    arguments["part_id"] = canonical_part_id

            if error is None and name == "create_service_order":
                if not _question_mentions_quantity(question, arguments["qty"]):
                    message = (
                        "Сколько штук заказать? Укажите количество, "
                        "прежде чем создавать заказ."
                    )
                    steps.append(ToolStep(tool=name, args=dict(arguments), error=message))
                    messages.append(tool_message(call, {"error": message}))
                    return finish(message)

            if error is None and name == "create_service_order" and not confirm:
                pending = {"tool": name, "args": dict(arguments)}
                steps.append(ToolStep(tool=name, args=dict(arguments), result={"needs_confirmation": True}))
                return AgentResult(
                    answer="Ожидается подтверждение создания заказа.",
                    steps=steps,
                    sources=sources,
                    refused=False,
                    needs_confirmation=True,
                    pending_action=pending,
                )

            if error is None:
                cache_key = (name, json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
                if cache_key in call_cache:
                    cached_result, cached_error = call_cache[cache_key]
                    result = dict(cached_result)
                    error = cached_error
                else:
                    try:
                        for attempt in range(3):
                            try:
                                raw_result = tools[name](**arguments)
                                if not isinstance(raw_result, dict):
                                    raise TypeError(
                                        f"Инструмент {name} должен возвращать словарь"
                                    )
                                result = raw_result
                                error = None
                                break
                            except ErpUnavailable as exc:
                                error = str(exc) or "ERP недоступна."
                                if attempt == 2:
                                    break
                        call_cache[cache_key] = (dict(result), error)
                    except (TypeError, ValueError) as exc:
                        error = f"Некорректный вызов инструмента: {exc}"
                        result = {"error": error}
                        call_cache[cache_key] = (dict(result), error)

                if error is not None:
                    result = result or {"error": error}
                    result.setdefault("error", error)
                elif "error" in result:
                    error = str(result["error"])

            if error is not None:
                if not result:
                    result = {"error": error}
                else:
                    result.setdefault("error", error)

            step = ToolStep(tool=name, args=dict(arguments or {}), result=dict(result) if result else None, error=error)
            steps.append(step)
            if result:
                tool_results.append(result)
                _collect_sources(result, sources)

            observation = result or {
                "error": error or "Инструмент не вернул результат."
            }
            messages.append(tool_message(call, observation))

        if attempted_calls >= max_steps:
            observations: list[str] = []
            for step in steps:
                if step.result:
                    if "error" in step.result:
                        observations.append(f"{step.tool}: {step.result['error']}")
                    else:
                        observations.append(f"{step.tool}: {json.dumps(step.result, ensure_ascii=False)}")
                elif step.error:
                    observations.append(f"{step.tool}: {step.error}")
            detail = "\n".join(observations)
            answer = (
                "Достигнут лимит вызовов инструментов; работа прервана."
            )
            if detail:
                answer += " Полученные результаты:\n" + detail
            return finish(answer, refused=not bool(tool_results))

        if len(tool_calls) > 0 and attempted_calls >= max_steps:
            return finish(
                "Достигнут лимит вызовов инструментов; работа прервана.",
                refused=not bool(tool_results),
            )

def _is_refusal(text: str, tool_results: list[dict[str, Any]]) -> bool:
    normalized = text.casefold()
    if (
        "в базе знаний не найдено" in normalized
        or "не найдено в базе знаний" in normalized
    ):
        return True
    return any(result.get("refused") is True for result in tool_results if isinstance(result, Mapping)) and not any(
        isinstance(result, Mapping)
        and any(key in result for key in ("price_rub", "order_id"))
        for result in tool_results
    )


def _validate_final_answer(
    answer: str,
    question: str,
    tool_results: list[dict[str, Any]],
) -> str | None:
    allowed_codes = _collect_codes(question, tool_results)
    answer_codes = set(find_codes(answer))
    invented_codes = sorted(answer_codes - allowed_codes)
    if invented_codes:
        return (
            "В ответе присутствуют номера кодов, которых нет "
            "в вопросе или результатах инструментов: "
            + ", ".join(invented_codes)
        )

    question_numbers = _number_tokens(question)
    allowed_prices: set[str] = set()
    allowed_stock: set[str] = set()
    for result in tool_results:
        if not isinstance(result, Mapping):
            continue
        price = result.get("price_rub")
        if isinstance(price, (int, float)) and not isinstance(price, bool):
            allowed_prices.update(_number_tokens(str(price)))
        stock = result.get("qty")
        if isinstance(stock, (int, float)) and not isinstance(stock, bool):
            allowed_stock.update(_number_tokens(str(stock)))

    money_pattern = re.compile(
        r"(?<!\w)(\d[\d\s,._]*)(?:\s*)(?:₽|руб(?:\.?|лей|ля)?|рубл(?:ь|я|ей)?|RUB)(?!\w)",
        flags=re.IGNORECASE,
    )
    for match in money_pattern.finditer(answer):
        amount = re.sub(r"[\s,._]", "", match.group(1))
        if amount not in allowed_prices and amount not in question_numbers:
            return (
                f"Цена {match.group(1).strip()} не подтверждена "
                "результатами инструментов."
            )

    stock_pattern = re.compile(
        r"(?<!\w)(\d[\d\s,._]*)(?:\s*)(?:шт\.?|штук(?:а|и)?|ед\.?)(?!\w)"
        r"|(?:остат(?:ок|ка|ке)|наличи(?:е|и)|на\s+складе)[^\d]{0,30}(\d[\d\s,._]*)",
        flags=re.IGNORECASE,
    )
    for match in stock_pattern.finditer(answer):
        raw = match.group(1) or match.group(2)
        amount = re.sub(r"[\s,._]", "", raw)
        if amount not in allowed_stock and amount not in question_numbers:
            return (
                f"Количество на складе {raw.strip()} не подтверждено "
                "результатами инструментов."
            )
    return None

def _number_tokens(text: str) -> set[str]:
    return {re.sub(r"[\s,._]", "", token) for token in re.findall(r"(?<!\w)\d[\d\s,._]*(?!\w)", text)}

def _collect_codes(question: str, tool_results: list[dict[str, Any]]) -> set[str]:
    codes = set(find_codes(question))
    for result in tool_results:
        try:
            serialized = json.dumps(result, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            serialized = str(result)
        codes.update(find_codes(serialized))
    return codes


def _collect_sources(value: Any, destination: list[str]) -> None:
    if isinstance(value, Mapping):
        sources = value.get("sources")
        if isinstance(sources, (list, tuple, set)):
            for source in sources:
                if isinstance(source, str) and source and source not in destination:
                    destination.append(source)
        for child in value.values():
            if isinstance(child, (Mapping, list, tuple)):
                _collect_sources(child, destination)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _collect_sources(child, destination)

def _question_mentions_quantity(question: str, quantity: Any) -> bool:
    if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
        return False
    numeric = re.compile(rf"(?<![\w]){quantity}(?![\w])")
    if numeric.search(question):
        return True
    words = [word for word, value in _QUANTITY_WORDS.items() if value == quantity]
    if not words:
        return False
    pattern = r"(?<![\w])(?:" + "|".join(map(re.escape, words)) + r")(?![\w])"
    return re.search(pattern, question, flags=re.IGNORECASE) is not None

_QUANTITY_WORDS = {
    "один": 1,
    "одна": 1,
    "одно": 1,
    "одну": 1,
    "одного": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "три": 3,
    "трёх": 3,
    "трех": 3,
    "четыре": 4,
    "четырёх": 4,
    "четырех": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

def _jsonable_arguments(arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(arguments, dict):
        return None, "Аргументы инструмента должны быть JSON-объектом."
    if "_raw" in arguments:
        return None, "Не удалось разобрать JSON аргументов инструмента."
    if any(not isinstance(key, str) for key in arguments):
        return None, "Имена аргументов должны быть строками."
    try:
        json.dumps(arguments, ensure_ascii=False)
    except (TypeError, ValueError):
        return None, (
            "Аргументы инструмента содержат неподдерживаемые "
            "значения."
        )
    return dict(arguments), None


def _validate_arguments(name: str, arguments: dict[str, Any]) -> str | None:
    required = _REQUIRED_ARGUMENTS.get(name)
    if required is None:
        return f"Неизвестный инструмент: {name}."
    missing = sorted(required - arguments.keys())
    extra = sorted(arguments.keys() - required)
    if missing:
        return f"Не указаны обязательные аргументы: {', '.join(missing)}."
    if extra:
        return f"Неизвестные аргументы инструмента: {', '.join(extra)}."

    if name in {"search_knowledge", "summarize_topic"}:
        if not isinstance(arguments["question"], str) or not arguments["question"].strip():
            return "Параметр question должен быть непустой строкой."

    if name == "create_service_order":
        qty = arguments["qty"]
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return (
                "Количество в заказе должно быть положительным "
                "целым числом."
            )
        model = arguments["model"]
        if not isinstance(model, str) or not model.strip():
            return "Параметр model должен быть непустой строкой."
    return None

_REQUIRED_ARGUMENTS: dict[str, frozenset[str]] = {
    "search_knowledge": frozenset({"question"}),
    "summarize_topic": frozenset({"question"}),
    "check_stock": frozenset({"part_id", "warehouse"}),
    "get_price": frozenset({"part_id"}),
    "create_service_order": frozenset({"part_id", "warehouse", "qty", "model"}),
}