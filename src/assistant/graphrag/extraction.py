"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
from typing import Any

from assistant.infra.config import vocabulary
from assistant.infra.grounding import canonical_name, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    # TODO: запрос к модели, разбор JSON, проверки по тексту чанка и словарю
    empty_result = ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id)
    vocab = vocabulary()
    known_codes = set(find_codes(chunk.text))
    known_names = set(find_names(chunk.text, vocab))

    system_prompt = """Ты извлекаешь факты из технического текста для ориентированного графа знаний.
Верни только JSON по заданной схеме с двумя массивами: entities и relations.
Извлекай только сущности и связи, которые прямо подтверждаются данным фрагментом.
Не додумывай отсутствующие номера, названия, связи или промежуточные факты.

Допустимые типы сущностей:
- ProductLine — название линейки оборудования;
- Model — код модели (например, AR-210);
- Component — название узла/компонента;
- Part — номер детали (например, P-1042B);
- ErrorCode — код ошибки (например, E-17);
- Procedure — номер регламента (например, SP-104);
- Supplier — название поставщика.

Допустимые типы связей и их НАПРАВЛЕНИЕ:
- Model -> ProductLine: BELONGS_TO (модель входит в линейку);
- Model -> Part: HAS_PART (в модели установлена деталь);
- Part -> Component: IS_A (деталь относится к виду узла);
- ErrorCode -> Component: INDICATES (код ошибки указывает на отказ узла);
- ErrorCode -> Procedure: FIXED_BY (ошибка устраняется по регламенту);
- Part -> Part: REPLACED_BY (старая деталь заменена новой; направление от старой к новой);
- Part -> Supplier: SUPPLIED_BY (деталь поставляется поставщиком);
- Model -> Component: FAILED (в модели зафиксирован отказ узла).

В entities указывай только тип и исходное имя сущности. В relations указывай
subject_type/subject как начало стрелки и object_type/object как конец стрелки.
Не создавай связь, если её направление или любой из её концов не подтверждены текстом."""

    user_prompt = f"Извлеки сущности и связи из следующего текста.\n\nТЕКСТ ЧАНКА:\n{chunk.text}"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    payload: dict[str, Any] | None = None
    for attempt in range(2):
        response_content = "<ответ не получен>"
        try:
            response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA)
            response_content = response.content
            payload = _parse_extraction_response(response_content)
            if payload is not None:
                break
        except Exception:
            payload = None

        if attempt == 0:
            messages = [
                *messages,
                {"role": "assistant", "content": response_content},
                {
                    "role": "user",
                    "content": (
                        "Предыдущий ответ не удалось разобрать или он не соответствовал "
                        "структуре схемы. Повтори извлечение. Верни корректный JSON-объект "
                        "с массивами entities и relations и всеми обязательными полями. "
                        "Не добавляй пояснений вне JSON."
                    ),
                },
            ]

    if payload is None:
        return empty_result

    result = ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id)
    accepted: dict[str, Entity] = {}

    for raw_entity in payload["entities"]:
        entity_type = raw_entity["type"]
        raw_name = raw_entity["name"]
        name = canonical_name(entity_type, raw_name, vocab)

        if name is None:
            result.dropped += 1
            continue

        if entity_type in {"Model", "Part", "ErrorCode", "Procedure"}:
            if name not in known_codes:
                result.dropped += 1
                continue
        elif (entity_type, name) not in known_names:
            result.dropped += 1
            continue

        entity = Entity(entity_type, name)
        accepted.setdefault(entity.node_id, entity)

    def is_grounded(entity: Entity) -> bool:
        if entity.type in {"Model", "Part", "ErrorCode", "Procedure"}:
            return entity.name in known_codes
        return (entity.type, entity.name) in known_names

    seen_relations: set[tuple[str, str, str]] = set()
    for raw_relation in payload["relations"]:
        subject_type = raw_relation["subject_type"]
        object_type = raw_relation["object_type"]
        relation_type = raw_relation["type"]

        subject_name = canonical_name(subject_type, raw_relation["subject"], vocab)
        object_name = canonical_name(object_type, raw_relation["object"], vocab)
        if subject_name is None or object_name is None:
            result.dropped += 1
            continue

        subject = Entity(subject_type, subject_name)
        obj = Entity(object_type, object_name)
        relation = Relation(subject, relation_type, obj)

        if not relation.matches_schema() or not is_grounded(subject) or not is_grounded(obj):
            result.dropped += 1
            continue

        accepted.setdefault(subject.node_id, subject)
        accepted.setdefault(obj.node_id, obj)

        key = (subject.node_id, relation_type, obj.node_id)
        if key not in seen_relations:
            result.relations.append(relation)
            seen_relations.add(key)

    result.entities = list(accepted.values())
    return result


def _parse_extraction_response(content: str) -> dict[str, list[dict[str, str]]] | None:
    try:
        data = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict):
        return None
    entities = data.get("entities")
    relations = data.get("relations")
    if not isinstance(entities, list) or not isinstance(relations, list):
        return None

    for entity in entities:
        if not isinstance(entity, dict):
            return None
        entity_type = entity.get("type")
        name = entity.get("name")
        if (
            not isinstance(entity_type, str)
            or entity_type not in ENTITY_TYPES
            or not isinstance(name, str)
            or not name.strip()
        ):
            return None

    for relation in relations:
        if not isinstance(relation, dict):
            return None
        subject_type = relation.get("subject_type")
        subject = relation.get("subject")
        relation_type = relation.get("type")
        object_type = relation.get("object_type")
        obj = relation.get("object")
        if (
            not isinstance(subject_type, str)
            or subject_type not in ENTITY_TYPES
            or not isinstance(subject, str)
            or not subject.strip()
            or not isinstance(relation_type, str)
            or relation_type not in RELATION_SIGNATURES
            or not isinstance(object_type, str)
            or object_type not in ENTITY_TYPES
            or not isinstance(obj, str)
            or not obj.strip()
        ):
            return None

    return {"entities": entities, "relations": relations}
