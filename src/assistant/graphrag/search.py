"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""
import json
from itertools import combinations
from typing import Any

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

_NOT_FOUND = "В базе знаний не найдено."
_MAX_FACTS_CHARS = 8000

def _node_label(graph: nx.DiGraph, node_id: str) -> str:
    attributes = graph.nodes[node_id]
    return str(attributes.get("name") or node_id.split(":", 1)[-1])

def _edge_fact(graph: nx.DiGraph, source: str, target: str) -> str:
    relation = str(graph.edges[source, target].get("type", "RELATED_TO"))
    return f"{_node_label(graph, source)} -{relation}-> {_node_label(graph, target)}"


def _document_ids(chunk_ids: set[str]) -> list[str]:
    return sorted({chunk_id.split("#", 1)[0] for chunk_id in chunk_ids if chunk_id})


def _anchors(question: str, kb: KnowledgeBase) -> tuple[list[str], list[str]]:
    graph = kb.graph
    anchor_ids: list[str] = []
    codes = find_codes(question)

    for code in codes:
        node_id = f"{code_type(code)}:{code}"
        if node_id in graph and node_id not in anchor_ids:
            anchor_ids.append(node_id)

    for entity_type, name in find_names(question, kb.vocabulary):
        node_id = f"{entity_type}:{name}"
        if node_id in graph and node_id not in anchor_ids:
            anchor_ids.append(node_id)

    return anchor_ids, codes


def _path_edges(graph: nx.DiGraph, anchors: list[str]) -> tuple[set[tuple[str, str]], set[str]]:
    undirected = graph.to_undirected()
    ordered = nx.Graph()
    ordered.add_nodes_from(sorted(undirected.nodes))
    ordered.add_edges_from(sorted(tuple(sorted(edge)) for edge in undirected.edges))

    selected_edges: set[tuple[str, str]] = set()
    path_nodes: set[str] = set(anchors)
    for left, right in combinations(anchors, 2):
        for path in nx.all_simple_paths(ordered, left, right, cutoff=3):
            path_nodes.update(path)
            for first, second in zip(path, path[1:], strict=False):
                if graph.has_edge(first, second):
                    selected_edges.add((first, second))
                if graph.has_edge(second, first):
                    selected_edges.add((second, first))

    return selected_edges, path_nodes


def _replacement_edges(graph: nx.DiGraph, start_nodes: set[str]) -> set[tuple[str, str]]:
    selected: set[tuple[str, str]] = set()

    def walk(current: str, visited: set[str]) -> None:
        successors = sorted(
            target
            for _, target, data in graph.out_edges(current, data=True)
            if data.get("type") == "REPLACED_BY" and target not in visited
        )
        for target in successors:
            selected.add((current, target))
            walk(target, visited | {target})

    for start in sorted(start_nodes):
        if graph.nodes[start].get("type") == "Part":
            walk(start, {start})

    return selected


def _collect_local_facts(graph: nx.DiGraph, anchors: list[str]) -> tuple[list[str], set[str]]:
    if len(anchors) >= 2:
        selected_edges, path_nodes = _path_edges(graph, anchors)
        selected_edges.update(_replacement_edges(graph, path_nodes))
    elif len(anchors) == 1:
        undirected = graph.to_undirected()
        distances = nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2)
        neighborhood = set(distances)
        selected_edges = {
            (source, target)
            for source, target in graph.edges
            if source in neighborhood and target in neighborhood
        }
    else:
        return [], set()

    facts: list[str] = []
    source_chunks: set[str] = set()
    for source, target in sorted(selected_edges):
        facts.append(_edge_fact(graph, source, target))
        source_chunks.update(
            str(value) for value in graph.edges[source, target].get("sources", []) if value
        )
    return facts, source_chunks


def _limit_facts(facts: list[str], limit: int = _MAX_FACTS_CHARS) -> list[str]:
    kept: list[str] = []
    used = 0
    for fact in facts:
        rendered = f"{len(kept) + 1}. {fact}"
        extra = len(rendered) + (1 if kept else 0)
        if used + extra > limit:
            break
        kept.append(fact)
        used += extra
    return kept

def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники
    graph = kb.graph
    anchor_ids, codes = _anchors(question, kb)

    for code in codes:
        if f"{code_type(code)}:{code}" not in graph:
            return Answer(text=_NOT_FOUND, refused=True)

    if not anchor_ids:
        return Answer(text=_NOT_FOUND, refused=True)

    facts, source_chunks = _collect_local_facts(graph, anchor_ids)
    facts = _limit_facts(facts)
    if not facts:
        return Answer(text=_NOT_FOUND, refused=True)

    numbered_facts = "\n".join(
        f"{index}. {fact}" for index, fact in enumerate(facts, start=1)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Ты — ассистент сервисной службы. Отвечай на вопрос ИСКЛЮЧИТЕЛЬНО по "
                "приведённым фактам графа знаний. Не добавляй сведения, которых нет в фактах. "
                "Если указана цепочка REPLACED_BY, называй последнюю деталь цепочки как "
                "актуальную замену. Если фактов недостаточно, прямо скажи, что в базе знаний "
                "не найдено. Отвечай кратко и на языке вопроса."
            ),
        },
        {
            "role": "user",
            "content": f"Вопрос: {question}\n\nФакты графа знаний (используй только их):\n{numbered_facts}",
        },
    ]
    response = llm.chat(messages)
    answer_text = (response.content or "").strip()
    if not answer_text:
        return Answer(text=_NOT_FOUND, facts=facts, refused=True)

    return Answer(
        text=answer_text,
        sources=_document_ids(source_chunks),
        facts=facts,
        refused=False,
    )


def _parse_map_response(content: str) -> tuple[str, int] | None:
    if not isinstance(content, str) or not content.strip():
        return None

    candidate = content.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            candidate = "\n".join(lines[1:-1]).strip()

    try:
        data: Any = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(data, dict):
        return None
    answer, score = data.get("answer"), data.get("score")
    if not isinstance(answer, str) or not answer.strip():
        return None
    if isinstance(score, bool) or not isinstance(score, int) or not 0 <= score <= 10:
        return None
    return answer.strip(), score


def _community_sources(kb: KnowledgeBase, nodes: set[str]) -> set[str]:
    graph = kb.graph
    chunks: set[str] = set()
    for node in nodes:
        if node in graph:
            chunks.update(
                str(value) for value in graph.nodes[node].get("sources", []) if value
            )
    for source, target, data in graph.edges(data=True):
        if source in nodes and target in nodes:
            chunks.update(str(value) for value in data.get("sources", []) if value)
    return chunks

def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение
    partial_answers: list[str] = []
    source_chunks: set[str] = set()

    for community in kb.communities:
        summary = community.summary or ""
        messages = [
            {
                "role": "system",
                "content": (
                    "Ты анализируешь одну сводку сообщества графа знаний. Ответь на вопрос "
                    "пользователя, используя исключительно эту сводку. Если сводка не содержит "
                    "полезной информации, верни пустой answer и score 0. Оцени полезность "
                    "частичного ответа целым числом от 0 до 10. Не выдумывай факты."
                ),
            },
            {
                "role": "user",
                "content": f"Вопрос: {question}\n\nСводка сообщества {community.community_id}:\n{summary}",
            },
        ]
        response = llm.chat(messages, json_schema=MAP_SCHEMA)
        parsed = _parse_map_response(response.content)
        if parsed is None:
            continue

        partial, score = parsed
        if score <= 0:
            continue
        partial_answers.append(partial)
        source_chunks.update(_community_sources(kb, set(community.nodes)))

    if not partial_answers:
        return Answer(text=_NOT_FOUND, refused=True)

    partial_text = "\n".join(
        f"{index}. {answer}" for index, answer in enumerate(partial_answers, start=1)
    )
    reduce_messages = [
        {
            "role": "system",
            "content": (
                "Ты объединяешь частичные ответы по сообществам графа знаний. Составь единый "
                "точный ответ на вопрос, используя только предоставленные частичные ответы. "
                "Не добавляй новые факты и не делай выводов, не подтверждённых ими. Если ответы "
                "противоречат друг другу, явно укажи неопределённость. Отвечай кратко и на языке вопроса."
            ),
        },
        {
            "role": "user",
            "content": f"Вопрос: {question}\n\nПолезные частичные ответы:\n{partial_text}",
        },
    ]
    final_response = llm.chat(reduce_messages)
    final_text = (final_response.content or "").strip()
    if not final_text:
        return Answer(text=_NOT_FOUND, refused=True)

    return Answer(
        text=final_text,
        sources=_document_ids(source_chunks),
        refused=False,
    )
