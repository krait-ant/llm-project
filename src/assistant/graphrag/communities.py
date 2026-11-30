"""Сообщества графа и их сводки. Требование FR-3."""
from collections import defaultdict

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    # TODO: снять направление рёбер, разбить с учётом weight, вернуть Community с номерами по порядку
    if graph.number_of_nodes() == 0:
        return []

    undirected = nx.Graph()
    undirected.add_nodes_from(graph.nodes(data=True))

    for source, target, attributes in graph.edges(data=True):
        weight = attributes.get("weight", 1)
        if not isinstance(weight, (int, float)) or isinstance(weight, bool):
            weight = 1
        weight = max(0, weight)
        if weight == 0:
            continue
        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += weight
        else:
            undirected.add_edge(source, target, weight=weight)

    if undirected.number_of_edges() == 0:
        normalized = [[node] for node in sorted(undirected.nodes)]
        return [Community(community_id=i, nodes=nodes) for i, nodes in enumerate(normalized)]

    partitions = nx.community.louvain_communities(
        undirected,
        weight="weight",
        seed=7,
    )
    normalized = sorted(
        (sorted(nodes) for nodes in partitions),
        key=lambda nodes: tuple(nodes),
    )
    return [Community(community_id=i, nodes=nodes) for i, nodes in enumerate(normalized)]



def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    # TODO: собрать факты и подсчёты сообщества, попросить модель написать сводку
    member_nodes = set(community.nodes)
    entity_lines: list[str] = []

    for node_id in sorted(member_nodes):
        if node_id not in graph:
            continue
        attributes = graph.nodes[node_id]
        entity_type = attributes.get("type")
        name = attributes.get("name")
        if not name:
            _, separator, parsed_name = str(node_id).partition(":")
            name = parsed_name if separator else str(node_id)
        if not entity_type:
            entity_type = str(node_id).partition(":")[0] or "Unknown"
        entity_lines.append(f"- {entity_type}: {name}")

    relation_totals: dict[str, int | float] = defaultdict(int)
    internal_edges: list[tuple[str, str, str, int | float]] = []
    for source, target, attributes in graph.edges(data=True):
        if source not in member_nodes or target not in member_nodes:
            continue
        relation_type = str(attributes.get("type", "RELATED_TO"))
        weight = attributes.get("weight", 1)
        if not isinstance(weight, (int, float)) or isinstance(weight, bool):
            weight = 1
        weight = max(0, weight)
        relation_totals[relation_type] += weight
        internal_edges.append((str(source), relation_type, str(target), weight))

    internal_edges.sort(key=lambda edge: (edge[1], edge[0], edge[2]))
    relation_lines = []
    for source, relation_type, target, weight in internal_edges:
        source_name = graph.nodes[source].get("name") or source.partition(":")[2] or source
        target_name = graph.nodes[target].get("name") or target.partition(":")[2] or target
        relation_lines.append(
            f"- {source_name} -{relation_type}-> {target_name} (weight: {weight})"
        )

    statistics_lines = [
        f"- {relation_type}: {weight}"
        for relation_type, weight in sorted(relation_totals.items())
    ]
    entities_text = "\n".join(entity_lines) if entity_lines else "- Нет доступных сущностей."
    relations_text = "\n".join(relation_lines) if relation_lines else "- Нет внутренних связей."
    statistics_text = "\n".join(statistics_lines) if statistics_lines else "- Нет статистики по связям."

    messages = [
        {
            "role": "system",
            "content": (
                "Ты составляешь краткую фактическую сводку сообщества графа знаний. "
                "Используй только переданные сущности, связи и рассчитанную статистику. "
                "Не добавляй внешние сведения и не придумывай числа. Числа из блока "
                "статистики уже рассчитаны программой: передавай их без пересчёта. "
                "Укажи наиболее значимые сущности, характер их связей и наиболее "
                "часто встречающиеся типы связей. Ответ должен быть не длиннее 150 слов."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Сообщество {community.community_id}.\n\n"
                f"Сущности ({len(entity_lines)}):\n{entities_text}\n\n"
                f"Внутренние связи ({len(internal_edges)}):\n{relations_text}\n\n"
                "Суммарные веса связей по типам "
                "(сумма weight всех внутренних рёбер данного типа):\n"
                f"{statistics_text}\n\n"
                "Составь связную сводку на русском языке. Не делай выводов, "
                "которые не подтверждаются перечисленными данными."
            ),
        },
    ]

    response = llm.chat(messages=messages, max_tokens=400)
    words = (response.content or "").split()
    summary = " ".join(words[:150])
    if summary:
        return summary

    if entity_lines:
        return f"Сообщество содержит {len(entity_lines)} сущностей."
    return "Сообщество не содержит доступных сущностей или связей."
