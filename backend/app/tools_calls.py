# tools_calls.py
import json
from typing import Any, Callable, Dict, List, Optional

from app.services_calls import (
    count_calls_on_date,
    get_call_status_payload,
    get_last_call,
    list_calls_by_callee,
    list_calls_by_caller,
    list_calls_by_client,
    list_calls_by_direction,
    list_calls_by_employee,
    list_calls_by_manager,
    search_calls_by_keywords,
    search_calls_semantic,
)

get_last_call_tool = {
    "type": "function",
    "function": {
        "name": "get_last_call",
        "description": (
            "Последний по дате звонок (статус в Qdrant). "
            "Параметр client — подстрока в поле клиента (КлиентПредставление); "
            "manager — подстрока в менеджере; "
            "employee — подстрока в ФИО сотрудника или в поле «кто звонил» (caller). "
            "Для вопросов вида «последний звонок Иванова» почти всегда нужен employee, а не client."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "client": {"type": ["string", "null"], "description": "Подстрока в названии клиента или null."},
                "manager": {"type": ["string", "null"], "description": "Подстрока в менеджере или null."},
                "employee": {
                    "type": ["string", "null"],
                    "description": "Подстрока в сотруднике (employee_name) или caller; для «последний звонок сотрудника X».",
                },
            },
            "required": [],
        },
    },
}

search_calls_semantic_tool = {
    "type": "function",
    "function": {
        "name": "search_calls_semantic",
        "description": (
            "Смысловый поиск по расшифровкам (эмбеддинги). "
            "Для заново проиндексированных звонков в вектор чанка входят caller/callee/направление/длительность и др.; "
            "старые точки без префикса метаданных ищутся только по тексту чанка."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Поисковая фраза."},
                "max_calls": {
                    "type": "integer",
                    "description": "Макс. число разных звонков (1–25).",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
}

search_calls_by_keywords_tool = {
    "type": "function",
    "function": {
        "name": "search_calls_by_keywords",
        "description": (
            "Поиск звонков, где все перечисленные слова встречаются как подстроки "
            "в caller/callee/направлении/длительности, клиенте, сотруднике, менеджере, дате, расшифровке или summary."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keywords": {"type": "string", "description": "Ключевые слова через пробел/запятую."},
                "limit": {"type": "integer", "description": "Макс. результатов (1–40).", "default": 15},
            },
            "required": ["keywords"],
        },
    },
}

count_calls_on_date_tool = {
    "type": "function",
    "function": {
        "name": "count_calls_on_date",
        "description": (
            "Сколько звонков за календарный день по дате из 1С (call_datetime). "
            "Дата в формате YYYY-MM-DD."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "Дата YYYY-MM-DD."},
            },
            "required": ["date"],
        },
    },
}

list_calls_by_client_tool = {
    "type": "function",
    "function": {
        "name": "list_calls_by_client",
        "description": "Список звонков по подстроке в названии клиента (без учёта регистра).",
        "parameters": {
            "type": "object",
            "properties": {
                "client_query": {"type": "string", "description": "Фрагмент имени клиента."},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["client_query"],
        },
    },
}

list_calls_by_employee_tool = {
    "type": "function",
    "function": {
        "name": "list_calls_by_employee",
        "description": "Список звонков по подстроке в ФИО сотрудника (employee_name).",
        "parameters": {
            "type": "object",
            "properties": {
                "employee_query": {"type": "string", "description": "Фрагмент ФИО сотрудника."},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["employee_query"],
        },
    },
}

list_calls_by_manager_tool = {
    "type": "function",
    "function": {
        "name": "list_calls_by_manager",
        "description": "Список звонков по подстроке в поле менеджера партнёра.",
        "parameters": {
            "type": "object",
            "properties": {
                "manager_query": {"type": "string", "description": "Фрагмент имени менеджера."},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["manager_query"],
        },
    },
}

list_calls_by_caller_tool = {
    "type": "function",
    "function": {
        "name": "list_calls_by_caller",
        "description": "Список звонков по подстроке в поле «кто звонил» (caller).",
        "parameters": {
            "type": "object",
            "properties": {
                "caller_query": {"type": "string", "description": "Фрагмент номера или имени звонящего."},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["caller_query"],
        },
    },
}

list_calls_by_callee_tool = {
    "type": "function",
    "function": {
        "name": "list_calls_by_callee",
        "description": "Список звонков по подстроке в поле «кому звонили» (callee).",
        "parameters": {
            "type": "object",
            "properties": {
                "callee_query": {"type": "string", "description": "Фрагмент номера или имени получателя."},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["callee_query"],
        },
    },
}

list_calls_by_direction_tool = {
    "type": "function",
    "function": {
        "name": "list_calls_by_direction",
        "description": (
            "Список звонков по направлению (direction): подстрока, например inbound, outbound, входящ."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "direction_query": {"type": "string", "description": "Направление или его часть."},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["direction_query"],
        },
    },
}

get_call_details_tool = {
    "type": "function",
    "function": {
        "name": "get_call_details",
        "description": "Краткая карточка звонка и начало расшифровки по call_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "call_id": {"type": "string", "description": "Идентификатор звонка из 1С."},
            },
            "required": ["call_id"],
        },
    },
}

CALL_TOOLS: List[Dict[str, Any]] = [
    get_last_call_tool,
    search_calls_semantic_tool,
    search_calls_by_keywords_tool,
    count_calls_on_date_tool,
    list_calls_by_client_tool,
    list_calls_by_employee_tool,
    list_calls_by_manager_tool,
    list_calls_by_caller_tool,
    list_calls_by_callee_tool,
    list_calls_by_direction_tool,
    get_call_details_tool,
]


def tool_get_last_call(
    *,
    qdrant_client,
    collection_name: str,
    client: Optional[str] = None,
    manager: Optional[str] = None,
    employee: Optional[str] = None,
) -> Dict[str, Any]:
    data = get_last_call(
        client=qdrant_client,
        collection_name=collection_name,
        client_filter=client,
        manager_filter=manager,
        employee_filter=employee,
    )
    return data or {}


def run_call_tool(
    name: str,
    arguments: Dict[str, Any],
    *,
    qdrant_client,
    collection_name: str,
    embed_texts_fn: Callable[[List[str]], List[List[float]]],
) -> Any:
    if name == "get_last_call":
        return tool_get_last_call(
            qdrant_client=qdrant_client,
            collection_name=collection_name,
            client=arguments.get("client"),
            manager=arguments.get("manager"),
            employee=arguments.get("employee"),
        )
    if name == "search_calls_semantic":
        return search_calls_semantic(
            qdrant_client,
            collection_name,
            embed_texts_fn,
            str(arguments.get("query") or ""),
            max_calls=int(arguments.get("max_calls") or 10),
        )
    if name == "search_calls_by_keywords":
        return search_calls_by_keywords(
            qdrant_client,
            collection_name,
            str(arguments.get("keywords") or ""),
            limit=int(arguments.get("limit") or 15),
        )
    if name == "count_calls_on_date":
        return count_calls_on_date(
            qdrant_client,
            collection_name,
            str(arguments.get("date") or ""),
        )
    if name == "list_calls_by_client":
        return list_calls_by_client(
            qdrant_client,
            collection_name,
            str(arguments.get("client_query") or ""),
            limit=int(arguments.get("limit") or 20),
        )
    if name == "list_calls_by_employee":
        return list_calls_by_employee(
            qdrant_client,
            collection_name,
            str(arguments.get("employee_query") or ""),
            limit=int(arguments.get("limit") or 20),
        )
    if name == "list_calls_by_manager":
        return list_calls_by_manager(
            qdrant_client,
            collection_name,
            str(arguments.get("manager_query") or ""),
            limit=int(arguments.get("limit") or 20),
        )
    if name == "list_calls_by_caller":
        return list_calls_by_caller(
            qdrant_client,
            collection_name,
            str(arguments.get("caller_query") or ""),
            limit=int(arguments.get("limit") or 20),
        )
    if name == "list_calls_by_callee":
        return list_calls_by_callee(
            qdrant_client,
            collection_name,
            str(arguments.get("callee_query") or ""),
            limit=int(arguments.get("limit") or 20),
        )
    if name == "list_calls_by_direction":
        return list_calls_by_direction(
            qdrant_client,
            collection_name,
            str(arguments.get("direction_query") or ""),
            limit=int(arguments.get("limit") or 20),
        )
    if name == "get_call_details":
        return get_call_status_payload(
            qdrant_client,
            collection_name,
            str(arguments.get("call_id") or ""),
        )
    return {"error": f"Неизвестный инструмент: {name}"}


def tool_results_to_rag_match_dicts(tool_name: str, result: Any) -> List[Dict[str, Any]]:
    """Плоские dict под RagMatch для ответа /rag/ask."""
    out: List[Dict[str, Any]] = []
    if not isinstance(result, dict):
        return out

    if tool_name == "get_last_call" and result.get("call_id"):
        out.append(
            {
                "call_id": result.get("call_id", ""),
                "erp_doc_ref": result.get("erp_doc_ref", ""),
                "chunk_index": -1,
                "text": result.get("transcript", ""),
                "summary": result.get("summary", ""),
                "call_datetime": result.get("call_datetime", ""),
                "caller": result.get("caller", ""),
                "callee": result.get("callee", ""),
                "direction": result.get("direction", ""),
                "duration_sec": result.get("duration_sec", 0),
                "manager": result.get("manager", ""),
                "client": result.get("client", ""),
                "client_ref": result.get("client_ref", ""),
                "employee_name": result.get("employee_name", ""),
                "employee_internal": result.get("employee_internal", ""),
                "audio_url": result.get("audio_url", ""),
                "source": "1c",
                "call_type": result.get("call_type", ""),
            }
        )
        return out

    if tool_name == "search_calls_semantic":
        for c in result.get("calls") or []:
            out.append(
                {
                    "call_id": c.get("call_id", ""),
                    "erp_doc_ref": c.get("erp_doc_ref", ""),
                    "chunk_index": 0,
                    "text": c.get("snippet", ""),
                    "summary": c.get("summary", ""),
                    "call_datetime": c.get("call_datetime", ""),
                    "caller": c.get("caller", ""),
                    "callee": c.get("callee", ""),
                    "direction": c.get("direction", ""),
                    "duration_sec": c.get("duration_sec", 0),
                    "manager": c.get("manager", ""),
                    "client": c.get("client", ""),
                    "client_ref": "",
                    "employee_name": c.get("employee_name", ""),
                    "employee_internal": "",
                    "audio_url": "",
                    "source": "1c",
                    "call_type": "",
                }
            )
        return out

    if tool_name == "search_calls_by_keywords":
        for m in result.get("matches") or []:
            out.append(
                {
                    "call_id": m.get("call_id", ""),
                    "erp_doc_ref": m.get("erp_doc_ref", ""),
                    "chunk_index": -1,
                    "text": m.get("summary", ""),
                    "summary": m.get("summary", ""),
                    "call_datetime": m.get("call_datetime", ""),
                    "caller": m.get("caller", ""),
                    "callee": m.get("callee", ""),
                    "direction": m.get("direction", ""),
                    "duration_sec": m.get("duration_sec", 0),
                    "manager": m.get("manager", ""),
                    "client": m.get("client", ""),
                    "client_ref": "",
                    "employee_name": m.get("employee_name", ""),
                    "employee_internal": "",
                    "audio_url": "",
                    "source": "1c",
                    "call_type": "",
                }
            )
        return out

    if tool_name in (
        "list_calls_by_client",
        "list_calls_by_employee",
        "list_calls_by_manager",
        "list_calls_by_caller",
        "list_calls_by_callee",
        "list_calls_by_direction",
    ):
        for m in result.get("calls") or []:
            out.append(
                {
                    "call_id": m.get("call_id", ""),
                    "erp_doc_ref": m.get("erp_doc_ref", ""),
                    "chunk_index": -1,
                    "text": m.get("summary", ""),
                    "summary": m.get("summary", ""),
                    "call_datetime": m.get("call_datetime", ""),
                    "caller": m.get("caller", ""),
                    "callee": m.get("callee", ""),
                    "direction": m.get("direction", ""),
                    "duration_sec": m.get("duration_sec", 0),
                    "manager": m.get("manager", ""),
                    "client": m.get("client", ""),
                    "client_ref": "",
                    "employee_name": m.get("employee_name", ""),
                    "employee_internal": "",
                    "audio_url": "",
                    "source": "1c",
                    "call_type": "",
                }
            )
        return out

    if tool_name == "get_call_details" and result.get("found"):
        c = result.get("call") or {}
        out.append(
            {
                "call_id": c.get("call_id", ""),
                "erp_doc_ref": c.get("erp_doc_ref", ""),
                "chunk_index": -1,
                "text": c.get("transcript_preview", ""),
                "summary": c.get("summary", ""),
                "call_datetime": c.get("call_datetime", ""),
                "caller": c.get("caller", ""),
                "callee": c.get("callee", ""),
                "direction": c.get("direction", ""),
                "duration_sec": c.get("duration_sec", 0),
                "manager": c.get("manager", ""),
                "client": c.get("client", ""),
                "client_ref": "",
                "employee_name": c.get("employee_name", ""),
                "employee_internal": "",
                "audio_url": "",
                "source": "1c",
                "call_type": "",
            }
        )
    return out


def parse_tool_arguments(tc: Any) -> Dict[str, Any]:
    raw = tc.function.arguments if hasattr(tc, "function") else None
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}
