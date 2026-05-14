# tools_calls.py
from typing import Any, Dict, Optional

from app.services_calls import get_last_call

get_last_call_tool = {
    "type": "function",
    "function": {
        "name": "get_last_call",
        "description": (
            "Вернуть данные о последнем по дате телефонном звонке, "
            "при необходимости фильтруя по клиенту и/или менеджеру."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "client": {
                    "type": ["string", "null"],
                    "description": "Название клиента или null.",
                },
                "manager": {
                    "type": ["string", "null"],
                    "description": "Имя/ФИО менеджера или null.",
                },
            },
            "required": [],
        },
    },
}

def tool_get_last_call(
    *,
    qdrant_client,
    collection_name: str,
    embed_texts_fn,
    client: Optional[str] = None,
    manager: Optional[str] = None,
) -> Dict[str, Any]:
    data = get_last_call(
        client=qdrant_client,
        collection_name=collection_name,
        embed_texts_fn=embed_texts_fn,
        client_filter=client,
        manager_filter=manager,
    )
    return data or {}