# services_calls.py
from typing import Any, Dict, List, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

def get_last_call(
    client: QdrantClient,
    collection_name: str,
    embed_texts_fn,
    client_filter: Optional[str] = None,
    manager_filter: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if client is None:
        raise RuntimeError("Qdrant client is not initialized")

    result = client.query_points(
        collection_name=collection_name,
        query=embed_texts_fn([""]),
        limit=1000,
        with_payload=True,
        query_filter=Filter(
            must=[
                FieldCondition(
                    key="chunk_index",
                    match=MatchValue(value=-1),
                ),
            ]
        ),
    )

    points = getattr(result, "points", None) or []
    if not points:
        return None

    candidates: List[Dict[str, Any]] = []
    for point in points:
        payload = point.payload or {}

        if client_filter and (payload.get("client") or "").lower() != client_filter.lower():
            continue
        if manager_filter and (payload.get("manager") or "").lower() != manager_filter.lower():
            continue

        candidates.append(payload)

    if not candidates:
        return None

    def dt_key(p: Dict[str, Any]) -> str:
        return str(p.get("call_datetime") or "")

    last_payload = max(candidates, key=dt_key)

    return {
        "call_id": last_payload.get("call_id", ""),
        "call_datetime": last_payload.get("call_datetime", ""),
        "direction": last_payload.get("direction", ""),
        "employee_name": last_payload.get("employee_name", ""),
        "client": last_payload.get("client", ""),
        "manager": last_payload.get("manager", ""),
        "duration_sec": last_payload.get("duration_sec", 0),
        "summary": last_payload.get("summary", ""),
        "transcript": last_payload.get("text", ""),
        "audio_url": last_payload.get("audio_url", ""),
    }