# services_calls.py
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue


def get_last_call(
    client: QdrantClient,
    collection_name: str,
    client_filter: Optional[str] = None,
    manager_filter: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if client is None:
        raise RuntimeError("Qdrant client is not initialized")

    status_filter = Filter(
        must=[
            FieldCondition(
                key="chunk_index",
                match=MatchValue(value=-1),
            ),
        ]
    )

    candidates: List[Dict[str, Any]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=status_filter,
            limit=512,
            offset=offset,
            with_payload=True,
        )
        for point in points:
            payload = point.payload or {}
            st = payload.get("status") or ""
            if st in ("processing", "accepted"):
                continue
            if client_filter and (payload.get("client") or "").lower() != client_filter.lower():
                continue
            if manager_filter and (payload.get("manager") or "").lower() != manager_filter.lower():
                continue
            candidates.append(payload)
        if offset is None:
            break

    if not candidates:
        return None

    def dt_key(p: Dict[str, Any]) -> str:
        return str(p.get("call_datetime") or "")

    last_payload = max(candidates, key=dt_key)

    return {
        "call_id": last_payload.get("call_id", ""),
        "erp_doc_ref": last_payload.get("erp_doc_ref", ""),
        "call_datetime": last_payload.get("call_datetime", ""),
        "direction": last_payload.get("direction", ""),
        "employee_name": last_payload.get("employee_name", ""),
        "employee_internal": last_payload.get("employee_internal", ""),
        "client": last_payload.get("client", ""),
        "client_ref": last_payload.get("client_ref", ""),
        "manager": last_payload.get("manager", ""),
        "duration_sec": last_payload.get("duration_sec", 0),
        "summary": last_payload.get("summary", ""),
        "transcript": last_payload.get("text", ""),
        "audio_url": last_payload.get("audio_url", ""),
        "call_type": last_payload.get("call_type", ""),
    }
