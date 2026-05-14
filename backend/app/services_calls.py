# services_calls.py
import re
from typing import Any, Dict, Iterable, List, Optional, Set

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range


def _normalize_call_id(call_id: str) -> str:
    return " ".join(str(call_id).replace("\xa0", " ").split())


def scroll_status_payloads(
    client: QdrantClient,
    collection_name: str,
) -> Iterable[Dict[str, Any]]:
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
            yield payload
        if offset is None:
            break


def status_row_compact(p: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "call_id": p.get("call_id", ""),
        "call_datetime": p.get("call_datetime", ""),
        "caller": p.get("caller", ""),
        "callee": p.get("callee", ""),
        "direction": p.get("direction", ""),
        "duration_sec": p.get("duration_sec", 0),
        "client": p.get("client", ""),
        "employee_name": p.get("employee_name", ""),
        "manager": p.get("manager", ""),
        "summary": (p.get("summary") or "")[:800],
        "status": p.get("status", ""),
        "erp_doc_ref": p.get("erp_doc_ref", ""),
    }


def get_last_call(
    client: QdrantClient,
    collection_name: str,
    client_filter: Optional[str] = None,
    manager_filter: Optional[str] = None,
    employee_filter: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for payload in scroll_status_payloads(client, collection_name):
        if client_filter:
            needle = client_filter.strip().lower()
            c = (payload.get("client") or "").lower()
            if needle not in c and c != needle:
                continue
        if manager_filter:
            needle = manager_filter.strip().lower()
            m = (payload.get("manager") or "").lower()
            if needle not in m and m != needle:
                continue
        if employee_filter:
            needle = employee_filter.strip().lower()
            em = (payload.get("employee_name") or "").lower()
            cr = (payload.get("caller") or "").lower()
            if needle not in em and needle not in cr:
                continue
        candidates.append(payload)

    if not candidates:
        return None

    def dt_key(p: Dict[str, Any]) -> str:
        return str(p.get("call_datetime") or "")

    last_payload = max(candidates, key=dt_key)

    return {
        "call_id": last_payload.get("call_id", ""),
        "erp_doc_ref": last_payload.get("erp_doc_ref", ""),
        "call_datetime": last_payload.get("call_datetime", ""),
        "caller": last_payload.get("caller", ""),
        "callee": last_payload.get("callee", ""),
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


def count_calls_on_date(
    client: QdrantClient,
    collection_name: str,
    date: str,
) -> Dict[str, Any]:
    """date: YYYY-MM-DD — число завершённых/зафиксированных звонков (по статус-точкам)."""
    date_key = (date or "").strip()[:10]
    if len(date_key) < 8:
        return {"date": date_key, "count": 0, "call_ids": [], "error": "Нужна дата в формате YYYY-MM-DD"}

    seen: Set[str] = set()
    for p in scroll_status_payloads(client, collection_name):
        dt = str(p.get("call_datetime") or "")
        if len(dt) >= 10 and dt[:10] == date_key:
            cid = _normalize_call_id(str(p.get("call_id", "")))
            if cid:
                seen.add(cid)

    ids = sorted(seen)
    return {"date": date_key, "count": len(seen), "call_ids": ids[:100]}


def list_calls_by_client(
    client: QdrantClient,
    collection_name: str,
    client_query: str,
    limit: int = 20,
) -> Dict[str, Any]:
    needle = (client_query or "").strip().lower()
    if not needle:
        return {"calls": [], "error": "Пустой запрос клиента"}

    rows: List[Dict[str, Any]] = []
    for p in scroll_status_payloads(client, collection_name):
        c = (p.get("client") or "").lower()
        if needle in c or c == needle:
            rows.append(status_row_compact(p))

    rows.sort(key=lambda r: str(r.get("call_datetime") or ""), reverse=True)
    lim = max(1, min(int(limit or 20), 50))
    return {"calls": rows[:lim], "total_matched": len(rows)}


def list_calls_by_employee(
    client: QdrantClient,
    collection_name: str,
    employee_query: str,
    limit: int = 20,
) -> Dict[str, Any]:
    needle = (employee_query or "").strip().lower()
    if not needle:
        return {"calls": [], "error": "Пустой запрос сотрудника"}

    rows: List[Dict[str, Any]] = []
    for p in scroll_status_payloads(client, collection_name):
        name = (p.get("employee_name") or "").lower()
        caller = (p.get("caller") or "").lower()
        if needle in name or name == needle or needle in caller or caller == needle:
            rows.append(status_row_compact(p))

    rows.sort(key=lambda r: str(r.get("call_datetime") or ""), reverse=True)
    lim = max(1, min(int(limit or 20), 50))
    return {"calls": rows[:lim], "total_matched": len(rows)}


def list_calls_by_manager(
    client: QdrantClient,
    collection_name: str,
    manager_query: str,
    limit: int = 20,
) -> Dict[str, Any]:
    needle = (manager_query or "").strip().lower()
    if not needle:
        return {"calls": [], "error": "Пустой запрос менеджера"}

    rows: List[Dict[str, Any]] = []
    for p in scroll_status_payloads(client, collection_name):
        m = (p.get("manager") or "").lower()
        if needle in m or m == needle:
            rows.append(status_row_compact(p))

    rows.sort(key=lambda r: str(r.get("call_datetime") or ""), reverse=True)
    lim = max(1, min(int(limit or 20), 50))
    return {"calls": rows[:lim], "total_matched": len(rows)}


def list_calls_by_caller(
    client: QdrantClient,
    collection_name: str,
    caller_query: str,
    limit: int = 20,
) -> Dict[str, Any]:
    needle = (caller_query or "").strip().lower()
    if not needle:
        return {"calls": [], "error": "Пустой запрос «кто звонил»"}

    rows: List[Dict[str, Any]] = []
    for p in scroll_status_payloads(client, collection_name):
        c = (p.get("caller") or "").lower()
        if needle in c or c == needle:
            rows.append(status_row_compact(p))

    rows.sort(key=lambda r: str(r.get("call_datetime") or ""), reverse=True)
    lim = max(1, min(int(limit or 20), 50))
    return {"calls": rows[:lim], "total_matched": len(rows)}


def list_calls_by_callee(
    client: QdrantClient,
    collection_name: str,
    callee_query: str,
    limit: int = 20,
) -> Dict[str, Any]:
    needle = (callee_query or "").strip().lower()
    if not needle:
        return {"calls": [], "error": "Пустой запрос «кому звонили»"}

    rows: List[Dict[str, Any]] = []
    for p in scroll_status_payloads(client, collection_name):
        c = (p.get("callee") or "").lower()
        if needle in c or c == needle:
            rows.append(status_row_compact(p))

    rows.sort(key=lambda r: str(r.get("call_datetime") or ""), reverse=True)
    lim = max(1, min(int(limit or 20), 50))
    return {"calls": rows[:lim], "total_matched": len(rows)}


def list_calls_by_direction(
    client: QdrantClient,
    collection_name: str,
    direction_query: str,
    limit: int = 20,
) -> Dict[str, Any]:
    needle = (direction_query or "").strip().lower()
    if not needle:
        return {"calls": [], "error": "Пустой запрос направления"}

    rows: List[Dict[str, Any]] = []
    for p in scroll_status_payloads(client, collection_name):
        d = (p.get("direction") or "").strip().lower()
        if not d:
            continue
        if needle in d:
            rows.append(status_row_compact(p))

    rows.sort(key=lambda r: str(r.get("call_datetime") or ""), reverse=True)
    lim = max(1, min(int(limit or 20), 50))
    return {"calls": rows[:lim], "total_matched": len(rows)}


def _status_keyword_haystack(p: Dict[str, Any]) -> str:
    """Текст для подстрочного поиска: метаданные + расшифровка + summary (вариант 1)."""
    parts = [
        str(p.get("caller") or ""),
        str(p.get("callee") or ""),
        str(p.get("direction") or ""),
        str(p.get("duration_sec") if p.get("duration_sec") is not None else ""),
        str(p.get("client") or ""),
        str(p.get("employee_name") or ""),
        str(p.get("manager") or ""),
        str(p.get("call_datetime") or ""),
        str(p.get("text") or ""),
        str(p.get("summary") or ""),
    ]
    return "\n".join(parts).lower()


def search_calls_by_keywords(
    client: QdrantClient,
    collection_name: str,
    keywords: str,
    limit: int = 15,
) -> Dict[str, Any]:
    """Подстрочный поиск: все слова встречаются в метаданных (caller/callee/направление/длительность и др.) или в расшифровке/summary."""
    raw = (keywords or "").strip()
    if not raw:
        return {"matches": [], "error": "Пустая строка ключевых слов"}

    parts = [p.lower() for p in re.split(r"[,;\s]+", raw) if p.strip()]
    if not parts:
        return {"matches": [], "error": "Нет ключевых слов"}

    rows: List[Dict[str, Any]] = []
    for p in scroll_status_payloads(client, collection_name):
        hay = _status_keyword_haystack(p)
        if all(k in hay for k in parts):
            rows.append(status_row_compact(p))

    rows.sort(key=lambda r: str(r.get("call_datetime") or ""), reverse=True)
    lim = max(1, min(int(limit or 15), 40))
    return {"matches": rows[:lim], "total_matched": len(rows), "keywords": parts}


def search_calls_semantic(
    client: QdrantClient,
    collection_name: str,
    embed_texts_fn,
    query: str,
    max_calls: int = 10,
    points_limit: int = 80,
) -> Dict[str, Any]:
    """Семантический поиск по чанкам транскриптов; агрегация по call_id (лучший скор)."""
    q = (query or "").strip()
    if not q:
        return {"calls": [], "error": "Пустой поисковый запрос"}

    query_vector = embed_texts_fn([q])[0]
    chunk_filter = Filter(
        must=[
            FieldCondition(key="chunk_index", range=Range(gte=0)),
        ]
    )
    search_result = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=points_limit,
        with_payload=True,
        query_filter=chunk_filter,
    )
    points = getattr(search_result, "points", None) or []

    best: Dict[str, Dict[str, Any]] = {}
    for pt in points:
        pl = pt.payload or {}
        cid = _normalize_call_id(str(pl.get("call_id", "")))
        if not cid:
            continue
        score = float(getattr(pt, "score", 0.0) or 0.0)
        prev = best.get(cid)
        if prev is None or score > prev["score"]:
            snippet = (pl.get("text") or "")[:500]
            best[cid] = {
                "call_id": cid,
                "score": score,
                "snippet": snippet,
                "summary": pl.get("summary", ""),
                "caller": pl.get("caller", ""),
                "callee": pl.get("callee", ""),
                "direction": pl.get("direction", ""),
                "duration_sec": pl.get("duration_sec", 0),
                "client": pl.get("client", ""),
                "call_datetime": pl.get("call_datetime", ""),
                "employee_name": pl.get("employee_name", ""),
                "manager": pl.get("manager", ""),
                "erp_doc_ref": pl.get("erp_doc_ref", ""),
            }

    ordered = sorted(best.values(), key=lambda x: x["score"], reverse=True)
    lim = max(1, min(int(max_calls or 10), 25))
    return {"calls": ordered[:lim], "total_unique_calls": len(best)}


def get_call_status_payload(
    client: QdrantClient,
    collection_name: str,
    call_id: str,
) -> Dict[str, Any]:
    cid = _normalize_call_id(call_id)
    if not cid:
        return {"found": False, "error": "Пустой call_id"}

    for p in scroll_status_payloads(client, collection_name):
        if _normalize_call_id(str(p.get("call_id", ""))) == cid:
            return {"found": True, "call": status_row_compact(p) | {"transcript_preview": (p.get("text") or "")[:1200]}}
    return {"found": False, "call_id": cid}
