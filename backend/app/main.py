import hashlib
import logging
import os
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import requests

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from openai import OpenAI
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams, Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
from faster_whisper import WhisperModel

from app.tools_calls import get_last_call_tool, tool_get_last_call

app = FastAPI(title="1C Call RAG API", version="1.0.0")
logger = logging.getLogger(__name__)

_UI_HTML_PATH = Path(__file__).resolve().parent / "static" / "rag_ui.html"


# =========================
# Config
# =========================

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "calls")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://host.docker.internal:1234/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "lm-studio")
LLM_CHAT_MODEL = os.getenv("LLM_CHAT_MODEL", "local-model")

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "medium")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "ru")

TRANSCRIPT_CHUNK_SIZE = int(os.getenv("TRANSCRIPT_CHUNK_SIZE", "800"))
TRANSCRIPT_CHUNK_OVERLAP = int(os.getenv("TRANSCRIPT_CHUNK_OVERLAP", "120"))
HTTP_TIMEOUT_SEC = int(os.getenv("HTTP_TIMEOUT_SEC", "120"))


# =========================
# Globals
# =========================

jobs_lock = threading.Lock()
jobs_store: Dict[str, Dict[str, Any]] = {}

embedding_model_lock = threading.Lock()
embedding_model: Optional[SentenceTransformer] = None

whisper_model_lock = threading.Lock()
whisper_model: Optional[WhisperModel] = None

qdrant_client: Optional[QdrantClient] = None
openai_client: Optional[OpenAI] = None

_zero_embedding: Optional[List[float]] = None
_zero_embedding_lock = threading.Lock()


# =========================
# Pydantic models
# =========================

class ImportCallRequest(BaseModel):
    call_id: str = Field(..., description="ID звонка")
    erp_doc_ref: Optional[str] = Field(default="", description="Ссылка/представление документа 1С")
    audio_url: str = Field(..., description="URL аудиозаписи")
    call_datetime: Optional[str] = Field(default=None, description="Дата-время звонка")
    caller: Optional[str] = Field(default="", description="Кто звонил")
    callee: Optional[str] = Field(default="", description="Кому звонили")
    direction: Optional[str] = Field(default="", description="Направление звонка: inbound/outbound")
    duration_sec: Optional[int] = Field(default=0, description="Длительность в секундах")

    # из 1С
    client: Optional[str] = Field(default="", description="Клиент (КлиентПредставление)")
    client_ref: Optional[str] = Field(default="", description="КлиентСсылка, строковое представление")
    manager: Optional[str] = Field(default="", description="Основной менеджер партнёра")
    employee_name: Optional[str] = Field(default="", description="ФИО нашего сотрудника (по ТелефоннойКниге)")
    employee_internal: Optional[str] = Field(default="", description="Внутренний номер сотрудника (ПТ20.Сотрудники)")

    call_type: Optional[str] = Field(default="", description="Тип/категория звонка из 1С (если есть)")
    source: Optional[str] = Field(default="1c", description="Источник")


class ImportCallResponse(BaseModel):
    status: str
    call_id: str
    message: str


class CallStatusResponse(BaseModel):
    status: str
    call_id: str
    erp_doc_ref: Optional[str] = ""
    transcript: Optional[str] = ""
    summary: Optional[str] = ""
    chunks_indexed: int = 0
    audio_url: Optional[str] = ""
    error: Optional[str] = None


class RagAskRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=10)
    call_id: Optional[str] = Field(default=None, description="Опциональный фильтр по звонку")


class RagMatch(BaseModel):
    call_id: str
    erp_doc_ref: Optional[str] = ""
    chunk_index: int
    text: str
    summary: Optional[str] = ""
    call_datetime: Optional[str] = None
    caller: Optional[str] = ""
    callee: Optional[str] = ""
    direction: Optional[str] = ""
    duration_sec: Optional[int] = 0
    manager: Optional[str] = ""
    client: Optional[str] = ""
    client_ref: Optional[str] = ""
    employee_name: Optional[str] = ""
    employee_internal: Optional[str] = ""
    audio_url: Optional[str] = ""
    source: Optional[str] = ""
    call_type: Optional[str] = ""


class RagAskResponse(BaseModel):
    answer: str
    matches: List[RagMatch]


class HealthResponse(BaseModel):
    status: str
    qdrant: str
    embedding_model: str
    whisper_model: str
    whisper_device: str
    llm_base_url: str
    llm_chat_model: str


# =========================
# Startup
# =========================

@app.on_event("startup")
def startup_event():
    global qdrant_client, openai_client
    qdrant_client = QdrantClient(url=QDRANT_URL)
    openai_client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    ensure_collection()
    get_zero_embedding()


# =========================
# Helpers
# =========================

def get_embedding_model() -> SentenceTransformer:
    global embedding_model
    with embedding_model_lock:
        if embedding_model is None:
            embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return embedding_model


def get_whisper_model() -> WhisperModel:
    global whisper_model
    with whisper_model_lock:
        if whisper_model is None:
            whisper_model = WhisperModel(
                WHISPER_MODEL_NAME,
                device=WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE_TYPE,
            )
        return whisper_model


def ensure_collection():
    client = qdrant_client
    if client is None:
        raise RuntimeError("Qdrant client is not initialized")

    if not client.collection_exists(QDRANT_COLLECTION):
        vector_size = len(embed_texts(["test"])[0])
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def now_iso() -> str:
    return datetime.utcnow().isoformat()


def normalize_call_id(call_id: str) -> str:
    return " ".join(str(call_id).replace("\xa0", " ").split())


def set_job(call_id: str, payload: Dict[str, Any]):
    with jobs_lock:
        if call_id not in jobs_store:
            jobs_store[call_id] = {}
        jobs_store[call_id].update(payload)


def get_job(call_id: str) -> Dict[str, Any]:
    with jobs_lock:
        return jobs_store.get(call_id, {}).copy()


def download_audio(audio_url: str) -> bytes:
    try:
        response = requests.get(audio_url, timeout=HTTP_TIMEOUT_SEC)
        response.raise_for_status()
        return response.content
    except Exception as e:
        raise RuntimeError(f"Ошибка скачивания аудио: {e}") from e


def transcribe_audio(audio_bytes: bytes, audio_url: str) -> str:
    model = get_whisper_model()

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()

        segments, info = model.transcribe(
            tmp.name,
            beam_size=5,
            language=WHISPER_LANGUAGE if WHISPER_LANGUAGE else None,
            vad_filter=True,
        )

        parts: List[str] = []
        for segment in segments:
            text = segment.text.strip()
            if text:
                parts.append(text)

    transcript = " ".join(parts).strip()
    if not transcript:
        transcript = f"[EMPTY TRANSCRIPT] Не удалось распознать аудио: {audio_url}"

    return transcript

def normalize_transcript(raw_transcript: str, req: ImportCallRequest) -> str:
    """
    Приводит сырой транскрибированный текст к более читаемому виду
    и по возможности размечает реплики как 'Сотрудник:' / 'Клиент:'.
    """
    client = openai_client
    if client is None or not raw_transcript:
        return raw_transcript

    direction = (req.direction or "").lower()
    direction_text = "исходящий" if direction == "outbound" else "входящий"

    meta = (
        f"Тип звонка: {direction_text}.\n"
        f"Клиент (из 1С): {req.client or 'не указан'}.\n"
        f"Наш сотрудник (из 1С): {req.employee_name or req.manager or 'не указан'}.\n"
        "Клиентом всегда считается контрагент (поле «Клиент»), "
        "наш сотрудник — программист/поддержка.\n"
        "Если звонок исходящий, инициатор разговора — наш сотрудник.\n"
    )

    prompt = (
        "Ниже дан сырой автоматический транскрипт телефонного разговора.\n"
        "Твоя задача – привести его в аккуратный вид:\n"
        "- исправить явные ошибки распознавания, склеенные слова и обрывки;\n"
        "- убрать лишние междометия и мусорные «угу», «эээ» и т.п., если они не несут смысла;\n"
        "- разбить речь на короткие фразы (по смыслу);\n"
        "- по возможности разделить реплики на две роли: «Сотрудник:» и «Клиент:».\n"
        "Используй такие правила ролей:\n"
        "- «Сотрудник» – это наш сотрудник из 1С;\n"
        "- «Клиент» – это контрагент;\n"
        "- если точно непонятно, кто говорит, выбери наиболее вероятный вариант, "
        "но не добавляй новых участников.\n"
        "Не изменяй смысл, не добавляй факты, которых нет в тексте.\n"
        "Верни только очищенный диалог, по одной реплике на строку, строго в формате:\n"
        "Сотрудник: ...\n"
        "Клиент: ...\n\n"
        f"{meta}\n"
        f"Сырой транскрипт:\n{raw_transcript}"
    )

    max_chars = 4000
    prompt_tail = prompt[-max_chars:]

    resp = client.chat.completions.create(
        model=LLM_CHAT_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "Ты редактор транскриптов телефонных звонков."},
            {"role": "user", "content": prompt_tail},
        ],
    )
    return resp.choices[0].message.content.strip()

def summarize_text(normalized_transcript: str, req: ImportCallRequest) -> str:
    client = openai_client
    if client is None:
        raise RuntimeError("LLM client is not initialized")

    direction = (req.direction or "").lower()
    direction_text = "исходящий" if direction == "outbound" else "входящий"

    meta = (
        f"Тип звонка: {direction_text}.\n"
        f"Клиент (из 1С): {req.client or 'не указан'}.\n"
        f"Наш сотрудник (из 1С): {req.employee_name or req.manager or 'не указан'}.\n"
        "НЕЛЬЗЯ придумывать новые имена или менять их, используй только эти.\n"
        "Клиентом всегда считается контрагент (поле «Клиент»), "
        "наш сотрудник — программист/поддержка.\n"
        "Если звонок исходящий, инициатор разговора — наш сотрудник; "
        "не пиши «клиент обратился» для исходящих звонков.\n"
    )

    prompt = (
        "Сделай краткое деловое summary телефонного звонка по 1С.\n"
        "Требования к ответу:\n"
        "- опиши только главное: зачем звонили, в чём проблема клиента и к чему пришли;\n"
        "- не пересказывай диалог по шагам и не цитируй реплики;\n"
        "- объединяй повторяющиеся детали в одно обобщение;\n"
        "- отбрось приветствия, прощания и мелкий small talk;\n"
        "- ориентируйся на 3–4 коротких предложения; если звонок сложный, можно до 6, "
        "но без лишних подробностей;\n"
        "- не используй списки, заголовки и форматирование, ответ должен быть одним "
        "небольшим абзацем текста.\n\n"
        f"{meta}\n"
        "Нормализованный диалог (по строкам):\n"
        f"{normalized_transcript}"
    )

    max_chars = 4000
    prompt_tail = prompt[-max_chars:]

    resp = client.chat.completions.create(
        model=LLM_CHAT_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "Ты помощник для анализа телефонных звонков."},
            {"role": "user", "content": prompt_tail},
        ],
    )
    return resp.choices[0].message.content.strip()


def clean_summary(summary: str) -> str:
    client = openai_client
    if client is None or not summary:
        return summary

    prompt = (
        "Ты редактор кратких саммари телефонных звонков.\n"
        "Текст ниже может содержать смешение русского и английского языков.\n"
        "Твоя задача:\n"
        "- переписать саммари на нормальном русском деловом языке;\n"
        "- убрать английские слова и явно машинные конструкции (\"wants to\", \"open report\" и т.п.);\n"
        "- ничего не выдумывать сверх того, что уже есть в саммари.\n\n"
        "Верни только исправленный текст без комментариев.\n\n"
        f"Исходное саммари:\n{summary}"
    )

    resp = client.chat.completions.create(
        model=LLM_CHAT_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": "Ты аккуратный редактор русских текстов."},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def chunk_text(text: str, chunk_size: int = TRANSCRIPT_CHUNK_SIZE, overlap: int = TRANSCRIPT_CHUNK_OVERLAP) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    model = get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vectors]


def get_zero_embedding() -> List[float]:
    """Кэш пустого вектора для статус-точек и фильтрованных запросов (без повторного encode)."""
    global _zero_embedding
    with _zero_embedding_lock:
        if _zero_embedding is None:
            _zero_embedding = embed_texts([""])[0]
        return _zero_embedding


def deterministic_point_id(call_id: str, chunk_index: int, text: str) -> str:
    raw = f"{call_id}::{chunk_index}::{text}"
    return str(uuid.UUID(hashlib.md5(raw.encode("utf-8")).hexdigest()))


def index_call_chunks(
    req: ImportCallRequest,
    transcript: str,
    summary: str,
) -> int:
    client = qdrant_client
    if client is None:
        raise RuntimeError("Qdrant client is not initialized")

    chunks = chunk_text(transcript)
    if not chunks:
        return 0

    vectors = embed_texts(chunks)
    points: List[PointStruct] = []

    normalized_call_id = normalize_call_id(req.call_id)

    for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
        payload = {
            "call_id": normalized_call_id,
            "erp_doc_ref": req.erp_doc_ref or "",
            "chunk_index": idx,
            "text": chunk,
            "summary": summary or "",
            "call_datetime": req.call_datetime,
            "caller": req.caller or "",
            "callee": req.callee or "",
            "direction": req.direction or "",
            "duration_sec": req.duration_sec or 0,
            "manager": req.manager or "",
            "client": req.client or "",
            "client_ref": req.client_ref or "",
            "employee_name": req.employee_name or "",
            "employee_internal": req.employee_internal or "",
            "audio_url": req.audio_url or "",
            "source": req.source or "1c",
            "call_type": req.call_type or "",
        }
        points.append(
            PointStruct(
                id=deterministic_point_id(normalized_call_id, idx, chunk),
                vector=vector,
                payload=payload,
            )
        )

    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    return len(points)

def index_call_status_in_qdrant(
    req: ImportCallRequest,
    status: str,
    transcript: str,
    summary: str,
    chunks_indexed: int,
    error: Optional[str],
):
    client = qdrant_client
    if client is None:
        raise RuntimeError("Qdrant client is not initialized")

    normalized_call_id = normalize_call_id(req.call_id)

    payload = {
        "call_id": normalized_call_id,
        "erp_doc_ref": req.erp_doc_ref or "",
        "chunk_index": -1,
        "text": transcript or "",
        "summary": summary or "",
        "status": status,
        "error": error or None,
        "chunks_indexed": chunks_indexed,
        "call_datetime": req.call_datetime,
        "caller": req.caller or "",
        "callee": req.callee or "",
        "direction": req.direction or "",
        "duration_sec": req.duration_sec or 0,
        "manager": req.manager or "",
        "client": req.client or "",
        "client_ref": req.client_ref or "",
        "employee_name": req.employee_name or "",
        "employee_internal": req.employee_internal or "",
        "audio_url": req.audio_url or "",
        "source": req.source or "1c",
        "call_type": req.call_type or "",
        "updated_at": now_iso(),
    }

    zero_vector = get_zero_embedding()

    point = PointStruct(
        id=deterministic_point_id(normalized_call_id, -1, "status"),
        vector=zero_vector,
        payload=payload,
    )

    client.upsert(collection_name=QDRANT_COLLECTION, points=[point])


def retrieve_matches(question: str, top_k: int, call_id: Optional[str] = None) -> List[Dict[str, Any]]:
    client = qdrant_client
    if client is None:
        raise RuntimeError("Qdrant client is not initialized")

    query_vector = embed_texts([question])[0]

    search_result = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        limit=top_k * 3 if call_id else top_k,
        with_payload=True,
    )

    points = getattr(search_result, "points", None) or []

    matches: List[Dict[str, Any]] = []
    normalized_filter = normalize_call_id(call_id) if call_id else None

    for point in points:
        payload = point.payload or {}
        payload_call_id = normalize_call_id(str(payload.get("call_id", "")))
        payload_chunk_index = int(payload.get("chunk_index", 0))

        if payload_chunk_index < 0:
            continue

        if normalized_filter and payload_call_id != normalized_filter:
            continue

        matches.append(payload)

        if len(matches) >= top_k:
            break

    return matches


def answer_question(question: str, matches: List[Dict[str, Any]]) -> str:
    client = openai_client
    if client is None:
        raise RuntimeError("LLM client is not initialized")

    if not matches:
        return "Подходящих фрагментов по этому вопросу не найдено."

    context_blocks = []
    for i, m in enumerate(matches, start=1):
        block = (
            f"[Фрагмент {i}]\n"
            f"call_id: {m.get('call_id', '')}\n"
            f"erp_doc_ref: {m.get('erp_doc_ref', '')}\n"
            f"text: {m.get('text', '')}\n"
            f"summary: {m.get('summary', '')}\n"
            f"manager: {m.get('manager', '')}\n"
            f"client: {m.get('client', '')}\n"
            f"call_type: {m.get('call_type', '')}\n"
        )
        context_blocks.append(block)

    prompt = (
        "Ты отвечаешь на вопрос по телефонным звонкам клиентов франчайзи 1С.\n"
        "Используй только переданный контекст. Если данных недостаточно, так и скажи.\n"
        "Отвечай по-русски, кратко и по делу.\n\n"
        f"Вопрос:\n{question}\n\n"
        f"Контекст:\n{chr(10).join(context_blocks)}"
    )

    resp = client.chat.completions.create(
        model=LLM_CHAT_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "Ты помощник для поиска по расшифровкам звонков клиентов франчайзи 1С."},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def _persist_call_status(
    req: ImportCallRequest,
    status: str,
    transcript: str,
    summary: str,
    chunks_indexed: int,
    error: Optional[str],
) -> None:
    try:
        index_call_status_in_qdrant(req, status, transcript, summary, chunks_indexed, error)
    except Exception as e:
        logger.warning("Не удалось записать статус звонка в Qdrant: %s", e)


def process_audio_import(req: ImportCallRequest):
    normalized_call_id = normalize_call_id(req.call_id)

    try:
        set_job(normalized_call_id, {
            "status": "processing",
            "call_id": normalized_call_id,
            "erp_doc_ref": req.erp_doc_ref or "",
            "audio_url": req.audio_url,
            "transcript": "",
            "summary": "",
            "chunks_indexed": 0,
            "error": None,
            "updated_at": now_iso(),
        })
        _persist_call_status(req, "processing", "", "", 0, None)

        audio_bytes = download_audio(req.audio_url)
        raw_transcript = transcribe_audio(audio_bytes, req.audio_url)

        # нормализуем транскрипт + разметка по ролям
        normalized_transcript = normalize_transcript(raw_transcript, req)

        # короткое summary уже по нормализованному тексту
        summary = summarize_text(normalized_transcript or raw_transcript, req)

        chunks_count = index_call_chunks(
            req,
            normalized_transcript or raw_transcript,
            summary,
        )

        final_transcript = normalized_transcript or raw_transcript
        set_job(normalized_call_id, {
            "status": "done",
            "call_id": normalized_call_id,
            "erp_doc_ref": req.erp_doc_ref or "",
            "audio_url": req.audio_url,
            "transcript": final_transcript,
            "summary": summary,
            "chunks_indexed": chunks_count,
            "error": None,
            "updated_at": now_iso(),
        })
        _persist_call_status(req, "done", final_transcript, summary, chunks_count, None)

    except Exception as e:
        set_job(normalized_call_id, {
            "status": "error",
            "call_id": normalized_call_id,
            "erp_doc_ref": req.erp_doc_ref or "",
            "audio_url": req.audio_url,
            "transcript": "",
            "summary": "",
            "chunks_indexed": 0,
            "error": str(e),
            "updated_at": now_iso(),
        })
        _persist_call_status(req, "error", "", "", 0, str(e))


# API
# =========================

@app.get("/", include_in_schema=False)
def root_to_ui():
    return RedirectResponse(url="/ui", status_code=302)


@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def rag_ui_page():
    if not _UI_HTML_PATH.is_file():
        raise HTTPException(status_code=500, detail="Файл интерфейса не найден")
    return HTMLResponse(_UI_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        qdrant=QDRANT_URL,
        embedding_model=EMBEDDING_MODEL_NAME,
        whisper_model=WHISPER_MODEL_NAME,
        whisper_device=WHISPER_DEVICE,
        llm_base_url=LLM_BASE_URL,
        llm_chat_model=LLM_CHAT_MODEL,
    )


@app.post("/calls/import", response_model=ImportCallResponse)
def import_call(req: ImportCallRequest, background_tasks: BackgroundTasks):
    normalized_call_id = normalize_call_id(req.call_id)

    set_job(normalized_call_id, {
        "status": "accepted",
        "call_id": normalized_call_id,
        "erp_doc_ref": req.erp_doc_ref or "",
        "audio_url": req.audio_url,
        "transcript": "",
        "summary": "",
        "chunks_indexed": 0,
        "error": None,
        "updated_at": now_iso(),
    })

    background_tasks.add_task(process_audio_import, req)

    return ImportCallResponse(
        status="accepted",
        call_id=normalized_call_id,
        message="Звонок принят в обработку",
    )


@app.get("/calls/{call_id}", response_model=CallStatusResponse)
def get_call_status(call_id: str):
    client = qdrant_client
    if client is None:
        raise HTTPException(status_code=500, detail="Qdrant client is not initialized")

    normalized_call_id = normalize_call_id(call_id)

    job = get_job(normalized_call_id)

    if not job:
        result = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=get_zero_embedding(),
            limit=1,
            with_payload=True,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="call_id",
                        match=MatchValue(value=normalized_call_id),
                    ),
                    FieldCondition(
                        key="chunk_index",
                        match=MatchValue(value=-1),
                    ),
                ]
            ),
        )

        points = getattr(result, "points", None) or []
        if not points:
            raise HTTPException(status_code=404, detail="Звонок не найден")

        payload = points[0].payload or {}

        job = {
            "status": payload.get("status", "unknown"),
            "call_id": payload.get("call_id", normalized_call_id),
            "erp_doc_ref": payload.get("erp_doc_ref", ""),
            "audio_url": payload.get("audio_url", ""),
            "transcript": payload.get("text", ""),
            "summary": payload.get("summary", ""),
            "chunks_indexed": payload.get("chunks_indexed", 0),
            "error": payload.get("error"),
        }

    return CallStatusResponse(
        status=job.get("status", "unknown"),
        call_id=job.get("call_id", normalized_call_id),
        erp_doc_ref=job.get("erp_doc_ref", ""),
        transcript=job.get("transcript", ""),
        summary=job.get("summary", ""),
        chunks_indexed=job.get("chunks_indexed", 0),
        audio_url=job.get("audio_url", ""),
        error=job.get("error"),
    )


@app.post("/rag/ask", response_model=RagAskResponse)
def rag_ask(req: RagAskRequest):
    """
    /rag/ask сначала даёт LLM возможность вызвать tool get_last_call.
    Если tool не вызван, используется старый RAG (retrieve_matches + answer_question).
    """
    if openai_client is None:
        raise HTTPException(status_code=500, detail="LLM client is not initialized")

    llm = openai_client
    tools = [get_last_call_tool]

    # 1. Первый проход: LLM решает, нужен ли tool
    first = llm.chat.completions.create(
        model=LLM_CHAT_MODEL,
        temperature=0,
        tools=tools,
        tool_choice="auto",
        messages=[
            {
                "role": "system",
                "content": (
                    "Ты помощник по телефонным звонкам. "
                    "Если вопрос про последний звонок (слова 'последний звонок', "
                    "'по последнему звонку', 'last call' и т.п.), "
                    "используй инструмент get_last_call. "
                    "Во всех остальных случаях отвечай на основе текста звонков (RAG)."
                ),
            },
            {"role": "user", "content": req.question},
        ],
    )

    message = first.choices[0].message

    # 2. Если LLM вызвала tool get_last_call
    if message.tool_calls:
        call = message.tool_calls[0]
        name = call.function.name
        arguments = json.loads(call.function.arguments or "{}")

        tool_result: Dict[str, Any] = {}
        if name == "get_last_call":
            tool_result = tool_get_last_call(
                qdrant_client=qdrant_client,
                collection_name=QDRANT_COLLECTION,
                client=arguments.get("client"),
                manager=arguments.get("manager"),
            )

        # matches для 1С по результату tool
        matches: List[Dict[str, Any]] = []
        if tool_result:
            matches.append({
                "call_id": tool_result.get("call_id", ""),
                "erp_doc_ref": tool_result.get("erp_doc_ref", ""),
                "chunk_index": -1,
                "text": tool_result.get("transcript", ""),
                "summary": tool_result.get("summary", ""),
                "call_datetime": tool_result.get("call_datetime", ""),
                "caller": "",
                "callee": "",
                "direction": tool_result.get("direction", ""),
                "duration_sec": tool_result.get("duration_sec", 0),
                "manager": tool_result.get("manager", ""),
                "client": tool_result.get("client", ""),
                "client_ref": tool_result.get("client_ref", ""),
                "employee_name": tool_result.get("employee_name", ""),
                "employee_internal": tool_result.get("employee_internal", ""),
                "audio_url": tool_result.get("audio_url", ""),
                "source": "1c",
                "call_type": tool_result.get("call_type", ""),
            })

        # 3. Второй проход: финальный ответ с учётом tool‑данных
        second = llm.chat.completions.create(
            model=LLM_CHAT_MODEL,
            temperature=0.2,
            tools=tools,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Ты помощник по анализу телефонных звонков. "
                        "Используй данные из tool‑ответа, чтобы кратко ответить пользователю "
                        "по последнему звонку. Отвечай по-русски, 2–4 предложения."
                    ),
                },
                {"role": "user", "content": req.question},
                message,
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                },
            ],
        )

        answer_text = second.choices[0].message.content.strip()

        return RagAskResponse(
            answer=answer_text,
            matches=[RagMatch(**m) for m in matches],
        )

    # 4. Если tools не вызывались – обычный RAG
    matches = retrieve_matches(req.question, req.top_k, req.call_id)
    answer = answer_question(req.question, matches)

    return RagAskResponse(
        answer=answer,
        matches=[RagMatch(**m) for m in matches],
    )