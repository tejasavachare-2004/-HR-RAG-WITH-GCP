"""09 · ingestion - explicit, active-document ingestion and lifecycle."""

import glob
import hashlib
import json
import logging
import os
import shutil
import uuid
import io
from pathlib import Path

from hr_assistant import config
from hr_assistant.document_loader import load_documents_from_local
from hr_assistant.processor import SUPPORTED_EXTENSIONS, parse_document, save_processed_document
from hr_assistant.splitter import split_into_chunks
from hr_assistant.vector_store import (
    collection_exists,
    delete_document_vectors,
    upsert_document_chunks,
)

logger = logging.getLogger(__name__)
_DOCUMENT_ID_NAMESPACE = uuid.UUID("8d0ca7a5-9d0d-45ef-a8bf-9e2b2d8e0a42")


def _metadata_path() -> str:
    os.makedirs(config.METADATA_DIR, exist_ok=True)
    return os.path.join(config.METADATA_DIR, "documents.json")


def _file_hash(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _document_id(name: str) -> str:
    return str(uuid.uuid5(_DOCUMENT_ID_NAMESPACE, name.strip().lower()))


def list_documents() -> list[dict]:
    path = _metadata_path()
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)

    changed = False
    for record in records:
        if "document_id" not in record:
            record["document_id"] = _document_id(record["name"])
            changed = True
        source_path = os.path.join(config.DOCUMENTS_DIR, record["name"])
        if not os.path.exists(source_path):
            if record.get("status") != "failed":
                record["status"] = "unindexed"
                record["active"] = False
                changed = True
        elif "status" not in record:
            record["status"] = "indexed"
            record["active"] = True
            changed = True
        record.setdefault("source_path", source_path)

    if changed:
        _save_document_index(records)
    return records


def _save_document_index(records: list[dict]) -> None:
    os.makedirs(config.METADATA_DIR, exist_ok=True)
    with open(_metadata_path(), "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)


def active_documents() -> list[dict]:
    return [
        record
        for record in list_documents()
        if record.get("active", False) and record.get("status") == "indexed"
    ]


def _mark_failed(name: str, error: str) -> None:
    records = list_documents()
    record = next((item for item in records if item["name"] == name), None)
    if record is None:
        record = {
            "name": name,
            "document_id": _document_id(name),
            "sha256": None,
            "size": 0,
            "pages": 0,
            "category": "Unknown",
        }
        records.append(record)
    record["status"] = "failed"
    record["active"] = False
    record["error"] = str(error)
    _save_document_index(records)


def ingest_uploaded_file(uploaded_file) -> dict:
    name = Path(uploaded_file.name).name
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension or '<none>'}")

    upload_size = getattr(uploaded_file, "size", None)
    if upload_size is None:
        upload_size = len(uploaded_file.getbuffer())
    if upload_size > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the {config.MAX_UPLOAD_MB} MB upload limit.")

    os.makedirs(config.DOCUMENTS_DIR, exist_ok=True)
    temp_path = os.path.join(
        config.DOCUMENTS_DIR,
        f".upload-{uuid.uuid4().hex}{extension}",
    )
    try:
        with open(temp_path, "wb") as handle:
            handle.write(uploaded_file.getbuffer())
        source_hash = _file_hash(temp_path)

        records = list_documents()
        existing = next((record for record in records if record["name"] == name), None)
        if (
            existing
            and existing.get("sha256") == source_hash
            and existing.get("status") == "indexed"
            and existing.get("active", False)
        ):
            os.remove(temp_path)
            return {"duplicate": True, "name": name, "sha256": source_hash}

        document_id = _document_id(name)
        parsed = parse_document(temp_path)
        if not parsed:
            raise ValueError("The document is empty or contains no extractable text.")

        for document in parsed:
            document.metadata.update(
                {
                    "source": name,
                    "source_path": os.path.join(config.DOCUMENTS_DIR, name),
                    "document_id": document_id,
                    "source_hash": source_hash,
                    "document_version": source_hash,
                }
            )

        chunks = split_into_chunks(parsed)
        if not chunks:
            raise ValueError("No searchable text chunks could be created.")
        for chunk in chunks:
            chunk.metadata.update(
                {
                    "source": name,
                    "source_path": os.path.join(config.DOCUMENTS_DIR, name),
                    "document_id": document_id,
                    "source_hash": source_hash,
                    "document_version": source_hash,
                }
            )

        delete_document_vectors(config.QDRANT_COLLECTION_NAME, document_id)
        try:
            chunk_count = upsert_document_chunks(chunks, config.QDRANT_COLLECTION_NAME)
        except Exception:
            raise

        destination = os.path.join(config.DOCUMENTS_DIR, name)
        os.replace(temp_path, destination)

        for filename in os.listdir(config.PROCESSED_DIR) if os.path.isdir(config.PROCESSED_DIR) else []:
            if filename.startswith(os.path.splitext(name)[0] + "_p"):
                os.remove(os.path.join(config.PROCESSED_DIR, filename))
        for document in parsed:
            save_processed_document(document, config.PROCESSED_DIR)

        record = {
            "name": name,
            "document_id": document_id,
            "sha256": source_hash,
            "size": os.path.getsize(destination),
            "pages": len(parsed),
            "chunk_count": chunk_count,
            "category": parsed[0].metadata.get("policy_category", "Unknown"),
            "source_path": destination,
            "status": "indexed",
            "active": True,
            "error": None,
        }
        records = [item for item in records if item["name"] != name]
        records.append(record)
        _save_document_index(records)
        logger.info(
            "Uploaded and indexed document=%s document_id=%s sha256=%s chunks=%d",
            name,
            document_id,
            source_hash,
            chunk_count,
        )
        return {"duplicate": False, "name": name, "sha256": source_hash, "chunk_count": chunk_count}
    except Exception as exc:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning("Temporary upload file could not be removed immediately: %s", temp_path)
        _mark_failed(name, exc)
        logger.exception("Failed to ingest document=%s", name)
        raise


def delete_document(name: str) -> bool:
    records = list_documents()
    record = next((item for item in records if item["name"] == name), None)
    if record is None:
        return False

    document_id = record["document_id"]
    delete_document_vectors(config.QDRANT_COLLECTION_NAME, document_id)

    source_path = os.path.join(config.DOCUMENTS_DIR, name)
    if os.path.exists(source_path):
        os.remove(source_path)

    stem = os.path.splitext(name)[0]
    if os.path.isdir(config.PROCESSED_DIR):
        for filename in os.listdir(config.PROCESSED_DIR):
            if filename.startswith(stem + "_p"):
                os.remove(os.path.join(config.PROCESSED_DIR, filename))

    _save_document_index([item for item in records if item["name"] != name])
    logger.info("Deleted document=%s document_id=%s", name, document_id)
    return True


def sync_index_from_active_documents(force: bool = False) -> dict:
    """Safely rebuild the collection only from active stored documents."""
    records = active_documents()
    if not records:
        raise RuntimeError("There are no active indexed documents to synchronize.")

    documents = []
    for record in records:
        source_path = record["source_path"]
        if not os.path.exists(source_path):
            continue
        parsed = parse_document(source_path)
        for document in parsed:
            document.metadata.update(
                {
                    "source": record["name"],
                    "source_path": source_path,
                    "document_id": record["document_id"],
                    "source_hash": record["sha256"],
                    "document_version": record["sha256"],
                }
            )
        documents.extend(parsed)

    chunks = split_into_chunks(documents)
    if not chunks:
        raise RuntimeError("Synchronization found no searchable text chunks.")

    from hr_assistant.vector_store import build_vector_store
    build_vector_store(
        chunks,
        hybrid=False,
        collection_name=config.QDRANT_COLLECTION_NAME,
        force=True,
    )
    return {"documents": len(records), "chunks": len(chunks)}


def reconcile_index_from_active_documents() -> dict:
    records = active_documents()
    if not records:
        raise RuntimeError("There are no active indexed documents to reconcile.")

    from hr_assistant.vector_store import reconcile_active_document_ids, upsert_document_chunks

    reconciliation = reconcile_active_document_ids(
        config.QDRANT_COLLECTION_NAME,
        [record["document_id"] for record in records],
    )
    present_ids = set(reconciliation["active_ids_present"])
    added_chunks = 0

    for record in records:
        if record["document_id"] in present_ids:
            continue
        source_path = record["source_path"]
        if not os.path.exists(source_path):
            continue
        parsed = parse_document(source_path)
        for document in parsed:
            document.metadata.update(
                {
                    "source": record["name"],
                    "source_path": source_path,
                    "document_id": record["document_id"],
                    "source_hash": record["sha256"],
                    "document_version": record["sha256"],
                }
            )
        chunks = split_into_chunks(parsed)
        added_chunks += upsert_document_chunks(
            chunks,
            config.QDRANT_COLLECTION_NAME,
        )

    reconciliation["added_chunks"] = added_chunks
    return reconciliation


def reingest_document(name: str) -> dict:
    record = next(
        (item for item in list_documents() if item["name"] == name),
        None,
    )
    if record is None:
        raise ValueError(f"Document '{name}' is not registered.")
    source_path = os.path.join(config.DOCUMENTS_DIR, name)
    if not os.path.exists(source_path):
        raise ValueError(f"Source file '{name}' is missing.")

    class _Upload:
        name = name
        size = os.path.getsize(source_path)

        @staticmethod
        def getbuffer():
            with open(source_path, "rb") as handle:
                return memoryview(handle.read())

    return ingest_uploaded_file(_Upload())


def ingest_hr_policies(force: bool = False) -> dict:
    if collection_exists(config.QDRANT_COLLECTION_NAME) and not force:
        logger.info("Collection '%s' already populated; reconciling.", config.QDRANT_COLLECTION_NAME)
        return reconcile_index_from_active_documents()
    return sync_index_from_active_documents(force=force)


def run_ingestion(force: bool = False, hr: bool = True, noisy: bool = False, upload: bool = True) -> dict:
    if hr:
        return ingest_hr_policies(force=force)
    return {"skipped": True}
