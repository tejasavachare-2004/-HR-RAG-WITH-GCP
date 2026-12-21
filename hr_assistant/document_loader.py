"""04 · document_loader - local document discovery and metadata."""

import glob
import os

from langchain_core.documents import Document

from hr_assistant import config
from hr_assistant.processor import parse_document


def extract_policy_category(text: str) -> str:
    for line in text.splitlines()[:5]:
        stripped = line.strip().lower()
        if stripped.startswith("policy category:"):
            return line.split(":", 1)[1].strip()
        if stripped.startswith("category:"):
            return line.split(":", 1)[1].strip()
    return "Unknown"


def load_documents_from_local(directory: str = None) -> list[Document]:
    directory = directory or config.DOCUMENTS_DIR
    os.makedirs(directory, exist_ok=True)
    active_names = set()
    metadata_path = os.path.join(config.METADATA_DIR, "documents.json")
    if os.path.exists(metadata_path):
        import json
        with open(metadata_path, "r", encoding="utf-8") as handle:
            records = json.load(handle)
        active_names = {
            record["name"]
            for record in records
            if record.get("active", False) and record.get("status") == "indexed"
        }
    documents = []
    for path in sorted(glob.glob(os.path.join(directory, "*"))):
        if os.path.isfile(path):
            if active_names and os.path.basename(path) not in active_names:
                continue
            if not active_names:
                continue
            try:
                documents.extend(parse_document(path))
            except (OSError, ValueError):
                continue
    return documents
