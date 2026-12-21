"""05 · processor - PDF, DOCX, TXT, and Markdown extraction."""

import json
import os
from pathlib import Path

import fitz
from docx import Document as DocxDocument
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def extract_policy_category(text: str) -> str:
    for line in text.splitlines()[:5]:
        stripped = line.strip().lower()
        if stripped.startswith("policy category:"):
            return line.split(":", 1)[1].strip()
        if stripped.startswith("category:"):
            return line.split(":", 1)[1].strip()
    return "Unknown"


def _clean_text(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def parse_document(path: str) -> list[Document]:
    file_path = Path(path)
    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension or '<none>'}")

    documents = []
    if extension == ".pdf":
        with fitz.open(str(file_path)) as pdf:
            for page_number in range(pdf.page_count):
                text = _clean_text(pdf.load_page(page_number).get_text("text"))
                if text:
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": file_path.name,
                                "source_path": str(file_path),
                                "page": page_number + 1,
                                "policy_category": extract_policy_category(text),
                            },
                        )
                    )
    elif extension == ".docx":
        doc = DocxDocument(str(file_path))
        text = _clean_text("\n".join(paragraph.text for paragraph in doc.paragraphs))
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path.name,
                        "source_path": str(file_path),
                        "page": None,
                        "policy_category": extract_policy_category(text),
                    },
                )
            )
    else:
        text = _clean_text(file_path.read_text(encoding="utf-8"))
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path.name,
                        "source_path": str(file_path),
                        "page": 1,
                        "policy_category": extract_policy_category(text),
                    },
                )
            )

    if not documents:
        raise ValueError("The document is empty or contains no extractable text.")
    return documents


def save_processed_document(document: Document, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    source = document.metadata["source"]
    stem = os.path.splitext(source)[0]
    page = document.metadata.get("page") or 1
    output_path = os.path.join(output_dir, f"{stem}_p{page}.json")
    record = {
        "source": source,
        "source_path": document.metadata.get("source_path"),
        "page": document.metadata.get("page"),
        "policy_category": document.metadata.get("policy_category", "Unknown"),
        "text": document.page_content,
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
    return output_path
