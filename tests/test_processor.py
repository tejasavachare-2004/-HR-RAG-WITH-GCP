import os
import fitz
from docx import Document as DocxDocument

from hr_assistant.processor import parse_document


def test_txt_extraction(tmp_path):
    path = tmp_path / "leave_policy.txt"
    path.write_text("Policy Category: Leave\nAnnual leave is 20 days.", encoding="utf-8")
    documents = parse_document(str(path))
    assert len(documents) == 1
    assert documents[0].metadata["page"] == 1
    assert documents[0].metadata["policy_category"] == "Leave"


def test_empty_document_rejected(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   ", encoding="utf-8")
    try:
        parse_document(str(path))
        assert False, "empty document should raise"
    except ValueError:
        pass


def test_invalid_extension_rejected(tmp_path):
    path = tmp_path / "policy.pptx"
    path.write_bytes(b"not used")
    try:
        parse_document(str(path))
        assert False, "unsupported document should raise"
    except ValueError:
        pass


def test_pdf_page_extraction(tmp_path):
    path = tmp_path / "leave.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Policy Category: Leave\nAnnual leave is 20 days.")
    pdf.save(str(path))
    pdf.close()

    documents = parse_document(str(path))
    assert len(documents) == 1
    assert documents[0].metadata["page"] == 1
    assert "20 days" in documents[0].page_content


def test_docx_extraction(tmp_path):
    path = tmp_path / "leave.docx"
    doc = DocxDocument()
    doc.add_paragraph("Policy Category: Leave")
    doc.add_paragraph("Annual leave is 20 days per year.")
    doc.save(str(path))

    documents = parse_document(str(path))
    assert len(documents) == 1
    assert documents[0].metadata["source"] == "leave.docx"
    assert "20 days" in documents[0].page_content


def test_markdown_extraction(tmp_path):
    path = tmp_path / "leave.md"
    path.write_text("# Leave\n\nPolicy Category: Leave\nAnnual leave is 20 days.", encoding="utf-8")
    documents = parse_document(str(path))
    assert len(documents) == 1
    assert "20 days" in documents[0].page_content
