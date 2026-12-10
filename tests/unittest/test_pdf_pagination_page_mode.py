"""Regression coverage for duplicate PDF catalog viewing preferences."""

import hashlib
import json
from io import BytesIO

import pytest
from docvortex.document.image_pagination import ImagePaginationOptions
from docvortex.document.pdf import PDFDocument

from mineru.parser.pagination import prepare_pdf_for_mineru


def _pdf(catalog_entries: bytes, *, long_page: bool) -> bytes:
    """Build a one-page vector PDF with an exact catalog and valid xref offsets."""
    height = 960 if long_page else 240
    stream = b"\n".join(f"BT /F1 10 Tf 10 {y} Td (Test row {y}) Tj ET".encode() for y in range(18, height - 12, 22))
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R " + catalog_entries + b" >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 180 {height}] ".encode()
        + b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
    )
    with BytesIO() as output:
        output.write(b"%PDF-1.4\n")
        offsets = []
        for number, pdf_object in enumerate(objects, 1):
            offsets.append(output.tell())
            output.write(f"{number} 0 obj\n".encode() + pdf_object + b"\nendobj\n")
        xref_offset = output.tell()
        output.write(b"xref\n0 6\n0000000000 65535 f \n")
        for offset in offsets:
            output.write(f"{offset:010d} 00000 n \n".encode())
        output.write(f"trailer\n<< /Root 1 0 R /Size 6 >>\nstartxref\n{xref_offset}\n%%EOF\n".encode())
        return output.getvalue()


@pytest.mark.parametrize("long_page", [False, True])
def test_pdf_with_duplicate_catalog_page_mode(long_page: bool) -> None:
    source = _pdf(b"/PageMode /UseNone /PageMode /UseOutlines", long_page=long_page)

    prepared = prepare_pdf_for_mineru(source, options=ImagePaginationOptions())

    assert prepared.source_page_count == 1
    assert prepared.paginated is long_page
    if not long_page:
        assert prepared.pdf_bytes == source
        assert prepared.output_page_count == 1
        return
    assert prepared.plan_json is not None
    plan = json.loads(prepared.plan_json)
    assert plan["source_pdf_sha256"] == hashlib.sha256(source).hexdigest()
    assert prepared.output_page_count > 1
    assert {page["source_page_index"] for page in plan["page_mappings"]} == {0}
    with PDFDocument(prepared.pdf_bytes) as document:
        assert document.page_count == prepared.output_page_count


@pytest.mark.parametrize(
    "catalog_entries",
    [
        b"/ViewerPreferences << /HideToolbar true >> /ViewerPreferences << /HideToolbar false >>",
        b"/PageMode /UseNone /PageMode /UseOutlines /Perms <<>>",
    ],
)
def test_pdf_pagination_rejects_unsupported_catalog_errors(catalog_entries: bytes) -> None:
    source = _pdf(catalog_entries, long_page=True)

    with pytest.raises(ValueError, match="Malformed long-page PDF input"):
        prepare_pdf_for_mineru(source, options=ImagePaginationOptions())
