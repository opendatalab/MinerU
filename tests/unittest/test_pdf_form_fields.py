"""验证已填写 AcroForm 字段值补回 PDF model-list。

样本按真实报销单版式用 reportlab 生成：标签在页面内容流中，填写值只在
widget 注释里，与 Acrobat 导出的填写表单一致。
"""

from io import BytesIO

from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject, NumberObject
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from mineru.backend.analysis.pdf.form_fields import append_pdf_form_field_blocks


def _expense_form_pdf() -> bytes:
    buffer = BytesIO()
    page = canvas.Canvas(buffer, pagesize=A4)
    page.setFont("Helvetica-Bold", 16)
    page.drawString(50, 790, "Expense Claim Form")
    page.setFont("Helvetica", 11)
    fields = [
        ("Employee name", "Li Wei"),
        ("Department", "Operations"),
        ("Total amount (CNY)", "1,286.50"),
    ]
    y = 730
    for label, value in fields:
        page.drawString(50, y, f"{label}:")
        page.acroForm.textfield(name=label, x=220, y=y - 4, width=240, height=18, value=value, fontSize=11)
        y -= 42
    page.drawString(50, y, "Manager approval:")
    page.acroForm.checkbox(name="approved", x=220, y=y - 4, size=14, checked=True)
    page.drawString(242, y, "Approved")
    y -= 42
    page.drawString(50, y, "Payment method:")
    page.acroForm.choice(
        name="method",
        x=220,
        y=y - 4,
        width=160,
        height=18,
        value="Bank transfer",
        options=["Cash", "Bank transfer"],
        fontSize=11,
    )
    y -= 42
    page.drawString(50, y, "Password:")
    page.acroForm.textfield(
        name="password",
        x=220,
        y=y - 4,
        width=240,
        height=18,
        value="do-not-export",
        fontSize=11,
        fieldFlags="password",
    )
    page.showPage()
    page.save()
    return buffer.getvalue()


def _label_blocks() -> list[list[dict]]:
    labels = [
        "Expense Claim Form",
        "Employee name:",
        "Department:",
        "Total amount (CNY):",
        "Manager approval:",
        "Payment method:",
        "Password:",
    ]
    blocks = []
    top = 0.04
    for label in labels:
        blocks.append({"type": "text", "bbox": [0.08, top, 0.35, top + 0.02], "content": label})
        top += 0.05
    return [blocks]


def test_filled_form_values_follow_their_labels() -> None:
    model_list = _label_blocks()
    inserted = append_pdf_form_field_blocks(_expense_form_pdf(), model_list)

    contents = [block["content"] for block in model_list[0]]
    assert inserted == 5
    assert contents == [
        "Expense Claim Form",
        "Employee name:",
        "Li Wei",
        "Department:",
        "Operations",
        "Total amount (CNY):",
        "1,286.50",
        "Manager approval:",
        "☑",
        "Payment method:",
        "Bank transfer",
        "Password:",
    ]
    assert "do-not-export" not in contents


def test_flattened_value_is_not_duplicated() -> None:
    model_list = _label_blocks()
    # 扁平化表单的值已作为普通文本出现在 widget 矩形内。
    model_list[0].insert(2, {"type": "text", "bbox": [0.37, 0.12, 0.77, 0.15], "content": "Li Wei"})
    append_pdf_form_field_blocks(_expense_form_pdf(), model_list)

    contents = [block["content"] for block in model_list[0]]
    assert contents.count("Li Wei") == 1


def test_hidden_widget_is_skipped() -> None:
    reader = PdfReader(BytesIO(_expense_form_pdf()))
    page = reader.pages[0]
    for annot_ref in page["/Annots"]:
        widget = annot_ref.get_object()
        if widget.get("/T") == "Employee name":
            widget.update({NameObject("/F"): NumberObject(2)})  # hidden
    writer = PdfWriter()
    writer.append(reader)
    buffer = BytesIO()
    writer.write(buffer)

    model_list = _label_blocks()
    append_pdf_form_field_blocks(buffer.getvalue(), model_list)
    contents = [block["content"] for block in model_list[0]]
    assert "Li Wei" not in contents
    assert "Operations" in contents


def test_rotated_page_bbox_is_visual() -> None:
    reader = PdfReader(BytesIO(_expense_form_pdf()))
    reader.pages[0].rotate(90)
    writer = PdfWriter()
    writer.append(reader)
    buffer = BytesIO()
    writer.write(buffer)

    model_list: list[list[dict]] = [[]]
    append_pdf_form_field_blocks(buffer.getvalue(), model_list)
    values = {block["content"]: block["bbox"] for block in model_list[0]}
    # 未旋转时员工姓名字段在页面上半部右侧；顺时针旋转后应位于右半部。
    assert values["Li Wei"][0] > 0.8
    assert 0.3 < values["Li Wei"][1] < 0.8


def test_pdf_without_form_is_untouched() -> None:
    buffer = BytesIO()
    page = canvas.Canvas(buffer, pagesize=A4)
    page.drawString(50, 790, "Plain report without any form fields.")
    page.showPage()
    page.save()

    model_list = _label_blocks()
    assert append_pdf_form_field_blocks(buffer.getvalue(), model_list) == 0
    assert len(model_list[0]) == 7
