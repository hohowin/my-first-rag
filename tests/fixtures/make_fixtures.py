"""Regenerate the committed fixture PDFs: `uv run python tests/fixtures/make_fixtures.py`."""

from pathlib import Path

import pymupdf

HERE = Path(__file__).parent


def text_pdf() -> None:
    doc = pymupdf.open()
    for i, body in enumerate(
        [
            "Introduction. We propose a contrastive pretraining method for image classifiers.",
            "Experiments. We evaluate on ImageNet, CIFAR-100 and COCO. Top-1 accuracy improves "
            "by 4.2% over the baseline.",
            "Limitations. Training takes 12 hours on 8 GPUs. Results are sensitive to label noise.",
        ],
        start=1,
    ):
        doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 540, 770), f"Page {i}. {body}")
    doc.save(HERE / "text.pdf")


def scanned_pdf() -> None:
    """Image-only pages, as a scanner produces: text.pdf's pages as 200 dpi grayscale JPEGs,
    with no text layer. OCR (Task 31) can read them back."""
    src, doc = pymupdf.open(HERE / "text.pdf"), pymupdf.open()
    for page in src:
        pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
        scan = doc.new_page(width=page.rect.width, height=page.rect.height)
        scan.insert_image(scan.rect, stream=pix.tobytes("jpeg", jpg_quality=75))
    doc.save(HERE / "scanned.pdf", garbage=4, deflate=True)


def encrypted_pdf() -> None:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Secret text.")
    doc.save(
        HERE / "encrypted.pdf",
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="user",
        owner_pw="owner",
    )


if __name__ == "__main__":
    text_pdf()
    scanned_pdf()
    encrypted_pdf()
