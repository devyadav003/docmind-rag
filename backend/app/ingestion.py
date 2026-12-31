from io import BytesIO

from pypdf import PdfReader


def extract_pages_from_pdf(file_bytes: bytes) -> list[tuple[int, str]]:
    """Return a list of (1-indexed page_number, extracted_text) tuples."""
    reader = PdfReader(BytesIO(file_bytes))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append((idx, text))
    return pages


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks, breaking cleanly on word boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            space_idx = cleaned.rfind(" ", start, end)
            if space_idx > start + chunk_size // 2:
                end = space_idx

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks