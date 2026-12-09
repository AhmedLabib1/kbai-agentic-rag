from hashlib import sha256
from io import BytesIO
from pathlib import Path

from ..contracts import Chunk


def make_doc_id(source_name: str, content: bytes) -> str:
    digest = sha256(source_name.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(content)
    return digest.hexdigest()


def extract_txt(content: bytes) -> str:
    text = content.decode("utf-8-sig")
    if not text.strip():
        raise ValueError("TXT File is empty")
    return text


def normalize_whitespace(text: str) -> str:
    words = text.split()
    return " ".join(words)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    words = text.split()
    step = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), step):
        end = i + chunk_size
        chunks.append(" ".join(words[i:end]))
        if end >= len(words):
            break
    return chunks


def build_chunks(
    parts: list[str], doc_id: str, source_name: str, page: int | None
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for index, part in enumerate(parts, start=1):
        chunks.append({
            "chunk_id": f"{doc_id}:{page}:{index}",
            "doc_id": doc_id,
            "source_name": source_name,
            "page": page,
            "text": part,
        })
    return chunks


def prepare_txt_chunks(
    source_name: str, content: bytes, chunk_size: int, overlap: int
) -> list[Chunk]:
    text = extract_txt(content)
    normalized_text = normalize_whitespace(text)
    parts = chunk_text(normalized_text, chunk_size, overlap)
    doc_id = make_doc_id(source_name, content)
    return build_chunks(parts, doc_id, source_name, page=None)


def prepare_chunks(
    source_name: str, content: bytes, chunk_size: int, overlap: int
) -> list[Chunk]:
    extension = Path(source_name).suffix.lower()
    if extension == ".txt":
        return prepare_txt_chunks(source_name, content, chunk_size, overlap)
    if extension != ".pdf":
        raise ValueError("Upload a PDF or TXT file")

    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    doc_id = make_doc_id(source_name, content)
    chunks = []
    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise ValueError("Unlock the PDF before uploading it")
        for page, pdf_page in enumerate(reader.pages, start=1):
            parts = chunk_text(pdf_page.extract_text() or "", chunk_size, overlap)
            chunks.extend(build_chunks(parts, doc_id, source_name, page))
    except PyPdfError as error:
        raise ValueError("Unable to read the PDF") from error
    if not chunks:
        raise ValueError("The PDF has no extractable text")
    return chunks
