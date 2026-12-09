"""Step 1: load documents (TXT and PDF) and extract readable text."""

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = (".txt", ".pdf")


class DocumentLoadError(Exception):
    """Raised when a file cannot be read or contains no readable text."""


@dataclass
class PageText:
    """Text of one page. TXT files have no pages, so page is None."""

    source: str        # file name, e.g. "sample.txt" (used later for citations)
    page: int | None   # 1-based page number for PDFs, None for TXT
    text: str


def load_document(path) -> list[PageText]:
    """Read a .txt or .pdf file and return its text, page by page."""
    path = Path(path)
    if not path.is_file():
        raise DocumentLoadError(f"File not found: {path}")

    extension = path.suffix.lower()
    if extension == ".txt":
        return _load_txt(path)
    if extension == ".pdf":
        return _load_pdf(path)
    raise DocumentLoadError(
        f"Unsupported file type '{extension}' for {path.name}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def find_documents(folder) -> list[Path]:
    """List all supported files inside a folder (not in sub-folders)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise DocumentLoadError(f"Folder not found: {folder}")
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)


def _load_txt(path: Path) -> list[PageText]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")  # normal UTF-8 (also handles a leading BOM)
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")  # common Windows encoding
    if not text.strip():
        raise DocumentLoadError(f"{path.name} is empty.")
    return [PageText(source=path.name, page=None, text=text)]


def _load_pdf(path: Path) -> list[PageText]:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise DocumentLoadError("PyMuPDF is not installed. Run: pip install -r requirements.txt")

    try:
        document = fitz.open(str(path))
    except Exception as error:  # corrupt or not really a PDF
        raise DocumentLoadError(f"Could not open {path.name}: {error}") from error

    try:
        if document.needs_pass:
            raise DocumentLoadError(f"{path.name} is password-protected.")
        pages = []
        for page_number, page in enumerate(document, start=1):
            text = page.get_text().strip()
            if text:  # skip blank pages
                pages.append(PageText(source=path.name, page=page_number, text=text))
    finally:
        document.close()

    if not pages:
        raise DocumentLoadError(
            f"No readable text found in {path.name} (it may be a scanned image; OCR is not supported)."
        )
    return pages
