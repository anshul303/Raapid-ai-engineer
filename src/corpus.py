from dataclasses import dataclass
from pathlib import Path
from typing import List

from src import config


@dataclass
class Document:
    document_id: str
    title: str
    text: str


def load_corpus(corpus_dir: Path = config.CORPUS_DIR) -> List[Document]:
    documents = []
    for path in sorted(corpus_dir.glob("*.txt")):
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        title = path.stem
        body = raw
        if lines and lines[0].lower().startswith("title:"):
            title = lines[0].split(":", 1)[1].strip()
            body = "\n".join(lines[1:]).strip()
        documents.append(Document(document_id=path.stem, title=title, text=body))
    return documents
