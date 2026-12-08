from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    "models",
    ".idea",
    ".vscode",
    "dist",
    "build",
}

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".rst",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".rs",
    ".go",
    ".java",
    ".swift",
    ".sh",
    ".zsh",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".csv",
    ".sql",
    ".html",
    ".css",
    ".xml",
    ".ini",
    ".cfg",
    ".env",
}


@dataclass
class DocumentChunk:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DocumentChunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            path=str(data["path"]),
            start_line=int(data["start_line"]),
            end_line=int(data["end_line"]),
            text=str(data["text"]),
        )


def _is_likely_text(path: Path, max_file_bytes: int = 2 * 1024 * 1024) -> bool:
    if not path.is_file():
        return False
    try:
        if path.stat().st_size > max_file_bytes:
            return False
    except OSError:
        return False
    if path.suffix.lower() in TEXT_EXTENSIONS or path.name in {"README", "LICENSE", "Makefile", "Dockerfile"}:
        return True
    try:
        with path.open("rb") as f:
            sample = f.read(2048)
        return b"\x00" not in sample
    except OSError:
        return False


def chunk_file(
    file_path: Path,
    base_dir: Path | None = None,
    max_chars: int = 1200,
    overlap_lines: int = 4,
) -> list[DocumentChunk]:
    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    lines = content.splitlines()
    if not lines:
        return []

    rel_path = str(file_path.relative_to(base_dir)) if base_dir else str(file_path)
    chunks: list[DocumentChunk] = []
    n = len(lines)
    i = 0
    chunk_idx = 0

    while i < n:
        cur_lines: list[str] = []
        cur_chars = 0
        start_idx = i

        while i < n:
            line = lines[i]
            add_len = len(line) + 1
            if cur_lines and cur_chars + add_len > max_chars:
                break
            cur_lines.append(line)
            cur_chars += add_len
            i += 1

        end_idx = i
        text = "\n".join(cur_lines).strip()
        if text:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{rel_path}::{chunk_idx}",
                    path=rel_path,
                    start_line=start_idx + 1,
                    end_line=end_idx,
                    text=text,
                )
            )
            chunk_idx += 1

        if i >= n:
            break
        i = max(start_idx + 1, i - overlap_lines)

    return chunks


def chunk_directory(
    root: str | Path,
    max_chars: int = 1200,
    overlap_lines: int = 4,
) -> list[DocumentChunk]:
    root_path = Path(root).expanduser().resolve()
    if root_path.is_file():
        return chunk_file(root_path, base_dir=root_path.parent, max_chars=max_chars, overlap_lines=overlap_lines)

    all_chunks: list[DocumentChunk] = []
    for path in sorted(root_path.rglob("*")):
        if any(part in IGNORED_DIRS for part in path.relative_to(root_path).parts):
            continue
        if path.name.startswith(".local_agent"):
            continue
        if _is_likely_text(path):
            all_chunks.extend(
                chunk_file(path, base_dir=root_path, max_chars=max_chars, overlap_lines=overlap_lines)
            )
    return all_chunks
