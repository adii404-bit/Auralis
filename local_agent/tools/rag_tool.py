from __future__ import annotations

from pathlib import Path
from typing import Callable

from local_agent.rag import LocalRAGIndex

from .registry import Tool, ToolRegistry


def register_rag_tools(
    registry: ToolRegistry,
    rag_index: LocalRAGIndex,
    index_file: Path,
    workspace_dir: Path,
    embed_fn: Callable[[str], list[float]] | None = None,
) -> None:
    def index_documents(path: str = ".", use_embeddings: bool = True) -> str:
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = (workspace_dir / target).resolve()
        if not target.exists():
            return f"Error: Path does not exist: {path}"

        fn = embed_fn if use_embeddings else None
        stats = rag_index.index_path(target, embed_fn=fn)
        rag_index.save(index_file)
        mode = "Hybrid (BM25 + neural embeddings)" if stats["embeddings"] else "BM25 lexical"
        return (
            f"Indexed {stats['files']} files ({stats['chunks']} chunks) from {target} "
            f"using {mode}. Saved index to {index_file.name}."
        )

    def search_documents(query: str, top_k: int = 5) -> str:
        if len(rag_index) == 0:
            stats = rag_index.index_path(workspace_dir, embed_fn=None)
            if stats["chunks"] == 0:
                return "No indexed documents yet. Use index_documents(path) or /index <path> first."

        top_k = max(1, min(int(top_k), 12))
        hits = rag_index.search(query, top_k=top_k, embed_fn=embed_fn)
        if not hits:
            return f"No relevant passages found for '{query}'."

        out_lines = [f"Top {len(hits)} local document matches for '{query}':"]
        for rank, hit in enumerate(hits, start=1):
            c = hit.chunk
            meta = f"score={hit.score:.4f} (bm25={hit.bm25_score:.2f}"
            if hit.dense_score > 0:
                meta += f", sem={hit.dense_score:.3f}"
            meta += ")"
            out_lines.append(f"\n[{rank}] {c.path}:{c.start_line}-{c.end_line}  [{meta}]")
            out_lines.append(c.text)
        return "\n".join(out_lines)

    registry.register(
        Tool(
            name="index_documents",
            description=(
                "Index a local folder of notes, markdown, docs, or source code into the "
                "from-scratch hybrid BM25 + neural RAG store."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Folder or file path to index (default '.' workspace).",
                    },
                    "use_embeddings": {
                        "type": "boolean",
                        "description": "Compute neural embeddings with local LLM (default true).",
                    },
                },
            },
            handler=index_documents,
            requires_approval=False,
        )
    )

    registry.register(
        Tool(
            name="search_documents",
            description=(
                "Search indexed local notes, documents, and code using hybrid BM25 + semantic "
                "embeddings. Returns matching passages with file paths and line numbers."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language or keyword query."},
                    "top_k": {"type": "integer", "description": "Number of matches to return (default 5)."},
                },
                "required": ["query"],
            },
            handler=search_documents,
            requires_approval=False,
        )
    )
