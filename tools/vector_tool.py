"""Tool 2: ChromaDB semantic search. Build: python -m tools.vector_tool build ; query: python -m tools.vector_tool "question" """
import re
import sys
import chromadb
from config import CHROMA_COLLECTION, CHROMA_DIR, DOCS_DIR


def split_into_chunks(text: str, max_chars: int = 500, overlap: int = 80):
    """Split on paragraphs first, then pack into chunks of ~max_chars with a small overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces = []
    for p in paras:
        while len(p) > max_chars:
            cut = p.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            pieces.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            pieces.append(p)
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) > max_chars:
            chunks.append(cur)
            tail = cur[-overlap:]
            sp = tail.find(" ")
            if sp != -1:
                tail = tail[sp + 1:]
            cur = tail + "\n" + p
        else:
            cur = (cur + "\n\n" + p) if cur else p
    if cur:
        chunks.append(cur)
    return chunks
    """Split on paragraphs first, then pack into chunks of ~max_chars with a small overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > max_chars:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n" + p
        else:
            cur = (cur + "\n\n" + p) if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def _collection():
    return chromadb.PersistentClient(path=str(CHROMA_DIR)).get_or_create_collection(
        CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index() -> int:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass
    col = client.create_collection(CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for f in sorted(DOCS_DIR.glob("*.md")):
        for i, ch in enumerate(split_into_chunks(f.read_text(encoding="utf-8"))):
            ids.append(f"{f.stem}-{i}"); docs.append(ch); metas.append({"source": f.name, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)  # default embedding: all-MiniLM-L6-v2
    return len(ids)


def search_policies(query: str, n_results: int = 3) -> dict:
    """Return the most relevant passages. Never raises."""
    try:
        if not isinstance(query, str) or not query.strip():
            return {"error": "query must be a non-empty string"}
        col = _collection()
        if col.count() == 0:
            return {"error": "vector index is empty. Run: python -m tools.vector_tool build"}
        n = max(1, min(int(n_results), 5))
        r = col.query(query_texts=[query], n_results=n)
        return {"passages": [{"source": m["source"], "chunk": m["chunk"],
                              "distance": round(d, 3), "text": t}
                             for t, m, d in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]}
    except Exception as e:
        return {"error": f"vector tool failed: {type(e).__name__}: {e}"}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        print("indexed chunks:", build_index())
    else:
        import json
        print(json.dumps(search_policies(" ".join(sys.argv[1:]) or "discount for month-to-month customers"), indent=2))
