"""Retrieval tests.

The unit tests use ``deterministic_stub_embedder`` so they don't have to pull
BGE-M3 (~2 GB) from HF. The integration tests write and read a real LanceDB index
and run a tiny checkpoint of the BGE architecture; they need the ``[rag]`` extra.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from app.retrieval.base import Document, Retriever
from app.retrieval.embedder import deterministic_stub_embedder
from app.retrieval.reranker import IdentityReranker


def test_document_to_citation_shape() -> None:
    doc = Document(text="hello world", score=0.42, source="doc.md", metadata={"chunk": 1})
    cite = doc.to_citation()
    assert cite["source"] == "doc.md"
    assert cite["score"] == 0.42
    assert cite["snippet"].startswith("hello")
    assert cite["metadata"] == {"chunk": 1}


def test_document_to_citation_omits_empty_metadata() -> None:
    doc = Document(text="x" * 500, source=None)
    cite = doc.to_citation()
    assert cite["source"] == "unknown"
    assert "metadata" not in cite
    assert len(cite["snippet"]) <= 240


def test_stub_embedder_is_deterministic() -> None:
    embed = deterministic_stub_embedder(dim=8)
    assert embed(["x"])[0] == embed(["x"])[0]
    assert embed(["x"])[0] != embed(["y"])[0]
    assert len(embed(["a", "b"])) == 2
    assert all(len(v) == 8 for v in embed(["a", "b"]))


def test_identity_reranker_preserves_order() -> None:
    docs = [Document(text="a", score=0.1), Document(text="b", score=0.9)]
    reranker = IdentityReranker()
    out = reranker.rerank("anything", docs, top_k=10)
    assert [d.text for d in out] == ["a", "b"]


def test_identity_reranker_respects_top_k() -> None:
    docs = [Document(text=str(i)) for i in range(5)]
    assert len(IdentityReranker().rerank("q", docs, top_k=3)) == 3


def test_factory_disabled_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_ENABLED", raising=False)
    from app.retrieval import build_retriever

    assert build_retriever() is None


def test_general_program_plain_when_rag_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``RAG_ENABLED``, GeneralProgram constructs ChainOfThought, not ReAct."""
    monkeypatch.delenv("RAG_ENABLED", raising=False)
    import dspy

    from app.dspy_modules.general_module import GeneralProgram

    program = GeneralProgram()
    assert program.retriever is None
    assert isinstance(program.predict, dspy.ChainOfThought)


def _stub_retriever(program: object, *docs: Document) -> None:
    class Stub:
        def search(self, query: str, k: int = 5) -> list[Document]:
            return list(docs)

    program.retriever = Stub()  # type: ignore[attr-defined]


def test_retrieved_passages_reach_the_response_sources() -> None:
    """The docs promise ``sources`` when RAG is on; nothing used to fill it."""
    import dspy

    from app.dspy_modules.general_module import GeneralProgram
    from app.experts import GeneralExpert

    program = GeneralProgram()
    _stub_retriever(program, Document(text="Paris.", source="facts.md", score=0.9))

    def react(question: str) -> dspy.Prediction:
        program._retrieve_tool(query=question)
        program._retrieve_tool(query=question)  # a second look at the same passage
        return dspy.Prediction(answer="Paris", confidence=0.8)

    program.predict = react
    formatted = GeneralExpert()._format_prediction(program(question="capital of France?"))
    assert [s["source"] for s in formatted["sources"]] == ["facts.md"]


def test_missing_index_disables_rag_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The table opened lazily, so a missing index failed every question instead."""
    pytest.importorskip("lancedb")
    from app.retrieval import build_retriever

    monkeypatch.setenv("RAG_ENABLED", "1")
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "absent"))
    assert build_retriever() is None


# ---------------------------------------------------------------------------
# Integration: a real LanceDB round-trip with a stub embedder. Needs the [rag]
# extra but no model download, so CI runs it; skipping it is how a broken hybrid
# query went unnoticed.
# ---------------------------------------------------------------------------


def test_lancedb_roundtrip(tmp_path) -> None:
    pytest.importorskip("lancedb")
    pytest.importorskip("pyarrow")
    from app.retrieval.lancedb_store import LanceDBRetriever, create_or_replace_table

    embed = deterministic_stub_embedder(dim=8)

    class _Embedder:
        dim = 8

        def __call__(self, texts):
            return embed(texts)

    rows = [
        {
            "id": "1",
            "text": "The capital of France is Paris.",
            "source": "facts.md",
            "metadata": {},
        },
        {
            "id": "2",
            "text": "Python uses the GIL for memory safety.",
            "source": "py.md",
            "metadata": {},
        },
        {
            "id": "3",
            "text": "DSPy programs are optimized, not prompted.",
            "source": "dspy.md",
            "metadata": {},
        },
    ]
    create_or_replace_table(tmp_path, rows, _Embedder(), table_name="documents")

    retriever = LanceDBRetriever(tmp_path, _Embedder(), reranker=IdentityReranker())
    results = retriever.search("Paris France capital", k=2)
    sources = {d.source for d in results}
    assert "facts.md" in sources

    # Re-indexing replaces the table instead of appending to it.
    create_or_replace_table(tmp_path, rows[:1], _Embedder(), table_name="documents")
    assert len(LanceDBRetriever(tmp_path, _Embedder()).search("Paris", k=5)) == 1

    # Sanity: every result has the JSON-decoded metadata, not the raw string.
    for doc in results:
        assert isinstance(doc.metadata, dict)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
    """An untrained XLM-RoBERTa, the architecture of both BGE models, saved to disk."""
    pytest.importorskip("sentence_transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import (
        PreTrainedTokenizerFast,
        XLMRobertaConfig,
        XLMRobertaForSequenceClassification,
    )

    words = ["<s>", "<pad>", "</s>", "<unk>", "paris", "france", "capital", "python"]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    path = tmp_path_factory.mktemp("tiny")
    PreTrainedTokenizerFast(
        tokenizer_object=raw,
        bos_token="<s>",
        eos_token="</s>",
        cls_token="<s>",
        sep_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=512,
    ).save_pretrained(path)
    config = XLMRobertaConfig(
        vocab_size=len(words),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=600,
        num_labels=1,
        pad_token_id=1,
    )
    XLMRobertaForSequenceClassification(config).save_pretrained(path)
    return str(path)


def test_the_real_models_run_with_the_locked_libraries(tiny_checkpoint: str) -> None:
    """Reranking failed on every question: its library called a removed API."""
    from app.retrieval.embedder import BGEM3Embedder
    from app.retrieval.reranker import BGEReranker

    vectors = BGEM3Embedder(tiny_checkpoint, device="cpu")(["paris france", "python"])
    assert [len(v) for v in vectors] == [16, 16]
    assert sum(x * x for x in vectors[0]) == pytest.approx(1.0, abs=1e-4)

    docs = [Document(text=t, source=t) for t in ("python", "paris " * 900, "capital")]
    ranked = BGEReranker(tiny_checkpoint, device="cpu").rerank("france capital", docs, top_k=3)
    assert {d.source for d in ranked} == {d.source for d in docs}
    scores = [d.score for d in ranked]
    assert scores == sorted(scores, reverse=True)
    assert len(BGEReranker(tiny_checkpoint, device="cpu").rerank("france", docs[:1])) == 1


def test_a_failing_reranker_keeps_the_fused_order(tmp_path: Path) -> None:
    pytest.importorskip("lancedb")
    from app.retrieval.lancedb_store import LanceDBRetriever, create_or_replace_table

    class Broken:
        def rerank(self, query: str, docs: object, top_k: int) -> list[Document]:
            raise RuntimeError("no weights")

    embed = deterministic_stub_embedder(dim=8)
    rows = [{"id": str(i), "text": f"fact {i}", "source": "s", "metadata": {}} for i in range(4)]
    create_or_replace_table(tmp_path, rows, embed, table_name="documents")
    assert len(LanceDBRetriever(tmp_path, embed, reranker=Broken()).search("fact 1", k=2)) == 2


def test_retriever_protocol_recognizes_stub() -> None:
    """A duck-typed object with the right ``search`` signature satisfies the
    Protocol — important for tests that inject fakes into GeneralProgram."""

    class FakeRetriever:
        def search(self, query: str, k: int = 5):
            return [Document(text=f"fake: {query}", source="stub")]

    fake = FakeRetriever()
    assert isinstance(fake, Retriever)
    assert fake.search("hi")[0].text == "fake: hi"


# ---------------------------------------------------------------------------
# Ingest script: chunking + suffix filtering
# ---------------------------------------------------------------------------


def test_build_rag_index_chunker(tmp_path) -> None:
    """Pull the chunker function via the script module without executing main()."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_rag_index",
        os.path.join(os.path.dirname(__file__), "..", "scripts", "build_rag_index.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_rag_index"] = mod
    spec.loader.exec_module(mod)

    para = "x" * 300
    text = "\n\n".join([para] * 5)
    chunks = mod._chunk(text, target_chars=800)
    assert all(len(c) <= 2000 for c in chunks)
    assert len(chunks) >= 2  # 5 * 300 chars >> 800-char budget
    assert "x" * 100 in chunks[0]


def test_build_rag_index_ignores_non_utf8(tmp_path) -> None:
    """Binary files in the source dir are skipped, not crashed on."""
    (tmp_path / "good.md").write_text("hello")
    (tmp_path / "bad.bin").write_bytes(b"\xff\xfe\x00\x01")
    # Renaming bad.bin to bad.md exercises the decode path. Just confirm the
    # _iter_files helper at least yields the .md file.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_rag_index",
        os.path.join(os.path.dirname(__file__), "..", "scripts", "build_rag_index.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files = list(mod._iter_files(tmp_path, {".md"}))
    assert len(files) == 1
    assert files[0].name == "good.md"


# ---------------------------------------------------------------------------
# .env.example contract — confirm the new RAG_ knobs are documented.
# ---------------------------------------------------------------------------


def test_starter_corpus_is_present_and_chunkable() -> None:
    """The bundled ``rag/corpus/`` should ship with real content the ingest
    script will accept. Catches accidental deletion of the corpus, and verifies
    that the default zero-arg ``make rag-index`` invocation has something to
    work with on a fresh checkout."""
    import importlib.util

    corpus_dir = os.path.join(os.path.dirname(__file__), "..", "rag", "corpus")
    assert os.path.isdir(corpus_dir), "rag/corpus/ must be checked into the repo"
    md_files = [f for f in os.listdir(corpus_dir) if f.endswith(".md")]
    assert len(md_files) >= 3, f"expected >= 3 starter corpus files, got {md_files}"

    spec = importlib.util.spec_from_file_location(
        "build_rag_index",
        os.path.join(os.path.dirname(__file__), "..", "scripts", "build_rag_index.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    total_chunks = 0
    for name in md_files:
        with open(os.path.join(corpus_dir, name), encoding="utf-8") as f:
            text = f.read()
        chunks = mod._chunk(text, target_chars=800)
        assert chunks, f"{name} produced zero chunks"
        total_chunks += len(chunks)
    assert total_chunks >= len(md_files), "every corpus file should yield >= 1 chunk"


def test_env_example_documents_rag_knobs() -> None:
    """Operators should be able to grep .env.example for the RAG envs."""
    env_text = os.path.join(os.path.dirname(__file__), "..", ".env.example")
    with open(env_text, encoding="utf-8") as f:
        content = f.read()
    for key in (
        "RAG_ENABLED",
        "RAG_INDEX_PATH",
    ):
        assert key in content, f"missing env doc for {key} in .env.example"


# Quiet ruff about the unused fixture parameter in one of the tests.
_ = json
