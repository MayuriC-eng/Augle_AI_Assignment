"""Phase 3: agentic RAG data auditor over a COCO annotation file and a training-metrics log.

Pipeline: structured chunking -> sentence-transformer embeddings -> FAISS vector store ->
retrieval-grounded prompt -> LLM with Python tool calling (areas, class balance, integrity).

LLM access uses any OpenAI-compatible chat-completions endpoint (OpenAI, Groq, Ollama,
vLLM, ...) configured via ``LLM_API_KEY`` / ``LLM_BASE_URL`` / ``LLM_MODEL``.

Examples:
  python llm_auditor.py --backend heuristic --embedder hash --demo      # offline, no key
  python llm_auditor.py --backend llm --embedder st --demo              # needs LLM_API_KEY
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

try:  # FAISS is preferred; a NumPy brute-force index is the documented fallback
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

LOGGER = logging.getLogger("llm_auditor")


# --------------------------------------------------------------------------- #
# 1. Pure-Python analysis (the code the LLM tools call into)
# --------------------------------------------------------------------------- #
class COCOAnalyzer:
    """Vectorised statistics over a COCO dict.  Areas are computed from the JSON itself."""

    def __init__(self, coco: dict) -> None:
        self.coco = coco
        self.images = {im["id"]: im for im in coco["images"]}
        self.categories = {c["id"]: c["name"] for c in coco["categories"]}
        anns = coco["annotations"]
        self.anns = anns
        self.bbox = np.asarray([a["bbox"] for a in anns], dtype=np.float64).reshape(-1, 4)
        self.cat = np.asarray([a["category_id"] for a in anns], dtype=np.int64)
        self.img_area = np.asarray(
            [self.images[a["image_id"]]["width"] * self.images[a["image_id"]]["height"]
             for a in anns], dtype=np.float64)
        self.box_area = self.bbox[:, 2] * self.bbox[:, 3]
        self.ratio = self.box_area / np.maximum(self.img_area, 1.0)

    @staticmethod
    def _stats(values: np.ndarray) -> Dict[str, float]:
        if values.size == 0:
            return {"count": 0}
        p = np.percentile(values, [5, 25, 50, 75, 95])
        return {"count": int(values.size), "mean": round(float(values.mean()), 2),
                "std": round(float(values.std()), 2), "min": round(float(values.min()), 2),
                "p5": round(float(p[0]), 2), "p25": round(float(p[1]), 2),
                "median": round(float(p[2]), 2), "p75": round(float(p[3]), 2),
                "p95": round(float(p[4]), 2), "max": round(float(values.max()), 2)}

    def summary(self) -> Dict[str, Any]:
        per_image = np.bincount([a["image_id"] for a in self.anns],
                                minlength=max(self.images) + 1)[list(self.images)]
        return {"num_images": len(self.images), "num_annotations": len(self.anns),
                "num_categories": len(self.categories),
                "images_without_annotations": int((per_image == 0).sum()),
                "annotations_per_image": self._stats(per_image.astype(float)),
                "box_area_px": self._stats(self.box_area),
                "box_area_ratio_of_image": self._stats(self.ratio)}

    def class_distribution(self, imbalance_threshold: float = 3.0) -> Dict[str, Any]:
        counts = {name: int((self.cat == cid).sum()) for cid, name in self.categories.items()}
        total = sum(counts.values())
        values = np.asarray(list(counts.values()), dtype=float)
        probs = values / total if total else values
        nz = probs[probs > 0]
        entropy = float(-(nz * np.log(nz)).sum() / np.log(len(values))) if len(values) > 1 and nz.size else 0.0
        ratio = (float(values.max() / values.min()) if values.min() > 0 else None)
        flagged = [n for n, c in counts.items() if total and c / total < 0.5 / len(counts)]
        return {"counts": counts,
                "shares": {n: round(c / total, 4) if total else 0.0 for n, c in counts.items()},
                "imbalance_ratio_max_over_min": None if ratio is None else round(ratio, 2),
                "has_empty_class": bool(values.min() == 0),
                "normalized_entropy": round(entropy, 3),
                "is_imbalanced": bool(ratio is None or ratio > imbalance_threshold),
                "under_represented_classes": flagged,
                "rule": f"imbalanced if max/min count > {imbalance_threshold} or a class is empty"}

    def small_boxes(self, max_area_ratio: float = 0.005, min_side_px: float = 16.0,
                    limit: int = 10) -> Dict[str, Any]:
        small = (self.ratio < max_area_ratio) | (self.bbox[:, 2:].min(axis=1) < min_side_px)
        idx = np.flatnonzero(small)
        idx = idx[np.argsort(self.ratio[idx])][:limit]
        worst = [{"annotation_id": self.anns[i]["id"],
                  "file_name": self.images[self.anns[i]["image_id"]]["file_name"],
                  "category": self.categories[self.anns[i]["category_id"]],
                  "bbox_xywh": [round(v, 1) for v in self.bbox[i].tolist()],
                  "area_px": round(float(self.box_area[i]), 1),
                  "area_ratio_of_image": round(float(self.ratio[i]), 6)} for i in idx]
        n = int(small.sum())
        return {"criteria": {"max_area_ratio": max_area_ratio, "min_side_px": min_side_px},
                "num_suspicious": n,
                "fraction_of_all_boxes": round(n / max(len(self.anns), 1), 4),
                "worst_offenders": worst}

    def area_stats(self, category: Optional[str] = None) -> Dict[str, Any]:
        if category is None:
            return {"category": "ALL", "box_area_px": self._stats(self.box_area),
                    "box_area_ratio": self._stats(self.ratio)}
        ids = [i for i, n in self.categories.items() if n == category]
        if not ids:
            return {"error": f"unknown category '{category}'",
                    "available": list(self.categories.values())}
        m = self.cat == ids[0]
        return {"category": category, "box_area_px": self._stats(self.box_area[m]),
                "box_area_ratio": self._stats(self.ratio[m])}

    def integrity_issues(self, dup_iou: float = 0.95) -> Dict[str, Any]:
        out_of_bounds, degenerate, area_mismatch = [], [], []
        for a in self.anns:
            x, y, w, h = a["bbox"]
            im = self.images[a["image_id"]]
            if w <= 0 or h <= 0:
                degenerate.append(a["id"])
            if x < -1 or y < -1 or x + w > im["width"] + 1 or y + h > im["height"] + 1:
                out_of_bounds.append(a["id"])
            if a.get("area", 0) > w * h * 1.02 + 1:
                area_mismatch.append(a["id"])
        duplicates = []
        by_img: Dict[int, List[dict]] = {}
        for a in self.anns:
            by_img.setdefault(a["image_id"], []).append(a)
        for group in by_img.values():
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    if group[i]["category_id"] == group[j]["category_id"] and \
                            _iou_xywh(group[i]["bbox"], group[j]["bbox"]) > dup_iou:
                        duplicates.append([group[i]["id"], group[j]["id"]])
        return {"degenerate_boxes": degenerate[:20], "out_of_bounds_boxes": out_of_bounds[:20],
                "area_exceeds_bbox_area": area_mismatch[:20],
                "near_duplicate_pairs": duplicates[:20],
                "counts": {"degenerate": len(degenerate), "out_of_bounds": len(out_of_bounds),
                           "area_mismatch": len(area_mismatch), "duplicates": len(duplicates)},
                "images_without_annotations": sum(1 for i in self.images if i not in by_img)}


def _iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9)


# --------------------------------------------------------------------------- #
# 2. Chunking
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    chunk_id: str
    kind: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def build_coco_chunks(coco: dict, images_per_chunk: int = 8) -> List[Chunk]:
    """Dataset summary + one chunk per category + windows of per-image annotation listings."""
    an = COCOAnalyzer(coco)
    chunks: List[Chunk] = []
    s = an.summary()
    chunks.append(Chunk("coco-summary", "coco_summary", (
        f"Dataset summary: {s['num_images']} images, {s['num_annotations']} annotations, "
        f"{s['num_categories']} categories ({', '.join(an.categories.values())}). "
        f"{s['images_without_annotations']} images have no annotations. "
        f"Annotations per image: {json.dumps(s['annotations_per_image'])}. "
        f"Box area in pixels: {json.dumps(s['box_area_px'])}. "
        f"Box area as a fraction of image area: {json.dumps(s['box_area_ratio_of_image'])}.")))
    dist = an.class_distribution()
    chunks.append(Chunk("coco-class-balance", "coco_class_balance", (
        f"Class balance: counts {json.dumps(dist['counts'])}; shares {json.dumps(dist['shares'])}; "
        f"max/min imbalance ratio {dist['imbalance_ratio_max_over_min']}; normalized entropy "
        f"{dist['normalized_entropy']}; flagged imbalanced={dist['is_imbalanced']}.")))
    for name in an.categories.values():
        st = an.area_stats(name)
        chunks.append(Chunk(f"coco-category-{name}", "coco_category",
                            f"Category '{name}': box area px {json.dumps(st['box_area_px'])}; "
                            f"area ratio {json.dumps(st['box_area_ratio'])}.", {"category": name}))
    by_img: Dict[int, List[dict]] = {i: [] for i in an.images}
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    ids = sorted(an.images)
    for start in range(0, len(ids), images_per_chunk):
        window = ids[start:start + images_per_chunk]
        lines = []
        for iid in window:
            im = an.images[iid]
            objs = "; ".join(
                f"{an.categories[a['category_id']]} bbox_xywh={[round(v, 1) for v in a['bbox']]} "
                f"area={round(a.get('area', 0))}" for a in by_img[iid]) or "no annotations"
            lines.append(f"image {iid} '{im['file_name']}' {im['width']}x{im['height']}: {objs}")
        chunks.append(Chunk(f"coco-images-{window[0]}-{window[-1]}", "coco_images",
                            "\n".join(lines), {"image_ids": window}))
    return chunks


def load_metrics(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_metrics_chunks(rows: List[dict], epochs_per_chunk: int = 5) -> List[Chunk]:
    if not rows:
        return []
    best = min(rows, key=lambda r: r["val_loss"])
    best_map = max(rows, key=lambda r: r.get("val_map50", 0.0))
    last = rows[-1]
    gap = last["val_loss"] - last["train_loss"]
    chunks = [Chunk("metrics-summary", "metrics_summary", (
        f"Training summary: {len(rows)} epochs logged. Lowest validation loss {best['val_loss']:.4f} "
        f"at epoch {best['epoch']}. Best val mAP@0.5 {best_map.get('val_map50', 0):.3f} at epoch "
        f"{best_map['epoch']}. Final epoch {last['epoch']}: train loss {last['train_loss']:.4f}, "
        f"val loss {last['val_loss']:.4f}, generalisation gap (val-train) {gap:.4f}. "
        f"Epochs since best val loss: {last['epoch'] - best['epoch']}."))]
    for i in range(0, len(rows), epochs_per_chunk):
        win = rows[i:i + epochs_per_chunk]
        text = "\n".join(
            f"epoch {r['epoch']}: train_loss={r['train_loss']:.4f} val_loss={r['val_loss']:.4f} "
            f"val_map50={r.get('val_map50', 0):.3f} lr={r['lr']:.2e}" for r in win)
        chunks.append(Chunk(f"metrics-epochs-{win[0]['epoch']}-{win[-1]['epoch']}",
                            "metrics_epochs", text))
    return chunks


# --------------------------------------------------------------------------- #
# 3. Embeddings + vector store
# --------------------------------------------------------------------------- #
class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True,
                                            convert_to_numpy=True), dtype=np.float32)


class HashEmbedder:
    """Offline bag-of-words hashing embedder (no model download; lexical, not semantic)."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in re.findall(r"[a-z0-9_]+", text.lower()):
                out[i, zlib.crc32(tok.encode()) % self.dim] += 1.0
        return out


class VectorStore:
    """Cosine-similarity store (inner product on L2-normalised vectors)."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder, self.chunks, self.index, self._matrix = embedder, [], None, None

    def add(self, chunks: Sequence[Chunk]) -> None:
        vecs = self.embedder.encode([c.text for c in chunks]).astype(np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        if faiss is not None:
            if self.index is None:
                self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)
        else:
            self._matrix = vecs if self._matrix is None else np.vstack([self._matrix, vecs])
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 5) -> List[Tuple[Chunk, float]]:
        q = self.embedder.encode([query]).astype(np.float32)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        k = min(k, len(self.chunks))
        if faiss is not None:
            scores, idx = self.index.search(q, k)
            scores, idx = scores[0], idx[0]
        else:
            sims = (self._matrix @ q[0])
            idx = np.argsort(-sims)[:k]
            scores = sims[idx]
        return [(self.chunks[i], float(s)) for i, s in zip(idx, scores) if i >= 0]


# --------------------------------------------------------------------------- #
# 4. Tools exposed to the LLM
# --------------------------------------------------------------------------- #
def _fn(name: str, desc: str, props: Dict[str, Any]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props}}}


class ToolRegistry:
    def __init__(self, analyzer: COCOAnalyzer) -> None:
        self.analyzer = analyzer
        self._impl: Dict[str, Callable[..., Any]] = {
            "find_suspicious_small_boxes": analyzer.small_boxes,
            "class_distribution": analyzer.class_distribution,
            "bbox_area_statistics": analyzer.area_stats,
            "check_annotation_integrity": analyzer.integrity_issues,
        }

    def specs(self) -> List[dict]:
        return [
            _fn("find_suspicious_small_boxes",
                "Compute bbox areas from the COCO JSON and list suspiciously small boxes "
                "(area ratio of the image below a threshold, or a side shorter than min_side_px).",
                {"max_area_ratio": {"type": "number", "description": "default 0.005"},
                 "min_side_px": {"type": "number", "description": "default 16"},
                 "limit": {"type": "integer", "description": "max offenders to list, default 10"}}),
            _fn("class_distribution",
                "Per-class annotation counts/shares, imbalance ratio, entropy and imbalance flag.",
                {"imbalance_threshold": {"type": "number", "description": "default 3.0"}}),
            _fn("bbox_area_statistics",
                "Mean/median/percentile bbox area (pixels and fraction of image), optionally per "
                "category name.", {"category": {"type": "string"}}),
            _fn("check_annotation_integrity",
                "Find degenerate, out-of-bounds, area-inconsistent or near-duplicate boxes.", {}),
        ]

    def call(self, name: str, arguments: str) -> str:
        if name not in self._impl:
            return json.dumps({"error": f"unknown tool '{name}'"})
        try:
            kwargs = json.loads(arguments) if arguments else {}
            return json.dumps(self._impl[name](**kwargs))
        except Exception as exc:  # noqa: BLE001 - reported back to the model
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- #
# 5. LLM client + agent loop
# --------------------------------------------------------------------------- #
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class LLMReply:
    content: Optional[str]
    tool_calls: List[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    def chat(self, messages: List[dict], tools: Optional[List[dict]]) -> LLMReply: ...


class OpenAICompatClient:
    def __init__(self, model: str, api_key: Optional[str] = None,
                 base_url: Optional[str] = None) -> None:
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ.get("LLM_API_KEY"),
                             base_url=base_url or os.environ.get("LLM_BASE_URL") or None)
        self.model = model

    def chat(self, messages: List[dict], tools: Optional[List[dict]]) -> LLMReply:
        kwargs: Dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            kwargs["tools"], kwargs["tool_choice"] = tools, "auto"
        msg = self.client.chat.completions.create(**kwargs).choices[0].message
        calls = [ToolCall(tc.id, tc.function.name, tc.function.arguments)
                 for tc in (msg.tool_calls or [])]
        return LLMReply(msg.content, calls)


class HeuristicClient:
    """Offline keyword router used when no LLM key is available.

    NOT an LLM: it only maps keywords to tools and echoes the tool output, so tool
    *routing* can be tested.  Do not present it as live LLM tool calling.
    """

    RULES = [(("small", "tiny", "area"), "find_suspicious_small_boxes"),
             (("integrity", "duplicate", "out-of-bounds", "invalid"), "check_annotation_integrity"),
             (("imbalance", "balance", "under-represented"), "class_distribution")]

    def chat(self, messages: List[dict], tools: Optional[List[dict]]) -> LLMReply:
        if messages[-1]["role"] == "tool":
            return LLMReply("[offline heuristic, not an LLM] tool output: "
                            + messages[-1]["content"][:700])
        user = messages[1]["content"]
        question = user.split("Question:")[-1].lower()
        for keywords, tool in self.RULES:
            if any(k in question for k in keywords):
                return LLMReply(None, [ToolCall("h1", tool, "{}")])
        context = user.split("Question:")[0]
        return LLMReply("[offline heuristic, not an LLM] no tool matched; top retrieved context:\n"
                        + context[:600])


SYSTEM_PROMPT = (
    "You are a meticulous ML data-quality auditor for an object-detection dataset (COCO format) "
    "and its training run. You receive retrieved context chunks, each tagged [chunk_id]. "
    "Rules: (1) ground statements in the chunks and cite their ids in square brackets; "
    "(2) for any computed number (areas, counts, ratios, outliers) call the provided tools "
    "instead of estimating or doing arithmetic yourself; (3) if the context and tools cannot "
    "answer, say so; (4) finish with a short, concrete verdict and recommended action.")


@dataclass
class AuditResult:
    question: str
    answer: str
    retrieved: List[Tuple[str, float]]
    tool_calls: List[Dict[str, Any]]


class DataAuditor:
    def __init__(self, store: VectorStore, tools: ToolRegistry, llm: LLMClient,
                 top_k: int = 5, max_tool_rounds: int = 4) -> None:
        self.store, self.tools, self.llm = store, tools, llm
        self.top_k, self.max_rounds = top_k, max_tool_rounds

    def ask(self, question: str) -> AuditResult:
        hits = self.store.search(question, self.top_k)
        context = "\n\n".join(f"[{c.chunk_id}]\n{c.text}" for c, _ in hits)
        messages: List[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Retrieved context:\n{context}\n\nQuestion: {question}"}]
        log: List[Dict[str, Any]] = []
        for _ in range(self.max_rounds):
            reply = self.llm.chat(messages, self.tools.specs())
            if not reply.tool_calls:
                return AuditResult(question, reply.content or "", [(c.chunk_id, s) for c, s in hits], log)
            messages.append({"role": "assistant", "content": reply.content, "tool_calls": [
                {"id": t.id, "type": "function",
                 "function": {"name": t.name, "arguments": t.arguments}} for t in reply.tool_calls]})
            for t in reply.tool_calls:
                result = self.tools.call(t.name, t.arguments)
                log.append({"tool": t.name, "arguments": t.arguments, "result": result})
                messages.append({"role": "tool", "tool_call_id": t.id, "content": result})
        final = self.llm.chat(messages, None)  # out of rounds: force a plain answer
        return AuditResult(question, final.content or "", [(c.chunk_id, s) for c, s in hits], log)


# --------------------------------------------------------------------------- #
# 6. Assembly, demo, CLI
# --------------------------------------------------------------------------- #
DEMO_QUESTIONS = [
    "Give me an overview of this dataset's statistical health.",
    "Are there suspiciously small bounding boxes? Show the worst offenders.",       # tool scenario 1
    "Is the dataset class-imbalanced? Which class is under-represented?",           # tool scenario 2
    "Are there annotation integrity problems such as out-of-bounds or duplicate boxes?",  # scenario 3
    "Did the model overfit? Compare train and validation loss over the epochs.",    # pure RAG
]


def build_auditor(coco_path: Path, metrics_path: Optional[Path], llm: LLMClient,
                  embedder: Optional[Embedder] = None, top_k: int = 5) -> DataAuditor:
    coco = json.loads(coco_path.read_text())
    chunks = build_coco_chunks(coco)
    if metrics_path and metrics_path.exists():
        chunks += build_metrics_chunks(load_metrics(metrics_path))
    store = VectorStore(embedder or SentenceTransformerEmbedder())
    store.add(chunks)
    LOGGER.info("indexed %d chunks (%s)", len(chunks), "faiss" if faiss else "numpy fallback")
    return DataAuditor(store, ToolRegistry(COCOAnalyzer(coco)), llm, top_k)


def format_result(res: AuditResult) -> str:
    lines = [f"### Q: {res.question}", "", "Retrieved chunks: " +
             ", ".join(f"{cid} ({s:.2f})" for cid, s in res.retrieved)]
    for call in res.tool_calls:
        lines += ["", f"Tool call: {call['tool']}({call['arguments'] or '{}'})",
                  f"Tool result: {call['result'][:600]}"]
    lines += ["", "Answer:", res.answer, ""]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coco", "--ann", type=Path, dest="coco",
                        default=Path("data/annotations/instances.json"))
    parser.add_argument("--metrics", type=Path, default=Path("outputs/metrics_log.jsonl"))
    parser.add_argument("--embedder", choices=["st", "hash"], default="st",
                        help="st = sentence-transformers (semantic), hash = offline lexical")
    parser.add_argument("--backend", choices=["llm", "heuristic"], default="llm",
                        help="llm = OpenAI-compatible API, heuristic = offline keyword router")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "gpt-4o-mini"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query", action="append", help="ask a question (repeatable)")
    parser.add_argument("--demo", action="store_true", help="run the scripted demo questions")
    parser.add_argument("-i", "--interactive", action="store_true")
    parser.add_argument("--tools-only", action="store_true",
                        help="print all tool outputs (no embeddings / LLM needed) and exit")
    parser.add_argument("--transcript", type=Path, default=Path("outputs/auditor_demo_log.txt"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.tools_only:
        an = COCOAnalyzer(json.loads(args.coco.read_text()))
        for name, out in [("summary", an.summary()), ("class_distribution", an.class_distribution()),
                          ("find_suspicious_small_boxes", an.small_boxes()),
                          ("check_annotation_integrity", an.integrity_issues())]:
            print(f"== {name} ==\n{json.dumps(out, indent=2)}")
        return
    llm = HeuristicClient() if args.backend == "heuristic" else OpenAICompatClient(args.model)
    embedder = HashEmbedder() if args.embedder == "hash" else None
    auditor = build_auditor(args.coco, args.metrics, llm, embedder, top_k=args.top_k)
    questions = (DEMO_QUESTIONS if args.demo else []) + (args.query or [])
    transcript = []
    for q in questions:
        text = format_result(auditor.ask(q))
        print(text)
        transcript.append(text)
    if transcript:
        args.transcript.parent.mkdir(parents=True, exist_ok=True)
        args.transcript.write_text("\n".join(transcript))
    if args.interactive or not questions:
        while True:
            q = input("audit> ").strip()
            if q.lower() in {"", "exit", "quit"}:
                break
            print(format_result(auditor.ask(q)))


if __name__ == "__main__":
    main()
