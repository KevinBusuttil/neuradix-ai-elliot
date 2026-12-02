"""Bounded local document manifests, byte chunks and deterministic toy tasks."""

import codecs
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re

SPLITS = ("train", "validation", "test")
MAX_MANIFEST = 8 * 1024 * 1024
MAX_DOCUMENT = 16 * 1024 * 1024
MAX_DOCUMENTS = 10000


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assigned_split(identity: str, seed: int = 0) -> str:
    value = int(hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()[:16], 16)
    fraction = value / 2**64
    return "train" if fraction < 0.8 else "validation" if fraction < 0.9 else "test"


def file_identity(path: Path) -> tuple[str, int]:
    total, digest = 0, hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            total += len(chunk)
            if total > MAX_DOCUMENT:
                raise ValueError(f"document exceeds {MAX_DOCUMENT} byte limit: {path}")
            decoder.decode(chunk)
            digest.update(chunk)
    decoder.decode(b"", final=True)
    if total < 2:
        raise ValueError(f"document needs at least two UTF-8 bytes: {path}")
    return digest.hexdigest(), total


@dataclass(frozen=True)
class Document:
    identifier: str
    path: Path
    split: str
    sha256: str
    size: int
    license: str
    source: str
    domain: str = "unspecified"


@dataclass(frozen=True)
class Corpus:
    documents: tuple[Document, ...]
    sha256: str
    manifest_sha256: str
    seed: int
    label: str

    def selected(self, split: str) -> tuple[Document, ...]:
        if split not in SPLITS:
            raise ValueError("unknown split")
        return tuple(doc for doc in self.documents if doc.split == split)

    def verify(self) -> None:
        for doc in self.documents:
            if file_identity(doc.path) != (doc.sha256, doc.size):
                raise ValueError(f"corpus changed during experiment: {doc.identifier}")

    def metadata(self) -> dict:
        return {"sha256": self.sha256, "manifest_sha256": self.manifest_sha256,
                "split_seed": self.seed, "label": self.label,
                "documents": [{"id": d.identifier, "split": d.split,
                               "sha256": d.sha256, "bytes": d.size,
                               "license": d.license, "source": d.source,
                               "domain": d.domain}
                              for d in self.documents],
                "limits": {"manifest_bytes": MAX_MANIFEST,
                           "document_bytes": MAX_DOCUMENT, "documents": MAX_DOCUMENTS},
                "note": "Manifest metadata is O(document count), capped; document content is streamed. Exact duplicates only."}


def load_corpus(path: str | Path, seed: int = 0) -> Corpus:
    path = Path(path).resolve()
    with path.open("rb") as handle:
        raw = handle.read(MAX_MANIFEST + 1)
    if len(raw) > MAX_MANIFEST:
        raise ValueError("manifest too large")
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("format") != "elliot-corpus-v1":
        raise ValueError("expected elliot-corpus-v1 manifest")
    entries = data.get("documents")
    if not isinstance(entries, list) or not 3 <= len(entries) <= MAX_DOCUMENTS:
        raise ValueError("manifest requires 3..10000 documents")
    explicit = [isinstance(item, dict) and "split" in item for item in entries]
    if any(explicit) and not all(explicit):
        raise ValueError("use either all explicit splits or all deterministic splits")
    documents, seen_ids, content_splits = [], set(), {}
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("invalid document entry")
        for field in ("id", "path", "license", "source"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"document requires nonempty {field}")
        if item["id"] in seen_ids:
            raise ValueError("duplicate document ID")
        seen_ids.add(item["id"])
        local = (path.parent / item["path"]).resolve()
        sha, size = file_identity(local)
        split = item.get("split", assigned_split(sha, seed))
        if split not in SPLITS:
            raise ValueError("unknown document split")
        if sha in content_splits and content_splits[sha] != split:
            raise ValueError("identical document content crosses splits")
        domain = item.get("domain", "unspecified")
        if not isinstance(domain, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", domain):
            raise ValueError("invalid document domain")
        if "sha256" in item and item["sha256"] != sha:
            raise ValueError(f"document differs from pinned sha256: {item['id']}")
        content_splits[sha] = split
        documents.append(Document(item["id"], local, split, sha, size,
                                  item["license"], item["source"], domain))
    if {d.split for d in documents} != set(SPLITS):
        raise ValueError("every split needs at least one document; supply explicit splits for small corpora")
    documents.sort(key=lambda d: d.identifier)
    identity = [{"id": d.identifier, "split": d.split, "sha256": d.sha256,
                 "license": d.license, "source": d.source,
                 **({"domain": d.domain} if d.domain != "unspecified" else {})} for d in documents]
    return Corpus(tuple(documents), digest_bytes(json.dumps(identity, sort_keys=True).encode()),
                  digest_bytes(raw), seed, str(data.get("label", "user_supplied")))


def document_chunks(document: Document, length: int):
    """Every adjacent byte pair exactly once, with an explicit document start."""
    if type(length) is not int or not 1 <= length <= 4096:
        raise ValueError("chunk length must be in 1..4096")
    if document.path.stat().st_size != document.size:
        raise ValueError("document size changed")
    with document.path.open("rb") as handle:
        previous, first = handle.read(1), True
        while tail := handle.read(length):
            data = previous + tail
            yield list(data[:-1]), list(data[1:]), first
            previous, first = data[-1:], False


@dataclass(frozen=True)
class Example:
    task: str
    prompt: bytes
    answer: bytes
    difficulty: int


def task_examples(task: str, split: str, count: int, length: int,
                  seed: int = 0) -> list[Example]:
    if task not in ("recall", "copy", "reverse", "arithmetic") or split not in SPLITS:
        raise ValueError("invalid task or split")
    if type(count) is not int or not 1 <= count <= 1000 or not 1 <= length <= 128:
        raise ValueError("task count/length outside bounded range")
    rng = random.Random(f"{task}:{split}:{length}:{seed}")
    result, seen = [], set()
    for _ in range(count * 10000):
        text = "".join(rng.choice("abcdefgh01234567") for _ in range(length))
        if task == "copy":
            prompt, answer = f"copy:{text}=", text
        elif task == "reverse":
            prompt, answer = f"reverse:{text}=", text[::-1]
        elif task == "recall":
            key = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(3))
            value = "".join(rng.choice("0123456789") for _ in range(3))
            prompt, answer = f"{key}:{value};{text};query:{key}=", value
        else:
            digits = min(length, 4)
            a, b = rng.randrange(10**digits), rng.randrange(10**digits)
            prompt, answer = f"{a}+{b}=", str(a + b)
        # Partition by the prompt itself, independent of generator seed/length.
        identity = digest_bytes(prompt.encode())
        if identity in seen or assigned_split(identity, 0) != split:
            continue
        seen.add(identity)
        result.append(Example(task, prompt.encode(), answer.encode(), length))
        if len(result) == count:
            return result
    raise ValueError("cannot generate enough distinct examples for task range")


def create_fixture(directory: Path) -> Path:
    """Authored miniature data; not a natural-language or coding benchmark."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.json"
    if manifest.exists():
        return manifest
    entries = []
    for split in SPLITS:
        for index in range(4):
            name = f"{split}-{index}.txt"
            content = (f"Example {split} {index}. A small model reads bytes. "
                       f"The item number is {index * 7 + len(split)}.\n") * 3
            (directory / name).write_text(content, encoding="utf-8")
            entries.append({"id": name, "path": name, "split": split,
                            "source": "authored M1 mechanics fixture",
                            "license": "project-authored fixture; repository license not assigned"})
    manifest.write_text(json.dumps({"format": "elliot-corpus-v1",
                                    "label": "miniature_authored_mechanics_only",
                                    "documents": entries}, indent=2) + "\n")
    return manifest
