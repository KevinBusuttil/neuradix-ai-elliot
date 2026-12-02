"""Prepare pinned local corpus files without downloading or executing content."""

import hashlib
import json
from pathlib import Path
import tempfile

from .data import MAX_DOCUMENT, load_corpus
from .engine import finite_json


def relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("recipe paths must be relative POSIX paths")
    path = Path(value)
    if path.is_absolute() or any(part in ("..", ".") for part in value.split("/")):
        raise ValueError("recipe path escapes its root")
    return path


def prepare(recipe_path, source_root, output):
    recipe_path, source_root, output = Path(recipe_path), Path(source_root).resolve(), Path(output).resolve()
    with recipe_path.open("rb") as handle:
        raw = handle.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("recipe exceeds 1 MiB")
    recipe = json.loads(raw)
    if not isinstance(recipe, dict) or recipe.get("format") != "elliot-local-corpus-recipe-v1":
        raise ValueError("unknown corpus recipe")
    if output.exists():
        raise ValueError("corpus output already exists; choose a fresh directory")
    documents, notices = recipe.get("documents"), recipe.get("notices")
    if not isinstance(documents, list) or not 3 <= len(documents) <= 128:
        raise ValueError("recipe needs 3..128 documents")
    if not isinstance(notices, list) or not 1 <= len(notices) <= 16:
        raise ValueError("recipe requires 1..16 preserved notice files")
    if not isinstance(recipe.get("label"), str) or not recipe["label"].strip():
        raise ValueError("recipe requires a label")
    entries, seen, total = [], set(), 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="elliot-corpus-", dir=output.parent) as temp:
        staging = Path(temp) / "prepared"
        staging.mkdir()
        for is_document, collection in ((True, documents), (False, notices)):
            for entry in collection:
                required = {"path", "sha256", "source", "license", "domain", "split"} if is_document else {"path", "sha256"}
                if not isinstance(entry, dict) or not required <= entry.keys():
                    raise ValueError("recipe entry is missing required fields")
                path = relative_path(entry["path"])
                if str(path) in seen:
                    raise ValueError("duplicate recipe path")
                seen.add(str(path))
                source = (source_root / path).resolve()
                if not source.is_relative_to(source_root):
                    raise ValueError("source symlink escapes supplied root")
                with source.open("rb") as handle:
                    data = handle.read(MAX_DOCUMENT + 1)
                total += len(data)
                if len(data) > MAX_DOCUMENT or total > 32 * 1024 * 1024:
                    raise ValueError("corpus preparation exceeds bounded size limits")
                data.decode("utf-8")
                digest = hashlib.sha256(data).hexdigest()
                if digest != entry["sha256"]:
                    raise ValueError(f"source hash mismatch: {path}")
                destination = staging / ("documents" if is_document else "notices") / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
                if is_document:
                    entries.append({"id": entry.get("id", path.as_posix()),
                                    "path": destination.relative_to(staging).as_posix(),
                                    "sha256": digest, "source": entry["source"],
                                    "license": entry["license"], "domain": entry["domain"], "split": entry["split"]})
        attribution = recipe.get("attribution", "")
        if not isinstance(attribution, str) or not attribution.strip():
            raise ValueError("recipe requires an attribution and modification statement")
        (staging / "ATTRIBUTION.txt").write_text(attribution + "\n", encoding="utf-8")
        finite_json(staging / "manifest.json", {"format": "elliot-corpus-v1", "label": recipe["label"],
                    "documents": entries, "recipe_sha256": hashlib.sha256(raw).hexdigest(),
                    "notices": [str(Path("notices") / relative_path(e["path"])) for e in notices]})
        corpus = load_corpus(staging / "manifest.json")
        finite_json(staging / "preparation.json", {"format": "elliot-corpus-preparation-v1",
                    "recipe_sha256": hashlib.sha256(raw).hexdigest(), "corpus_sha256": corpus.sha256,
                    "document_count": len(entries), "copied_bytes_including_notices": total,
                    "transformation": "byte-identical selected source files; document-level split; no execution"})
        # Rename only after every hash, path and manifest check succeeds.
        staging.rename(output)
    return output / "manifest.json"
