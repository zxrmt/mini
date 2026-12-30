from pathlib import Path


def write_text_atomically(path: Path, text: str) -> None:
    """Readers never see half a file, and a writer that is killed leaves the previous version intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.is_file():  # e.g. /dev/null
        path.write_text(text)
        return
    target = path.resolve()
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(text)
    temporary.replace(target)
