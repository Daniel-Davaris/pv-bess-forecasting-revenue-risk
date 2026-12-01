from pathlib import Path

def storage_path(value: Path | str) -> Path:

    text = str(value)
    if "://" in text or text.lower().startswith("s3:"):
        raise ValueError("Use a local filesystem path; remote storage is no longer supported")
    return Path(value).expanduser()

def save_figure(figure, destination: Path | str, *, dpi=300) -> Path:
    destination = storage_path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image_format = destination.suffix.lstrip(".") or "png"
    figure.savefig(destination, format=image_format, dpi=dpi)
    return destination
