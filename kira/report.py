"""A durable Markdown summary of the books produced by a batch."""

from datetime import datetime, timezone
from html import escape
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional

REPORT_FILENAME = "batch_report.md"


def _text(value: Any) -> str:
    return escape(" ".join(str(value).splitlines())).replace("\\", "\\\\").replace("|", "\\|")


def _megabytes(book: dict) -> float:
    if book.get("size_bytes") is not None:
        return int(book["size_bytes"]) / 1_000_000
    return float(book.get("size_mb", 0))


def render_batch_report(
    results: List[Dict],
    failures: List[Dict],
    config: Dict[str, Any],
    warnings: Optional[List[str]] = None,
) -> str:
    """Render one row per final book or split part, with optional feature metadata."""
    warnings = list(warnings or [])
    rows = []
    total_pages = 0
    total_size = 0.0
    total_item_time = 0.0

    for result in results:
        if Path(str(result.get("output", ""))).suffix.lower() == ".zip":
            continue

        title = result.get("title", "—")
        status = result.get("status", "ok")
        label = "FALLBACK" if status == "fallback" else "OK"
        if result.get("resume_state") == "skipped" or status == "skipped":
            label = "SKIPPED"
        if status == "fallback":
            warnings.append(f"{title} gerou um CBZ de fallback.")
        action = result.get("size_guard_action")
        parts = result.get("output_parts") or []
        if action == "compressed":
            warnings.append(f"{title} teve os JPEGs recomprimidos.")
        elif action == "split":
            warnings.append(f"{title} foi dividido em {len(parts)} EPUBs.")

        item_time = float(result.get("time_seconds", 0))
        total_item_time += 0.0 if label == "SKIPPED" else item_time
        warned = result.get("size_warning", False)
        for index, book in enumerate(parts or [result]):
            file = Path(str(book.get("output", ""))).name or "—"
            pages = int(book.get("pages", 0))
            size = _megabytes(book)
            too_large = size > 200 or warned or book.get("size_warning", False)
            if too_large:
                warnings.append(f"{file} ({size:.2f} MB) tem um aviso de tamanho.")
            total_pages += pages
            total_size += size
            page_summary = str(pages)
            if index == 0 and result.get("skipped_ai_pages") is not None:
                scope = " no volume" if parts else ""
                page_summary += f" ({int(result['skipped_ai_pages'])} puladas{scope})"
            size_summary = f"⚠ **{size:.2f}**" if too_large else f"{size:.2f}"
            time_summary = f"{0.0 if label == 'SKIPPED' else item_time:.1f}" if index == 0 else "—"
            rows.append(f"| {_text(title)} | {page_summary} | {size_summary} | {time_summary} | {label} | {_text(file)} |")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = ["# Relatório do lote Kira", "", f"Gerado em {stamp}.", ""]
    for key, title in (
        ("model", "Modelo"), ("profile", "Perfil Kindle"), ("format", "Formato"),
        ("canvas", "Canvas"), ("auto_merge_mode", "Auto-merge"), ("device", "Dispositivo"), ("gpu", "GPU"),
    ):
        if config.get(key) is not None:
            value = config[key]
            if isinstance(value, bool):
                value = "Ativo" if value else "Desativado"
            lines.append(f"- **{title}** · {_text(value)}")
    total_time = float(config.get("elapsed_seconds", total_item_time))
    lines.extend([
        "", "## Resumo", "",
        f"- Livros na saída · {len(rows)}",
        f"- Páginas · {total_pages}",
        f"- Tamanho total · {total_size:.2f} MB",
        f"- Tempo total · {total_time:.1f} s",
        f"- Falhas · {len(failures)}",
        f"- Avisos · {len(warnings)}",
        "", "## Arquivos", "",
        "| Título | Páginas | Tamanho (MB) | Tempo (s) | Status | Arquivo |",
        "| --- | ---: | ---: | ---: | --- | --- |",
        *rows,
    ])
    if warnings:
        lines.extend(["", "## Avisos", "", *(f"- {_text(warning)}" for warning in warnings)])
    if failures:
        lines.extend([
            "", "## Falhas", "",
            *(f"- **{_text(failure['item'])}** · {_text(failure['error'])}" for failure in failures),
        ])
    return "\n".join(lines) + "\n"


def write_batch_report(
    output_dir: Path,
    results: List[Dict],
    failures: List[Dict],
    config: Dict[str, Any],
    warnings: Optional[List[str]] = None,
) -> Path:
    """Stage the complete report beside its destination and replace it atomically."""
    destination = Path(output_dir) / REPORT_FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = render_batch_report(results, failures, config, warnings)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, prefix=".batch_report-", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
