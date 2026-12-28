"""Read-only, CPU-only manga page inspector for human review of credits/extras."""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from kira.extractor import MangaExtractor, SUPPORTED_ARCHIVE_EXTS
from kira.utils import get_image_files, natural_sort_filenames
from kira.visual_audit import _read_ordered_images

REPORT_SCHEMA_VERSION = 1
DEFAULT_MIN_REPEATS = 2
DEFAULT_MIN_FOOTER_REPEATS = 3
DEFAULT_HAMMING_THRESHOLD = 6
DEFAULT_FOOTER_HAMMING_THRESHOLD = 10
SPREAD_ASPECT_RATIO = 1.2
FLAT_STD_IGNORE_DHASH = 10.0
BLANK_STD_THRESHOLD = 15.0
BLANK_PIXEL_RATIO_THRESHOLD = 0.97
QR_MAX_SIDE = 900
THUMB_MAX_SIDE = 240
SUSPICIOUS_FILENAME_TOKENS = (
    "credit",
    "credits",
    "recruit",
    "discord",
    "promo",
    "banner",
    "scanlator",
)


def dhash(gray: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) from a 2D grayscale image."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for value in diff.flatten():
        bits = (bits << 1) | int(bool(value))
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two integer hashes."""
    return (a ^ b).bit_count()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _decode_gray_and_bgr(data: bytes) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        with Image.open(io.BytesIO(data)) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return gray, bgr


def _thumbnail_data_uri(bgr: np.ndarray, max_side: int = THUMB_MAX_SIDE) -> str:
    h, w = bgr.shape[:2]
    scale = min(1.0, max_side / max(1, max(h, w)))
    if scale < 1.0:
        resized = cv2.resize(
            bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = bgr
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 72])
    if not ok:
        return ""
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _detect_qr_code(gray: np.ndarray) -> bool:
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return False
    scale = min(1.0, QR_MAX_SIDE / max(h, w))
    sample = (
        cv2.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else gray
    )
    detector = cv2.QRCodeDetector()
    try:
        decoded, points, _ = detector.detectAndDecode(sample)
        if decoded:
            return True
        if points is not None and len(points) > 0:
            # Confirm geometry is non-degenerate to avoid empty false hits.
            found, _ = detector.detect(sample)
            return bool(found)
    except cv2.error:
        return False
    return False


def _filename_tags(name: str) -> List[str]:
    stem = Path(name).stem.lower()
    return [token for token in SUSPICIOUS_FILENAME_TOKENS if token in stem]


def _is_protected_name(name: str) -> bool:
    return Path(name).stem.lower() == "0000_cover"


def _cluster_hashes(
    entries: Sequence[Dict[str, Any]],
    *,
    threshold: int,
    min_size: int,
    unique_page_count: bool = True,
) -> List[List[Dict[str, Any]]]:
    n = len(entries)
    if n < min_size:
        return []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        hi = entries[i]["hash"]
        for j in range(i + 1, n):
            if hamming_distance(hi, entries[j]["hash"]) <= threshold:
                union(i, j)

    groups: Dict[int, List[Dict[str, Any]]] = {}
    for idx, entry in enumerate(entries):
        groups.setdefault(find(idx), []).append(entry)

    result: List[List[Dict[str, Any]]] = []
    for members in groups.values():
        distinct = {m["index"] for m in members} if unique_page_count else set(range(len(members)))
        if len(distinct) >= min_size:
            members.sort(key=lambda m: (m["index"], m.get("part", "full")))
            result.append(members)
    result.sort(key=lambda grp: (grp[0]["index"], grp[0].get("part", "full")))
    return result


def _iter_source_pages(input_path: Path) -> Tuple[str, List[Tuple[str, bytes]]]:
    """Read (relative_name, raw_bytes) strictly read-only, cleaning temp extraction dirs."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    if input_path.is_dir():
        images = natural_sort_filenames(get_image_files(input_path, recursive=True))
        pages = [(img.relative_to(input_path).as_posix(), img.read_bytes()) for img in images]
        return "directory", pages

    suffix = input_path.suffix.lower()
    if suffix == ".epub":
        with zipfile.ZipFile(input_path) as archive:
            _spine, image_names, _image_map = _read_ordered_images(archive)
            pages = [(name, archive.read(name)) for name in image_names]
        return "epub", pages

    if suffix in SUPPORTED_ARCHIVE_EXTS:
        with tempfile.TemporaryDirectory(prefix="kira-inspect-") as temp_dir:
            extractor = MangaExtractor(temp_dir=Path(temp_dir))
            extracted_root, _ = extractor.extract(input_path)
            images = natural_sort_filenames(get_image_files(extracted_root, recursive=True))
            pages = [(img.relative_to(extracted_root).as_posix(), img.read_bytes()) for img in images]
        return "archive", pages

    raise ValueError(
        f"Unsupported input for inspect-pages: {input_path} "
        f"(expected directory, .epub, or one of {sorted(SUPPORTED_ARCHIVE_EXTS)})"
    )


def inspect_pages(
    input_path: Union[str, Path],
    *,
    min_repeats: int = DEFAULT_MIN_REPEATS,
    min_footer_repeats: int = DEFAULT_MIN_FOOTER_REPEATS,
    hamming_threshold: int = DEFAULT_HAMMING_THRESHOLD,
    footer_hamming_threshold: int = DEFAULT_FOOTER_HAMMING_THRESHOLD,
    include_thumbnails: bool = True,
) -> Tuple[Dict[str, Any], Dict[int, str]]:
    """Inspect pages read-only and return (report_dict, thumbnails_by_index)."""
    if min_repeats < 2:
        raise ValueError("min_repeats must be >= 2")
    if min_footer_repeats < 2:
        raise ValueError("min_footer_repeats must be >= 2")
    if hamming_threshold < 0 or footer_hamming_threshold < 0:
        raise ValueError("hamming thresholds must be >= 0")

    src = Path(input_path)
    input_type, raw_pages = _iter_source_pages(src)

    pages: List[Dict[str, Any]] = []
    thumbs: Dict[int, str] = {}
    full_hash_entries: List[Dict[str, Any]] = []
    half_and_full_entries: List[Dict[str, Any]] = []
    footer_entries: List[Dict[str, Any]] = []

    for index, (name, data) in enumerate(raw_pages, 1):
        gray, bgr = _decode_gray_and_bgr(data)
        height, width = gray.shape[:2]
        is_spread = width > height * SPREAD_ASPECT_RATIO
        protected = _is_protected_name(name)
        std_luma = float(np.std(gray))
        near_white_ratio = float(np.mean(gray >= 245))
        near_black_ratio = float(np.mean(gray <= 10))
        is_blank = (
            std_luma < BLANK_STD_THRESHOLD
            or near_white_ratio > BLANK_PIXEL_RATIO_THRESHOLD
            or near_black_ratio > BLANK_PIXEL_RATIO_THRESHOLD
        )
        has_qr = _detect_qr_code(gray)
        tags = _filename_tags(name)

        reasons: List[str] = []
        if has_qr:
            reasons.append("qr_code")
        if is_blank:
            reasons.append("blank_or_solid")

        page_record: Dict[str, Any] = {
            "index": index,
            "name": name,
            "sha256": _sha256_bytes(data),
            "width": int(width),
            "height": int(height),
            "is_spread": bool(is_spread),
            "protected": bool(protected),
            "reasons": reasons,
            "tags": tags,
            "clusters": [],
            "max_hamming": 0,
            "has_qr": bool(has_qr),
            "is_blank_or_solid": bool(is_blank),
            "std_luma": round(std_luma, 2),
            "near_white_ratio": round(near_white_ratio, 4),
            "near_black_ratio": round(near_black_ratio, 4),
            "part_signals": [],
            "approved_for_removal": False,
        }
        pages.append(page_record)

        if include_thumbnails:
            thumbs[index] = _thumbnail_data_uri(bgr)

        if std_luma >= FLAT_STD_IGNORE_DHASH:
            page_hash = dhash(gray)
            full_hash_entries.append({"index": index, "name": name, "part": "full", "hash": page_hash})
            if not is_spread:
                half_and_full_entries.append({"index": index, "name": name, "part": "full", "hash": page_hash})

        if is_spread and width >= 2:
            mid = width // 2
            for part_name, half in (("left", gray[:, :mid]), ("right", gray[:, mid:])):
                if float(np.std(half)) >= FLAT_STD_IGNORE_DHASH:
                    half_and_full_entries.append({
                        "index": index,
                        "name": name,
                        "part": part_name,
                        "hash": dhash(half),
                    })

        footer_start = int(round(height * 0.8))
        footer = gray[footer_start:, :]
        if footer.size > 0 and float(np.std(footer)) >= FLAT_STD_IGNORE_DHASH:
            footer_entries.append({
                "index": index,
                "name": name,
                "part": "footer",
                "hash": dhash(footer),
            })

    pages_by_index = {p["index"]: p for p in pages}
    clusters: List[Dict[str, Any]] = []

    def _register_clusters(
        groups: List[List[Dict[str, Any]]],
        kind: str,
        prefix: str,
        reason_label: str,
    ) -> None:
        for num, members in enumerate(groups, 1):
            cluster_id = f"{prefix}_{num:02d}"
            ref_hash = members[0]["hash"]
            max_dist = 0
            out_members = []
            for member in members:
                dist = hamming_distance(ref_hash, member["hash"])
                max_dist = max(max_dist, dist)
                page = pages_by_index[member["index"]]
                if reason_label not in page["reasons"]:
                    page["reasons"].append(reason_label)
                if cluster_id not in page["clusters"]:
                    page["clusters"].append(cluster_id)
                page["max_hamming"] = max(page["max_hamming"], dist)
                part = member.get("part", "full")
                if part in ("left", "right") and part not in page["part_signals"]:
                    page["part_signals"].append(part)
                out_members.append({
                    "index": member["index"],
                    "name": member["name"],
                    "part": part,
                    "hamming_to_ref": dist,
                    "protected": page["protected"],
                    "approved_for_removal": False,
                })
            clusters.append({
                "id": cluster_id,
                "kind": kind,
                "count": len(out_members),
                "max_hamming": max_dist,
                "members": out_members,
            })

    full_groups = _cluster_hashes(full_hash_entries, threshold=hamming_threshold, min_size=min_repeats)
    _register_clusters(full_groups, "repeat_full", "repeat_full", "repeat_full")

    # Spread-half detection: keep clusters that include at least one spread half
    # (pure full-page repeats are already reported under repeat_full).
    raw_half_groups = _cluster_hashes(
        half_and_full_entries, threshold=hamming_threshold, min_size=min_repeats
    )
    spread_half_groups = [
        grp for grp in raw_half_groups if any(m.get("part") in ("left", "right") for m in grp)
    ]
    _register_clusters(spread_half_groups, "repeat_half", "repeat_half", "repeat_half")

    # Footer 20% disclaimer detection: require min_footer_repeats distinct visual pages
    # (so repeated full-page credits do not inflate the footer count with a single extra page).
    full_cluster_by_index = {
        m["index"]: c["id"]
        for c in clusters
        if c["kind"] == "repeat_full"
        for m in c["members"]
    }
    raw_footer_groups = _cluster_hashes(
        footer_entries, threshold=footer_hamming_threshold, min_size=min_footer_repeats
    )
    footer_groups = [
        grp
        for grp in raw_footer_groups
        if len({full_cluster_by_index.get(m["index"], m["index"]) for m in grp}) >= min_footer_repeats
    ]
    _register_clusters(footer_groups, "repeat_footer", "repeat_footer", "repeat_footer")

    suspect_pages = [p for p in pages if p["reasons"]]
    protected_matches = [p for p in suspect_pages if p["protected"]]

    report: Dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "input": str(src.resolve()),
        "input_type": input_type,
        "page_count": len(pages),
        "parameters": {
            "min_repeats": min_repeats,
            "min_footer_repeats": min_footer_repeats,
            "hamming_threshold": hamming_threshold,
            "footer_hamming_threshold": footer_hamming_threshold,
        },
        "summary": {
            "clusters": len(clusters),
            "suspect_pages": len(suspect_pages),
            "protected_matches": len(protected_matches),
        },
        "clusters": clusters,
        "pages": pages,
    }
    return report, thumbs


def _render_review_html(report: Dict[str, Any], thumbs: Dict[int, str]) -> str:
    pages_by_index = {p["index"]: p for p in report["pages"]}
    parts: List[str] = [
        "<!DOCTYPE html>",
        "<html lang=\"pt-BR\">",
        "<head>",
        "<meta charset=\"utf-8\">",
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline';\">",
        "<title>Kira Page Inspection Review</title>",
        "<style>",
        "body{font-family:system-ui,-apple-system,sans-serif;background:#111;color:#eee;margin:24px;line-height:1.4;}",
        "h1,h2{margin:0 0 10px;} .meta{color:#bbb;margin-bottom:20px;font-size:14px;}",
        "section{background:#1b1b1b;border:1px solid #333;border-radius:8px;padding:16px;margin-bottom:18px;}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px;}",
        ".card{background:#242424;border:1px solid #3a3a3a;border-radius:6px;padding:8px;font-size:12px;}",
        ".card img{width:100%;height:auto;border-radius:4px;background:#000;display:block;margin-bottom:6px;}",
        ".badge{display:inline-block;padding:2px 6px;border-radius:4px;font-size:11px;margin:2px 2px 0 0;background:#3a3a3a;}",
        ".protected{background:#1f5f3a;color:#c9f7dc;} .qr{background:#664d03;color:#ffecb5;} .blank{background:#495057;color:#e9ecef;}",
        "</style>",
        "</head>",
        "<body>",
        "<h1>Kira Page Inspection Review</h1>",
        f"<div class=\"meta\">Entrada: <code>{html.escape(report['input'])}</code> · "
        f"Páginas: {report['page_count']} · Clusters: {report['summary']['clusters']} · "
        f"Suspeitas: {report['summary']['suspect_pages']} · "
        f"Protegidas: {report['summary']['protected_matches']} · "
        "<strong>Nenhuma página foi removida (approved_for_removal: false).</strong></div>",
    ]

    def _card(idx: int, label_extra: str = "") -> str:
        page = pages_by_index[idx]
        thumb = thumbs.get(idx, "")
        img_tag = f'<img src="{thumb}" alt="page {idx}">' if thumb else '<div style="height:120px;background:#000"></div>'
        badges = []
        if page["protected"]:
            badges.append('<span class="badge protected">PROTEGIDA</span>')
        for r in page["reasons"]:
            cls = "qr" if r == "qr_code" else ("blank" if r == "blank_or_solid" else "")
            badges.append(f'<span class="badge {cls}">{html.escape(r)}</span>')
        for tag in page["tags"]:
            badges.append(f'<span class="badge">tag:{html.escape(tag)}</span>')
        extra = f"<div>{html.escape(label_extra)}</div>" if label_extra else ""
        return (
            f'<div class="card">{img_tag}'
            f'<div><strong>#{idx}</strong> {html.escape(page["name"])}</div>'
            f'{extra}<div>{"".join(badges)}</div></div>'
        )

    for cluster in report["clusters"]:
        parts.append(
            f'<section><h2>{html.escape(cluster["id"])} ({html.escape(cluster["kind"])}) — '
            f'{cluster["count"]} ocorrência(s), Hamming máx. {cluster["max_hamming"]}</h2><div class="grid">'
        )
        for member in cluster["members"]:
            detail = f'parte={member["part"]} · d={member["hamming_to_ref"]}'
            parts.append(_card(member["index"], detail))
        parts.append("</div></section>")

    for title, pred in (
        ("QR Codes detectados", lambda p: p["has_qr"]),
        ("Páginas quase em branco / cor sólida", lambda p: p["is_blank_or_solid"]),
        ("Tags informativas de nome de arquivo", lambda p: bool(p["tags"]) and not p["reasons"]),
    ):
        matched = [p for p in report["pages"] if pred(p)]
        if matched:
            parts.append(f'<section><h2>{html.escape(title)} ({len(matched)})</h2><div class="grid">')
            for page in matched:
                parts.append(_card(page["index"], f'std={page["std_luma"]}'))
            parts.append("</div></section>")

    if not report["clusters"] and not report["summary"]["suspect_pages"]:
        parts.append("<section><h2>Nenhuma página suspeita encontrada.</h2></section>")

    parts.append("</body></html>\n")
    return "\n".join(parts)


def write_review_report(
    report: Dict[str, Any],
    thumbs: Dict[int, str],
    output_dir: Union[str, Path],
) -> Tuple[Path, Path]:
    """Persist report.json and offline self-contained review.html to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    html_path = out / "review.html"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    html_path.write_text(_render_review_html(report, thumbs), encoding="utf-8")
    return report_path, html_path


def _read_comicinfo_bytes(input_path: Path) -> Optional[bytes]:
    """Return ComicInfo.xml bytes from input dir/archive if present (read-only)."""
    if input_path.is_dir():
        for entry in input_path.iterdir():
            if entry.is_file() and entry.name.lower() == "comicinfo.xml":
                return entry.read_bytes()
        return None
    suffix = input_path.suffix.lower()
    if suffix in {".cbz", ".zip", ".epub"}:
        with zipfile.ZipFile(input_path) as archive:
            for info in archive.infolist():
                if not info.is_dir() and Path(info.filename).name.lower() == "comicinfo.xml":
                    return archive.read(info)
        return None
    if suffix in SUPPORTED_ARCHIVE_EXTS:
        with tempfile.TemporaryDirectory(prefix="kira-comicinfo-") as temp_dir:
            extractor = MangaExtractor(temp_dir=Path(temp_dir))
            extracted_root, _ = extractor.extract(input_path)
            for entry in extracted_root.rglob("*"):
                if entry.is_file() and entry.name.lower() == "comicinfo.xml":
                    return entry.read_bytes()
    return None


def apply_page_filter(
    input_path: Union[str, Path],
    report_path: Union[str, Path],
    output_path: Union[str, Path],
) -> Dict[str, Any]:
    """Create a clean CBZ copy omitting only explicitly approved pages from report.json.

    Never modifies or deletes input_path. Fails closed on overwrite attempts,
    hash/identity mismatches, or partial spread-half approvals.
    """
    import os

    src = Path(input_path).resolve()
    rep_path = Path(report_path).resolve()
    dst_raw = Path(output_path)

    if not src.exists():
        raise FileNotFoundError(f"Input path not found: {src}")
    if not rep_path.is_file():
        raise FileNotFoundError(f"Inspection report not found: {rep_path}")

    if dst_raw.suffix.lower() == ".cbz":
        target_cbz = dst_raw.resolve()
    else:
        target_dir = dst_raw.resolve()
        target_cbz = target_dir / f"{src.stem}_clean.cbz"

    # Anti-overwrite guards: never write onto or inside the original input.
    if target_cbz == src or (dst_raw.exists() and dst_raw.resolve() == src):
        raise ValueError(f"Refusing to overwrite input path in place: {target_cbz}")
    if src.is_dir() and target_cbz.is_relative_to(src):
        raise ValueError(f"Output path must be outside the input directory: {target_cbz}")

    try:
        report = json.loads(rep_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid report JSON {rep_path}: {exc}") from exc

    if not isinstance(report, dict) or report.get("schema_version") != REPORT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported report schema_version {report.get('schema_version')!r}; "
            f"expected {REPORT_SCHEMA_VERSION}"
        )

    report_pages = report.get("pages")
    if not isinstance(report_pages, list):
        raise ValueError("Report is missing a valid 'pages' list.")

    # Gather explicit removals strictly requiring boolean True.
    remove_by_index: Dict[int, str] = {}
    for entry in report_pages:
        if entry.get("approved_for_removal") is True:
            idx = int(entry["index"])
            remove_by_index[idx] = str(entry["name"])

    for cluster in report.get("clusters") or []:
        for member in cluster.get("members") or []:
            if member.get("approved_for_removal") is True:
                part = member.get("part", "full")
                if part in ("left", "right"):
                    raise ValueError(
                        f"Partial spread removal is not supported automatically for "
                        f"#{member.get('index')} ({member.get('name')}, part={part}). "
                        "Approve the full page in report['pages'] or split manually."
                    )
                idx = int(member["index"])
                remove_by_index[idx] = str(member["name"])

    # Read source read-only and verify exact count, order/name, and SHA-256 identity.
    _input_type, raw_pages = _iter_source_pages(src)
    if len(raw_pages) != len(report_pages) or len(raw_pages) != int(report.get("page_count", len(report_pages))):
        raise ValueError(
            f"Input page count changed since inspection "
            f"(expected {report.get('page_count')}, found {len(raw_pages)})."
        )

    for (actual_name, actual_bytes), expected in zip(raw_pages, report_pages):
        expected_name = str(expected.get("name", ""))
        expected_sha = str(expected.get("sha256", "")).lower()
        actual_sha = _sha256_bytes(actual_bytes)
        if actual_name != expected_name or actual_sha != expected_sha:
            raise ValueError(
                f"Page mismatch at index {expected.get('index')}: "
                f"expected ({expected_name!r}, {expected_sha[:12]}...), "
                f"found ({actual_name!r}, {actual_sha[:12]}...). Refusing to filter modified input."
            )

    comicinfo = _read_comicinfo_bytes(src)
    kept: List[Tuple[str, bytes]] = []
    removed: List[Dict[str, Any]] = []
    for index, (name, data) in enumerate(raw_pages, 1):
        if index in remove_by_index:
            removed.append({"index": index, "name": name})
        else:
            kept.append((name, data))

    if not kept:
        raise ValueError("Refusing to create an empty CBZ: all pages were marked for removal.")

    target_cbz.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_cbz.stem}.", suffix=".cbz.tmp", dir=target_cbz.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as archive:
            if comicinfo is not None:
                archive.writestr("ComicInfo.xml", comicinfo)
            for name, data in kept:
                archive.writestr(name, data)
        os.replace(tmp_path, target_cbz)
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "input": str(src),
        "output": str(target_cbz),
        "total_pages": len(raw_pages),
        "kept_pages": len(kept),
        "removed_pages": len(removed),
        "removed": removed,
        "preserved_comicinfo": comicinfo is not None,
    }
