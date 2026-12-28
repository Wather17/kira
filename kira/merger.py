import functools
import importlib.resources
import inspect
import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import yaml
from tqdm import tqdm

from kira.extractor import MangaExtractor
from kira.utils import SUPPORTED_ARCHIVE_EXTS, create_cbz_archive, get_image_files, natural_sort_filenames

# Default pre-set mapping for Attack on Titan (Shingeki no Kyojin) - Volumes 1 to 34 (Chapters 1 to 139)
AOT_VOLUME_MAPPING: Dict[int, List[int]] = {
    1: [1, 2, 3, 4],
    2: [5, 6, 7, 8, 9],
    3: [10, 11, 12, 13],
    4: [14, 15, 16, 17, 18],
    5: [19, 20, 21, 22],
    6: [23, 24, 25, 26],
    7: [27, 28, 29, 30],
    8: [31, 32, 33, 34],
    9: [35, 36, 37, 38],
    10: [39, 40, 41, 42],
    11: [43, 44, 45, 46],
    12: [47, 48, 49, 50],
    13: [51, 52, 53, 54],
    14: [55, 56, 57, 58],
    15: [59, 60, 61, 62],
    16: [63, 64, 65, 66],
    17: [67, 68, 69, 70],
    18: [71, 72, 73, 74],
    19: [75, 76, 77, 78],
    20: [79, 80, 81, 82],
    21: [83, 84, 85, 86],
    22: [87, 88, 89, 90],
    23: [91, 92, 93, 94],
    24: [95, 96, 97, 98],
    25: [99, 100, 101, 102],
    26: [103, 104, 105, 106],
    27: [107, 108, 109, 110],
    28: [111, 112, 113, 114],
    29: [115, 116, 117, 118],
    30: [119, 120, 121, 122],
    31: [123, 124, 125, 126],
    32: [127, 128, 129, 130],
    33: [131, 132, 133, 134],
    34: [135, 136, 137, 138, 139],
}


def auto_detect_manga_title(chapters_dir: Union[str, Path]) -> str:
    """Automatically detect manga series title from directory name or chapter filenames."""
    path = Path(chapters_dir).resolve()
    generic_names = {"chapters", "chapter", "capitulos", "input", "inputs", "manga", "mangas", "raw", "temp", "cbz", "zip", "scratch"}
    
    # 1. Check folder name first
    dir_name = path.name
    if dir_name.lower() not in generic_names and not dir_name.isdigit():
        clean_dir = re.sub(r"\[.*?\]|\(.*?\)", "", dir_name)
        clean_dir = re.sub(r"[_\.]+", " ", clean_dir).strip()
        if len(clean_dir) > 1:
            return clean_dir

    # 2. Check chapter files inside directory
    try:
        sample_files = [f for f in path.iterdir() if f.is_file() or f.is_dir()][:5]
        for f in sample_files:
            raw_name = f.stem
            clean = re.sub(r"\[.*?\]|\(.*?\)", "", raw_name)
            
            # Format: "Ch. 1 - Attack on Titan"
            m_after = re.search(r"(?:ch|chapter|cap)[\s_\-\.]*\d+[\s_\-\.]*[-–—][\s_\-\.]*(.+)", clean, re.IGNORECASE)
            if m_after:
                title_cand = m_after.group(1).strip()
                if title_cand:
                    return re.sub(r"[_\.]+", " ", title_cand).strip()
                    
            # Format: "Death_Note_Ch_01" or "Monster - Chapter 12"
            clean = re.sub(r"(?:[\s_\-\.]*(?:ch|chapter|cap|capitulo|c|vol|volume)[\s_\-\.]*\d+.*)", "", clean, flags=re.IGNORECASE)
            clean = re.sub(r"^(?:unofficial|raw|scan)[\s_\-\.]*", "", clean, flags=re.IGNORECASE)
            clean = re.sub(r"[_\.]+", " ", clean).strip()
            if len(clean) > 2:
                return clean
    except Exception:
        pass

    return "Manga"


def _normalize_catalog_title(title: str) -> str:
    """Normalize manga title for case-, punctuation-, and underscore-insensitive lookup."""
    if not title:
        return ""
    cleaned = title.lower().replace("_", " ").replace("-", " ")
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


@functools.lru_cache(maxsize=1)
def _load_builtin_catalog_index() -> Dict[str, Dict[int, List[int]]]:
    """Load and index the packaged local JSON catalog once per process."""
    index: Dict[str, Dict[int, List[int]]] = {}
    try:
        mappings_dir = importlib.resources.files("kira").joinpath("data", "mappings")
        entries = sorted(
            (entry for entry in mappings_dir.iterdir() if entry.name.endswith(".json")),
            key=lambda entry: entry.name,
        )
    except Exception:
        return index

    for entry in entries:
        try:
            payload = json.loads(entry.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        candidates = [payload.get("title", "")]
        aliases = payload.get("aliases") or []
        if isinstance(aliases, list):
            candidates.extend(aliases)
        normalized_candidates = {
            _normalize_catalog_title(str(candidate))
            for candidate in candidates
            if candidate
        }
        volumes = payload.get("volumes")
        if not isinstance(volumes, dict):
            continue
        try:
            volume_map = {
                int(vol_key): [int(ch) for ch in ch_list]
                for vol_key, ch_list in sorted(volumes.items(), key=lambda kv: int(kv[0]))
            }
        except Exception:
            continue
        for normalized_name in normalized_candidates:
            if normalized_name and normalized_name not in index:
                index[normalized_name] = volume_map
    return index


def load_builtin_mapping(manga_title: str) -> Optional[Dict[int, List[int]]]:
    """Load an official volume-to-chapter mapping from the packaged local JSON catalog."""
    normalized_query = _normalize_catalog_title(manga_title)
    if not normalized_query:
        return None

    cached = _load_builtin_catalog_index().get(normalized_query)
    if cached is None:
        return None
    return {vol: list(chs) for vol, chs in cached.items()}


_CHAPTER_SEPARATORS = r"[\s_\-.]*"
_CHAPTER_PREFIX = rf"(?<![^\W_])(?:chapter|cap[ií]tulo|ch|cap|c){_CHAPTER_SEPARATORS}"
_CHAPTER_NAME = re.compile(rf"{_CHAPTER_PREFIX}\d", re.IGNORECASE)


def has_chapter_prefix(name: str) -> bool:
    """Require a chapter marker delimited from the preceding word."""
    return _CHAPTER_NAME.search(name) is not None


def discover_chapter_items(chapters_dir: Union[str, Path]) -> List[Path]:
    """Discover local chapter archives or image folders in natural order."""
    chapters_path = Path(chapters_dir).resolve()
    if not chapters_path.is_dir():
        return []

    found: List[Path] = []

    def _collect(directory: Path) -> None:
        for entry in directory.iterdir():
            if entry.name.startswith("."):
                continue
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_ARCHIVE_EXTS:
                found.append(entry)
            elif entry.is_dir():
                if get_image_files(entry, recursive=False):
                    found.append(entry)
                else:
                    _collect(entry)

    _collect(chapters_path)
    return natural_sort_filenames(found)


def estimate_chapters_per_volume(
    meta: Optional[Dict[str, Any]],
    total_local_chapters: int,
) -> Optional[int]:
    """Estimate chapters per volume from AniList/Jikan metadata (opt-in fallback only)."""
    if not isinstance(meta, dict):
        return None
    volumes = meta.get("volumes")
    if not isinstance(volumes, int) or isinstance(volumes, bool) or volumes <= 0:
        return None
    chapters = meta.get("chapters")
    if isinstance(chapters, int) and not isinstance(chapters, bool) and chapters > 0:
        return max(1, round(chapters / volumes))
    if total_local_chapters > 0:
        return max(1, math.ceil(total_local_chapters / volumes))
    return None


class VolumeMerger:
    """Combines individual chapter files/folders into official Volume CBZ archives."""

    def __init__(self, manga_title: Optional[str] = None):
        self.manga_title = manga_title
        self.last_mapping: Dict[int, List[int]] = {}
        self.last_plan: List[Dict[str, Any]] = []
        self.last_audit: Dict[str, Any] = {"matched_by_volume": {}, "missing_by_volume": {}, "orphan_files": []}
        self.last_warnings: List[str] = []
        self.last_mapping_source: Optional[str] = None


    def load_mapping(self, mapping_source: Union[str, Path, Dict]) -> Dict[int, List[int]]:
        """
        Load chapter-to-volume mapping from JSON file, YAML file, or dictionary.
        Format: { 1: [1, 2, 3, 4], 2: [5, 6, 7, 8, 9], ... }
        """
        if isinstance(mapping_source, dict):
            raw_dict = mapping_source
        else:
            mapping_path = Path(mapping_source)
            if not mapping_path.exists():
                raise FileNotFoundError(f"Mapping file not found: {mapping_path}")

            content = mapping_path.read_text(encoding='utf-8')
            if mapping_path.suffix.lower() in ('.yaml', '.yml'):
                raw_dict = yaml.safe_load(content)
            else:
                raw_dict = json.loads(content)

        if not isinstance(raw_dict, dict):
            raise ValueError(f"Invalid volume mapping format: expected object/dict, got {type(raw_dict).__name__}")
        normalized: Dict[int, List[int]] = {}
        for k, v in raw_dict.items():
            if not isinstance(v, (list, tuple)) or any(isinstance(c, bool) for c in v):
                raise ValueError(f"Invalid chapter list for volume {k!r}: expected list of chapter numbers")
            normalized[int(k)] = [int(c) for c in v]
        return normalized

    def find_chapter_files(self, chapters_dir: Path, chapter_num: Union[int, float]) -> List[Path]:
        """Locate file(s) or folder(s) matching chapter number (e.g. 'Ch. 1', 'ch_01', 'Ch. 13.5', '#013', '(013)').

        Only explicit chapter markers match (ch/chapter/cap/capitulo prefix or '#'/'()' format);
        loose numbers ('Vol_1', '0001.jpg', 'Volume 2') never match as chapters.
        """
        candidates = [
            entry for entry in chapters_dir.rglob("*")
            if entry.is_dir() or (entry.is_file() and entry.suffix.lower() in SUPPORTED_ARCHIVE_EXTS)
        ]
        return self._match_chapter(natural_sort_filenames(candidates), chapter_num)

    @staticmethod
    def _match_chapter(candidates: List[Path], chapter_num: Union[int, float]) -> List[Path]:
        number = rf"0*{re.escape(str(chapter_num))}(?!\d)"
        pattern = re.compile(
            rf"(?:{_CHAPTER_PREFIX}|#{_CHAPTER_SEPARATORS}){number}"
            rf"|\({_CHAPTER_SEPARATORS}{number}{_CHAPTER_SEPARATORS}\)"
            rf"|\[{_CHAPTER_SEPARATORS}{number}{_CHAPTER_SEPARATORS}\]",
            re.IGNORECASE,
        )
        return [item for item in candidates if pattern.search(item.name)]

    def audit_mapping(self, chapters_dir: Union[str, Path], vol_map: Dict[int, List[int]]) -> Dict[str, Any]:
        """Find the local files, in-range gaps, and unassigned chapter inputs."""
        candidates = discover_chapter_items(chapters_dir)
        chapter_matches = {
            chapter: self._match_chapter(candidates, chapter)
            for chapter in {chapter for chapters in vol_map.values() for chapter in chapters}
        }
        available = [chapter for chapter, files in chapter_matches.items() if files]
        matched_by_volume = {}
        missing_by_volume = {}
        assigned = set()
        if available:
            first, last = min(available), max(available)
            for volume, chapters in vol_map.items():
                matched = list(dict.fromkeys(file for chapter in chapters for file in chapter_matches[chapter]))
                if matched:
                    matched_by_volume[volume] = matched
                    assigned.update(matched)
                    missing = [chapter for chapter in chapters if first <= chapter <= last and not chapter_matches[chapter]]
                    if missing:
                        missing_by_volume[volume] = missing
        return {
            "matched_by_volume": matched_by_volume,
            "missing_by_volume": missing_by_volume,
            "orphan_files": [file for file in candidates if file not in assigned],
        }

    def merge_chapter_group(
        self,
        volume_num: int,
        chapter_paths: List[Path],
        output_dir: Union[str, Path],
        verbose: bool = True,
        meta: Optional[Dict[str, Any]] = None,
        vol_covers: Optional[Dict[int, str]] = None,
    ) -> Optional[Path]:
        """
        Merge an ordered list of chapter files/folders into a single Volume CBZ archive.

        Supports arbitrary chapter filenames (used by both official mapping and chunk modes).
        """
        if not chapter_paths:
            if verbose:
                print(f"[Kira Merger] Skipping Volume {volume_num:02d}: No matching chapter files found.")
            return None

        if not self.manga_title:
            self.manga_title = auto_detect_manga_title(chapter_paths[0].parent)

        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        from kira.utils import get_safe_temp_dir
        vol_temp = get_safe_temp_dir(f"vol_{volume_num:02d}")

        try:
            extractor = MangaExtractor(temp_dir=vol_temp / "extracted")
            pages_dir = vol_temp / "pages"
            pages_dir.mkdir()
            global_page_idx = 1
            found_chapters = 0

            for ch_file in chapter_paths:
                found_chapters += 1
                _, ch_images = extractor.extract(ch_file)

                # Copy images to volume temp dir with ordered sequential names
                for img_path in ch_images:
                    ext = img_path.suffix.lower()
                    target_name = f"page_{global_page_idx:04d}{ext}"
                    shutil.copy2(img_path, pages_dir / target_name)
                    global_page_idx += 1

            if global_page_idx == 1:
                if verbose:
                    print(f"[Kira Merger] Skipping Volume {volume_num:02d}: No images found in chapters.")
                return None

            # Apply commercial Kindle metadata and cover optimization before archiving
            from kira.metadata import optimize_volume_structure
            from kira.providers import OnlineMangaProvider

            if meta is None:
                meta = OnlineMangaProvider.search_manga_metadata(self.manga_title)
            author = meta.get("author", "Unknown") if meta else "Unknown"

            # Fetch official volume cover if available
            if vol_covers is None:
                vol_covers = OnlineMangaProvider.fetch_volume_covers(self.manga_title)
            cover_url = vol_covers.get(volume_num) or (meta.get("cover_url") if (meta and volume_num == 1) else None)

            cover_file = None
            if cover_url:
                cover_file = pages_dir / "0000_cover.jpg"
                OnlineMangaProvider.download_image(cover_url, cover_file)

            optimize_volume_structure(
                pages_dir,
                series_name=self.manga_title,
                volume_number=volume_num,
                author=author,
                custom_cover=cover_file if (cover_file and cover_file.exists()) else None
            )

            vol_name = f"{self.manga_title}_Vol_{volume_num:02d}.cbz"
            output_cbz = out_path / vol_name
            res = create_cbz_archive(pages_dir, output_cbz)

            if verbose:
                print(f"[Kira Merger] Created {vol_name} ({global_page_idx - 1} pages from {found_chapters} chapters)")
            return res

        finally:
            shutil.rmtree(vol_temp, ignore_errors=True)

    def merge_volume(
        self,
        volume_num: int,
        chapter_nums: List[int],
        chapters_dir: Union[str, Path],
        output_dir: Union[str, Path],
        verbose: bool = True,
        meta: Optional[Dict[str, Any]] = None,
        vol_covers: Optional[Dict[int, str]] = None,
    ) -> Optional[Path]:
        """
        Merge a set of chapter files/folders into a single volume CBZ archive.

        `meta` and `vol_covers` are resolved once by `merge_all_volumes` and shared
        across volumes; when omitted, they are resolved internally (single-volume path).
        """
        chapters_path = Path(chapters_dir).resolve()
        chapter_paths: List[Path] = []
        for ch_num in chapter_nums:
            chapter_paths.extend(self.find_chapter_files(chapters_path, ch_num))

        return self.merge_chapter_group(
            volume_num=volume_num,
            chapter_paths=chapter_paths,
            output_dir=output_dir,
            verbose=verbose,
            meta=meta,
            vol_covers=vol_covers,
        )

    @staticmethod
    def _call_provider(func, title: str, metadata: Optional[dict], **options):
        try:
            params = inspect.signature(func).parameters
        except (TypeError, ValueError):
            params = {}
        kwargs = {key: value for key, value in options.items() if key in params}
        if "meta" in params:
            kwargs["meta"] = metadata
        return func(title, **kwargs)

    def _group_volumes(
        self,
        chapters_root: Path,
        mapping: Optional[Union[Dict[int, List[int]], str, Path]],
        mode: str,
        chapters_per_volume: int,
        allow_estimated_fallback: bool,
        strict_chapters: bool,
        *,
        plan_only: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Optional[dict]]:
        from kira.providers import OnlineMangaProvider

        if mode not in {"official", "chunks"}:
            raise ValueError(f"Invalid merge mode: {mode!r}. Expected 'official' or 'chunks'.")
        if chapters_per_volume < 0 or (mode == "chunks" and not chapters_per_volume):
            raise ValueError("chapters_per_volume must be > 0 in chunks mode and >= 0 otherwise.")

        self.last_plan = []
        self.last_mapping = {}
        self.last_mapping_source = None
        self.last_audit = {"matched_by_volume": {}, "missing_by_volume": {}, "orphan_files": []}
        self.last_warnings = []
        if not self.manga_title:
            self.manga_title = auto_detect_manga_title(chapters_root)

        if mode == "chunks":
            volume_map, source = {}, "chunks"
        elif mapping is not None:
            volume_map, source = self.load_mapping(mapping), "custom"
        else:
            volume_map, source = load_builtin_mapping(self.manga_title) or {}, "builtin_catalog"

        lookup_mapping = mode == "official" and not volume_map and mapping is None
        meta = None
        if not plan_only or lookup_mapping:
            try:
                meta = OnlineMangaProvider.search_manga_metadata(self.manga_title)
            except Exception as exc:
                print(f"[Kira Merger] Warning: metadata lookup failed for '{self.manga_title}': {exc}")

        if lookup_mapping:
            fetched = self._call_provider(
                OnlineMangaProvider.fetch_volume_chapter_mapping, self.manga_title, meta, with_source=True,
            )
            if isinstance(fetched, tuple):
                volume_map, source = fetched
            else:
                volume_map, source = fetched or {}, "mangadex"

        if volume_map:
            self.last_mapping = self.load_mapping(volume_map)
            self.last_audit = self.audit_mapping(chapters_root, self.last_mapping)
            groups = list(self.last_audit["matched_by_volume"].items())
            for volume, missing in self.last_audit["missing_by_volume"].items():
                self.last_warnings.append(f"Missing chapters in volume {volume:02d}: {', '.join(map(str, missing))}")
            orphans = self.last_audit["orphan_files"]
            if orphans:
                names = ", ".join(str(path.relative_to(chapters_root)) for path in orphans)
                self.last_warnings.append(f"Orphan chapter files: {names}")
        else:
            candidates = discover_chapter_items(chapters_root)
            chunk_size = chapters_per_volume if mode == "chunks" or lookup_mapping else 0
            if lookup_mapping and chunk_size:
                source = "chunks"
                print(f"[Kira Merger] Warning: Falling back to fixed chunks of {chunk_size} chapters per volume.")
            elif lookup_mapping and allow_estimated_fallback:
                chunk_size = estimate_chapters_per_volume(meta, len(candidates))
                source = "estimated"
                if chunk_size:
                    print(f"[Kira Merger] Warning: Using estimated grouping of ~{chunk_size} chapters per volume.")
            groups = [
                (index, candidates[offset:offset + chunk_size])
                for index, offset in enumerate(range(0, len(candidates), chunk_size), 1)
            ] if chunk_size else []
            self.last_audit["matched_by_volume"] = dict(groups)

        self.last_mapping_source = source if groups else None
        if strict_chapters and self.last_warnings:
            raise ValueError("\n".join(self.last_warnings))
        plan = [
            {
                "volume": volume,
                "output": f"{self.manga_title}_Vol_{volume:02d}",
                "chapters": [path.relative_to(chapters_root).as_posix() for path in chapters],
            }
            for volume, chapters in groups
        ]
        return plan, meta

    def plan_volumes(
        self,
        chapters_dir: Union[str, Path],
        mapping: Optional[Union[Dict[int, List[int]], str, Path]] = None,
        mode: str = "official",
        chapters_per_volume: int = 0,
        allow_estimated_fallback: bool = False,
        strict_chapters: bool = False,
    ) -> List[Dict[str, Any]]:
        root = Path(chapters_dir).resolve()
        plan, _ = self._group_volumes(
            root, mapping, mode, chapters_per_volume, allow_estimated_fallback, strict_chapters, plan_only=True,
        )
        self.last_plan = plan
        return plan

    def merge_all_volumes(
        self,
        chapters_dir: Union[str, Path],
        output_dir: Union[str, Path],
        mapping: Optional[Union[Dict[int, List[int]], str, Path]] = None,
        mode: str = "official",
        chapters_per_volume: int = 0,
        allow_estimated_fallback: bool = False,
        strict_chapters: bool = False,
    ) -> List[Path]:
        """Merge according to official division or chapter chunks, auditing the mapping first."""
        from kira.providers import OnlineMangaProvider

        root = Path(chapters_dir).resolve()
        plan, meta = self._group_volumes(
            root, mapping, mode, chapters_per_volume, allow_estimated_fallback, strict_chapters,
        )
        for warning in self.last_warnings:
            print(f"[Kira Merger] Warning: {warning}")
        if not plan:
            return []

        try:
            covers = self._call_provider(OnlineMangaProvider.fetch_volume_covers, self.manga_title, meta) or {}
        except Exception as exc:
            print(f"[Kira Merger] Warning: volume covers lookup failed for '{self.manga_title}': {exc}")
            covers = {}

        output_files = []
        with tqdm(plan, desc="Merging Volumes", unit="vol") as progress:
            for item in progress:
                volume = item["volume"]
                progress.set_postfix_str(f"Vol {volume:02d}")
                cbz = self.merge_chapter_group(
                    volume, [root / path for path in item["chapters"]], output_dir,
                    verbose=False, meta=meta or {}, vol_covers=covers,
                )
                if cbz:
                    output_files.append(cbz)
                    self.last_plan.append(item)
        print(f"[Kira Merger] Successfully merged {len(output_files)} volumes for '{self.manga_title}'.")
        return output_files
