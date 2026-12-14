import re
import time
import requests
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import shutil


class OnlineMangaProvider:
    """Fetches official manga metadata, volume-to-chapter breakdown, and covers with robust retries & fallbacks."""

    ANILIST_URL = "https://graphql.anilist.co"
    MANGADEX_URL = "https://api.mangadex.org"
    JIKAN_URL = "https://api.jikan.moe/v4"
    WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
    HEADERS = {
        "User-Agent": "KiraMangaPipeline/1.0 (https://github.com/Wather17/kira; contact: dev@kira)",
        "Accept": "application/json"
    }

    @classmethod
    def _request_with_retry(cls, method: str, url: str, **kwargs) -> Optional[requests.Response]:
        """Execute HTTP request with exponential backoff and timeout handling."""
        kwargs.setdefault("headers", cls.HEADERS)
        kwargs.setdefault("timeout", 15)
        
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                res = requests.request(method, url, **kwargs)
                if res.status_code == 200:
                    return res
                elif res.status_code == 429:
                    # Rate limit hit -> back off
                    wait = 2.0 * attempt
                    time.sleep(wait)
                elif res.status_code in (500, 502, 503, 504):
                    time.sleep(1.0 * attempt)
                else:
                    return res
            except (requests.exceptions.RequestException, requests.exceptions.Timeout):
                if attempt < max_retries:
                    time.sleep(1.5 * attempt)
        return None

    @classmethod
    def search_manga_metadata(cls, manga_title: str) -> Optional[Dict[str, Any]]:
        """Query AniList (primary) or Jikan/MAL (fallback) for official title, author, description, and cover URL."""
        # 1. Primary: AniList GraphQL API
        query = """
        query ($search: String) {
          Media(search: $search, type: MANGA) {
            id
            idMal
            title {
              english
              romaji
              native
            }
            volumes
            chapters
            description(asHtml: false)
            coverImage {
              extraLarge
              large
            }
            staff {
              edges {
                role
                node {
                  name {
                    full
                  }
                }
              }
            }
          }
        }
        """
        try:
            res = cls._request_with_retry("POST", cls.ANILIST_URL, json={"query": query, "variables": {"search": manga_title}})
            if res and res.status_code == 200:
                data = res.json().get("data", {}).get("Media")
                if data:
                    author = "Unknown"
                    staff_edges = data.get("staff", {}).get("edges", [])
                    for edge in staff_edges:
                        role = edge.get("role", "").lower()
                        if "story" in role or "art" in role or "original" in role:
                            author = edge.get("node", {}).get("name", {}).get("full", "Unknown")
                            break
                    if author == "Unknown" and staff_edges:
                        author = staff_edges[0].get("node", {}).get("name", {}).get("full", "Unknown")

                    title_dict = data.get("title", {})
                    official_title = title_dict.get("english") or title_dict.get("romaji") or manga_title

                    return {
                        "id": data.get("id"),
                        "source": "anilist",
                        "anilist_id": data.get("id"),
                        "mal_id": data.get("idMal"),
                        "title": official_title,
                        "romaji": title_dict.get("romaji"),
                        "author": author,
                        "description": data.get("description", ""),
                        "volumes": data.get("volumes"),
                        "chapters": data.get("chapters"),
                        "cover_url": data.get("coverImage", {}).get("extraLarge") or data.get("coverImage", {}).get("large")
                    }
        except Exception:
            pass

        # 2. Secondary Fallback: Jikan / MyAnimeList Open API
        try:
            j_res = cls._request_with_retry("GET", f"{cls.JIKAN_URL}/manga", params={"q": manga_title, "limit": 1})
            if j_res and j_res.status_code == 200:
                j_list = j_res.json().get("data", [])
                if j_list:
                    j_data = j_list[0]
                    authors = [a.get("name") for a in j_data.get("authors", [])]
                    author_str = ", ".join(authors) if authors else "Unknown"
                    return {
                        "id": j_data.get("mal_id"),
                        "source": "jikan",
                        "anilist_id": None,
                        "mal_id": j_data.get("mal_id"),
                        "title": j_data.get("title_english") or j_data.get("title") or manga_title,
                        "romaji": j_data.get("title"),
                        "author": author_str,
                        "description": j_data.get("synopsis", ""),
                        "volumes": j_data.get("volumes"),
                        "chapters": j_data.get("chapters"),
                        "cover_url": j_data.get("images", {}).get("jpg", {}).get("large_image_url")
                    }
        except Exception:
            pass

        return None

    @staticmethod
    def _normalize_title(text: Optional[str]) -> str:
        if not text:
            return ""
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()

    @staticmethod
    def _split_top_level_args(body: str) -> List[str]:
        """Split pipe-separated template arguments only at brace/bracket depth 0."""
        parts: List[str] = []
        current: List[str] = []
        brace_depth = 0
        bracket_depth = 0
        i = 0
        length = len(body)
        while i < length:
            two = body[i:i + 2]
            if two == "{{":
                brace_depth += 1
                current.append(two)
                i += 2
                continue
            if two == "}}" and brace_depth > 0:
                brace_depth -= 1
                current.append(two)
                i += 2
                continue
            if two == "[[":
                bracket_depth += 1
                current.append(two)
                i += 2
                continue
            if two == "]]" and bracket_depth > 0:
                bracket_depth -= 1
                current.append(two)
                i += 2
                continue
            ch = body[i]
            if ch == "|" and brace_depth == 0 and bracket_depth == 0:
                parts.append("".join(current))
                current = []
            else:
                current.append(ch)
            i += 1
        parts.append("".join(current))
        return parts

    @classmethod
    def _extract_balanced_templates(cls, text: str, name_prefix: str) -> List[Tuple[int, int, str]]:
        """Return (start, end, inner_body) for balanced {{name_prefix ...}} templates."""
        results: List[Tuple[int, int, str]] = []
        pattern = re.compile(r"\{\{\s*" + re.escape(name_prefix) + r"(?=\s|\||\}\}|/)", re.IGNORECASE)
        pos = 0
        while pos < len(text):
            match = pattern.search(text, pos)
            if not match:
                break
            start = match.start()
            depth = 0
            i = start
            end = -1
            while i < len(text):
                two = text[i:i + 2]
                if two == "{{":
                    depth += 1
                    i += 2
                    continue
                if two == "}}":
                    depth -= 1
                    i += 2
                    if depth == 0:
                        end = i
                        break
                    continue
                i += 1
            if end == -1:
                break
            results.append((start, end, text[start + 2:end - 2]))
            pos = end
        return results

    @classmethod
    def _extract_chapters_from_field(cls, field_text: str) -> List[int]:
        """Extract ordered integer chapter numbers from a Wikipedia ChapterList field."""
        chapters: List[int] = []

        # Support {{Numbered list|start=N|...}} used by series like 20th Century Boys / Vagabond.
        numbered_blocks = cls._extract_balanced_templates(field_text, "Numbered list")
        if numbered_blocks:
            for _, _, inner in numbered_blocks:
                args = cls._split_top_level_args(inner)
                start_num = 1
                items: List[str] = []
                for arg in args[1:]:
                    stripped = arg.strip()
                    if not stripped:
                        continue
                    key_match = re.match(r"^([A-Za-z0-9_-]+)\s*=\s*(.*)$", stripped, re.DOTALL)
                    if key_match:
                        key_name = key_match.group(1).lower()
                        key_val = key_match.group(2).strip()
                        if key_name == "start" and key_val.isdigit():
                            start_num = int(key_val)
                        continue
                    items.append(stripped)
                for offset in range(len(items)):
                    chapters.append(start_num + offset)

        # Parse bullet/line formats (* Chapter 001:, * Ch. 1, * #1, * 001., * 1.)
        line_patterns = [
            re.compile(r"^(?:chapter|chap\.?|ch\.?)\s*#?\s*0*(\d+)(?:\.\d+)?(?=\s*[:.\-–—]|$|\s)", re.IGNORECASE),
            re.compile(r"^#\s*0*(\d+)(?:\.\d+)?(?=\s*[:.\-–—]|$|\s)"),
            re.compile(r"^0*(\d+)(?:\.\d+)?(?=\s*[.:](?:\s|$|\{)|\s*[-–—]\s)"),
        ]
        for raw_line in field_text.splitlines():
            cleaned = re.sub(r"^[\s*#:]+", "", raw_line).strip()
            if not cleaned or cleaned.startswith("{{") or cleaned.startswith("|") or cleaned.startswith("}"):
                continue
            for pat in line_patterns:
                m = pat.match(cleaned)
                if m:
                    chapters.append(int(m.group(1)))
                    break

        return sorted(set(chapters))

    @classmethod
    def _parse_wikipedia_graphic_novel_list(cls, wikitext: str) -> Dict[int, List[int]]:
        """Parse the primary {{Graphic novel list}} table into {volume_num: [chapter_nums]}."""
        if not wikitext:
            return {}

        cleaned = re.sub(r"<!--.*?-->", "", wikitext, flags=re.DOTALL)
        cleaned = re.sub(r"<ref\b[^>]*/>", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"<ref\b[^>]*>.*?</ref>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)

        tokens: List[Tuple[int, str, str]] = []
        for start, _, inner in cls._extract_balanced_templates(cleaned, "Graphic novel list"):
            head = inner.lstrip().lower()
            if head.startswith("graphic novel list/header"):
                tokens.append((start, "header", inner))
            elif head.startswith("graphic novel list/footer"):
                tokens.append((start, "footer", inner))
            elif re.match(r"^graphic novel list(?:\s|\||$)", head):
                tokens.append((start, "row", inner))

        volume_mapping: Dict[int, List[int]] = {}
        max_vol_seen = 0

        for _, kind, inner in tokens:
            if kind in ("header", "footer"):
                if volume_mapping:
                    break
                continue

            fields: Dict[str, str] = {}
            for part in cls._split_top_level_args(inner)[1:]:
                if "=" not in part:
                    continue
                key, val = part.split("=", 1)
                fields[key.strip().lower()] = val.strip()

            vol_raw = fields.get("volumenumber", "")
            vol_match = re.search(r"\d+", vol_raw)
            if not vol_match:
                continue
            vol_num = int(vol_match.group(0))

            # Secondary edition tables restart at VolumeNumber = 1; never overwrite main table.
            if volume_mapping and (vol_num <= max_vol_seen or vol_num in volume_mapping):
                break

            chapters: List[int] = []
            for key in ("chapterlist", "chapterlistcol1", "chapterlistcol2"):
                if key in fields and fields[key]:
                    chapters.extend(cls._extract_chapters_from_field(fields[key]))
            chapters = sorted(set(chapters))
            if chapters:
                volume_mapping[vol_num] = chapters
                max_vol_seen = max(max_vol_seen, vol_num)

        return dict(sorted(volume_mapping.items()))

    @classmethod
    def _fetch_wikipedia_page_wikitext(cls, page_title: str) -> Tuple[Optional[str], Optional[str]]:
        """Fetch raw wikitext for a Wikipedia page; returns (wikitext, error_code)."""
        res = cls._request_with_retry(
            "GET",
            cls.WIKIPEDIA_API_URL,
            params={
                "action": "parse",
                "page": page_title,
                "redirects": 1,
                "prop": "wikitext",
                "format": "json",
            },
        )
        if not res or res.status_code != 200:
            return None, None
        payload = res.json()
        if not isinstance(payload, dict):
            return None, None
        if "error" in payload and isinstance(payload["error"], dict):
            return None, payload["error"].get("code")
        wikitext = payload.get("parse", {}).get("wikitext", {}).get("*")
        return (wikitext if isinstance(wikitext, str) else None), None

    @classmethod
    def fetch_wikipedia_volume_mapping(
        cls,
        manga_title: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[int, List[int]]]:
        """Fetch official volume-to-chapter breakdown from English Wikipedia MediaWiki API."""
        try:
            title_candidates: List[str] = []
            for candidate in (
                manga_title,
                meta.get("title") if meta else None,
                meta.get("romaji") if meta else None,
            ):
                if candidate and candidate.strip() and candidate.strip() not in title_candidates:
                    title_candidates.append(candidate.strip())

            tried_pages: set = set()
            saw_missing = False

            for base_title in title_candidates:
                page_title = f"List of {base_title} chapters"
                if page_title.lower() in tried_pages:
                    continue
                tried_pages.add(page_title.lower())
                wikitext, err_code = cls._fetch_wikipedia_page_wikitext(page_title)
                if err_code == "missingtitle":
                    saw_missing = True
                if wikitext:
                    parsed = cls._parse_wikipedia_graphic_novel_list(wikitext)
                    if parsed:
                        return parsed

            if saw_missing or not title_candidates:
                primary_title = title_candidates[0] if title_candidates else manga_title
                search_res = cls._request_with_retry(
                    "GET",
                    cls.WIKIPEDIA_API_URL,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": f"List of {primary_title} chapters",
                        "srlimit": 3,
                        "format": "json",
                    },
                )
                if search_res and search_res.status_code == 200:
                    hits = search_res.json().get("query", {}).get("search", [])
                    stop_words = {"of", "the", "a", "an", "and", "in", "no", "list", "chapters", "volumes"}
                    target_tokens = {
                        tok for tok in cls._normalize_title(primary_title).split()
                        if tok and tok not in stop_words
                    }
                    for hit in hits:
                        hit_title = hit.get("title", "")
                        hit_norm = cls._normalize_title(hit_title)
                        if not re.search(r"\blist of\b.+\b(chapters|volumes)\b", hit_norm):
                            continue
                        if target_tokens and not any(tok in hit_norm.split() for tok in target_tokens):
                            continue
                        if hit_title.lower() in tried_pages:
                            continue
                        tried_pages.add(hit_title.lower())
                        wikitext, _ = cls._fetch_wikipedia_page_wikitext(hit_title)
                        if wikitext:
                            parsed = cls._parse_wikipedia_graphic_novel_list(wikitext)
                            if parsed:
                                return parsed
            return None
        except Exception as e:
            print(f"[Kira Warning] Wikipedia volume mapping lookup skipped for '{manga_title}': {e}")
            return None

    @classmethod
    def _resolve_mangadex_candidates(
        cls,
        manga_title: str,
        meta: Optional[Dict[str, Any]] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Query MangaDex and rank candidates by AniList/MAL ID match and exact title match."""
        search_res = cls._request_with_retry(
            "GET",
            f"{cls.MANGADEX_URL}/manga",
            params={"title": manga_title, "order[relevance]": "desc", "limit": limit},
        )
        if not search_res or search_res.status_code != 200:
            return []

        manga_list = search_res.json().get("data", [])
        if not isinstance(manga_list, list) or not manga_list:
            return []

        anilist_id = None
        mal_id = None
        expected_titles = {cls._normalize_title(manga_title)}
        if meta:
            anilist_id = meta.get("anilist_id") or (meta.get("id") if meta.get("source") == "anilist" else None)
            mal_id = meta.get("mal_id") or (meta.get("id") if meta.get("source") == "jikan" else None)
            for key in ("title", "romaji"):
                norm = cls._normalize_title(meta.get(key))
                if norm:
                    expected_titles.add(norm)
        expected_titles.discard("")

        anilist_str = str(anilist_id) if anilist_id is not None else None
        mal_str = str(mal_id) if mal_id is not None else None

        scored: List[Tuple[int, int, Dict[str, Any]]] = []
        for idx, item in enumerate(manga_list):
            attrs = item.get("attributes") or {}
            links = attrs.get("links") or {}
            if not isinstance(links, dict):
                links = {}

            score = 0
            if anilist_str and str(links.get("al", "")) == anilist_str:
                score += 1000
            if mal_str and str(links.get("mal", "")) == mal_str:
                score += 1000

            title_map = attrs.get("title") or {}
            if isinstance(title_map, dict):
                for val in title_map.values():
                    if cls._normalize_title(val) in expected_titles:
                        score += 100
                        break

            alt_titles = attrs.get("altTitles") or []
            if isinstance(alt_titles, list):
                matched_alt = False
                for alt in alt_titles:
                    if isinstance(alt, dict):
                        for val in alt.values():
                            if cls._normalize_title(val) in expected_titles:
                                matched_alt = True
                                break
                    if matched_alt:
                        score += 50
                        break

            scored.append((score, idx, item))

        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        return [entry[2] for entry in scored]

    @classmethod
    def _parse_mangadex_aggregate(cls, volumes_data: Any) -> Dict[int, List[int]]:
        if not isinstance(volumes_data, dict):
            return {}
        volume_mapping: Dict[int, List[int]] = {}
        for vol_num_str, vol_info in volumes_data.items():
            if not str(vol_num_str).isdigit() or not isinstance(vol_info, dict):
                continue
            vol_num = int(vol_num_str)
            chapters_dict = vol_info.get("chapters", {})
            if not isinstance(chapters_dict, dict):
                continue

            ch_list = []
            for ch_str in chapters_dict.keys():
                try:
                    ch_float = float(ch_str)
                    ch_int = int(ch_float)
                    if ch_int not in ch_list:
                        ch_list.append(ch_int)
                except ValueError:
                    continue

            if ch_list:
                volume_mapping[vol_num] = sorted(ch_list)

        return dict(sorted(volume_mapping.items()))

    @classmethod
    def fetch_volume_chapter_mapping(
        cls,
        manga_title: str,
        meta: Optional[Dict[str, Any]] = None,
        *,
        with_source: bool = False,
    ) -> Optional[Union[Dict[int, List[int]], Tuple[Dict[int, List[int]], str]]]:
        """Fetch official volume-to-chapter breakdown using Wikipedia first, then disambiguated MangaDex."""
        wiki_mapping = cls.fetch_wikipedia_volume_mapping(manga_title, meta=meta)
        if wiki_mapping:
            return (wiki_mapping, "wikipedia") if with_source else wiki_mapping

        try:
            candidates = cls._resolve_mangadex_candidates(manga_title, meta=meta, limit=10)
            if not candidates:
                return None

            for candidate in candidates:
                manga_id = candidate.get("id")
                if not manga_id:
                    continue
                agg_res = cls._request_with_retry("GET", f"{cls.MANGADEX_URL}/manga/{manga_id}/aggregate")
                if not agg_res or agg_res.status_code != 200:
                    continue
                volume_mapping = cls._parse_mangadex_aggregate(agg_res.json().get("volumes", {}))
                if volume_mapping:
                    return (volume_mapping, "mangadex") if with_source else volume_mapping

            return None

        except Exception as e:
            print(f"[Kira Warning] Volume mapping lookup skipped for '{manga_title}': {e}")
            return None

    @classmethod
    def fetch_volume_covers(
        cls,
        manga_title: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[int, str]:
        """Fetch official volume cover URLs from MangaDex API using disambiguated candidate ranking."""
        try:
            candidates = cls._resolve_mangadex_candidates(manga_title, meta=meta, limit=10)
            if not candidates:
                return {}

            manga_id = candidates[0]["id"]
            cover_res = cls._request_with_retry(
                "GET",
                f"{cls.MANGADEX_URL}/cover",
                params={"manga[]": [manga_id], "limit": 100}
            )
            if not cover_res or cover_res.status_code != 200:
                return {}

            volume_covers = {}
            for c in cover_res.json().get("data", []):
                vol_str = c.get("attributes", {}).get("volume")
                file_name = c.get("attributes", {}).get("fileName")
                if vol_str and vol_str.isdigit() and file_name:
                    vol_num = int(vol_str)
                    volume_covers[vol_num] = f"https://uploads.mangadex.org/covers/{manga_id}/{file_name}"

            return volume_covers
        except Exception:
            return {}

    @classmethod
    def download_image(cls, image_url: str, output_path: Path) -> bool:
        """Download remote image URL to local file path with retry."""
        try:
            res = cls._request_with_retry("GET", image_url, stream=True)
            if res and res.status_code == 200:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                with open(output_path, "wb") as f:
                    shutil.copyfileobj(res.raw, f)
                return True
        except Exception:
            pass
        return False
