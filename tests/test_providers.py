import pytest
from unittest.mock import MagicMock
from kira.providers import OnlineMangaProvider


def _make_response(payload, status_code=200):
    res = MagicMock()
    res.status_code = status_code
    res.json.return_value = payload
    return res


ANILIST_PAYLOAD = {
    "data": {
        "Media": {
            "id": 30001,
            "idMal": 1,
            "title": {"english": "Monster", "romaji": "Monster", "native": "モンスター"},
            "volumes": 18,
            "chapters": 162,
            "description": "A masterpiece. (asHtml false)",
            "coverImage": {"extraLarge": "https://img.example/monster.jpg", "large": "https://img.example/monster.jpg"},
            "staff": {
                "edges": [
                    {"role": "Story & Art", "node": {"name": {"full": "Naoki Urasawa"}}},
                ]
            },
        }
    }
}


def test_search_manga_metadata_success(monkeypatch):
    monkeypatch.setattr(
        OnlineMangaProvider,
        "_request_with_retry",
        classmethod(lambda cls, *args, **kwargs: _make_response(ANILIST_PAYLOAD)),
    )
    meta = OnlineMangaProvider.search_manga_metadata("Monster")
    assert meta is not None
    assert meta["title"] == "Monster"
    assert meta["source"] == "anilist"
    assert meta["anilist_id"] == 30001
    assert meta["mal_id"] == 1
    assert "Urasawa" in meta["author"]
    assert meta["cover_url"] is not None


def test_search_manga_metadata_jikan_fallback(monkeypatch):
    # AniList returns None (failed request), Jikan responds
    def fake_request(cls, method, url, **kwargs):
        if OnlineMangaProvider.ANILIST_URL in url:
            return None
        return _make_response({
            "data": [
                {
                    "mal_id": 19,
                    "title": "Monster",
                    "title_english": "Monster",
                    "synopsis": "A masterpiece.",
                    "volumes": 18,
                    "chapters": 162,
                    "images": {"jpg": {"large_image_url": "https://img.example/monster.jpg"}},
                    "authors": [{"name": "Naoki Urasawa"}],
                }
            ]
        })

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    meta = OnlineMangaProvider.search_manga_metadata("Monster")
    assert meta is not None
    assert meta["title"] == "Monster"
    assert meta["source"] == "jikan"
    assert meta["anilist_id"] is None
    assert meta["mal_id"] == 19
    assert "Urasawa" in meta["author"]


def test_search_manga_metadata_anilist_error_status(monkeypatch):
    # AniList returns 429 (rate-limit), Jikan also fails -> None
    def fake_request(cls, method, url, **kwargs):
        if OnlineMangaProvider.ANILIST_URL in url:
            return _make_response({}, status_code=429)
        return _make_response({}, status_code=500)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    assert OnlineMangaProvider.search_manga_metadata("Monster") is None


def _mangadex_search_payload():
    return {
        "data": [
            {"id": "manga_123", "attributes": {}},
        ]
    }


def test_fetch_volume_chapter_mapping_success(monkeypatch):
    def fake_request(cls, method, url, **kwargs):
        if "/manga" in url and "/aggregate" not in url:
            return _make_response(_mangadex_search_payload())
        if url.endswith("/aggregate"):
            return _make_response({
                "volumes": {
                    "1": {"chapters": {"1": {}, "2": {}, "3": {}}},
                    "2": {"chapters": {"1": {"publishDate": "2020-01-01"}, "2": {}}},
                }
            })
        return _make_response({}, status_code=404)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    mapping = OnlineMangaProvider.fetch_volume_chapter_mapping("Fullmetal Alchemist")
    assert mapping is not None
    assert mapping == {1: [1, 2, 3], 2: [1, 2]}


def test_fetch_volume_chapter_mapping_returns_none_on_failure(monkeypatch):
    monkeypatch.setattr(
        OnlineMangaProvider,
        "_request_with_retry",
        classmethod(lambda cls, *args, **kwargs: None),
    )
    assert OnlineMangaProvider.fetch_volume_chapter_mapping("Fullmetal Alchemist") is None


def test_fetch_volume_covers_parses_mangadex(monkeypatch):
    def fake_request(cls, method, url, **kwargs):
        if url.endswith("/manga"):
            return _make_response(_mangadex_search_payload())
        if url.endswith("/cover"):
            return _make_response({
                "data": [
                    {"attributes": {"volume": "1", "fileName": "cover1.jpg"}},
                    {"attributes": {"volume": "2", "fileName": "cover2.jpg"}},
                    {"attributes": {"volume": None, "fileName": "coverNone.jpg"}},
                ]
            })
        return _make_response({}, status_code=404)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    covers = OnlineMangaProvider.fetch_volume_covers("Fullmetal Alchemist")
    assert covers == {
        1: "https://uploads.mangadex.org/covers/manga_123/cover1.jpg",
        2: "https://uploads.mangadex.org/covers/manga_123/cover2.jpg",
    }


def test_retry_handles_rate_limit_and_recovers(monkeypatch):
    calls = {"n": 0}

    def fake_request_request(method, url, **kwargs):
        calls["n"] += 1
        if calls["n"] < 2:
            res = MagicMock()
            res.status_code = 429
            return res
        res = MagicMock()
        res.status_code = 200
        res.json.return_value = ANILIST_PAYLOAD
        return res

    monkeypatch.setattr("kira.providers.requests.request", fake_request_request)
    monkeypatch.setattr("kira.providers.time.sleep", lambda *a, **k: None)

    res = OnlineMangaProvider._request_with_retry("POST", "$FAKE_URL$")
    assert res is not None
    assert calls["n"] == 2


def test_retry_returns_none_on_persistent_5xx(monkeypatch):
    def fake_request_request(method, url, **kwargs):
        res = MagicMock()
        res.status_code = 503
        return res

    monkeypatch.setattr("kira.providers.requests.request", fake_request_request)
    monkeypatch.setattr("kira.providers.time.sleep", lambda *a, **k: None)

    assert OnlineMangaProvider._request_with_retry("GET", "$FAKE_URL$") is None


MONSTER_STYLE_WIKITEXT = """
{{Graphic novel list/header
| Language = Japanese
| WithTitle = yes
}}
{{Graphic novel list
<!-- comment with ISBN 978-4-09-183651-9 and 999 -->
| VolumeNumber = 01
| OriginalRelDate = 30 June 1995<ref name="v1">{{cite web | url = https://example.com | date = 1995-06-30 }}</ref>
| OriginalISBN = 4-09-183651-8
| ChapterList =
* Chapter 001: {{nihongo|"Herr Dr. Tenma"|ヘルDr.テンマ}}
* Chapter 002: {{nihongo|"Kill"|ころして|Koroshite}}
* Ch. 3: [[Article 999|Room 202]]<ref>Chapter 999 should be ignored</ref>
* #004: "Brother and Sister 1995"
* 005. {{nihongo|"Murder"|殺人事件}}
}}
{{Graphic novel list
| VolumeNumber = 02
| OriginalRelDate = 30 September 1995
| OriginalISBN = 4-09-183652-6
| ChapterList =
* 6. "Young Woman of Heidelberg"
* Chapter 007: {{nihongo|"Monster"|「モンスター」}}
| ChapterListCol2 =
* Chapter 008: "Execution Night"
}}
{{Graphic novel list/footer}}

'''Another Monster'''
{{Graphic novel list/header
| Language = Japanese
}}
{{Graphic novel list
| VolumeNumber = 1
| ChapterList =
* Chapter 1 - Preface
* Chapter 2 - Vienna
}}
{{Graphic novel list
| VolumeNumber = 2
| ChapterList =
* Chapter 12 - Prague
}}
{{Graphic novel list/footer}}
"""


def test_fetch_wikipedia_volume_mapping_parses_monster_and_ignores_secondary_table(monkeypatch):
    def fake_request(cls, method, url, **kwargs):
        params = kwargs.get("params", {})
        if OnlineMangaProvider.WIKIPEDIA_API_URL in url and params.get("action") == "parse":
            assert params.get("page") == "List of Monster chapters"
            return _make_response({"parse": {"wikitext": {"*": MONSTER_STYLE_WIKITEXT}}})
        return _make_response({}, status_code=404)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    mapping = OnlineMangaProvider.fetch_wikipedia_volume_mapping("Monster")
    assert mapping == {
        1: [1, 2, 3, 4, 5],
        2: [6, 7, 8],
    }


def test_fetch_wikipedia_volume_mapping_numbered_list_and_search_fallback(monkeypatch):
    wikitext = """
{{Graphic novel list/header}}
{{Graphic novel list
| VolumeNumber = 1
| ChapterList =
{{Numbered list
|{{nihongo|"Friends"|ともだち}}
|{{nihongo|"Karaoke"|カラオケ}}
}}
| ChapterListCol2 =
{{Numbered list|start=3
|{{nihongo|"Guitar"|ギター}}
}}
}}
{{Graphic novel list/footer}}
"""

    def fake_request(cls, method, url, **kwargs):
        params = kwargs.get("params", {})
        if params.get("action") == "parse":
            if params.get("page") == "List of 20th Century Boys chapters":
                return _make_response({"error": {"code": "missingtitle"}})
            if params.get("page") == "List of 20th Century Boys chapters and volumes":
                return _make_response({"parse": {"wikitext": {"*": wikitext}}})
        if params.get("action") == "query" and params.get("list") == "search":
            return _make_response({
                "query": {
                    "search": [
                        {"title": "20th Century Boys (film)"},
                        {"title": "List of 20th Century Boys chapters and volumes"},
                    ]
                }
            })
        return _make_response({}, status_code=404)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    mapping = OnlineMangaProvider.fetch_wikipedia_volume_mapping("20th Century Boys")
    assert mapping == {1: [1, 2, 3]}


def test_fetch_volume_chapter_mapping_prefers_wikipedia_then_falls_back_to_mangadex(monkeypatch):
    def fake_wiki(cls, title, meta=None):
        return {1: [1, 2], 2: [3, 4]}

    def fail_mangadex(cls, *args, **kwargs):
        raise AssertionError("MangaDex should not be called when Wikipedia succeeds")

    monkeypatch.setattr(OnlineMangaProvider, "fetch_wikipedia_volume_mapping", classmethod(fake_wiki))
    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fail_mangadex))
    assert OnlineMangaProvider.fetch_volume_chapter_mapping("Monster") == {1: [1, 2], 2: [3, 4]}


def test_mangadex_disambiguates_by_anilist_mal_and_skips_empty_aggregates(monkeypatch):
    homonym_2021_id = "057c89e8-40f2-4215-9bd0-754d7e5572b6"
    monster_1994_id = "d9e30523-9d65-469e-92a2-302995770950"
    aggregate_calls = []

    def fake_request(cls, method, url, **kwargs):
        if OnlineMangaProvider.WIKIPEDIA_API_URL in url:
            return _make_response({"error": {"code": "missingtitle"}})
        if url.endswith("/manga"):
            return _make_response({
                "data": [
                    {
                        "id": homonym_2021_id,
                        "attributes": {"title": {"en": "Monster"}, "links": {"al": "99999"}},
                    },
                    {
                        "id": monster_1994_id,
                        "attributes": {"title": {"en": "Monster"}, "links": {"al": "30001", "mal": "1"}},
                    },
                ]
            })
        if url.endswith(f"/manga/{monster_1994_id}/aggregate"):
            aggregate_calls.append(monster_1994_id)
            return _make_response({"volumes": {"none": {"chapters": {"1": {}}}}})
        if url.endswith(f"/manga/{homonym_2021_id}/aggregate"):
            aggregate_calls.append(homonym_2021_id)
            return _make_response({"volumes": {"1": {"chapters": {"1": {}, "2": {}}}}})
        return _make_response({}, status_code=404)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    meta = {"source": "anilist", "anilist_id": 30001, "mal_id": 1, "title": "Monster"}
    mapping = OnlineMangaProvider.fetch_volume_chapter_mapping("Monster", meta=meta)
    assert aggregate_calls == [monster_1994_id, homonym_2021_id]
    assert mapping == {1: [1, 2]}


def test_fetch_volume_covers_uses_disambiguated_candidate(monkeypatch):
    homonym_id = "057c89e8-40f2-4215-9bd0-754d7e5572b6"
    target_id = "d9e30523-9d65-469e-92a2-302995770950"

    def fake_request(cls, method, url, **kwargs):
        if url.endswith("/manga"):
            return _make_response({
                "data": [
                    {"id": homonym_id, "attributes": {"title": {"en": "Monster"}, "links": {}}},
                    {"id": target_id, "attributes": {"title": {"en": "Monster"}, "links": {"al": "30001", "mal": "1"}}},
                ]
            })
        if url.endswith("/cover"):
            assert kwargs["params"]["manga[]"] == [target_id]
            return _make_response({
                "data": [{"attributes": {"volume": "1", "fileName": "monster_v1.jpg"}}]
            })
        return _make_response({}, status_code=404)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    covers = OnlineMangaProvider.fetch_volume_covers("Monster", meta={"anilist_id": 30001, "mal_id": 1})
    assert covers == {1: f"https://uploads.mangadex.org/covers/{target_id}/monster_v1.jpg"}


def test_wikipedia_and_mangadex_handle_malformed_responses_gracefully(monkeypatch):
    def bad_json_response():
        raise ValueError("invalid json")

    res = MagicMock()
    res.status_code = 200
    res.json.side_effect = bad_json_response

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(lambda cls, *a, **kw: res))
    assert OnlineMangaProvider.fetch_wikipedia_volume_mapping("Monster") is None
    assert OnlineMangaProvider.fetch_volume_chapter_mapping("Monster") is None
    assert OnlineMangaProvider.fetch_volume_covers("Monster") == {}


def test_retry_returns_none_on_connection_error(monkeypatch):
    import requests as req

    def fake_request_request(method, url, **kwargs):
        raise req.RequestException("Connection refused")

    monkeypatch.setattr("kira.providers.requests.request", fake_request_request)
    monkeypatch.setattr("kira.providers.time.sleep", lambda *a, **k: None)

    assert OnlineMangaProvider._request_with_retry("GET", "$FAKE_URL$") is None


MONSTER_STYLE_WIKITEXT = """
{{Graphic novel list/header
| Language = Japanese
| WithTitle = yes
}}
{{Graphic novel list
<!-- comment with ISBN 978-4-09-183651-9 and 999 -->
| VolumeNumber = 01
| OriginalRelDate = 30 June 1995<ref name="v1">{{cite web | url = https://example.com | date = 1995-06-30 }}</ref>
| OriginalISBN = 4-09-183651-8
| ChapterList =
* Chapter 001: {{nihongo|"Herr Dr. Tenma"|ヘルDr.テンマ}}
* Chapter 002: {{nihongo|"Kill"|ころして|Koroshite}}
* Ch. 3: [[Article 999|Room 202]]<ref>Chapter 999 should be ignored</ref>
* #004: "Brother and Sister 1995"
* 005. {{nihongo|"Murder"|殺人事件}}
}}
{{Graphic novel list
| VolumeNumber = 02
| OriginalRelDate = 30 September 1995
| OriginalISBN = 4-09-183652-6
| ChapterList =
* 6. "Young Woman of Heidelberg"
* Chapter 007: {{nihongo|"Monster"|「モンスター」}}
| ChapterListCol2 =
* Chapter 008: "Execution Night"
}}
{{Graphic novel list/footer}}

'''Another Monster'''
{{Graphic novel list/header
| Language = Japanese
}}
{{Graphic novel list
| VolumeNumber = 1
| ChapterList =
* Chapter 1 - Preface
* Chapter 2 - Vienna
}}
{{Graphic novel list
| VolumeNumber = 2
| ChapterList =
* Chapter 12 - Prague
}}
{{Graphic novel list/footer}}
"""


def test_fetch_wikipedia_volume_mapping_parses_monster_and_ignores_secondary_table(monkeypatch):
    def fake_request(cls, method, url, **kwargs):
        params = kwargs.get("params", {})
        if OnlineMangaProvider.WIKIPEDIA_API_URL in url and params.get("action") == "parse":
            assert params.get("page") == "List of Monster chapters"
            return _make_response({"parse": {"wikitext": {"*": MONSTER_STYLE_WIKITEXT}}})
        return _make_response({}, status_code=404)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    mapping = OnlineMangaProvider.fetch_wikipedia_volume_mapping("Monster")
    assert mapping == {
        1: [1, 2, 3, 4, 5],
        2: [6, 7, 8],
    }


def test_fetch_wikipedia_volume_mapping_numbered_list_and_search_fallback(monkeypatch):
    wikitext = """
{{Graphic novel list/header}}
{{Graphic novel list
| VolumeNumber = 1
| ChapterList =
{{Numbered list
|{{nihongo|"Friends"|ともだち}}
|{{nihongo|"Karaoke"|カラオケ}}
}}
| ChapterListCol2 =
{{Numbered list|start=3
|{{nihongo|"Guitar"|ギター}}
}}
}}
{{Graphic novel list/footer}}
"""

    def fake_request(cls, method, url, **kwargs):
        params = kwargs.get("params", {})
        if params.get("action") == "parse":
            if params.get("page") == "List of 20th Century Boys chapters":
                return _make_response({"error": {"code": "missingtitle"}})
            if params.get("page") == "List of 20th Century Boys chapters and volumes":
                return _make_response({"parse": {"wikitext": {"*": wikitext}}})
        if params.get("action") == "query" and params.get("list") == "search":
            return _make_response({
                "query": {
                    "search": [
                        {"title": "20th Century Boys (film)"},
                        {"title": "List of 20th Century Boys chapters and volumes"},
                    ]
                }
            })
        return _make_response({}, status_code=404)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    mapping = OnlineMangaProvider.fetch_wikipedia_volume_mapping("20th Century Boys")
    assert mapping == {1: [1, 2, 3]}


def test_fetch_volume_chapter_mapping_prefers_wikipedia_then_falls_back_to_mangadex(monkeypatch):
    def fake_wiki(cls, title, meta=None):
        return {1: [1, 2], 2: [3, 4]}

    def fail_mangadex(cls, *args, **kwargs):
        raise AssertionError("MangaDex should not be called when Wikipedia succeeds")

    monkeypatch.setattr(OnlineMangaProvider, "fetch_wikipedia_volume_mapping", classmethod(fake_wiki))
    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fail_mangadex))
    assert OnlineMangaProvider.fetch_volume_chapter_mapping("Monster") == {1: [1, 2], 2: [3, 4]}


def test_mangadex_disambiguates_by_anilist_mal_and_skips_empty_aggregates(monkeypatch):
    homonym_2021_id = "057c89e8-40f2-4215-9bd0-754d7e5572b6"
    monster_1994_id = "d9e30523-9d65-469e-92a2-302995770950"
    aggregate_calls = []

    def fake_request(cls, method, url, **kwargs):
        if OnlineMangaProvider.WIKIPEDIA_API_URL in url:
            return _make_response({"error": {"code": "missingtitle"}})
        if url.endswith("/manga"):
            return _make_response({
                "data": [
                    {
                        "id": homonym_2021_id,
                        "attributes": {"title": {"en": "Monster"}, "links": {"al": "99999"}},
                    },
                    {
                        "id": monster_1994_id,
                        "attributes": {"title": {"en": "Monster"}, "links": {"al": "30001", "mal": "1"}},
                    },
                ]
            })
        if url.endswith(f"/manga/{monster_1994_id}/aggregate"):
            aggregate_calls.append(monster_1994_id)
            return _make_response({"volumes": {"none": {"chapters": {"1": {}}}}})
        if url.endswith(f"/manga/{homonym_2021_id}/aggregate"):
            aggregate_calls.append(homonym_2021_id)
            return _make_response({"volumes": {"1": {"chapters": {"1": {}, "2": {}}}}})
        return _make_response({}, status_code=404)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    meta = {"source": "anilist", "anilist_id": 30001, "mal_id": 1, "title": "Monster"}
    mapping = OnlineMangaProvider.fetch_volume_chapter_mapping("Monster", meta=meta)
    assert aggregate_calls == [monster_1994_id, homonym_2021_id]
    assert mapping == {1: [1, 2]}


def test_fetch_volume_covers_uses_disambiguated_candidate(monkeypatch):
    homonym_id = "057c89e8-40f2-4215-9bd0-754d7e5572b6"
    target_id = "d9e30523-9d65-469e-92a2-302995770950"

    def fake_request(cls, method, url, **kwargs):
        if url.endswith("/manga"):
            return _make_response({
                "data": [
                    {"id": homonym_id, "attributes": {"title": {"en": "Monster"}, "links": {}}},
                    {"id": target_id, "attributes": {"title": {"en": "Monster"}, "links": {"al": "30001", "mal": "1"}}},
                ]
            })
        if url.endswith("/cover"):
            assert kwargs["params"]["manga[]"] == [target_id]
            return _make_response({
                "data": [{"attributes": {"volume": "1", "fileName": "monster_v1.jpg"}}]
            })
        return _make_response({}, status_code=404)

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(fake_request))
    covers = OnlineMangaProvider.fetch_volume_covers("Monster", meta={"anilist_id": 30001, "mal_id": 1})
    assert covers == {1: f"https://uploads.mangadex.org/covers/{target_id}/monster_v1.jpg"}


def test_wikipedia_and_mangadex_handle_malformed_responses_gracefully(monkeypatch):
    def bad_json_response():
        raise ValueError("invalid json")

    res = MagicMock()
    res.status_code = 200
    res.json.side_effect = bad_json_response

    monkeypatch.setattr(OnlineMangaProvider, "_request_with_retry", classmethod(lambda cls, *a, **kw: res))
    assert OnlineMangaProvider.fetch_wikipedia_volume_mapping("Monster") is None
    assert OnlineMangaProvider.fetch_volume_chapter_mapping("Monster") is None
    assert OnlineMangaProvider.fetch_volume_covers("Monster") == {}
