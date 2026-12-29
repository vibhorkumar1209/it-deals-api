"""Give every deal a direct link to the page that reports it.

Gemini's grounding links are vertexaisearch.cloud.google.com redirect wrappers,
and the URL the model types into its JSON is often invented. So for each deal:

1. Candidates: the model's own URL plus every grounding link, each followed
   through its redirects to the real page (the wrapper itself is never kept).
2. Each candidate page is fetched once (cached per run) and must mention both
   the buyer and the vendor to count as the deal's source.
3. Among pages that pass, prefer the original announcement (the vendor's or
   buyer's own site, then a press-release wire) over news coverage, then the
   page the model named, then the best title match.

Pages are fetched from our server, and many news and vendor sites refuse data-centre
IPs (Render). So when no fetched page passes, Parallel Search (which fetches on its
side and returns real URLs with page excerpts) is asked for the deal's announcement,
and its results go through the same both-names check and ranking.

A deal with no page that passes gets source "" rather than a wrong link.
Each deal also gets `_source_check` saying how its link was settled.
"""
from __future__ import annotations

import asyncio
import html
import logging
import re
from urllib.parse import urlparse, urlunparse

import os

import httpx

logger = logging.getLogger(__name__)

_WRAPPER = re.compile(r"(^|\.)vertexaisearch\.cloud\.google\.com$|(^|\.)google\.[a-z.]+$", re.I)
_WIRES = ("businesswire.com", "prnewswire.com", "globenewswire.com", "newswire.com",
          "accesswire.com", "einpresswire.com", "prweb.com", "sec.gov")
# Aggregators and mirrors — never the original source of a deal.
_THIRD_PARTY = ("bing.com", "yahoo.com", "msn.com", "feedly.com", "scribd.com",
                "zoominfo.com", "crunchbase.com", "pitchbook.com", "cbinsights.com",
                "marketscreener.com", "investing.com", "stocktitan.net", "tipranks.com",
                "theorg.com", "craft.co", "owler.com", "wikipedia.org", "facebook.com", "x.com",
                "twitter.com", "youtube.com", "reddit.com", "slideshare.net")
_COMMON = {"with", "that", "this", "from", "will", "their", "which", "have", "been", "into",
           "also", "over", "more", "across", "including", "company", "companies", "services",
           "service", "solutions", "technology", "technologies", "digital", "partnership",
           "agreement", "contract", "deal", "signed", "announced", "provide", "providing", "support",
           "years", "year", "global", "enterprise", "business", "strategic", "partner", "platform"}
_UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
       "Accept-Language": "en-US,en;q=0.9"}
_MAX_BYTES = 600_000
_STOP = {"the", "and", "of", "inc", "ltd", "llc", "corp", "corporation", "company", "co", "group",
         "plc", "limited", "holdings", "technologies", "technology", "solutions", "services",
         "systems", "global", "international", "consulting", "digital", "data", "sa", "ag", "gmbh"}


def _host(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower().removeprefix("www.")
    except ValueError:
        return ""


def _norm(url: str) -> str:
    try:
        p = urlparse(url.strip())
        return urlunparse(("https", (p.hostname or "").lower().removeprefix("www."),
                           p.path.rstrip("/"), "", p.query, "")).lower()
    except ValueError:
        return url


def name_tokens(name: str) -> list[str]:
    """Distinctive words of a company name: 'Exxon Mobil Corporation' -> ['exxon', 'mobil']."""
    core = re.sub(r"\([^)]*\)", " ", name or "")
    words = [w for w in re.findall(r"[a-z0-9&]+", core.lower()) if w not in _STOP and len(w) > 1]
    return words or re.findall(r"[a-z0-9]+", (name or "").lower())[:1]


def _mentions(text: str, name: str) -> bool:
    toks = name_tokens(name)
    if not toks:
        return False
    squashed = text.replace(" ", "")
    # Either the first distinctive word, or the whole name run together ('exxonmobil').
    return bool(re.search(rf"\b{re.escape(toks[0])}", text)) or "".join(toks) in squashed


def _is_third_party(host: str) -> bool:
    return any(host == d or host.endswith("." + d) for d in _THIRD_PARTY)


class SourceResolver:
    """One per run: caches every fetched page so a URL is fetched once."""

    def __init__(self, concurrency: int = 12):
        self._pages: dict[str, asyncio.Task] = {}
        self._sem = asyncio.Semaphore(concurrency)
        self._client = httpx.AsyncClient(headers=_UA, follow_redirects=True, timeout=15,
                                         limits=httpx.Limits(max_connections=concurrency))

    async def close(self):
        await self._client.aclose()

    async def _fetch(self, url: str) -> tuple[str, str] | None:
        """(final_url, lowercased page text), or None if unreachable."""
        async with self._sem:
            try:
                async with self._client.stream("GET", url) as resp:
                    if resp.status_code >= 400:
                        return None
                    final = str(resp.url)
                    if _WRAPPER.search(_host(final)):
                        return None
                    body = b""
                    async for chunk in resp.aiter_bytes():
                        body += chunk
                        if len(body) > _MAX_BYTES:
                            break
            except Exception as e:
                logger.debug(f"source fetch failed {url[:80]}: {type(e).__name__}")
                return None
        raw = body.decode("utf-8", "ignore")
        title = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S)
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.I | re.S)
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
        text = re.sub(r"\s+", " ", ((title.group(1) if title else "") + " " + text)).lower()
        return final, text

    def page(self, url: str) -> asyncio.Task:
        key = url.strip()
        if key not in self._pages:
            self._pages[key] = asyncio.ensure_future(self._fetch(key))
        return self._pages[key]

    def _score(self, final: str, text: str, title: str, deal: dict, company_name: str,
               company_domain: str, model_url: str) -> float | None:
        """Rank a page as this deal's source, or None if it can't be the source."""
        vendor = deal.get("vendor", "")
        host = _host(final)
        if (not host or _WRAPPER.search(host) or _is_third_party(host)
                or not _mentions(text, vendor) or not _mentions(text, company_name)):
            return None
        want = set(re.findall(r"[a-z0-9]+", f"{vendor} {deal.get('description', '')}".lower()))
        own = (any(t in host for t in name_tokens(vendor) if len(t) > 2)
               or any(t in host for t in name_tokens(company_name) if len(t) > 2)
               or bool(company_domain and _host("https://" + company_domain.split("/")[0]) in host))
        return (4 * own
                + 2 * any(host == w or host.endswith("." + w) for w in _WIRES)
                + 3 * bool(model_url and _norm(final) == _norm(model_url))
                + min(len(want & set(re.findall(r"[a-z0-9]+", (title or "").lower()))), 5) * 0.2)

    async def _search(self, deal: dict, company_name: str) -> list[tuple[str, str, str]]:
        """Parallel Search for the deal's announcement: [(url, title, lowercased excerpt text)]."""
        key = os.getenv("PARALLEL_API_KEY", "")
        if not key:
            return []
        vendor = re.sub(r"\s*\([^)]*\)\s*$", "", deal.get("vendor", ""))
        year = (deal.get("last_detected") or deal.get("start_date") or "")[:4]
        topic = " ".join((deal.get("description") or "").split()[:12])
        body = {
            "objective": (f"Find the original announcement (press release, newsroom post, filing or "
                          f"original news article) of the {vendor} deal with {company_name}"
                          f"{' in ' + year if year else ''}: {topic}"),
            "search_queries": [f"{company_name} {vendor} {year} {topic}".strip(),
                               f"{vendor} {company_name} contract OR agreement OR partnership {year}".strip()],
            "mode": "advanced",
            "advanced_settings": {"max_results": 8, "excerpt_settings": {"max_chars_per_result": 1500}},
        }
        try:
            async with self._sem:
                resp = await self._client.post("https://api.parallel.ai/v1/search", json=body,
                                               headers={"x-api-key": key}, timeout=40)
            resp.raise_for_status()
            results = resp.json().get("results") or []
        except Exception as e:
            logger.warning(f"Parallel source search failed for {vendor}: {type(e).__name__}")
            return []
        return [(r.get("url", ""), r.get("title", "") or "",
                 f"{r.get('title', '')} {' '.join(r.get('excerpts') or [])}".lower())
                for r in results if r.get("url")]

    async def pick(self, deal: dict, company_name: str, company_domain: str = "") -> str:
        url, how = await self._pick(deal, company_name, company_domain)
        deal["_source_check"] = how
        return url

    async def _pick(self, deal: dict, company_name: str, company_domain: str = "") -> tuple[str, str]:
        model_url = (deal.get("_model_source") or "").strip()
        candidates: list[tuple[str, str]] = []  # (url, grounding title)
        if model_url.startswith("http"):
            candidates.append((model_url, ""))
        candidates += [(u, t) for u, t in deal.get("_grounding") or [] if u]
        if not deal.get("vendor"):
            return "", "no vendor"

        fetched = await asyncio.gather(*(self.page(u) for u, _ in candidates))
        best, best_score = "", None
        for (_, title), got in zip(candidates, fetched):
            if got:
                sc = self._score(got[0], got[1], title, deal, company_name, company_domain, model_url)
                if sc is not None and (best_score is None or sc > best_score):
                    best, best_score = got[0], sc
        reached = sum(1 for g in fetched if g)
        if best:
            return best, f"page ({reached}/{len(candidates)} pages reached)"

        found = await self._search(deal, company_name)
        # A search hit only names both firms somewhere, so it must also be about THIS deal:
        # the deal's year, or several of its distinctive topic words, appear in the page.
        names = set(name_tokens(deal.get("vendor", ""))) | set(name_tokens(company_name))
        topic = {w for w in re.findall(r"[a-z]{4,}", (deal.get("description") or "").lower())
                 if w not in names and w not in _COMMON}
        year = (deal.get("last_detected") or deal.get("start_date") or "")[:4]
        for url, title, text in found:
            hits = sum(1 for w in topic if w in text)
            if hits < 3 and not (year.isdigit() and year in text and hits >= 1):
                continue
            sc = self._score(url, text, title, deal, company_name, company_domain, model_url)
            if sc is not None and (best_score is None or sc > best_score):
                best, best_score = url, sc
        if best:
            return best, f"search ({reached}/{len(candidates)} pages reached)"
        return "", f"none ({reached}/{len(candidates)} pages reached, {len(found)} search results)"


async def attach_sources(deals: list[dict], company_name: str, company_domain: str,
                         resolver: SourceResolver) -> int:
    """Set each deal's `source` in place and drop the working fields. Returns how many got one."""
    picks = await asyncio.gather(*(resolver.pick(d, company_name, company_domain) for d in deals),
                                 return_exceptions=True)
    found = 0
    for d, p in zip(deals, picks):
        d["source"] = p if isinstance(p, str) else ""
        found += bool(d["source"])
        d.pop("_model_source", None)
        d.pop("_grounding", None)
    return found
