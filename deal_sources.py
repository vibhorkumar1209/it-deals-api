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

A deal with no page that passes gets source "" rather than a wrong link.
"""
from __future__ import annotations

import asyncio
import html
import logging
import re
from urllib.parse import urlparse, urlunparse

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

    async def pick(self, deal: dict, company_name: str, company_domain: str = "") -> str:
        vendor = deal.get("vendor", "")
        model_url = (deal.get("_model_source") or "").strip()
        candidates: list[tuple[str, str]] = []  # (url, grounding title)
        if model_url.startswith("http"):
            candidates.append((model_url, ""))
        candidates += [(u, t) for u, t in deal.get("_grounding") or [] if u]
        if not candidates or not vendor:
            return ""

        fetched = await asyncio.gather(*(self.page(u) for u, _ in candidates))
        want = set(re.findall(r"[a-z0-9]+", f"{vendor} {deal.get('description', '')}".lower()))
        vendor_toks, buyer_toks = name_tokens(vendor), name_tokens(company_name)
        model_norm = _norm(model_url) if model_url else ""
        best, best_score = "", None
        for (url, title), got in zip(candidates, fetched):
            if not got:
                continue
            final, text = got
            host = _host(final)
            if _is_third_party(host) or not _mentions(text, vendor) or not _mentions(text, company_name):
                continue
            own = (any(t in host for t in vendor_toks if len(t) > 2)
                   or any(t in host for t in buyer_toks if len(t) > 2)
                   or (company_domain and _host("https://" + company_domain.split("/")[0]) in host))
            score = (
                4 * own
                + 2 * any(host == w or host.endswith("." + w) for w in _WIRES)
                + 3 * (url == model_url or _norm(final) == model_norm)
                + min(len(want & set(re.findall(r"[a-z0-9]+", (title or "").lower()))), 5) * 0.2
            )
            if best_score is None or score > best_score:
                best, best_score = final, score
        return best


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
