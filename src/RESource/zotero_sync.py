"""Sync a manuscript's DOI references with one Zotero collection and export a .bib.

Author: Md Eliasinul Islam

What it does
1. Reads every DOI in a Markdown manuscript.
2. Looks each one up in the whole Zotero library, by DOI and then by title
   (so nothing is duplicated).
   - already in the target collection: nothing to do;
   - in the library but elsewhere: the existing item is also filed in the collection;
   - not in the library: a new item is built from the publisher record at doi.org.
3. Exports the collection to ``references.bib`` and ``references.json`` (CSL JSON)
   next to the manuscript, for ``pandoc --citeproc``.

Without ``--apply`` it only reports; nothing is written to Zotero.

The library location (collection), the manuscript of each paper and its data and
software sources are set in ``config/zotero.yaml``; ``--paper <name>`` reads them.

Credentials: ``credentials/zotero_api.yaml`` (git-ignored), one line
``<zotero username>:<api key>``. The key is never printed.

Example
    uv run python -m RESource.zotero_sync --paper bc_iul_policy_brief            # report only
    uv run python -m RESource.zotero_sync --paper bc_iul_policy_brief --apply    # write

Ported from PyPSA_BC (workflow/scripts/documentation/zotero_sync.py) so that both
repositories share one mechanism: Zotero is the source of truth, the .bib is a copy.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.zotero.org"
# Parentheses are allowed inside a DOI (e.g. 10.1061/(ASCE)WR.1943-5452.0001343);
# an unbalanced closing one, as in "(https://doi.org/10.x/y)", is removed by normalise_doi.
DOI_PATTERN = re.compile(r"10\.\d{4,9}/[^\s\"'<>\]|,;]+", re.IGNORECASE)
CSL_TO_ZOTERO_TYPE = {
    "article-journal": "journalArticle",
    "article": "preprint",
    "posted-content": "preprint",
    "report": "report",
    "thesis": "thesis",
    "book": "book",
    "chapter": "bookSection",
    "paper-conference": "conferencePaper",
    "dataset": "dataset",
}


def normalise_doi(text: str) -> str:
    """Lower-case DOI without resolver prefix or trailing punctuation."""
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", text.strip(), flags=re.IGNORECASE)
    while True:
        trimmed = doi.rstrip(".")
        if trimmed.endswith(")") and trimmed.count(")") > trimmed.count("("):
            trimmed = trimmed[:-1]
        if trimmed == doi:
            return doi.lower()
        doi = trimmed


def extract_dois(markdown: str) -> list[str]:
    """Unique DOIs in order of first appearance."""
    seen: dict[str, None] = {}
    for match in DOI_PATTERN.findall(markdown):
        seen.setdefault(normalise_doi(match), None)
    return list(seen)


def item_dois(data: dict) -> set[str]:
    """DOIs carried by a Zotero item in its DOI, url or extra field."""
    text = " ".join(str(data.get(field, "")) for field in ("DOI", "url", "extra"))
    return {normalise_doi(m) for m in DOI_PATTERN.findall(text)}


def title_key(title: str) -> str:
    """Title reduced to lower-case letters and digits, for matching items that lack a DOI."""
    return re.sub(r"[^a-z0-9]", "", str(title).lower())


def csl_to_zotero(csl: dict, template: dict, doi: str, collection_key: str) -> dict:
    """Fill a Zotero item template from a CSL JSON record. Unknown fields are skipped."""
    item = dict(template)

    def put(field: str, value) -> None:
        if value and field in item:
            item[field] = str(value)

    put("title", csl.get("title"))
    put("publicationTitle", csl.get("container-title"))
    put("repository", csl.get("publisher"))
    put("volume", csl.get("volume"))
    put("issue", csl.get("issue"))
    put("pages", csl.get("page") or csl.get("article-number"))
    put("ISSN", csl.get("ISSN")[0] if isinstance(csl.get("ISSN"), list) else csl.get("ISSN"))
    put("DOI", doi)
    put("url", f"https://doi.org/{doi}")
    parts = (csl.get("issued") or {}).get("date-parts") or [[]]
    put("date", "-".join(f"{int(p):02d}" if i else str(p) for i, p in enumerate(parts[0])))
    if "DOI" not in item:  # item types without a DOI field keep it in extra
        put("extra", f"DOI: {doi}")
    item["creators"] = [
        {"creatorType": "author", "lastName": a["family"], "firstName": a.get("given", "")}
        if "family" in a
        else {"creatorType": "author", "name": a.get("literal") or a.get("name", "")}
        for a in csl.get("author", [])
    ]
    item["collections"] = [collection_key]
    return item


class Zotero:
    """Minimal Zotero web API client (stdlib only)."""

    def __init__(self, credentials: Path):
        line = credentials.read_text().strip()
        if ":" not in line:
            raise ValueError(f"{credentials}: expected one line '<username>:<api key>'")
        self._key = line.split(":", 1)[1].strip()
        self.user_id = self._request("GET", "/keys/current")["userID"]
        self.prefix = f"/users/{self.user_id}"

    def _request(self, method: str, path: str, body=None, headers=None, raw=False):
        request = urllib.request.Request(
            API + path,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Zotero-API-Key": self._key,
                "Zotero-API-Version": "3",
                "Content-Type": "application/json",
                **(headers or {}),
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read().decode()
        return payload if raw else (json.loads(payload) if payload else None)

    def paged(self, path: str) -> list[dict]:
        out, start = [], 0
        joiner = "&" if "?" in path else "?"
        while True:
            page = self._request("GET", f"{self.prefix}{path}{joiner}limit=100&start={start}")
            out += page
            if len(page) < 100:
                return out
            start += 100

    def collection_key(self, path: str) -> str:
        """Resolve 'Parent/Child' to a collection key; fail if absent or ambiguous."""
        collections = self.paged("/collections")
        parent = False
        for name in path.split("/"):
            hits = [
                c
                for c in collections
                if c["data"]["name"] == name and c["data"]["parentCollection"] == parent
            ]
            if len(hits) != 1:
                raise LookupError(f"collection '{name}' in '{path}': {len(hits)} matches")
            parent = hits[0]["key"]
        return parent

    def add_to_collection(self, item: dict, collection_key: str) -> None:
        collections = sorted(set(item["data"].get("collections", [])) | {collection_key})
        self._request(
            "PATCH",
            f"{self.prefix}/items/{item['key']}",
            {"collections": collections},
            {"If-Unmodified-Since-Version": str(item["version"])},
        )

    def create(self, item: dict) -> str:
        result = self._request("POST", f"{self.prefix}/items", [item])
        if result.get("failed"):
            raise RuntimeError(f"Zotero rejected item: {result['failed']}")
        return result["successful"]["0"]["key"]

    def item(self, key: str) -> dict:
        return self._request("GET", f"{self.prefix}/items/{key}")

    def template(self, item_type: str) -> dict:
        return self._request("GET", f"/items/new?itemType={item_type}")

    def export(self, collection_key: str, fmt: str) -> str:
        chunks, start = [], 0
        while True:
            chunk = self._request(
                "GET",
                f"{self.prefix}/collections/{collection_key}/items/top"
                f"?format={fmt}&limit=100&start={start}",
                raw=True,
            )
            chunks.append(chunk)
            if chunk.count("\n@") + chunk.startswith("@") < 100 and fmt == "bibtex":
                break
            if fmt != "bibtex" and len(json.loads(chunk)["items"]) < 100:
                break
            start += 100
        if fmt == "bibtex":
            return "\n".join(chunks)
        return json.dumps(
            [i for c in chunks for i in json.loads(c)["items"]], indent=1, ensure_ascii=False
        )


def fetch_csl(doi: str) -> dict:
    """Publisher metadata for a DOI as CSL JSON (doi.org content negotiation)."""
    request = urllib.request.Request(
        "https://doi.org/" + urllib.parse.quote(doi, safe="/"),
        headers={"Accept": "application/vnd.citationstyles.csl+json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--paper", help="paper name in the config file")
    parser.add_argument("--config", type=Path, default=Path("config/zotero.yaml"))
    parser.add_argument("--manuscript", type=Path, help="overrides the config")
    parser.add_argument("--collection", help="overrides the config")
    parser.add_argument("--credentials", type=Path, help="overrides the config")
    parser.add_argument(
        "--apply", action="store_true", help="write to Zotero (default: report only)"
    )
    parser.add_argument("--no-export", action="store_true", help="skip references.bib / .json")
    args = parser.parse_args()

    import yaml  # only the command line needs it; the helpers above are stdlib-only

    config = yaml.safe_load(args.config.read_text())["zotero"] if args.config.exists() else {}
    paper = {}
    if args.paper:
        if args.paper not in config.get("papers", {}):
            parser.error(f"paper '{args.paper}' is not defined in {args.config}")
        paper = config["papers"][args.paper]
    args.manuscript = args.manuscript or Path(paper.get("manuscript", ""))
    args.collection = args.collection or config.get("collection")
    args.credentials = args.credentials or Path(
        config.get("credentials", "credentials/zotero_api.yaml")
    )
    if not args.manuscript.is_file() or not args.collection:
        parser.error("give --paper, or --manuscript and --collection")

    dois = extract_dois(args.manuscript.read_text())
    dois += [d for d in map(normalise_doi, paper.get("extra_dois", [])) if d not in dois]
    zotero = Zotero(args.credentials)
    target = zotero.collection_key(args.collection)
    print(f"library: user {zotero.user_id}, collection: {args.collection} ({target})")

    by_doi: dict[str, list[dict]] = {}
    by_title: dict[str, list[dict]] = {}
    for item in zotero.paged("/items/top"):
        for doi in item_dois(item["data"]):
            by_doi.setdefault(doi, []).append(item)
        if item["data"].get("title"):
            by_title.setdefault(title_key(item["data"]["title"]), []).append(item)

    counts = {"in collection": 0, "filed from library": 0, "created": 0, "failed": 0}
    for doi in dois:
        matches = by_doi.get(doi, [])
        csl = None
        if not matches:
            try:
                csl = fetch_csl(doi)
            except (urllib.error.URLError, ValueError) as error:
                counts["failed"] += 1
                print(f"FAILED   {doi}  (no publisher record: {error})")
                continue
            # An item saved without its DOI is still the same work: match it by title.
            matches = by_title.get(title_key(csl.get("title", "")), [])
        if any(target in m["data"].get("collections", []) for m in matches):
            counts["in collection"] += 1
            print(f"ok       {doi}")
        elif matches:
            counts["filed from library"] += 1
            print(f"file     {doi}  (existing item {matches[0]['key']})")
            if args.apply:
                zotero.add_to_collection(matches[0], target)
        else:
            item_type = CSL_TO_ZOTERO_TYPE.get(csl.get("type", ""), "journalArticle")
            counts["created"] += 1
            print(f"create   {doi}  ({item_type}: {str(csl.get('title'))[:60]})")
            if args.apply:
                zotero.create(csl_to_zotero(csl, zotero.template(item_type), doi, target))

    for key, label in paper.get("existing_items", {}).items():
        item = zotero.item(key)
        if target in item["data"].get("collections", []):
            counts["in collection"] += 1
            print(f"ok       {key}  {label}")
        else:
            counts["filed from library"] += 1
            print(f"file     {key}  {label}")
            if args.apply:
                zotero.add_to_collection(item, target)

    print({**counts, "applied": args.apply})
    if not args.no_export:
        for fmt, suffix in (("bibtex", ".bib"), ("csljson", ".json")):
            out = args.manuscript.with_name("references" + suffix)
            out.write_text(zotero.export(target, fmt))
            print(f"wrote {out}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
