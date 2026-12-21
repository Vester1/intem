"""Загрузка официальных документов МИФИ. Владелец: Денис Иртуганов."""
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
import httpx
from .html_document import extract_main
from .ocr import ocr_cache

CATALOG = "https://mephi.ru/sveden/document"
# По точным заголовкам исключаем старые ссылки и документы филиалов.
TITLES = ["положение о промежуточной аттестации обучающихся нияу мифи",
          "положение о порядке перевода, восстановления и отчисления обучающихся нияу мифи",
          "положение о кредитно-модульной системе нияу мифи",
          'правила внутреннего распорядка обучающихся федерального государственного']


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.href, self.parts, self.links = None, [], []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href, self.parts = dict(attrs).get("href"), []

    def handle_data(self, data):
        if self.href:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            self.links.append((" ".join(" ".join(self.parts).split()), urljoin(CATALOG, self.href)))
            self.href = None


def fetch(client, url):
    for _ in range(6):
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in {"mephi.ru", "www.mephi.ru"} or parsed.port not in {None, 443}:
            raise ValueError("Only HTTPS documents on the main mephi.ru website are allowed")
        response = client.get(url)
        if response.is_redirect:
            url = urljoin(url, response.headers["location"])
            continue
        response.raise_for_status()
        if len(response.content) > 40_000_000:
            raise ValueError("Document exceeds 40 MB")
        return response
    raise ValueError("Too many redirects")


SCHOLARSHIPS = "https://mephi.ru/obrdeyat/Stipendia"
STUDENT_PAGES = [
    "https://mephi.ru/Schedule/prava-i-obyazannosti-studentov",
    "https://mephi.ru/students/pravila-vnutrennego-rasporyadka-obuchayushchikhsya",
]


def official_pdf(url):
    parsed = urlparse(url)
    return (parsed.scheme == "https" and parsed.hostname in {"mephi.ru", "www.mephi.ru"}
            and parsed.path.lower().endswith(".pdf"))


def select_admissions(links):
    """Определяет год приёма по опубликованным ссылкам."""
    candidates = []
    for title, url in links:
        years = re.search(r"\b(20\d{2})\s*/\s*(20\d{2})\b", title)
        if "приема" not in title.lower().replace("ё", "е") or not official_pdf(url) or not years:
            continue
        start, end = map(int, years.groups())
        if end == start + 1:
            if title.lower().startswith("приема "):
                title = "Правила " + title
            candidates.append((start, title, url))
    if not candidates:
        raise ValueError("No dated admission rules in official catalog; inspect the catalog")
    latest = max(item[0] for item in candidates)
    selected = []
    for year, title, url in candidates:
        if year != latest:
            continue
        lower = title.lower()
        level = next((name for token, name in [
            ("магистратур", "masters"), ("аспирантур", "postgraduate"),
            ("ординатур", "residency"), ("среднего профессионального", "vocational")]
                      if token in lower), "undergraduate")
        selected.append({"url": url, "title": title, "category": "admissions",
                         "academic_year": f"{latest}/{latest+1}", "education_level": level,
                         "catalog_url": CATALOG, "source_type": "pdf"})
    return selected


def declared_period(title):
    match = re.search(r"с\s+(\d{2}\.\d{2}\.\d{4})\s+по\s+(\d{2}\.\d{2}\.\d{4})", title)
    if not match:
        return {}
    def iso(value):
        return datetime.strptime(value, "%d.%m.%Y").date().isoformat()
    return {"valid_from": iso(match[1]), "valid_until": iso(match[2])}


def sync_mephi(app, directory="data/mephi"):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    entries = {entry["url"]: entry for entry in previous}
    def save():
        temporary = root / "manifest.json.tmp"
        temporary.write_text(json.dumps(list(entries.values()), ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(manifest_path)
    with httpx.Client(timeout=90, follow_redirects=False) as client:
        catalog = fetch(client, CATALOG)
        catalog_document = extract_main(catalog.text, CATALOG)
        core = [{"url": url, "title": title, "category": "core", "catalog_url": CATALOG, "source_type": "pdf"}
                for title, url in catalog_document.links if any(t in title.lower() for t in TITLES) and official_pdf(url)]
        if len(core) < 4:
            raise ValueError("Official catalog changed: expected at least four core documents; inspect the catalog")
        admissions = select_admissions(catalog_document.links)
        scholarship_response = fetch(client, SCHOLARSHIPS)
        scholarship_document = extract_main(scholarship_response.text, SCHOLARSHIPS)
        scholarships = [{"url": url, "title": title, "category": "scholarships", "catalog_url": SCHOLARSHIPS,
                         "source_type": "pdf", **declared_period(title)}
                        for title, url in scholarship_document.links if official_pdf(url)]
        if not scholarships:
            raise ValueError("No scholarship PDF documents found; inspect the page")
        selected = {entry["url"]: entry for entry in core + admissions + scholarships}
        selected[SCHOLARSHIPS] = {"url": SCHOLARSHIPS, "title": scholarship_document.title,
                                 "category": "scholarships", "catalog_url": SCHOLARSHIPS,
                                 "source_type": "html", "document_role": "official_overview"}
        page_responses = {SCHOLARSHIPS: scholarship_response}
        for page_url in STUDENT_PAGES:
            response = fetch(client, page_url)
            document = extract_main(response.text, page_url)
            page_responses[page_url] = response
            selected[page_url] = {"url": page_url, "title": document.title, "category": "student_rules",
                                  "catalog_url": page_url, "source_type": "html",
                                  "document_role": "official_document_index"}
            for title, pdf_url in document.links:
                if not official_pdf(pdf_url):
                    continue
                if pdf_url not in selected:
                    selected[pdf_url] = {"url": pdf_url, "title": title, "category": "student_rules",
                                         "catalog_url": page_url, "source_type": "pdf",
                                         "document_role": "normative_act"}
                selected[pdf_url].setdefault("linked_from", []).append(page_url)
        excluded = [{"url": url, "title": title, "reason": "external_host" if urlparse(url).hostname not in {"mephi.ru", "www.mephi.ru"} else "unsupported_format"}
                    for title, url in scholarship_document.links
                    if url not in selected and urlparse(url).path.lower().endswith((".pdf", ".docx", ".doc", ".rtf"))]
        (root / "excluded-links.json").write_text(json.dumps(excluded, ensure_ascii=False, indent=2), encoding="utf-8")
        failures = []
        for number, (url, spec) in enumerate(selected.items(), 1):
            print(f"[{number}/{len(selected)}] {spec['title'][:90]}", file=sys.stderr, flush=True)
            try:
                response = page_responses.get(url)
                if response is None:
                    response = fetch(client, url)
                if spec["source_type"] == "pdf" and not response.content.startswith(b"%PDF-"):
                    raise ValueError("Expected PDF response")
                filename = hashlib.sha256(url.encode()).hexdigest()[:12] + (".html" if spec["source_type"] == "html" else ".pdf")
                path = root / filename
                path.write_bytes(response.content)
                metadata = {k: v for k, v in spec.items() if k != "url"}
                metadata.update(downloaded_at=datetime.now(timezone.utc).isoformat(),
                                sha256=hashlib.sha256(response.content).hexdigest(), authority="НИЯУ МИФИ",
                                validity="published_in_official_catalog_not_legally_verified")
                try:
                    chunks = app.retrieval.ingest(path, source=url, metadata=metadata)
                    status = "indexed"
                    if path.suffix == ".pdf" and ocr_cache(path).exists():
                        metadata.update(extraction_method="tesseract_ocr", ocr_cache_file=str(ocr_cache(path)))
                except ValueError as exc:
                    if "OCR required" not in str(exc):
                        raise
                    chunks, status = 0, "ocr_required"
                entries[url] = {"url": url, "file": str(path), **metadata, "chunks": chunks, "status": status, "active": True}
                print(f"  {status}: {chunks} фрагментов", file=sys.stderr, flush=True)
            except (httpx.HTTPError, ValueError) as exc:
                failures.append({"url": url, "error_type": type(exc).__name__})
                if url not in entries:
                    entries[url] = {**spec, "status": "download_failed", "chunks": 0, "active": False}
                entries[url]["last_sync_error"] = type(exc).__name__
                print(f"  failed: {type(exc).__name__}", file=sys.stderr, flush=True)
            save()
        # Старые правила архивируем после индексации новых.
        new_admissions_ready = all(entries.get(item["url"], {}).get("status") == "indexed" for item in admissions)
        if new_admissions_ready:
            year = admissions[0]["academic_year"]
            for entry in entries.values():
                if entry.get("category") == "admissions" and entry.get("academic_year") != year:
                    entry["active"] = False
                    with app.store.connect() as db:
                        db.execute("DELETE FROM chunks WHERE source=?", (entry["url"],))
            save()
        if failures:
            print(f"Скачивание не завершено для {len(failures)} источников; см. last_sync_error в манифесте.", file=sys.stderr)
    return list(entries.values())


def index_downloaded(app, directory="data/mephi"):
    """Переиндексирует сохранённые документы."""
    root = Path(directory)
    entries = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for entry in entries:
        if not entry.get("active", True) or entry.get("status") in {"download_failed", "ocr_required"}:
            continue
        path = root / Path(entry["file"]).name
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Downloaded document checksum mismatch: " + str(path))
        metadata = {k: v for k, v in entry.items() if k not in {"url", "file", "chunks", "status", "active", "last_sync_error"}}
        entry["chunks"] = app.retrieval.ingest(path, source=entry["url"], metadata=metadata)
        entry["status"] = "indexed"
    (root / "manifest.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return entries
