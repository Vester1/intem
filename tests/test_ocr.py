import hashlib
import json
from pypdf import PdfWriter
import pytest
from intem.ocr import apply_cached_ocr, ocr_cache
from intem.citations import source_location, source_link


def make_scan(tmp_path):
    path = tmp_path / 'scan.pdf'
    writer = PdfWriter()
    writer.add_blank_page(width=500, height=700)
    writer.add_blank_page(width=500, height=700)
    with path.open('wb') as stream:
        writer.write(stream)
    return path


def write_cache(path, **updates):
    data = {'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'pages': [{'page': 1, 'text': 'ТЕСТОВАЯ ФИКСТУРА. Правила назначения академической стипендии студентам университета.'},
                      {'page': 2, 'text': 'ТЕСТОВАЯ ФИКСТУРА. Порядок подачи заявления на государственную социальную стипендию.'}]}
    data.update(updates)
    ocr_cache(path).write_text(json.dumps(data, ensure_ascii=False))


def test_scan_uses_hash_verified_page_mapped_cache(app, tmp_path):
    path = make_scan(tmp_path)
    write_cache(path)
    count = app.retrieval.ingest(path, source='https://mephi.ru/test-scan.pdf')
    assert count == 2
    rows = app.retrieval.search('социальная стипендия')
    row = next(r for r in rows if r['page'] == 2)
    assert row['metadata']['extraction_method'] == 'tesseract_ocr'
    assert source_location(row) == 'стр. 2, OCR'
    assert source_link(row) == 'https://mephi.ru/test-scan.pdf#page=2'


def test_stale_ocr_cache_is_rejected(app, tmp_path):
    path = make_scan(tmp_path)
    write_cache(path, source_sha256='wrong-hash')
    with pytest.raises(ValueError, match='does not match'):
        app.retrieval.ingest(path)
    assert not app.store.chunks()


def test_ocr_page_numbers_cannot_be_reassigned(tmp_path):
    path = make_scan(tmp_path)
    write_cache(path, pages=[{'page': 99, 'text': 'wrong page'}])
    with pytest.raises(ValueError, match='page map'):
        apply_cached_ocr(path, [(1, ''), (2, '')])


def test_native_text_is_preserved_when_cache_exists(tmp_path):
    path = make_scan(tmp_path)
    write_cache(path)
    original = 'Исходный текстовый слой страницы с нормативной информацией, достаточный для индексации.'
    pages, metadata = apply_cached_ocr(path, [(1, original), (2, '')])
    assert pages[0] == (1, original)
    assert metadata['ocr_pages'] == [2]
