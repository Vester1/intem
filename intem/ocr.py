"""Распознавание PDF с привязкой к хешу и номеру страницы."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from pypdf import PdfReader


PROJECT = Path(__file__).resolve().parent.parent


def tesseract_runtime():
    environment = os.environ.copy()
    executable = shutil.which('tesseract')
    if not executable:
        root = PROJECT / 'var/ocr/runtime/usr'
        executable = root / 'bin/tesseract'
        if not executable.is_file():
            raise ValueError('Tesseract is unavailable; install it or run tools/bootstrap_ocr.py')
        environment['LD_LIBRARY_PATH'] = str(root / 'lib/x86_64-linux-gnu') + (':' + environment['LD_LIBRARY_PATH'] if environment.get('LD_LIBRARY_PATH') else '')
        environment['TESSDATA_PREFIX'] = str(root / 'share/tesseract-ocr/5/tessdata')
    environment['OMP_THREAD_LIMIT'] = '1'
    return str(executable), environment


def ocr_cache(path):
    path = Path(path)
    return path.with_suffix(path.suffix + '.ocr.json')


def apply_cached_ocr(path, pages):
    cache = ocr_cache(path)
    if not cache.exists():
        return pages, {}
    data = json.loads(cache.read_text(encoding='utf-8'))
    if data['source_sha256'] != hashlib.sha256(Path(path).read_bytes()).hexdigest():
        raise ValueError('OCR cache does not match the original PDF; rerun OCR')
    by_page = {item['page']: item for item in data['pages']}
    if set(by_page) != {page for page, _ in pages}:
        raise ValueError('OCR page map does not match the original PDF')
    used = [page for page, text in pages if len(text.strip()) < 40 and len(by_page[page]['text'].strip()) >= 40]
    result = [(page, by_page[page]['text'] if page in used else text) for page, text in pages]
    return result, {'extraction_method': 'tesseract_ocr', 'ocr_pages': used,
                    'ocr_cache_file': str(cache),
                    'ocr_warning': 'OCR может ошибаться в числах, датах и формулировках; сверяйте их с оригиналом PDF.'}


def recognize_pdf(path, workers=4):
    path = Path(path).resolve()
    executable, environment = tesseract_runtime()
    if not shutil.which('pdftoppm'):
        raise ValueError('pdftoppm is required for PDF OCR')
    page_count = len(PdfReader(path).pages)
    def recognize(page):
        with TemporaryDirectory(prefix='intem-ocr-') as temp:
            prefix = str(Path(temp) / 'page')
            subprocess.run(['pdftoppm', '-f', str(page), '-l', str(page), '-r', '200', '-singlefile', '-png', str(path), prefix],
                           check=True, capture_output=True, timeout=90)
            output = str(Path(temp) / 'recognized')
            subprocess.run([executable, prefix + '.png', output, '-l', 'rus+eng', '--psm', '3', 'txt', 'tsv'],
                           check=True, capture_output=True, timeout=120, env=environment)
            text = Path(output + '.txt').read_text(encoding='utf-8')
            with open(output + '.tsv', encoding='utf-8') as stream:
                confidence = [float(r['conf']) for r in csv.DictReader(stream, delimiter='\t') if r.get('text', '').strip() and float(r['conf']) >= 0]
            return {'page': page, 'text': text, 'mean_confidence': round(sum(confidence)/len(confidence), 2) if confidence else None}
    pages = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(recognize, page) for page in range(1, page_count + 1)]
        for completed, future in enumerate(as_completed(futures), 1):
            pages.append(future.result())
            if completed % 5 == 0 or completed == page_count:
                print(f'OCR {path.name}: {completed}/{page_count}', file=sys.stderr, flush=True)
    data = {'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'engine': 'tesseract-5',
            'languages': 'rus+eng', 'dpi': 200, 'pages': sorted(pages, key=lambda p: p['page'])}
    cache = ocr_cache(path)
    temp = cache.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(cache)
    return cache


def ocr_downloaded(app, directory='data/mephi'):
    root = Path(directory)
    manifest = root / 'manifest.json'
    entries = json.loads(manifest.read_text(encoding='utf-8'))
    for entry in entries:
        if not entry.get('active', True) or entry.get('status') != 'ocr_required':
            continue
        path = root / Path(entry['file']).name
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Original document checksum mismatch before OCR')
        recognize_pdf(path)
        metadata = {k: v for k, v in entry.items() if k not in {'url', 'file', 'chunks', 'status', 'active'}}
        count = app.retrieval.ingest(path, source=entry['url'], metadata=metadata)
        entry.update(status='indexed', chunks=count, extraction_method='tesseract_ocr', ocr_cache_file=str(ocr_cache(path)))
        temp = manifest.with_suffix('.tmp')
        temp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(manifest)
        print(f'Indexed OCR: {path.name}, {count} фрагментов', file=sys.stderr, flush=True)
    return entries
