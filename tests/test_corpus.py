import json
import hashlib
import pytest
from intem.corpus import select_admissions, declared_period, index_downloaded
from intem.html_document import extract_main
from intem.citations import source_link, source_location


def test_latest_published_admission_year_is_selected():
    selected = select_admissions([
        ('Правила приема бакалавриат 2025/2026 учебный год', 'https://mephi.ru/old.pdf'),
        ('Правила приема бакалавриат 2026/2027 учебный год', 'https://mephi.ru/new.pdf'),
        ('Правила приема магистратура 2026/2027 учебный год', 'https://mephi.ru/master.pdf'),
        ('Правила приема 2028/2029 учебный год', 'https://another.example/future.pdf'),
        ('Правила приема 2029/2030 учебный год', 'https://mephi.ru/signature.pdf.sig'),
        ('Отчет 2030/2031', 'https://mephi.ru/report.pdf'),
    ])
    assert {s['url'] for s in selected} == {'https://mephi.ru/new.pdf', 'https://mephi.ru/master.pdf'}
    assert all(s['academic_year'] == '2026/2027' for s in selected)
    assert {s['education_level'] for s in selected} == {'undergraduate', 'masters'}


def test_no_dated_rules_does_not_guess_a_year():
    with pytest.raises(ValueError, match='No dated admission rules'):
        select_admissions([('Правила приема без года', 'https://mephi.ru/rules.pdf')])


def test_scholarship_period_is_preserved():
    assert declared_period('Приказ на период с 01.02.2025 по 31.01.2026') == {'valid_from': '2025-02-01', 'valid_until': '2026-01-31'}
    assert declared_period('Положение о стипендиях') == {}


def scholarship_html():
    return '''<nav>НЕ ИНДЕКСИРОВАТЬ МЕНЮ <a href="/menu.pdf">Меню</a></nav>
    <h1 id="page-title">Виды стипендий</h1>
    <div class="field field-name-body"><div><p>Государственные академические стипендии.
    <a href="/norms.pdf">Порядок назначения стипендий обучающимся университета</a></p>
    <script>do_not_index_secret_script()</script></div></div>
    <footer>НЕ ИНДЕКСИРОВАТЬ ПОДВАЛ</footer>'''


def test_html_article_excludes_navigation_and_scripts():
    doc = extract_main(scholarship_html(), 'https://mephi.ru/obrdeyat/Stipendia')
    assert doc.title == 'Виды стипендий'
    assert doc.links == [('Порядок назначения стипендий обучающимся университета', 'https://mephi.ru/norms.pdf')]
    assert 'Государственные академические' in doc.text
    assert 'МЕНЮ' not in doc.text and 'ПОДВАЛ' not in doc.text and 'secret_script' not in doc.text


def test_html_layout_failure_is_explicit():
    with pytest.raises(ValueError, match='body is missing'):
        extract_main('<html>Страница изменилась</html>', 'https://mephi.ru/page')


def test_html_is_indexed_and_cited_as_a_webpage(app, tmp_path):
    path = tmp_path / 'scholarships.html'
    path.write_text(scholarship_html())
    app.retrieval.ingest(path, source='https://mephi.ru/obrdeyat/Stipendia')
    result = app.retrieval.search('академические стипендии')[0]
    assert result['metadata']['source_type'] == 'html'
    assert source_link(result) == 'https://mephi.ru/obrdeyat/Stipendia'
    assert source_location(result) == 'веб-страница'


def test_offline_index_skips_archived_and_unavailable_entries(app, tmp_path):
    path = tmp_path / 'active.txt'
    path.write_text('Правила назначения государственной академической стипендии обучающимся университета.')
    entries = [
        {'url': 'https://mephi.ru/active.pdf', 'file': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'active': True, 'status': 'indexed'},
        {'url': 'https://mephi.ru/old.pdf', 'active': False, 'status': 'indexed'},
        {'url': 'https://mephi.ru/missing.pdf', 'active': False, 'status': 'download_failed'},
    ]
    (tmp_path / 'manifest.json').write_text(json.dumps(entries))
    index_downloaded(app, tmp_path)
    assert len(app.store.chunks()) == 1
    assert app.store.chunks()[0]['source'] == 'https://mephi.ru/active.pdf'


def test_sync_preserves_manifest_and_archives_only_old_admissions(app, tmp_path, monkeypatch):
    import httpx
    from intem.corpus import sync_mephi, CATALOG, SCHOLARSHIPS, TITLES, STUDENT_PAGES
    original_client = httpx.Client
    core_links = ''.join(f'<a href="https://mephi.ru/core-{i}.pdf">{title}</a>' for i, title in enumerate(TITLES))
    catalog = '<div class="field-name-body">' + core_links + '<a href="/new.pdf">Правила приема магистратура 2026/2027 учебный год</a><a href="/old.pdf">Правила приема 2025/2026 учебный год</a></div>'
    scholarships = '<h1 id="page-title">Виды стипендий</h1><div class="field-name-body"><a href="/stip.pdf">Положение о государственных академических стипендиях обучающихся</a></div>'
    def handler(request):
        if str(request.url) == CATALOG:
            return httpx.Response(200, text=catalog)
        if str(request.url) == SCHOLARSHIPS:
            return httpx.Response(200, text=scholarships)
        if str(request.url) in STUDENT_PAGES:
            return httpx.Response(200, text='<h1 id="page-title">Права и обязанности студентов</h1><div class="field-name-body"><a href="/student-rules.pdf">Положение о правах, обязанностях и внутреннем распорядке обучающихся</a></div>')
        return httpx.Response(200, content=b'%PDF-test')
    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: original_client(transport=httpx.MockTransport(handler)))
    ingested = []
    def ingest(path, source=None, metadata=None):
        ingested.append((source, metadata))
        return 1
    monkeypatch.setattr(app.retrieval, 'ingest', ingest)
    (tmp_path / 'manifest.json').write_text(json.dumps([
        {'url': 'https://mephi.ru/custom.pdf', 'title': 'Дополнительный источник', 'status': 'indexed', 'active': True},
        {'url': 'https://mephi.ru/old.pdf', 'category': 'admissions', 'academic_year': '2025/2026', 'status': 'indexed', 'active': True},
    ]))
    result = sync_mephi(app, tmp_path)
    by_url = {e['url']: e for e in result}
    assert by_url['https://mephi.ru/custom.pdf']['active']
    assert not by_url['https://mephi.ru/old.pdf']['active']
    assert by_url['https://mephi.ru/new.pdf']['academic_year'] == '2026/2027'
    assert by_url[SCHOLARSHIPS]['source_type'] == 'html'
    assert not any(source.endswith('/old.pdf') for source, _ in ingested)
    for page in STUDENT_PAGES:
        assert by_url[page]['source_type'] == 'html'
        assert by_url[page]['document_role'] == 'official_document_index'
    assert by_url['https://mephi.ru/student-rules.pdf']['linked_from'] == STUDENT_PAGES
    assert sum(source.endswith('/student-rules.pdf') for source, _ in ingested) == 1
    assert len(ingested) == 10  # Семь исходных документов, две HTML-страницы и общий PDF.
