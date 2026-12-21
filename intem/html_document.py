"""Извлечение основного текста страниц МИФИ."""
from html.parser import HTMLParser
from urllib.parse import urljoin
import re


class MainContent(HTMLParser):
    def __init__(self, url):
        super().__init__()
        self.url = url
        self.depth = 0
        self.found = False
        self.skip = 0
        self.in_title = False
        self.title_parts, self.parts, self.links = [], [], []
        self.href, self.link_parts = None, []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'h1' and attrs.get('id') == 'page-title':
            self.in_title = True
        if tag == 'div':
            if self.depth:
                self.depth += 1
            elif 'field-name-body' in attrs.get('class', '').split():
                self.depth = 1
                self.found = True
        if not self.depth:
            return
        if tag in {'script', 'style'}:
            self.skip += 1
        if tag in {'p', 'li', 'tr', 'h1', 'h2', 'h3', 'br'}:
            self.parts.append('\n')
        if tag == 'a':
            self.href = urljoin(self.url, attrs.get('href', ''))
            self.link_parts = []

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)
        if self.depth and not self.skip:
            self.parts.append(data)
            if self.href:
                self.link_parts.append(data)

    def handle_endtag(self, tag):
        if tag == 'h1':
            self.in_title = False
        if not self.depth:
            return
        if tag == 'a' and self.href:
            self.links.append((' '.join(' '.join(self.link_parts).split()), self.href))
            self.href = None
        if tag in {'p', 'li', 'tr', 'h1', 'h2', 'h3'}:
            self.parts.append('\n')
        if tag in {'script', 'style'} and self.skip:
            self.skip -= 1
        if tag == 'div':
            self.depth -= 1

    @property
    def title(self):
        return ' '.join(' '.join(self.title_parts).split())

    @property
    def text(self):
        return '\n'.join(line for part in ''.join(self.parts).splitlines() if (line := re.sub(r'\s+', ' ', part).strip()))


def extract_main(html, url):
    document = MainContent(url)
    document.feed(html)
    if not document.found or len(document.text) < 40:
        raise ValueError('MEPhI article body is missing or empty; inspect page layout')
    return document
