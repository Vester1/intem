"""Локальная установка пакетов OCR для Ubuntu и Debian."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent.parent / 'var/ocr'
packages, runtime = root / 'packages', root / 'runtime'
packages.mkdir(parents=True, exist_ok=True)
runtime.mkdir(parents=True, exist_ok=True)
subprocess.run(['apt-get', 'download', 'tesseract-ocr', 'libtesseract5', 'libleptonica6',
                'tesseract-ocr-rus', 'tesseract-ocr-eng', 'tesseract-ocr-osd'], cwd=packages, check=True)
for package in packages.glob('*.deb'):
    subprocess.run(['dpkg-deb', '--extract', str(package), str(runtime)], check=True)
print('Local Tesseract runtime:', runtime)
