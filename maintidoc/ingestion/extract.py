"""Extraction PDF (PyMuPDF), OCR local (RapidOCR/ONNX) pour les pages scannées, découpage en chunks
et extraction des figures avec leur légende. Toutes les métadonnées utiles sont conservées
(document, version, statut, page, section, figure, droits d'accès)."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pymupdf
from PIL import Image

FIG_RX = re.compile(r"^(Figure\s+\d+)\s*[-–:]\s*(.+)$")
SECTION_RX = re.compile(r"^\d+\.\s+\S")
HEADER_RX = re.compile(r"^[A-Z]{2}-[\w-]+ \| .+ \| version .+$|^Page \d+$")


@dataclass
class Chunk:
    chunk_id: str
    text: str
    page: int
    section: str
    meta: dict = field(default_factory=dict)


@dataclass
class FigureItem:
    figure_id: str
    page: int
    label: str
    caption: str
    image_bytes: bytes
    ext: str
    meta: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def ocr_image(img: Image.Image) -> str:
    """OCR local (aucune donnée envoyée à l'extérieur). Retourne les lignes triées de haut en bas."""
    result, _ = _ocr_engine()(np.array(img.convert("RGB")))
    if not result:
        return ""
    lines = sorted(result, key=lambda r: (round(r[0][0][1] / 15), r[0][0][0]))
    return "\n".join(r[1] for r in lines if float(r[2]) > 0.5)


def page_text(page: pymupdf.Page) -> tuple[str, bool]:
    """Texte de la page ; bascule sur l'OCR si la page n'a pas de couche texte (page scannée)."""
    txt = page.get_text("text", sort=True).strip()
    if len(txt) >= 20:
        return txt, False
    pix = page.get_pixmap(dpi=150)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return ocr_image(img), True


def _clean_lines(text: str) -> list[str]:
    return [l.strip() for l in text.splitlines() if l.strip() and not HEADER_RX.match(l.strip())]


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;:])\s+(?=[A-ZÉÈÀ0-9])", text) if s.strip()]


def chunk_page(lines: list[str], doc_meta: dict, page_no: int, current_section: str, max_chars: int = 700, overlap: int = 1) -> tuple[list[Chunk], str]:
    """Regroupe les phrases par section en chunks de ~max_chars avec recouvrement d'une phrase."""
    blocks: list[tuple[str, list[str]]] = []
    buf: list[str] = []
    for line in lines:
        if FIG_RX.match(line):
            continue  # les légendes sont indexées avec les figures
        if SECTION_RX.match(line) and len(line) < 90:
            if buf:
                blocks.append((current_section, buf))
            current_section, buf = line, []
        else:
            buf.append(line)
    if buf:
        blocks.append((current_section, buf))

    chunks: list[Chunk] = []
    for section, blines in blocks:
        sentences = _split_sentences(" ".join(blines))
        cur: list[str] = []
        for s in sentences:
            if cur and len(" ".join(cur + [s])) > max_chars:
                chunks.append(_mk_chunk(doc_meta, page_no, section, cur, len(chunks)))
                cur = cur[-overlap:] if overlap else []
            cur.append(s)
        if cur:
            chunks.append(_mk_chunk(doc_meta, page_no, section, cur, len(chunks)))
    return chunks, current_section


def _mk_chunk(doc_meta: dict, page_no: int, section: str, sentences: list[str], idx: int) -> Chunk:
    body = " ".join(sentences)
    # Le titre et la section sont préfixés : ils portent le contexte (modèle, type de document).
    text = f"{doc_meta['title']} — {section}\n{body}" if section else f"{doc_meta['title']}\n{body}"
    return Chunk(f"{doc_meta['doc_id']}:p{page_no}:c{idx}", text, page_no, section, dict(doc_meta))


def extract_figures(doc: pymupdf.Document, page: pymupdf.Page, doc_meta: dict) -> list[FigureItem]:
    figures = []
    words_lines = _clean_lines(page.get_text("text", sort=True))
    captions = [FIG_RX.match(l) for l in words_lines]
    captions = [m for m in captions if m]
    seen: set[int] = set()
    for i, info in enumerate(page.get_images(full=True)):
        xref = info[0]
        if xref in seen:
            continue
        seen.add(xref)
        rects = page.get_image_rects(xref)
        if rects and rects[0].width > page.rect.width * 0.9:
            continue  # page scannée entière : ce n'est pas une figure
        label, caption = "Figure ?", ""
        if rects:
            below = page.get_text("text", clip=pymupdf.Rect(0, rects[0].y1, page.rect.width, rects[0].y1 + 40)).strip()
            m = FIG_RX.match(below.splitlines()[0]) if below else None
            if m:
                label, caption = m.group(1), m.group(2).strip()
        if not caption and i < len(captions):
            label, caption = captions[i].group(1), captions[i].group(2)
        raw = doc.extract_image(xref)
        figures.append(FigureItem(f"{doc_meta['doc_id']}:p{page.number + 1}:{label.replace(' ', '')}", page.number + 1, label, caption,
                                  raw["image"], raw["ext"], dict(doc_meta)))
    return figures


def extract_document(path, doc_meta: dict) -> tuple[list[Chunk], list[FigureItem], dict]:
    doc = pymupdf.open(path)
    chunks, figures, ocr_pages = [], [], []
    section = ""
    for page in doc:
        text, used_ocr = page_text(page)
        if used_ocr:
            ocr_pages.append(page.number + 1)
        page_chunks, section = chunk_page(_clean_lines(text), doc_meta | {"ocr": used_ocr}, page.number + 1, section)
        chunks += page_chunks
        figures += extract_figures(doc, page, doc_meta)
    stats = {"pages": doc.page_count, "ocr_pages": ocr_pages, "chunks": len(chunks), "figures": len(figures)}
    doc.close()
    return chunks, figures, stats
