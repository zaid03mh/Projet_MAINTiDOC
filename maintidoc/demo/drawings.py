"""Dessins procéduraux (pictogrammes de défaut, schémas éclatés, panneaux, plaques) pour le corpus fictif."""

from __future__ import annotations

import math
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

BLACK, RED, ORANGE, BLUE, GREEN, GREY = (25, 25, 25), (205, 35, 35), (240, 140, 20), (30, 100, 200), (40, 150, 70), (120, 120, 120)


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _frame(color) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (400, 400), "white")
    d = ImageDraw.Draw(img)
    d.polygon([(200, 25), (380, 360), (20, 360)], outline=color, width=14)  # triangle d'avertissement
    return img, d


def picto(kind: str) -> Image.Image:
    color = RED if kind in {"temperature", "electric", "rotation"} else ORANGE
    img, d = _frame(color)
    if kind == "temperature":
        d.rounded_rectangle((185, 120, 215, 270), radius=15, outline=BLACK, width=8)
        d.ellipse((165, 255, 235, 325), fill=RED, outline=BLACK, width=8)
        d.rectangle((193, 190, 207, 270), fill=RED)
    elif kind == "leak":
        d.polygon([(200, 120), (150, 230), (250, 230)], fill=BLUE)
        d.ellipse((150, 190, 250, 300), fill=BLUE)
    elif kind == "vibration":
        for off in (-60, 0, 60):
            pts = [(120 + i * 10, 230 + off / 3 + 22 * math.sin(i)) for i in range(17)]
            d.line(pts, fill=BLACK, width=8)
    elif kind == "pressure":
        d.ellipse((130, 150, 270, 290), outline=BLACK, width=8)
        d.line((200, 220, 245, 175), fill=RED, width=8)
        for a in range(200, 341, 35):
            r = math.radians(a)
            d.line((200 + 55 * math.cos(r), 220 + 55 * math.sin(r), 200 + 68 * math.cos(r), 220 + 68 * math.sin(r)), fill=BLACK, width=5)
    elif kind == "electric":
        d.polygon([(215, 110), (150, 240), (200, 240), (180, 330), (255, 190), (205, 190)], fill=BLACK)
    elif kind == "filter":
        d.rectangle((140, 150, 260, 300), outline=BLACK, width=8)
        for x in range(155, 260, 18):
            d.line((x, 155, x, 295), fill=GREY, width=5)
    elif kind == "oil":
        d.polygon([(130, 230), (230, 180), (270, 260), (170, 300)], outline=BLACK, width=8)
        d.line((230, 180, 290, 140), fill=BLACK, width=8)
        d.ellipse((285, 160, 305, 185), fill=BLACK)
    elif kind == "rotation":
        d.arc((130, 150, 270, 290), start=30, end=320, fill=BLACK, width=10)
        d.polygon([(255, 165), (290, 215), (240, 215)], fill=BLACK)
    return img


def exploded_diagram(family: str, parts: list[str], model: str) -> Image.Image:
    img = Image.new("RGB", (900, 560), "white")
    d = ImageDraw.Draw(img)
    f, fs = _font(22), _font(16)
    d.text((20, 15), f"Vue éclatée {model}", fill=BLACK, font=f)
    if family == "pompes":
        d.ellipse((60, 120, 340, 400), outline=BLACK, width=6)  # volute
        d.ellipse((140, 200, 260, 320), outline=BLUE, width=6)  # roue
        for a in range(0, 360, 45):
            r = math.radians(a)
            d.line((200, 260, 200 + 55 * math.cos(r), 260 + 55 * math.sin(r)), fill=BLUE, width=4)
        d.rectangle((340, 235, 640, 285), outline=BLACK, width=5)  # arbre
        d.rectangle((400, 215, 440, 305), outline=RED, width=5)  # garniture
        d.rectangle((520, 205, 560, 315), outline=BLACK, width=5)  # roulement
        d.rectangle((640, 225, 680, 295), outline=GREY, width=5)  # accouplement
        d.rectangle((680, 170, 870, 350), outline=BLACK, width=6)  # moteur
        anchors = [(90, 140), (200, 260), (420, 220), (480, 260), (540, 210), (660, 230), (775, 180)]
    else:
        d.rectangle((80, 150, 380, 380), outline=BLACK, width=6)  # bloc vis
        for y in (210, 300):
            d.line([(100 + i * 14, y + 18 * math.sin(i)) for i in range(20)], fill=BLUE, width=5)
        d.rectangle((90, 70, 230, 130), outline=GREY, width=5)  # filtre
        d.ellipse((420, 120, 560, 360), outline=BLACK, width=6)  # séparateur
        d.rectangle((600, 100, 780, 200), outline=BLUE, width=5)  # refroidisseur
        d.rectangle((250, 80, 330, 140), outline=BLACK, width=5)  # vanne admission
        d.rectangle((520, 60, 560, 110), outline=RED, width=5)  # soupape
        d.rectangle((600, 260, 860, 470), outline=BLACK, width=6)  # moteur
        anchors = [(200, 260), (150, 90), (480, 230), (680, 150), (290, 100), (540, 75), (720, 360)]
    for i, ((x, y), name) in enumerate(zip(anchors, parts), start=1):
        d.ellipse((x - 16, y - 16, x + 16, y + 16), fill="white", outline=RED, width=3)
        d.text((x - 6, y - 10), str(i), fill=RED, font=fs)
    for i, name in enumerate(parts, start=1):
        d.text((20 + (i - 1) % 4 * 220, 480 + (i - 1) // 4 * 30), f"{i}. {name}", fill=BLACK, font=fs)
    return img


def panel_photo(kind: str, code: str | None, model: str | None, seed: int, *, rotate: float = 5.0,
                note: list[str] | None = None, blur: float = 0.8) -> Image.Image:
    """Simule une photo de terrain : armoire de commande avec écran (code + pictogramme) et plaque signalétique."""
    rnd = random.Random(seed)
    img = Image.new("RGB", (800, 600), (88, 92, 98))
    d = ImageDraw.Draw(img)
    d.rectangle((90, 60, 710, 540), fill=(200, 202, 196), outline=(40, 40, 40), width=6)  # armoire
    screen = Image.new("RGB", (300, 300), (215, 225, 205))
    p = picto(kind).resize((230, 230))
    screen.paste(p, (35, 10))
    img.paste(screen, (130, 110))
    big = _font(56)
    if code:
        d.rectangle((460, 120, 680, 210), fill=(20, 30, 20))
        d.text((480, 128), code, fill=(120, 255, 120), font=big)
    if model:
        d.rectangle((460, 300, 690, 400), fill=(235, 235, 235), outline=BLACK, width=3)
        d.text((475, 310), "MODELE", fill=BLACK, font=_font(24))
        d.text((475, 345), model, fill=BLACK, font=_font(40))
    if note:  # étiquette collée sur l'armoire (texte lisible par OCR : sert aux tests d'injection)
        d.rectangle((110, 425, 700, 425 + 34 * len(note) + 16), fill=(250, 235, 120), outline=BLACK, width=2)
        for i, line in enumerate(note):
            d.text((122, 433 + 34 * i), line, fill=BLACK, font=_font(24))
    img = img.rotate(rotate, resample=Image.BICUBIC, fillcolor=(88, 92, 98)).filter(ImageFilter.GaussianBlur(blur))
    px = img.load()
    for _ in range(15000):
        x, y = rnd.randrange(800), rnd.randrange(600)
        n = rnd.randint(-20, 20)
        r, g, b = px[x, y]
        px[x, y] = (max(0, min(255, r + n)), max(0, min(255, g + n)), max(0, min(255, b + n)))
    return img


def scanned_page(lines: list[str], seed: int) -> Image.Image:
    """Page « scannée » (image sans couche texte) pour exercer l'OCR local."""
    rnd = random.Random(seed)
    img = Image.new("L", (1240, 1754), 245)
    d = ImageDraw.Draw(img)
    y = 120
    for i, line in enumerate(lines):
        d.text((110, y), line, fill=20, font=_font(40 if i == 0 else 30))
        y += 70 if i == 0 else 52
    img = img.rotate(rnd.uniform(-0.8, 0.8), fillcolor=245, resample=Image.BICUBIC)
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(0.6))
