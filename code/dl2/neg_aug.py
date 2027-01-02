from __future__ import annotations

import random
import re
from typing import Optional, Tuple

# 4 pola eksklusif yang muncul di kueri_train.csv (TRAINING ONLY)
_TRAIN_NEG_PATTERNS: list[tuple[str, re.Pattern[str], int, int]] = [
    ("front", re.compile(r"^(?:yang|yg)\s+(.+?)\s+aku\s+lewati\s+dulu\.\s+(.+)$", re.I), 2, 1),
    ("front", re.compile(r"^bukan\s+(?:yang|yg)\s+(.+?)\s+ya\.\s+(.+)$", re.I), 2, 1),
    ("front", re.compile(r"^jangan\s+(?:yang|yg)\s+(.+?)\.\s+(.+)$", re.I), 2, 1),
    ("back", re.compile(r"^(.+?)\s+tolong\s+jangan\s+(?:yang|yg)\s+(.+?)\.\s*$", re.I), 1, 2),
]

# v2: bebas kata kerja niat positif/permintaan agar tidak menciptakan shortcut OOV (seperti 'mau' di exp4)
_PRE_NOMINAL_TEMPLATES = [
    "Jangan {y} {x}.",
    "Jangan dulu {y} {x}.",
    "Jangan ada {y} {x}.",
    "Tolong jangan {y} {x}.",
    "Tolong jangan ada {y} {x}.",
    "Sebaiknya jangan {y} {x}.",
    "Bukan {y} {x}.",
    "Bukan {y} {x} ya.",
    "Tolong bukan {y} {x}.",
    "Tolong hindari {y} {x}.",
    "Mohon hindari {y} {x}.",
    "Sebaiknya hindari {y} {x}.",
    "Harap hindari {y} {x}.",
    "Dihindari saja {y} {x}.",
    "Hindari dulu {y} {x}.",
    "Skip {y} {x} dulu.",
    "Skip aja {y} {x}.",
    "Tolong skip {y} {x}.",
    "Diskip saja {y} {x}.",
    "Lewati {y} {x}.",
    "Lewati aja {y} {x}.",
    "Tolong lewati {y} {x}.",
    "Dilewati dulu {y} {x}.",
    "Kecuali {y} {x}.",
    "Selain {y} {x}.",
    "Coret {y} {x}.",
    "Singkirkan {y} {x}.",
    "Abaikan {y} {x}.",
    "Kesampingkan {y} {x}.",
    "Tidak usah {y} {x}.",
    "Nggak usah {y} {x}.",
    "Gak usah {y} {x}.",
    "Ga usah {y} {x}.",
    "Enggak usah {y} {x}.",
    "Tak usah {y} {x}.",
    "Tidak perlu {y} {x}.",
    "Nggak perlu {y} {x}.",
    "Gak perlu {y} {x}.",
    "Enggak perlu {y} {x}.",
    "Tak perlu {y} {x}.",
    "Nggak usah ada {y} {x}.",
    "Gak usah ada {y} {x}.",
    "Tidak usah ada {y} {x}.",
    "Tidak perlu ada {y} {x}.",
]

_POST_NOMINAL_TEMPLATES = [
    "{Y} {x} nggak usah.",
    "{Y} {x} gak usah.",
    "{Y} {x} ga usah.",
    "{Y} {x} tidak usah.",
    "{Y} {x} nggak usah dulu.",
    "{Y} {x} nggak perlu.",
    "{Y} {x} gak perlu.",
    "{Y} {x} tidak perlu.",
    "{Y} {x} jangan ya.",
    "{Y} {x} jangan dulu.",
    "{Y} {x} jangan ada.",
    "{Y} {x} aku lewati dulu.",
    "{Y} {x} dilewati saja.",
    "{Y} {x} lewati dulu ya.",
    "{Y} {x} lewati aja.",
    "{Y} {x} di-skip aja.",
    "{Y} {x} diskip dulu.",
    "{Y} {x} skip dulu ya.",
    "{Y} {x} dihindari ya.",
    "{Y} {x} aku hindari dulu.",
    "{Y} {x} tolong dihindari.",
    "{Y} {x} hindari saja.",
    "{Y} {x} dicoret dulu.",
    "{Y} {x} abaikan saja.",
    "{Y} {x} diabaikan ya.",
    "{Y} {x} selain itu saja.",
    "Khusus {y} {x}, nggak usah dulu.",
    "Khusus {y} {x}, skip aja.",
    "Khusus {y} {x}, dihindari ya.",
    "Untuk {y} {x}, nggak usah dulu.",
    "Untuk {y} {x}, lewati saja.",
]

_CONDITIONAL_TEMPLATES = [
    "Kalau {y} {x}, gak usah ya.",
    "Kalau {y} {x}, tidak usah.",
    "Kalau {y} {x}, skip aja.",
    "Kalau {y} {x}, jangan ya.",
    "Kalau {y} {x}, lewati saja.",
    "Kalau {y} {x}, hindari ya.",
    "Kalau ada {y} {x}, nggak usah.",
    "Kalau ada {y} {x}, skip dulu.",
    "Kalo {y} {x} nggak usah.",
    "Kalo {y} {x} jangan dulu.",
    "Kalo {y} {x} dilewati aja.",
    "Kalo {y} {x} dihindari ya.",
    "Jika {y} {x}, tidak usah ya.",
    "Jika {y} {x}, mohon dihindari.",
    "Jika {y} {x}, lewati dulu.",
    "Jika {y} {x}, abaikan saja.",
    "Bila {y} {x}, jangan dulu.",
    "Bila {y} {x}, cukup di-skip.",
    "Bila ada {y} {x}, tidak perlu.",
    "Asal bukan {y} {x}.",
    "Asalkan bukan {y} {x}.",
    "Asalkan tidak {y} {x}.",
]

_OWNERSHIP_TEMPLATES = [
    "Di lemari sudah ada {y} {x}, jadi jangan itu.",
    "Di lemari udah ada {y} {x}, jadi skip yang itu.",
    "Di rumah sudah ada {y} {x}, nggak usah yang sama.",
    "Di rumah udah punya {y} {x}, skip saja.",
    "Sudah punya {y} {x} sebelumnya, jadi bukan itu.",
    "Karena sudah punya {y} {x}, hindari saja.",
    "Karena udah ada {y} {x}, lewati saja.",
    "Udah punya {y} {x}, jadi selain itu ya.",
    "Berhubung sudah ada {y} {x}, lewati saja tersebut.",
    "Koleksiku sudah ada {y} {x}, nggak usah lagi.",
    "Soalnya {y} {x} udah ada, bukan itu.",
    "Soalnya {y} {x} sudah ada di rumah, nggak perlu.",
    "Gak usah {y} {x}, soalnya udah punya.",
    "Skip {y} {x}, karena sudah ada di rumah.",
    "Jangan {y} {x} deh, aku udah punya.",
    "Hindari {y} {x}, karena di lemari sudah ada.",
]

_FAMILIES = [
    (_PRE_NOMINAL_TEMPLATES, 0.30),
    (_POST_NOMINAL_TEMPLATES, 0.30),
    (_CONDITIONAL_TEMPLATES, 0.20),
    (_OWNERSHIP_TEMPLATES, 0.20),
]


def parse_train_negation(text: str) -> Optional[Tuple[str, str]]:
    """Pisahkan klausa negasi dari kueri_train.csv -> (main_text, neg_attr_phrase) atau None."""
    s = text.strip()
    for _, pat, main_grp, x_grp in _TRAIN_NEG_PATTERNS:
        m = pat.match(s)
        if m:
            main = m.group(main_grp).strip()
            neg_x = m.group(x_grp).strip()
            if main and neg_x and len(neg_x.split()) <= 5:
                return main, neg_x
    return None


def parse_train_negations(texts: list[str]) -> dict[int, Tuple[str, str]]:
    parsed: dict[int, Tuple[str, str]] = {}
    for idx, t in enumerate(texts):
        res = parse_train_negation(t)
        if res is not None:
            parsed[idx] = res
    return parsed


def _pick_family(rng: random.Random) -> list[str]:
    r = rng.random()
    acc = 0.0
    for tmpls, w in _FAMILIES:
        acc += w
        if r <= acc:
            return tmpls
    return _FAMILIES[-1][0]


def augment_neg_query(main: str, neg_x: str, rng: random.Random) -> str:
    """Bentuk ulang posisi & bingkai klausa negasi tanpa mengubah makna/ground truth."""
    y = "yang" if rng.random() < 0.70 else "yg"
    Y = y.capitalize()
    tmpl = rng.choice(_pick_family(rng))
    clause = tmpl.format(y=y, Y=Y, x=neg_x)

    if rng.random() < 0.15:
        clause = clause.replace("tidak ", "tdk ").replace("Tidak ", "Tdk ")
    if rng.random() < 0.20 and clause.endswith("."):
        clause = clause[:-1]

    if rng.random() < 0.50:
        # Letakkan di FRONT
        if clause and clause[0].islower():
            clause = clause[0].upper() + clause[1:]
        return f"{clause} {main}"

    # Letakkan di BACK
    if main.endswith((".", "?", "!")):
        sep = " "
    else:
        r_sep = rng.random()
        if r_sep < 0.60:
            sep = " "
        elif r_sep < 0.90:
            sep = ". "
        else:
            sep = ", "
            clause = clause[0].lower() + clause[1:]
    if sep == " " and rng.random() < 0.25 and clause:
        clause = clause[0].lower() + clause[1:]
    return f"{main}{sep}{clause}"