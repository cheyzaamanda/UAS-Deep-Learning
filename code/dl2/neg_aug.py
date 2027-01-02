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

_PRE_NOMINAL_TEMPLATES = [
    "Jangan tampilkan {y} {x}.",
    "Jangan munculkan {y} {x}.",
    "Jangan sertakan {y} {x}.",
    "Jangan masukkan {y} {x}.",
    "Jangan masukin {y} {x}.",
    "Jangan kasih {y} {x}.",
    "Jangan ambil {y} {x}.",
    "Jangan pilih {y} {x}.",
    "Tolong jangan tampilkan {y} {x}.",
    "Tolong jangan {y} {x}.",
    "Jangan {y} {x}.",
    "Bukan {y} {x}.",
    "Bukan {y} {x} ya.",
    "Tolong hindari {y} {x}.",
    "Mohon hindari {y} {x}.",
    "Sebaiknya hindari {y} {x}.",
    "Harap hindari {y} {x}.",
    "Dihindari saja {y} {x}.",
    "Skip {y} {x} dulu.",
    "Skip aja {y} {x}.",
    "Tolong skip {y} {x}.",
    "Lewati {y} {x}.",
    "Lewati aja {y} {x}.",
    "Tolong lewati {y} {x}.",
    "Kecuali {y} {x}.",
    "Selain {y} {x}.",
    "Coret {y} {x}.",
    "Singkirkan {y} {x}.",
    "Tidak usah {y} {x}.",
    "Nggak usah {y} {x}.",
    "Gak usah {y} {x}.",
    "Ga usah {y} {x}.",
    "Tidak perlu {y} {x}.",
    "Nggak perlu {y} {x}.",
    "Gak perlu {y} {x}.",
    "Nggak mau {y} {x}.",
    "Gak mau {y} {x}.",
    "Tidak mau {y} {x}.",
    "Kurang suka {y} {x}.",
    "Nggak suka {y} {x}.",
    "Gak suka {y} {x}.",
    "Jangan ada {y} {x}.",
    "Jangan ikutkan {y} {x}.",
    "Tanpa menampilkan {y} {x}.",
    "Gak usah tampilkan {y} {x}.",
    "Nggak usah dimunculkan {y} {x}.",
    "Tidak usah sertakan {y} {x}.",
]

_POST_NOMINAL_TEMPLATES = [
    "{Y} {x} nggak usah.",
    "{Y} {x} gak usah.",
    "{Y} {x} ga usah.",
    "{Y} {x} tidak usah.",
    "{Y} {x} nggak usah dulu.",
    "{Y} {x} gak perlu.",
    "{Y} {x} tidak perlu.",
    "{Y} {x} jangan ya.",
    "{Y} {x} jangan dulu.",
    "{Y} {x} jangan ikut.",
    "{Y} {x} jangan ditampilkan.",
    "{Y} {x} jangan dimasukkan.",
    "{Y} {x} jangan dipilih.",
    "{Y} {x} aku lewati dulu.",
    "{Y} {x} dilewati saja.",
    "{Y} {x} lewati dulu ya.",
    "{Y} {x} di-skip aja.",
    "{Y} {x} skip dulu ya.",
    "{Y} {x} dihindari ya.",
    "{Y} {x} aku hindari dulu.",
    "{Y} {x} nggak mau.",
    "{Y} {x} gak mau.",
    "{Y} {x} tidak mau.",
    "{Y} {x} kurang cocok.",
    "{Y} {x} tolong dihindari.",
    "{Y} {x} nggak usah ditampilin.",
    "Untuk {y} {x}, nggak usah dulu.",
    "Soal {y} {x}, skip aja.",
    "Bagian {y} {x} jangan dimasukkan.",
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
    "Jika {y} {x}, tidak usah ditampilkan.",
    "Jika {y} {x}, mohon dihindari.",
    "Jika {y} {x}, lewati dulu.",
    "Bila {y} {x}, jangan disertakan.",
    "Bila {y} {x}, cukup di-skip.",
    "Asal bukan {y} {x}.",
    "Asalkan tidak {y} {x}.",
]

_OWNERSHIP_TEMPLATES = [
    "Di lemari sudah ada {y} {x}, jadi jangan itu.",
    "Aku udah ada {y} {x}, jadi skip yang itu.",
    "Sudah ada {y} {x} di rumah, nggak usah itu.",
    "Punya {y} {x} sebelumnya, jadi bukan itu.",
    "Karena sudah punya {y} {x}, hindari itu ya.",
    "Saya sudah punya {y} {x}, jangan yang itu.",
    "Sebelumnya udah beli {y} {x}, jadi nggak usah itu.",
    "Udah punya {y} {x}, jadi selain itu ya.",
    "Berhubung sudah ada {y} {x}, lewati saja itu.",
    "Koleksiku sudah ada {y} {x}, gak mau yang itu.",
    "Soalnya {y} {x} udah punya, jangan diambil.",
    "Kemarin udah ambil {y} {x}, jadi tidak usah itu.",
    "Gak usah {y} {x}, soalnya udah punya.",
    "Skip {y} {x}, karena sudah ada di rumah.",
    "Jangan {y} {x} deh, aku udah punya.",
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