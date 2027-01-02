from __future__ import annotations

import random
import re

# Variasi klausa positif 'yang/yg' (counterpart simetris neg_aug.py v2)
_POS_VERB_YANG = [
    "Aku mau {y} {x}.",
    "Saya mau {y} {x}.",
    "Aku ingin {y} {x}.",
    "Saya ingin {y} {x}.",
    "Aku pengen {y} {x}.",
    "Saya pengen {y} {x}.",
    "Aku suka {y} {x}.",
    "Saya suka {y} {x}.",
    "Aku butuh {y} {x}.",
    "Saya butuh {y} {x}.",
    "Aku perlu {y} {x}.",
    "Saya perlu {y} {x}.",
    "Mau {y} {x}.",
    "Ingin {y} {x}.",
    "Pengen {y} {x}.",
    "Butuh {y} {x}.",
    "Perlu {y} {x}.",
    "Lebih suka {y} {x}.",
    "Cari {y} {x}.",
    "Pilih {y} {x}.",
    "Ambil {y} {x}.",
    "Harus {y} {x}.",
    "Wajib {y} {x}.",
    "Tolong cari {y} {x}.",
    "Tolong tampilkan {y} {x}.",
    "Tolong {y} {x}.",
    "Tunjukin {y} {x}.",
    "Boleh lihat {y} {x}?",
    "Ada {y} {x}?",
    "Ada {y} {x} nggak?",
    "Maunya {y} {x}.",
    "Kasih {y} {x}.",
]

# Posisi depan positif agar kalimat berawalan 'Yang/Yg' tidak 100% berkorelasi dengan negasi
_POS_FRONT_YANG = [
    "{Y} {x} ada?",
    "{Y} {x} ada nggak?",
    "{Y} {x} dong.",
    "{Y} {x} boleh?",
    "{Y} {x} ya.",
    "{Y} {x}, tolong.",
    "Kalau ada {y} {x}, boleh.",
]

_POS_COLOR_SIMPLE = [
    "Warnanya {c}.",
    "Warna {c}.",
    "Harus warna {c}.",
    "Wajib warna {c}.",
    "Aku mau warna {c}.",
    "Saya mau warna {c}.",
    "Aku ingin warna {c}.",
    "Saya ingin warna {c}.",
    "Aku pengen warna {c}.",
    "Aku suka warna {c}.",
    "Saya suka warna {c}.",
    "Aku butuh warna {c}.",
    "Aku perlu warna {c}.",
    "Lebih suka warna {c}.",
    "Mau warna {c}.",
    "Pilih warna {c}.",
    "Cari warna {c}.",
    "Warna incaranku {c}.",
    "Warna pilihanku {c}.",
    "Aku pilih warna {c}.",
]

# Coreference warna dengan kata 'itu' agar 'itu' tidak eksklusif di template kepemilikan neg_aug
_POS_COLOR_COREF_FRONT = [
    ("Aku suka warna {c}.", "warna itu"),
    ("Saya suka warna {c}.", "dengan warna itu"),
    ("Aku lagi pengen warna {c}.", "warna itu"),
    ("Warna incaranku {c}.", "yang warna itu"),
    ("Warna pilihanku {c}.", "warna itu"),
    ("Aku prefer warna {c}.", "dengan warna itu"),
    ("Preferensi warnaku {c}.", "warna itu"),
    ("Untuk warna aku mau {c}.", "warna itu"),
]

_POS_OPENINGS = [
    "lagi cari",
    "aku lagi cari",
    "saya lagi cari",
    "cariin",
    "tolong carikan",
    "rekomendasi",
    "ada",
    "aku mau",
    "saya mau",
    "aku ingin",
    "saya ingin",
    "aku pengen",
    "saya pengen",
    "aku butuh",
    "saya butuh",
    "aku perlu",
    "saya perlu",
    "aku suka",
    "mau lihat",
    "pengen lihat",
    "ingin lihat",
    "lihat",
    "tunjukin",
    "tampilkan",
    "boleh lihat",
    "boleh minta pilihan",
    "mau cari",
    "ingin cari",
    "butuh",
    "perlu",
    "tolong tampilkan",
    "kasih lihat",
]

_GREETINGS = ["", "Halo, ", "Kak, ", "Min, ", "Permisi, ", "Hai, ", "Bang, ", "Sis, "]
_NON_CAT_AFTER_ADA = {"kantong", "saku", "corak", "motif", "yang", "yg", "tidak", "tanpa"}

_S1_GREET_RE = re.compile(r"^(halo|kak|min|permisi|hai|bang|sis),\s+", re.I)
_S1_VERB_RE = re.compile(r"^(lagi cari|cariin|rekomendasi|ada)\s+(.+)$", re.I)
_S2_PILIH_RE = re.compile(r"^pilih\s+(?:yang|yg)\s+(.+?)\.?$", re.I)
_S2_WARNA_RE = re.compile(r"^warnanya\s+(.+?)\.?$", re.I)
_COMMA_YANG_RE = re.compile(r"^(.+?),\s+(?:yang|yg)\s+(.+)$", re.I)
_LAGI_CARI_YANG_RE = re.compile(r"^(.+?)\s+(?:yang|yg)\s+(.+)$", re.I)
_DONG_RE = re.compile(r"\s+dong([.!?]*)$", re.I)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _cap_first(s: str) -> str:
    return (s[0].upper() + s[1:]) if s else s


def _low_first(s: str) -> str:
    return (s[0].lower() + s[1:]) if s else s


def _strip_end_punct(s: str) -> str:
    return s.rstrip(".!?, ")


def _split_greeting(s: str) -> tuple[str, str]:
    m = _S1_GREET_RE.match(s)
    if m:
        return m.group(0), s[m.end() :].strip()
    return "", s.strip()


def _join_greeting(greet: str, body: str) -> str:
    return f"{greet}{_low_first(body)}" if greet else _cap_first(body)


def _rewrite_opening_parts(s1: str, rng: random.Random) -> tuple[str, str]:
    orig_greet, core = _split_greeting(s1)
    verb_m = _S1_VERB_RE.match(core)
    if verb_m:
        v_raw = verb_m.group(1).lower()
        rest = verb_m.group(2).strip()
        first_word = rest.split()[0].lower() if rest else ""
        if not (v_raw == "ada" and first_word in _NON_CAT_AFTER_ADA):
            new_v = rng.choice(_POS_OPENINGS)
            if new_v.startswith(("ada", "boleh")) and not rest.endswith("?"):
                rest = _strip_end_punct(_DONG_RE.sub("", rest)) + "?"
            elif new_v in (
                "tunjukin",
                "lihat",
                "tampilkan",
                "mau lihat",
                "pengen lihat",
                "ingin lihat",
                "kasih lihat",
            ):
                rest = _DONG_RE.sub("", rest)
            core = f"{new_v} {rest}"
    elif rng.random() < 0.65:
        new_v = rng.choice(_POS_OPENINGS)
        rest = core
        if new_v.startswith(("ada", "boleh")) and not rest.endswith("?"):
            rest = _strip_end_punct(_DONG_RE.sub("", rest)) + "?"
        core = f"{new_v} {_low_first(rest)}"

    greet = rng.choice(_GREETINGS) if rng.random() < 0.55 else orig_greet
    return greet, core


def augment_pos_query(main: str, rng: random.Random) -> str:
    """Parafrase bingkai klausa positif secara umum tanpa mengubah label/atribut."""
    s = main.strip()
    if not s:
        return s
    sents = [p.strip() for p in _SENT_SPLIT_RE.split(s) if p.strip()]
    if not sents:
        return s

    y = "yang" if rng.random() < 0.70 else "yg"
    Y = y.capitalize()

    if len(sents) == 2:
        s1, s2 = sents[0], sents[1]
        m_pilih = _S2_PILIH_RE.match(s2)
        m_warna = _S2_WARNA_RE.match(s2)

        if m_pilih:
            x = _strip_end_punct(m_pilih.group(1).strip())
            greet, core = _rewrite_opening_parts(s1, rng) if rng.random() < 0.75 else _split_greeting(s1)
            if rng.random() < 0.30:
                front = rng.choice(_POS_FRONT_YANG).format(y=y, Y=Y, x=x)
                return f"{_join_greeting(greet, front)} {_cap_first(core)}"
            tmpl = rng.choice(_POS_VERB_YANG)
            s2_new = tmpl.format(y=y, Y=Y, x=x)
            if rng.random() < 0.15 and s2_new.endswith("."):
                s2_new = s2_new[:-1]
            return f"{_join_greeting(greet, core)} {s2_new}"

        if m_warna:
            c = _strip_end_punct(m_warna.group(1).strip())
            greet, core = _rewrite_opening_parts(s1, rng) if rng.random() < 0.75 else _split_greeting(s1)
            if "(" not in c and rng.random() < 0.45:
                intro, ref = rng.choice(_POS_COLOR_COREF_FRONT)
                core_clean = _strip_end_punct(core)
                sep = ", " if rng.random() < 0.6 else " "
                end = "." if rng.random() < 0.5 else ""
                return f"{_join_greeting(greet, intro.format(c=c))} {_cap_first(core_clean)}{sep}{ref}{end}"
            s2_new = rng.choice(_POS_COLOR_SIMPLE).format(c=c)
            if rng.random() < 0.15 and s2_new.endswith("."):
                s2_new = s2_new[:-1]
            return f"{_join_greeting(greet, core)} {s2_new}"

        greet, core = _rewrite_opening_parts(s1, rng)
        return f"{_join_greeting(greet, core)} {s2}"

    s1 = sents[0]
    m_cy = _COMMA_YANG_RE.match(s1)
    if m_cy and rng.random() < 0.70:
        head, tail = m_cy.group(1).strip(), _strip_end_punct(m_cy.group(2).strip())
        if head.count("(") == head.count(")") and tail:
            greet, core = _rewrite_opening_parts(head, rng)
            if rng.random() < 0.22:
                front = rng.choice(_POS_FRONT_YANG).format(y=y, Y=Y, x=tail)
                return f"{_join_greeting(greet, front)} {_cap_first(_strip_end_punct(core))}"
            clause = rng.choice(_POS_VERB_YANG).format(y=y, Y=Y, x=tail)
            if rng.random() < 0.15 and clause.endswith("."):
                clause = clause[:-1]
            sep = ". " if rng.random() < 0.70 else ", "
            if sep == ", ":
                clause = _low_first(clause)
            return f"{_strip_end_punct(_join_greeting(greet, core))}{sep}{clause}"

    if re.search(r"\b(?:yang|yg)\b", s1, re.I) and rng.random() < 0.60:
        m_ly = _LAGI_CARI_YANG_RE.match(s1)
        if m_ly:
            head, tail = m_ly.group(1).strip(), _strip_end_punct(m_ly.group(2).strip())
            if head.count("(") == head.count(")") and tail and not head.endswith("?"):
                greet, core = _rewrite_opening_parts(head, rng)
                if rng.random() < 0.18:
                    front = rng.choice(_POS_FRONT_YANG).format(y=y, Y=Y, x=tail)
                    return f"{_join_greeting(greet, front)} {_cap_first(_strip_end_punct(core))}"
                clause = rng.choice(_POS_VERB_YANG).format(y=y, Y=Y, x=tail)
                if rng.random() < 0.15 and clause.endswith("."):
                    clause = clause[:-1]
                return f"{_strip_end_punct(_join_greeting(greet, core))}. {clause}"

    greet, core = _rewrite_opening_parts(s1, rng)
    return _join_greeting(greet, core)