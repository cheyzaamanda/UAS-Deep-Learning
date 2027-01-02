from __future__ import annotations

import io
import os
import re
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

try:
    from torch.utils.data import Dataset
except ImportError:
    class Dataset:  # type: ignore[no-redef]
        pass


DL2_ATTRS = ("category", "color", "pattern", "sleeve", "pocket")
DL1_ATTRS = ("category", "color", "pattern")
IGNORE_INDEX = -100

CANONICAL_LABELS: dict[str, list[str]] = {
    "category": [
        "celana",
        "celana_pendek",
        "gaun",
        "hoodie",
        "jaket",
        "kardigan",
        "kaus",
        "kemeja",
        "polo",
        "rok",
        "rompi",
        "sweter",
    ],
    "color": [
        "abu",
        "biru",
        "cokelat",
        "hijau",
        "hitam",
        "jingga",
        "krem",
        "kuning",
        "marun",
        "merah",
        "merah_muda",
        "navy",
        "putih",
        "toska",
        "ungu",
        "zaitun",
    ],
    "pattern": [
        "bunga",
        "garis_diagonal",
        "garis_horizontal",
        "garis_vertikal",
        "kotak",
        "polkadot",
        "polos",
        "zigzag",
    ],
    "sleeve": ["na", "short", "long"],
    "pocket": ["no_pocket", "has_pocket"],
}

CATEGORY_ALIASES: dict[str, str] = {
    "cardigan": "kardigan",
    "kardigan": "kardigan",
    "celana panjang": "celana",
    "trousers": "celana",
    "celana pendek": "celana_pendek",
    "shorts": "celana_pendek",
    "dress": "gaun",
    "gaun": "gaun",
    "hem": "kemeja",
    "kemeja": "kemeja",
    "hoodie": "hoodie",
    "hoodie pullover": "hoodie",
    "jaket": "jaket",
    "jaket ritsleting": "jaket",
    "jaket zip": "jaket",
    "kaos": "kaus",
    "kaus": "kaus",
    "t-shirt": "kaus",
    "kaos polo": "polo",
    "kaus polo": "polo",
    "polo": "polo",
    "rok": "rok",
    "skirt": "rok",
    "rompi": "rompi",
    "vest": "rompi",
    "sweater": "sweter",
    "sweter": "sweter",
}

COLOR_ALIASES: dict[str, str] = {
    "abu": "abu",
    "abu-abu": "abu",
    "kelabu": "abu",
    "grey": "abu",
    "gray": "abu",
    "beige": "krem",
    "cream": "krem",
    "krem": "krem",
    "biru": "biru",
    "blue": "biru",
    "biru dongker": "navy",
    "dongker": "navy",
    "navy": "navy",
    "black": "hitam",
    "hitam": "hitam",
    "item": "hitam",
    "brown": "cokelat",
    "cokelat": "cokelat",
    "coklat": "cokelat",
    "burgundy": "marun",
    "marun": "marun",
    "merah marun": "marun",
    "green": "hijau",
    "hijau": "hijau",
    "hijau toska": "toska",
    "toska": "toska",
    "turquoise": "toska",
    "hijau zaitun": "zaitun",
    "olive": "zaitun",
    "zaitun": "zaitun",
    "jingga": "jingga",
    "orange": "jingga",
    "oranye": "jingga",
    "kuning": "kuning",
    "yellow": "kuning",
    "merah": "merah",
    "red": "merah",
    "merah jambu": "merah_muda",
    "merah muda": "merah_muda",
    "pink": "merah_muda",
    "purple": "ungu",
    "ungu": "ungu",
    "putih": "putih",
    "white": "putih",
}

SLEEVE_ALIASES: dict[str, str] = {
    "berlengan panjang": "long",
    "lengan panjang": "long",
    "long sleeve": "long",
    "tangan panjang": "long",
    "berlengan pendek": "short",
    "lengan pendek": "short",
    "short sleeve": "short",
    "tangan pendek": "short",
}

POCKET_ALIASES: dict[str, str] = {
    "ada kantong tempel": "has_pocket",
    "bersaku tempel": "has_pocket",
    "dengan saku tempel di depan": "has_pocket",
    "pakai saku tempel": "has_pocket",
    "tanpa kantong tempel": "no_pocket",
    "tanpa saku tempel": "no_pocket",
    "tanpa saku tempel di depan": "no_pocket",
    "tidak ada saku tempel": "no_pocket",
}

_PATTERN_PREFIX_RE = re.compile(r"^(?:bermotif|motif|corak|pola)\s+")


def normalize_pattern(raw: str) -> str:
    txt = _PATTERN_PREFIX_RE.sub("", raw.strip().lower()).strip()
    if txt in {"polos", "plain", "tanpa corak", "tanpa motif", "tanpa pola"}:
        return "polos"
    if any(k in txt for k in ("horizontal", "mendatar", "melintang")):
        return "garis_horizontal"
    if any(k in txt for k in ("vertikal", "tegak", "memanjang")):
        return "garis_vertikal"
    if any(k in txt for k in ("diagonal", "miring", "serong")):
        return "garis_diagonal"
    if any(k in txt for k in ("kotak", "plaid", "tartan")):
        return "kotak"
    if any(k in txt for k in ("polkadot", "polka dot", "titik", "bintik", "dots")):
        return "polkadot"
    if any(k in txt for k in ("zigzag", "zig-zag", "chevron")):
        return "zigzag"
    if any(k in txt for k in ("bunga", "kembang", "floral")):
        return "bunga"
    raise ValueError(f"Frasa pattern tidak dikenali: {raw!r} (normalized={txt!r})")


def parse_description(desc: str) -> tuple[str, str, str, str, str]:
    """Parse satu baris deskripsi_train.csv menjadi 5 label kanonik (TRAINING ONLY)."""
    parts = [p.strip().lower() for p in str(desc).split(",")]
    if len(parts) == 4:
        cat_raw, col_raw, pat_raw, pkt_raw = parts
        sleeve = "na"
    elif len(parts) == 5:
        cat_raw, col_raw, pat_raw, slv_raw, pkt_raw = parts
        if slv_raw not in SLEEVE_ALIASES:
            raise ValueError(f"Frasa sleeve tidak dikenali: {slv_raw!r} dalam {desc!r}")
        sleeve = SLEEVE_ALIASES[slv_raw]
    else:
        raise ValueError(f"Jumlah slot bukan 4 atau 5 ({len(parts)}): {desc!r}")

    if cat_raw not in CATEGORY_ALIASES:
        raise ValueError(f"Frasa category tidak dikenali: {cat_raw!r} dalam {desc!r}")
    if col_raw not in COLOR_ALIASES:
        raise ValueError(f"Frasa color tidak dikenali: {col_raw!r} dalam {desc!r}")
    if pkt_raw not in POCKET_ALIASES:
        raise ValueError(f"Frasa pocket tidak dikenali: {pkt_raw!r} dalam {desc!r}")

    return (
        CATEGORY_ALIASES[cat_raw],
        COLOR_ALIASES[col_raw],
        normalize_pattern(pat_raw),
        sleeve,
        POCKET_ALIASES[pkt_raw],
    )


def parse_descriptions_df(desc_df: pd.DataFrame) -> pd.DataFrame:
    """Konversi deskripsi_train.csv menjadi DataFrame 5 kolom kanonik."""
    rows = [parse_description(d) for d in desc_df["description"].tolist()]
    out = pd.DataFrame(rows, columns=list(DL2_ATTRS))
    out.insert(0, "product_id", desc_df["product_id"].astype(str).str.strip().tolist())
    return out


def get_attr_offsets(label_maps: dict[str, list[str]] | None = None) -> dict[str, tuple[int, int]]:
    lm = label_maps or CANONICAL_LABELS
    offsets: dict[str, tuple[int, int]] = {}
    pos = 0
    for attr in DL2_ATTRS:
        n = len(lm[attr])
        offsets[attr] = (pos, pos + n)
        pos += n
    return offsets


def encode_attr_matrix(
    parsed_df: pd.DataFrame, label_maps: dict[str, list[str]] | None = None
) -> np.ndarray:
    """Bangun matriks one-hot float32 (N, 41) dari hasil parse_descriptions_df."""
    lm = label_maps or CANONICAL_LABELS
    offsets = get_attr_offsets(lm)
    dim = sum(len(lm[a]) for a in DL2_ATTRS)
    mat = np.zeros((len(parsed_df), dim), dtype=np.float32)
    for attr in DL2_ATTRS:
        start, _ = offsets[attr]
        lbl2idx = {lbl: i for i, lbl in enumerate(lm[attr])}
        idxs = [lbl2idx[v] for v in parsed_df[attr].tolist()]
        mat[np.arange(len(parsed_df)), start + np.asarray(idxs)] = 1.0
    return mat


def resolve_shard_path(dl1_dir: str | Path, shard_value: str) -> Path:
    """Prioritas: file .zip (struktur lokal) -> folder hasil ekstraksi (mis. Kaggle)."""
    base = Path(dl1_dir)
    shard_clean = str(shard_value).strip().replace("\\", "/")
    name = Path(shard_clean).name
    stem = name[:-4] if name.lower().endswith(".zip") else name
    rel_no_ext = shard_clean[:-4] if shard_clean.lower().endswith(".zip") else shard_clean

    raw_candidates: list[Path] = []
    if shard_clean.lower().endswith(".zip"):
        raw_candidates.extend([base / shard_clean, base / "gambar" / name])
    else:
        raw_candidates.extend([base / "gambar" / f"{stem}.zip", base / f"{rel_no_ext}.zip"])
    raw_candidates.extend([base / rel_no_ext, base / "gambar" / stem])

    candidates = list(dict.fromkeys(raw_candidates))
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def save_embs_npz(path: str | Path, id_key: str, ids: list[str] | np.ndarray, embeddings: np.ndarray) -> None:
    """Simpan file .npz sesuai kontrak retrieval.py (allow_pickle=False, float32, Unicode str IDs)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ids_arr = np.asarray([str(x) for x in ids], dtype=str)
    embs_arr = np.asarray(embeddings, dtype=np.float32)
    if embs_arr.ndim != 2 or len(ids_arr) != embs_arr.shape[0]:
        raise ValueError(f"Shape mismatch: ids={ids_arr.shape}, embeddings={embs_arr.shape}")
    np.savez(out_p, **{id_key: ids_arr, "embeddings": embs_arr})


def load_csr_relevance(
    pq_path: str | Path,
    query_ids: list[str],
    pid_to_idx: dict[str, int],
    batch_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    """Streaming relevansi_<split>.parquet -> (indptr int64, indices int32) sesuai urutan query_ids."""
    qid_to_row = {str(q): i for i, q in enumerate(query_ids)}
    n_q = len(query_ids)
    lists_by_row: list[np.ndarray | None] = [None] * n_q

    pf = pq.ParquetFile(pq_path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["query_id", "product_ids"]):
        q_col = batch.column("query_id").to_pylist()
        p_col = batch.column("product_ids").to_pylist()
        for qid, pids in zip(q_col, p_col):
            row = qid_to_row.get(str(qid))
            if row is not None:
                lists_by_row[row] = np.fromiter((pid_to_idx[p] for p in pids), dtype=np.int32, count=len(pids))

    missing = sum(1 for x in lists_by_row if x is None)
    if missing:
        raise ValueError(f"{missing} query_id tidak ditemukan di {pq_path}")

    lengths = np.fromiter((len(x) for x in lists_by_row), dtype=np.int64, count=n_q)  # type: ignore[arg-type]
    indptr = np.zeros(n_q + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])
    indices = np.concatenate(lists_by_row)  # type: ignore[arg-type]
    return indptr, indices


class DL2ImageDataset(Dataset):
    """Dataset gambar DL2 (dual-mode .zip / folder) dengan opsional 5 target atribut saat training."""

    def __init__(
        self,
        df: pd.DataFrame,
        dl1_dir: str | Path,
        label_maps: dict[str, list[str]] | None = None,
        transform: Callable | None = None,
        include_labels: bool = False,
        max_open_zips: int = 32,
    ) -> None:
        self.dl1_dir = Path(dl1_dir)
        self.transform = transform
        self.include_labels = include_labels
        self.max_open_zips = max_open_zips

        required = {"product_id", "image_id", "shard"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Kolom wajib hilang: {sorted(missing)}")

        self.product_ids = [str(x).strip() for x in df["product_id"].tolist()]
        self.image_ids = [str(x).strip() for x in df["image_id"].tolist()]
        raw_shards = [str(x).strip() for x in df["shard"].tolist()]

        unique_resolved = {s: str(resolve_shard_path(self.dl1_dir, s)) for s in set(raw_shards)}
        self.shard_paths = [unique_resolved[s] for s in raw_shards]
        self._is_dir_map = {p: Path(p).is_dir() for p in set(unique_resolved.values())}

        self.targets: dict[str, list[int]] = {}
        if self.include_labels:
            lm = label_maps or CANONICAL_LABELS
            for attr in DL2_ATTRS:
                if attr not in df.columns:
                    raise ValueError(f"Kolom label '{attr}' tidak ada di DataFrame.")
                l2i = {lbl: i for i, lbl in enumerate(lm[attr])}
                self.targets[attr] = [l2i[str(v)] for v in df[attr].tolist()]

        self._pid: int = -1
        self._zip_cache: OrderedDict[str, zipfile.ZipFile] = OrderedDict()

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_pid"] = -1
        state["_zip_cache"] = OrderedDict()
        return state

    def _get_zip(self, shard_path: str) -> zipfile.ZipFile:
        pid = os.getpid()
        if pid != self._pid:
            self._close_all()
            self._pid = pid
        if shard_path in self._zip_cache:
            zf = self._zip_cache.pop(shard_path)
            self._zip_cache[shard_path] = zf
            return zf
        if len(self._zip_cache) >= self.max_open_zips:
            _, old_zf = self._zip_cache.popitem(last=False)
            old_zf.close()
        zf = zipfile.ZipFile(shard_path, mode="r")
        self._zip_cache[shard_path] = zf
        return zf

    def _read_image(self, shard_path: str, image_id: str) -> Image.Image:
        member = image_id if image_id.lower().endswith((".jpg", ".jpeg")) else f"{image_id}.jpg"
        if self._is_dir_map.get(shard_path, False):
            folder = Path(shard_path)
            img_path = folder / member
            try:
                with Image.open(img_path) as img:
                    return img.convert("RGB")
            except FileNotFoundError:
                matches = list(folder.rglob(member))
                if not matches:
                    raise FileNotFoundError(f"'{member}' tidak ditemukan di folder '{shard_path}'")
                with Image.open(matches[0]) as img:
                    return img.convert("RGB")

        zf = self._get_zip(shard_path)
        try:
            raw_bytes = zf.read(member)
        except KeyError:
            matches = [n for n in zf.namelist() if Path(n).name == member]
            if not matches:
                raise FileNotFoundError(f"'{member}' tidak ditemukan di '{shard_path}'")
            raw_bytes = zf.read(matches[0])
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.convert("RGB")

    def _close_all(self) -> None:
        for zf in self._zip_cache.values():
            try:
                zf.close()
            except Exception:
                pass
        self._zip_cache.clear()

    def __del__(self) -> None:
        if hasattr(self, "_zip_cache"):
            self._close_all()

    def __len__(self) -> int:
        return len(self.product_ids)

    def __getitem__(self, idx: int) -> dict:
        img = self._read_image(self.shard_paths[idx], self.image_ids[idx])
        if self.transform is not None:
            img = self.transform(img)
        item: dict = {
            "image": img,
            "product_id": self.product_ids[idx],
            "image_id": self.image_ids[idx],
        }
        if self.include_labels:
            for attr in DL2_ATTRS:
                item[attr] = self.targets[attr][idx]
        return item