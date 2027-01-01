from __future__ import annotations

import io
import os
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

ATTR_COLS = ("category", "color", "pattern")
IGNORE_INDEX = -100


def normalize_text(value: object) -> str | None:
    """Normalisasi teks label/ID; kembalikan None jika kosong."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return text


def resolve_shard_path(data_dir: str | Path, shard_value: str) -> Path:
    """
    Ubah nilai kolom `shard` menjadi path absolut yang valid.
    Prioritas: file .zip (struktur asli) -> folder hasil ekstraksi (mis. Kaggle).
    """
    base = Path(data_dir)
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


def load_label_maps(label_csv: str | Path) -> dict[str, list[str]]:
    """
    Baca label.csv menjadi mapping:
      {"category": [...], "color": [...], "pattern": [...]}
    Mendukung format wide (3 kolom: category, color, pattern) maupun format long (2 kolom).
    """
    df = pd.read_csv(label_csv, dtype=str, keep_default_na=False)
    cols_lower = {c.strip().lower(): c for c in df.columns}

    if all(attr in cols_lower for attr in ATTR_COLS):
        label_maps: dict[str, list[str]] = {}
        for attr in ATTR_COLS:
            raw_vals = [normalize_text(v) for v in df[cols_lower[attr]].tolist()]
            label_maps[attr] = list(dict.fromkeys(v for v in raw_vals if v is not None))
        return label_maps

    if len(df.columns) >= 2:
        col_candidates = [
            cols_lower[k]
            for k in ("attribute", "atribut", "field", "kolom", "target", "column", "type", "jenis")
            if k in cols_lower
        ]
        val_candidates = [
            cols_lower[k]
            for k in ("label", "value", "nilai", "name", "nama", "class", "kelas")
            if k in cols_lower
        ]

        attr_col = col_candidates[0] if col_candidates else df.columns[0]
        val_col = (
            val_candidates[0]
            if val_candidates and val_candidates[0] != attr_col
            else [c for c in df.columns if c != attr_col][0]
        )

        grouped: dict[str, list[str]] = {attr: [] for attr in ATTR_COLS}
        alias_map = {
            "category": "category",
            "kategori": "category",
            "color": "color",
            "warna": "color",
            "pattern": "pattern",
            "pola": "pattern",
            "motif": "pattern",
        }

        for raw_attr, raw_val in zip(df[attr_col].tolist(), df[val_col].tolist()):
            key_raw = normalize_text(raw_attr)
            val = normalize_text(raw_val)
            if key_raw is None or val is None:
                continue
            key = alias_map.get(key_raw.lower())
            if key in grouped and val not in grouped[key]:
                grouped[key].append(val)

        if all(len(grouped[attr]) > 0 for attr in ATTR_COLS):
            return grouped

    raise ValueError(
        f"Format label.csv tidak dikenali.\n"
        f"Kolom ditemukan: {list(df.columns)}\n"
        f"5 baris pertama:\n{df.head(5)}"
    )


class DL1Dataset(Dataset):
    """
    PyTorch Dataset untuk DL1 yang membaca JPEG langsung dari ZIP shard
    atau dari folder hasil ekstraksi (fallback otomatis).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        data_dir: str | Path,
        label_maps: dict[str, list[str]] | None = None,
        transform: Callable | None = None,
        is_test: bool = False,
        max_open_zips: int = 32,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.is_test = is_test
        self.max_open_zips = max_open_zips
        self.ignore_index = ignore_index

        required = {"image_id", "shard"}
        missing_req = required - set(df.columns)
        if missing_req:
            raise ValueError(f"Kolom wajib hilang di DataFrame: {sorted(missing_req)}")

        self.image_ids: list[str] = [str(x).strip() for x in df["image_id"].tolist()]
        raw_shards = [str(x).strip() for x in df["shard"].tolist()]

        unique_resolved = {s: str(resolve_shard_path(self.data_dir, s)) for s in set(raw_shards)}
        self.shard_paths: list[str] = [unique_resolved[s] for s in raw_shards]
        self._is_dir_map: dict[str, bool] = {
            path: Path(path).is_dir() for path in set(unique_resolved.values())
        }

        self.has_labels = not is_test and all(c in df.columns for c in ATTR_COLS)
        self.targets: dict[str, list[int]] = {}
        self.label_to_idx: dict[str, dict[str, int]] = {}

        if self.has_labels:
            if label_maps is None:
                raise ValueError("label_maps wajib diisi saat is_test=False.")
            for attr in ATTR_COLS:
                mapping = {label: idx for idx, label in enumerate(label_maps[attr])}
                self.label_to_idx[attr] = mapping
                encoded: list[int] = []
                for raw_val in df[attr].tolist():
                    val = normalize_text(raw_val)
                    if val is None:
                        encoded.append(self.ignore_index)
                    elif val in mapping:
                        encoded.append(mapping[val])
                    else:
                        raise ValueError(
                            f"Label '{val}' pada atribut '{attr}' tidak ada di label.csv."
                        )
                self.targets[attr] = encoded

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
        member = (
            image_id
            if image_id.lower().endswith((".jpg", ".jpeg"))
            else f"{image_id}.jpg"
        )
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
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> dict:
        img = self._read_image(self.shard_paths[idx], self.image_ids[idx])
        if self.transform is not None:
            img = self.transform(img)

        item: dict = {
            "image": img,
            "image_id": self.image_ids[idx],
        }
        if self.has_labels:
            for attr in ATTR_COLS:
                item[attr] = self.targets[attr][idx]
        return item
