# Kontribusi Anggota Kelompok

**Mata Kuliah:** Deep Learning (UAS — Katalog Fashion)  
**Repositori:** https://github.com/cheyzaamanda/UAS-Deep-Learning  
**Deadline:** Sabtu, 9 Januari 2027 pukul 23:59 WIB

> Semua anggota wajib meninjau (*review*) dan menyetujui isi file ini sebelum pengumpulan akhir. Setiap klaim pekerjaan harus terhubung dengan **Pull Request (PR) yang sudah di-review dan di-merge** ke branch `main`.

---

## 1. Identitas & Pembagian Peran

| Nama Lengkap | NIM | Akun GitHub | Peran Utama |
| --- | --- | --- | --- |
| **Cheyza Amanda** | *(isi NIM)* | `@cheyzaamanda` | Lead Task 3 (DL3), Lead Data/Evaluasi/Retrieval/Error Analysis Task 2 (DL2), Setup Repo, Reproducibility & Kompilasi `laporan.pdf`, Reviewer PR Monica |
| **Monica** | *(isi NIM)* | *(isi username)* | Lead Task 1 (DL1), Lead Training Model & Ekspor Embedding Task 2 (DL2), Draf Laporan DL1 & Arsitektur/Training DL2, Reviewer PR Cheyza |

---

## 2. Rincian Pekerjaan & Link Pull Request (PR)

### Cheyza Amanda
- [x] Inisialisasi repositori kelompok (`main`), `.gitignore`, `code/README.md`, `code/requirements.txt`, dan template `kontribusi.md` (Initial commit).
- [ ] **PR #1:** *(DL3 chunked Parquet ETL + validation pipeline + DL2 data loader & metric evaluator)* — Link PR: *(diisi setelah merge)*
- [ ] **PR #2:** *(DL3 baseline top-12 popular, neural next-basket model, dan eksperimen uji urutan pembelian)* — Link PR: *(diisi setelah merge)*
- [ ] **PR #3:** *(DL3 analisis segmen 1-order vs >1-order, error analysis, freeze & inferensi Desember `rekomendasi.csv`)* — Link PR: *(diisi setelah merge)*
- [ ] **PR #4:** *(DL2 fast top-10 retrieval, error analysis 2 kueri beda 1 detail, dan `pencarian.csv`)* — Link PR: *(diisi setelah merge)*
- [ ] **PR #5:** *(Finalisasi `code/README.md` 1-command reproduction, kompilasi `laporan.pdf` ≤18 hal, dan audit akhir)* — Link PR: *(diisi setelah merge)*

### Monica
- [ ] **PR #1:** *(DL1 ZIP-shard DataLoader tanpa ekstrak, EDA frekuensi label & missing labels)* — Link PR: *(diisi setelah merge)*
- [ ] **PR #2:** *(DL1 masked multi-task NN: baseline, model utama, dan 1 perubahan terkontrol)* — Link PR: *(diisi setelah merge)*
- [ ] **PR #3:** *(DL1 error analysis 2 label tertukar, freeze model & `atribut.csv`)* — Link PR: *(diisi setelah merge)*
- [ ] **PR #4:** *(DL2 training dual-encoder baseline, model utama, 1 perubahan terkontrol & ekspor embedding/weights)* — Link PR: *(diisi setelah merge)*
- [ ] **PR #5:** *(Draf laporan DL1 + arsitektur/training DL2 dan review akhir `laporan.pdf`)* — Link PR: *(diisi setelah merge)*

---

## 3. Pengungkapan Penggunaan AI Tools (*AI Disclosure*)

| Anggota | Nama Tool AI | Kegunaan | Cara Verifikasi |
| --- | --- | --- | --- |
| **Cheyza Amanda** | Antigravity (Google DeepMind) | Perancangan struktur repo, audit skema dataset, penulisan/refactoring skrip ETL, evaluasi metrik, dan dokumentasi | Seluruh skrip dijalankan ulang secara lokal terhadap dataset resmi; metrik dihitung ulang deterministik; format CSV diverifikasi dengan `periksa.py` |
| **Monica** | *(isi jika menggunakan AI, atau tulis "Tidak menggunakan")* | *(diisi Monica)* | *(diisi Monica)* |

---

## 4. Persetujuan Anggota
- [ ] **Cheyza Amanda** — telah meninjau dan menyetujui isi `kontribusi.md`
- [ ] **Monica** — telah meninjau dan menyetujui isi `kontribusi.md`
