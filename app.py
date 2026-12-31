"""
Sales Performance Dashboard - Cashloan Channeling
=================================================

Jalankan:
    pip install -r requirements.txt
    streamlit run app.py

Sumber data: `mart.zip` hasil notebook Analisis_Cashloan_Channeling (bagian ekspor).
File dicari otomatis di folder app.py, di `hasil_analisis/`, dan satu tingkat di atasnya.
Bisa juga diunggah lewat sidebar.

Untuk deploy tanpa data di GitHub, isi Secrets (di komputer: .streamlit/secrets.toml):
    sandi    = "kata sandi aplikasi"
    data_url = "https://huggingface.co/datasets/USERNAME/NAMA-DATASET/resolve/main/mart.zip"
    hf_token = "token Hugging Face tipe Read"

Isi mart:
    cube.csv.gz    : agregat per tahun, bulan, area, cabang, kendaraan, program, channel, jenis aplikasi
    sources.csv.gz : agregat per sumber order (AXI/partner), identitas sudah diganti angka
    meta.json      : periode pembanding, KPI notebook untuk rekonsiliasi

Semua angka neto pembatalan. Tidak ada data pribadi nasabah.
"""
from __future__ import annotations

import hmac
import inspect
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# =============================================================================
# 1. KONSTANTA
# =============================================================================
st.set_page_config(page_title="Sales Performance · Cashloan Channeling", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")

HERE = Path(__file__).resolve().parent
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

DIMENSI = {
    "area": "Area",
    "branch": "Cabang",
    "channel": "Channel",
    "vehicle": "Kendaraan",
    "program": "Program produk",
    "apptype": "Jenis aplikasi",
}

# Warna mengikuti entitas, bukan peringkat, supaya tidak berubah saat difilter.
PALET = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#e34948"]
ABU = "#9aa0a6"
NAIK = "#257de0"
TURUN = "#e34948"
WARNA_CHANNEL = {
    "02. AXI": PALET[0],
    "03. AXI BINAAN CBD": PALET[1],
    "05. PARTNERSHIP": PALET[2],
    "01. SOC": PALET[3],
    "06. KPM PRIMA DANAMON": PALET[4],
    "07. KEDAY": PALET[5],
    "04. DIRECT CBD": PALET[6],
    "08. DIGITAL CHANNELING": PALET[7],
    "09. AXI DEALER": ABU,
}
WARNA_KENDARAAN = {"MOBIL": PALET[0], "MOTOR": PALET[1]}
WARNA_APP = {"AO": PALET[0], "NEW": PALET[1], "RO": PALET[2]}
RAMP_TAHUN = ["#b7d3f6", "#5b9be8", "#144a94"]

UKURAN = {
    "AF (Rp miliar)": ("af", 1e9),
    "Kontrak (UF)": ("uf", 1),
    "Rata-rata per kontrak (Rp juta)": ("avg", 1e6),
    "Rate tertimbang (%)": ("rate", 1),
    "Tenor tertimbang (bulan)": ("tenor", 1),
}
KELOMPOK_SUMBER = ["1 kontrak", "2–3", "4–10", "11–30", ">30"]
BATAS_SUMBER = [0, 1, 3, 10, 30, np.inf]
NUMERIK = ["uf", "af", "tn", "tw", "rs", "rw", "tac"]

# =============================================================================
# 2. GAYA
# =============================================================================
CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1500px;}
.hero {border-radius: 16px; padding: 20px 26px; margin-bottom: 16px; color: #fff;
       background: linear-gradient(115deg, #0d2f63 0%, #1b5fb8 70%, #2f86e0 100%);}
.hero h1 {color: #fff; font-size: 1.65rem; margin: 0; padding: 0;}
.hero p {margin: 6px 0 0 0; opacity: .88; font-size: .92rem;}
.kpi {border: 1px solid rgba(128,128,128,.22); border-radius: 14px; padding: 14px 16px 10px 16px;
      background: rgba(128,128,128,.045); min-height: 138px; margin-bottom: 12px;}
.kpi .label {font-size: .78rem; opacity: .7; text-transform: uppercase; letter-spacing: .04em;}
.kpi .value {font-size: 1.75rem; font-weight: 700; line-height: 1.25; margin-top: 2px;}
.kpi .delta {font-size: .82rem; font-weight: 600; margin-top: 2px;}
.kpi .up {color: #1a9c4b;} .kpi .down {color: #e34948;} .kpi .flat {opacity: .65;}
.kpi svg {display: block; margin-top: 6px; width: 100%; height: 26px;}
.kpi {position: relative; cursor: help; outline: none;}
.kpi:hover, .kpi:focus {border-color: #257de0;}
.kpi .info {float: right; opacity: .55; font-size: .85rem;}
.kpi .tip {display: none; position: absolute; top: calc(100% - 6px); left: 0; z-index: 99999; width: max-content;
      min-width: 100%; max-width: min(460px, 90vw); background: #10233f; color: #fff; border-radius: 10px;
      padding: 11px 14px; font-size: .8rem; font-weight: 400; line-height: 1.65; text-align: left;
      box-shadow: 0 8px 24px rgba(0,0,0,.28);}
.kpi .tip i {opacity: .75;}
.kpi:hover .tip, .kpi:focus .tip {display: block;}
[data-testid="stColumn"]:last-child .kpi .tip {left: auto; right: 0;}
.note {border-left: 3px solid #257de0; background: rgba(37,125,224,.08); border-radius: 0 10px 10px 0;
       padding: 10px 14px; margin: 4px 0 10px 0; font-size: .92rem;}
.note.warn {border-color: #f2a600; background: rgba(242,166,0,.10);}
.note.bad {border-color: #e34948; background: rgba(227,73,72,.09);}
.note.good {border-color: #1a9c4b; background: rgba(26,156,75,.09);}
[data-testid="stExpander"] details {border: 1px solid rgba(37,125,224,.28); border-radius: 12px; background: rgba(37,125,224,.04);}
[data-testid="stExpander"] summary {font-weight: 600; color: #257de0;}
.rumus {font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .84rem; background: rgba(128,128,128,.09);
        border-radius: 8px; padding: 8px 12px; margin: 4px 0 10px 0; line-height: 1.7;}
.sub {opacity: .68; font-size: .86rem; margin-top: -8px; margin-bottom: 8px;}
</style>
"""

# =============================================================================
# 3. PEMUATAN DATA
# =============================================================================
def baca_meta(isi: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(isi)) as z:
        return json.loads(z.read("meta.json"))


@st.cache_data(show_spinner="Memuat data…")
def muat_mart(isi: bytes):
    """Baca isi mart.zip menjadi (cube, sources, meta)."""
    with zipfile.ZipFile(io.BytesIO(isi)) as z:
        def csv(nama):
            return pd.read_csv(io.BytesIO(z.read(nama)), compression="gzip")
        cube, src = csv("cube.csv.gz"), csv("sources.csv.gz")
        meta = json.loads(z.read("meta.json"))
    for df in (cube, src):
        for kolom in DIMENSI:
            df[kolom] = df[kolom].fillna("(KOSONG)").astype(str)
        df["year"] = df["year"].astype(int)
        df["m"] = df["m"].astype(int)
    return cube, src, meta


@st.cache_data
def muat_sebaran(isi: bytes):
    """sebaran.csv.gz (notebook v3). None bila mart.zip dibuat notebook lama."""
    with zipfile.ZipFile(io.BytesIO(isi)) as z:
        if "sebaran.csv.gz" not in z.namelist():
            return None
        df = pd.read_csv(io.BytesIO(z.read("sebaran.csv.gz")), compression="gzip")
    for kolom in DIMENSI:
        df[kolom] = df[kolom].fillna("(KOSONG)").astype(str)
    return df


def cari_mart():
    """Cari mart.zip terbaru di sekitar app.py. Mengembalikan (isi, lokasi)."""
    calon = [HERE / "mart.zip", HERE / "hasil_analisis" / "mart.zip",
             HERE.parent / "hasil_analisis" / "mart.zip", *HERE.glob("*/hasil_analisis/mart.zip")]
    ada = []
    for p in calon:
        if p.exists():
            isi = p.read_bytes()
            try:
                dibuat = baca_meta(isi).get("dibuat", "")
            except (KeyError, zipfile.BadZipFile, json.JSONDecodeError):
                continue
            ada.append(((dibuat, p.stat().st_mtime), str(p), isi))
    if not ada:
        return None, None
    _, lokasi, isi = max(ada)
    return isi, lokasi


def rahasia(nama: str) -> str:
    """Nilai dari Secrets; kosong bila tidak diisi atau file secrets tidak ada."""
    try:
        return str(st.secrets.get(nama, ""))
    except FileNotFoundError:
        return ""


def cek_sandi():
    """Tahan aplikasi sampai kata sandi benar.

    Wajib bila data diambil otomatis; dilewati saat dijalankan lokal tanpa Secrets.
    """
    benar = rahasia("sandi")
    if not benar:
        if rahasia("data_url"):
            st.error("`sandi` belum diisi di Secrets. Aplikasi dikunci agar data tidak terbuka untuk umum.")
            st.stop()
        return
    if st.session_state.get("masuk"):
        return
    st.title("Sales Performance · Cashloan Channeling")
    with st.form("form_sandi"):
        isian = st.text_input("Kata sandi", type="password")
        kirim = st.form_submit_button("Masuk")
    if kirim:
        if hmac.compare_digest(isian.encode(), benar.encode()):
            st.session_state["masuk"] = True
            st.rerun()
        st.error("Kata sandi salah.")
    st.stop()


@st.cache_data(ttl=3600, show_spinner="Mengambil data…")
def unduh_mart(url: str, token: str) -> bytes:
    """Ambil mart.zip dari penyimpanan privat. Disimpan di cache selama 1 jam."""
    r = requests.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=60)
    r.raise_for_status()
    return r.content


def ambil_mart():
    """(isi, asal): dari data_url bila diisi, selain itu cari file lokal."""
    url = rahasia("data_url")
    if not url:
        return cari_mart()
    try:
        return unduh_mart(url, rahasia("hf_token")), "Penyimpanan privat"
    except requests.RequestException as e:
        kode = getattr(e.response, "status_code", None)
        st.error("Data gagal diambil" + (f" (HTTP {kode})" if kode else "") + ". Cek data_url dan hf_token.")
        st.stop()


@st.cache_data
def petakan_area_terbaru(cube: pd.DataFrame) -> dict:
    """Peta cabang -> area pada tahun terbaru cabang itu aktif.

    Dipakai agar pemecahan area (mis. area baru di tahun terakhir) tidak
    merusak perbandingan antar tahun.
    """
    g = cube.groupby(["branch", "year", "area"], as_index=False)["af"].sum()
    g = g.sort_values(["branch", "year", "af"])
    return g.groupby("branch")["area"].last().to_dict()


def area_baru(cube: pd.DataFrame) -> list[str]:
    """Area yang tidak ada pada tahun pertama."""
    tahun = sorted(cube.year.unique())
    if len(tahun) < 2:
        return []
    awal = set(cube.loc[cube.year == tahun[0], "area"])
    akhir = set(cube.loc[cube.year == tahun[-1], "area"])
    return sorted(akhir - awal)


# =============================================================================
# 4. FORMAT
# =============================================================================
def kosong(v) -> bool:
    return v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v)))


def rupiah(v, desimal=1) -> str:
    """Format ringkas: T (triliun), M (miliar), jt (juta)."""
    if kosong(v):
        return "–"
    tanda, a = ("−" if v < 0 else ""), abs(v)
    if a >= 1e12:
        return f"{tanda}Rp{a / 1e12:,.2f} T"
    if a >= 1e9:
        return f"{tanda}Rp{a / 1e9:,.{desimal}f} M"
    return f"{tanda}Rp{a / 1e6:,.{desimal}f} jt"


def angka(v, desimal=0) -> str:
    return "–" if kosong(v) else f"{v:,.{desimal}f}"


def persen(v, desimal=1) -> str:
    return "–" if kosong(v) else f"{v:.{desimal}f}%"


def tumbuh(baru, lama) -> float:
    if kosong(baru) or kosong(lama) or lama == 0:
        return np.nan
    return (baru / lama - 1) * 100


def teks_tumbuh(v) -> str:
    return "–" if kosong(v) else f"{v:+.1f}%"


# =============================================================================
# 5. MESIN METRIK
# =============================================================================
def ukur(df: pd.DataFrame) -> dict:
    """KPI utama untuk sekumpulan baris cube."""
    s = df[NUMERIK].sum()
    af, uf = float(s.af), float(s.uf)
    axi = df.loc[df.channel.str.contains("AXI"), "af"].sum()
    uf_new = df.loc[df.apptype == "NEW", "uf"].sum()
    return {
        "af_axi": float(axi),
        "uf_new": float(uf_new),
        "rs": float(s.rs), "rw": float(s.rw), "tn": float(s.tn), "tw": float(s.tw),
        "af": af,
        "uf": uf,
        "avg": af / uf if uf else np.nan,
        "rate": s.rs / s.rw if s.rw else np.nan,
        "tenor": s.tn / s.tw if s.tw else np.nan,
        "tac": s.tac / af * 100 if af else np.nan,
        "axi": axi / af * 100 if af else np.nan,
        "new": df.loc[df.apptype == "NEW", "uf"].sum() / uf * 100 if uf else np.nan,
        "mobil": df.loc[df.vehicle == "MOBIL", "af"].sum() / af * 100 if af else np.nan,
    }


def agregat(df: pd.DataFrame, oleh) -> pd.DataFrame:
    """Agregasi cube + metrik turunan."""
    g = df.groupby(oleh)[NUMERIK].sum()
    g["avg"] = g.af / g.uf.replace(0, np.nan)
    g["rate"] = g.rs / g.rw.replace(0, np.nan)
    g["tenor"] = g.tn / g.tw.replace(0, np.nan)
    g["tac_pct"] = g.tac / g.af.replace(0, np.nan) * 100
    return g


def banding(cur: pd.DataFrame, prv: pd.DataFrame, dim: str) -> pd.DataFrame:
    """Tabel perbandingan periode ini vs pembanding menurut satu dimensi."""
    a = agregat(cur, dim)
    b = agregat(prv, dim)
    idx = a.index.union(b.index)
    a, b = a.reindex(idx), b.reindex(idx)
    t = pd.DataFrame(index=idx)
    t["AF"] = a.af.fillna(0)
    t["AF lalu"] = b.af.fillna(0)
    t["UF"] = a.uf.fillna(0)
    t["UF lalu"] = b.uf.fillna(0)
    t["Porsi AF %"] = t.AF / t.AF.sum() * 100 if t.AF.sum() else np.nan
    t["Selisih AF"] = t.AF - t["AF lalu"]
    t["YoY AF %"] = (t.AF / t["AF lalu"].replace(0, np.nan) - 1) * 100
    t["YoY UF %"] = (t.UF / t["UF lalu"].replace(0, np.nan) - 1) * 100
    t["Per kontrak (jt)"] = a.avg / 1e6
    t["Rate %"] = a.rate
    t["Tenor"] = a.tenor
    return t.sort_values("AF", ascending=False)


def per_sumber(src: pd.DataFrame) -> pd.DataFrame:
    """Kontrak & nilai per sumber order; hanya yang kontrak netonya > 0."""
    g = src.groupby("sumber")[["uf", "af"]].sum()
    return g[g.uf > 0]


def statistik_sumber(s: pd.DataFrame) -> dict:
    if s.empty:
        return {"aktif": 0, "uf_total": 0, "uf_per": np.nan, "af_per": np.nan, "top10": np.nan, "top10pct": np.nan, "sekali": np.nan}
    urut = s.af.sort_values(ascending=False)
    total = urut.sum()
    n10 = max(1, len(urut) // 10)
    return {
        "aktif": len(s),
        "uf_total": s.uf.sum(),
        "uf_per": s.uf.mean(),
        "af_per": s.af.mean(),
        "top10": urut.head(10).sum() / total * 100 if total else np.nan,
        "top10pct": urut.head(n10).sum() / total * 100 if total else np.nan,
        "sekali": (s.uf == 1).mean() * 100,
    }


def lmdi_sumber(lama: pd.DataFrame, baru: pd.DataFrame) -> pd.DataFrame | None:
    """AF = sumber aktif × kontrak per sumber × nilai per kontrak (tanpa sisa)."""
    if lama.empty or baru.empty:
        return None

    def faktor(x):
        return np.array([len(x), x.uf.sum() / len(x), x.af.sum() / x.uf.sum()], dtype=float)

    f0, f1 = faktor(lama), faktor(baru)
    v0, v1 = lama.af.sum(), baru.af.sum()
    if v0 <= 0 or v1 <= 0:
        return None
    selisih, log_total = v1 - v0, np.log(v1 / v0)
    sumbangan = [selisih * np.log(b / a) / log_total if log_total else 0.0 for a, b in zip(f0, f1)]
    return pd.DataFrame({
        "Faktor": ["Jumlah sumber aktif", "Kontrak per sumber", "Nilai per kontrak"],
        "Pembanding": f0,
        "Sekarang": f1,
        "Perubahan %": (f1 / f0 - 1) * 100,
        "Sumbangan AF": sumbangan,
    })


def volume_mix_ticket(prv: pd.DataFrame, cur: pd.DataFrame, dim: str) -> dict | None:
    """Pecah selisih AF menjadi volume, bauran, dan nilai per kontrak."""
    x = prv.groupby(dim)[["uf", "af"]].sum()
    z = cur.groupby(dim)[["uf", "af"]].sum()
    if x.uf.sum() <= 0 or z.uf.sum() <= 0:
        return None
    idx = x.index.union(z.index)
    x, z = x.reindex(idx, fill_value=0), z.reindex(idx, fill_value=0)
    p0 = x.af / x.uf.replace(0, np.nan)
    p1 = z.af / z.uf.replace(0, np.nan)
    p0, p1 = p0.fillna(p1), p1.fillna(p0)
    rata0 = x.af.sum() / x.uf.sum()
    return {
        "Volume kontrak": (z.uf.sum() - x.uf.sum()) * rata0,
        "Bauran": (z.uf * p0).sum() - z.uf.sum() * rata0,
        "Nilai per kontrak": (z.uf * (p1 - p0)).sum(),
    }


def sisa_pokok_kubus(df: pd.DataFrame, tahun: int, bulan: int) -> float:
    """Sisa pokok indikatif dari baris cube dengan jadwal anuitas (tenor & rate rata-rata baris)."""
    if df.empty:
        return 0.0
    n = (df.tn / df.tw.replace(0, np.nan)).fillna(0).to_numpy()
    i = (df.rs / df.rw.replace(0, np.nan)).fillna(0).to_numpy() / 1200
    k = ((tahun - df.year) * 12 + (bulan - df.m)).to_numpy()
    sudah = k >= 0
    k = np.minimum(np.maximum(k, 0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        anuitas = ((1 + i) ** n - (1 + i) ** k) / ((1 + i) ** n - 1)
        lurus = 1 - k / np.where(n > 0, n, np.nan)
        sisa = np.where(i > 0, anuitas, lurus)
    return float(np.nansum(np.where(sudah & (n > 0), df.af.to_numpy() * sisa, 0)))


KOLOM_LTV = ["ltv_pembilang", "ltv_harga", "ph_pembilang", "ph_harga"]


def rasio_ltv(seb: pd.DataFrame | None, oleh) -> pd.DataFrame:
    """LTV Final dan PH/harga (Σ pembilang ÷ Σ harga unit) per kelompok."""
    kunci = [oleh] if isinstance(oleh, str) else list(oleh)
    if seb is None or not set(KOLOM_LTV) <= set(seb.columns):
        return pd.DataFrame(columns=["LTV Final %", "PH/harga %"], dtype=float)
    g = seb.groupby(kunci)[KOLOM_LTV].sum()
    return pd.DataFrame({"LTV Final %": g.ltv_pembilang / g.ltv_harga.replace(0, np.nan) * 100,
                         "PH/harga %": g.ph_pembilang / g.ph_harga.replace(0, np.nan) * 100})


def rasio_total(seb: pd.DataFrame | None) -> tuple[float, float]:
    """(LTV Final %, PH/harga %) untuk seluruh baris."""
    if seb is None or seb.empty:
        return np.nan, np.nan
    r = rasio_ltv(seb.assign(semua=1), "semua")
    return (r.iloc[0, 0], r.iloc[0, 1]) if len(r) else (np.nan, np.nan)


def sebaran_periode(k, tahun: int | None = None) -> pd.DataFrame | None:
    """Baris sebaran untuk satu tahun pada rentang bulan terpilih."""
    if k.sebaran is None:
        return None
    return k.jendela(k.sebaran[k.sebaran.year == (tahun or k.tahun)])


def tambah_ltv(t: pd.DataFrame, seb: pd.DataFrame | None, dim: str) -> pd.DataFrame:
    """Tempel kolom LTV ke tabel yang indeksnya kategori `dim`."""
    r = rasio_ltv(seb, dim)
    r.index = r.index.astype(str)
    return t.assign(**{kol: r[kol].reindex(t.index.astype(str)).to_numpy() for kol in r.columns})


def rumus(*baris: str):
    st.markdown('<div class="rumus">' + "<br>".join(baris) + "</div>", unsafe_allow_html=True)


def rincian_vmt(prv: pd.DataFrame, cur: pd.DataFrame, dim: str) -> tuple[pd.DataFrame, dict]:
    """Sumbangan tiap kategori terhadap efek volume, bauran, dan nilai per kontrak."""
    x = prv.groupby(dim)[["uf", "af"]].sum()
    z = cur.groupby(dim)[["uf", "af"]].sum()
    idx = x.index.union(z.index)
    x, z = x.reindex(idx, fill_value=0), z.reindex(idx, fill_value=0)
    p0 = x.af / x.uf.replace(0, np.nan)
    p1 = z.af / z.uf.replace(0, np.nan)
    p0, p1 = p0.fillna(p1), p1.fillna(p0)
    n0, n1 = x.uf.sum(), z.uf.sum()
    rata0 = x.af.sum() / n0
    s0, s1 = x.uf / n0, z.uf / n1
    t = pd.DataFrame({"UF lalu": x.uf, "UF": z.uf, "Porsi lalu %": s0 * 100, "Porsi kini %": s1 * 100,
                      "Ticket lalu (jt)": p0 / 1e6, "Ticket (jt)": p1 / 1e6,
                      "Volume (Rp M)": (z.uf - x.uf) * rata0 / 1e9,
                      "Bauran (Rp M)": n1 * (s1 - s0) * (p0 - rata0) / 1e9,
                      "Nilai (Rp M)": z.uf * (p1 - p0) / 1e9})
    t.index.name = DIMENSI[dim]
    return t.sort_values("UF", ascending=False), {"n0": n0, "n1": n1, "rata0": rata0}


def tabel_rinci(t: pd.DataFrame):
    fmt = {c: ("{:,.0f}" if c in ("UF", "UF lalu") else "{:+,.2f}" if "(Rp M)" in c or c.startswith("Efek")
               else "{:,.2f}") for c in t.columns}
    st.dataframe(t.style.format(fmt, na_rep="–"), width="stretch")


# =============================================================================
# 6. KOMPONEN TAMPILAN
# =============================================================================
def sparkline(nilai, warna="#257de0") -> str:
    """SVG garis kecil untuk kartu KPI."""
    v = [float(x) for x in nilai if not kosong(float(x))]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    rentang = (hi - lo) or 1
    titik = " ".join(f"{i * 100 / (len(v) - 1):.1f},{23 - (x - lo) / rentang * 20:.1f}" for i, x in enumerate(v))
    return (f'<svg viewBox="0 0 100 26" preserveAspectRatio="none"><polyline points="{titik}" fill="none" '
            f'stroke="{warna}" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>')


def penuh(v) -> str:
    """Rupiah lengkap sampai satuan, untuk hover dan rincian."""
    if kosong(v):
        return "–"
    return f"{'−' if v < 0 else ''}Rp{abs(v):,.0f}"


def rinci_kpi(arti, lbl1, v1, fmt, cara1="", lbl0=None, v0=None, cara0="", poin=None) -> list[str]:
    """Baris hover kartu: definisi, hitungan periode ini, pembanding, lalu perubahannya.

    `poin` diisi nama satuan bila perubahan berupa selisih (bukan persen).
    """
    def satu(lbl, v, cara):
        return f"<b>{lbl}</b>: {cara} = <b>{fmt(v)}</b>" if cara else f"<b>{lbl}</b>: <b>{fmt(v)}</b>"

    baris = [f"<i>{arti}</i>", satu(lbl1, v1, cara1)]
    if lbl0 is None or v0 is None or kosong(v0) or kosong(v1):
        return baris
    baris.append(satu(lbl0, v0, cara0))
    if poin:
        d = v1 - v0
        baris.append(f"Perubahan: {fmt(v1)} − {fmt(v0)} = <b>{d:+,.2f} {poin}</b>")
    else:
        baris.append(f"Selisih: {'+' if v1 >= v0 else ''}{fmt(v1 - v0)}")
        if v0:
            baris.append(f"Perubahan: {fmt(v1)} ÷ {fmt(v0)} − 1 = <b>{tumbuh(v1, v0):+.2f}%</b>")
    return baris


def rinci_ltv(judul_ltv, pembilang, lbl1, seb1, lbl0, seb0) -> list[str]:
    """Hover LTV: Σ pembilang ÷ Σ harga unit."""
    kol = ("ltv_pembilang", "ltv_harga") if pembilang == "ltv" else ("ph_pembilang", "ph_harga")

    def hitung(seb):
        if seb is None or not set(kol) <= set(seb.columns) or not seb[kol[1]].sum():
            return np.nan, ""
        a, b = seb[kol[0]].sum(), seb[kol[1]].sum()
        return a / b * 100, f"{penuh(a)} ÷ {penuh(b)}"

    v1, c1 = hitung(seb1)
    v0, c0 = hitung(seb0)
    arti = (f"{judul_ltv} = Σ (total PH − angsuran) ÷ Σ harga unit" if pembilang == "ltv"
            else f"{judul_ltv} = Σ hutang pokok ÷ Σ harga unit")
    return rinci_kpi(arti, lbl1, v1, lambda x: persen(x, 2), c1, lbl0, v0, c0, "poin")


def kartu(kolom, label, nilai, delta=None, satuan="%", tren=None, pembanding=True, rinci=None):
    """Kartu KPI. `delta` numerik; satuan '%' atau 'poin' atau lainnya."""
    if not pembanding:
        baris = ""
    elif delta is None or kosong(delta):
        baris = '<div class="delta flat">tanpa pembanding</div>'
    else:
        kelas = "up" if delta > 0.05 else "down" if delta < -0.05 else "flat"
        panah = "▲" if delta > 0.05 else "▼" if delta < -0.05 else "■"
        akhiran = "%" if satuan == "%" else f" {satuan}"
        baris = f'<div class="delta {kelas}">{panah} {delta:+.1f}{akhiran}</div>'
    grafik = sparkline(tren) if tren is not None else ""
    info = tip = ""
    if rinci:
        info = '<span class="info">ⓘ</span>'
        tip = '<div class="tip">' + "<br>".join(rinci) + "</div>"
    kolom.markdown(f'<div class="kpi" tabindex="0"><div class="label">{label}{info}</div><div class="value">{nilai}</div>'
                   f'{baris}{grafik}{tip}</div>', unsafe_allow_html=True)


def catatan(teks: str, jenis: str = ""):
    st.markdown(f'<div class="note {jenis}">{teks}</div>', unsafe_allow_html=True)


def judul(teks: str, keterangan: str = ""):
    st.subheader(teks)
    if keterangan:
        st.markdown(f'<div class="sub">{keterangan}</div>', unsafe_allow_html=True)


def rapi(fig: go.Figure, tinggi=360, judul_grafik=None, legenda=True) -> go.Figure:
    fig.update_layout(
        height=tinggi,
        margin=dict(l=8, r=8, t=48 if judul_grafik or legenda else 16, b=8),
        title=dict(text=judul_grafik or "", x=0, font=dict(size=14)),
        showlegend=legenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title_text=""),
        hoverlabel=dict(font_size=12),
        bargap=.28,
    )
    if any(t.type == "pie" for t in fig.data):
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=0, xanchor="center", x=.5), margin=dict(b=70))
    return fig


def tampil(fig: go.Figure, kunci: str, wadah=None):
    (wadah or st).plotly_chart(fig, width="stretch", key=kunci, config={"displaylogo": False})


FORMAT_KOLOM = {
    "AF": "{:,.0f}", "AF lalu": "{:,.0f}", "Selisih AF": "{:+,.0f}",
    "UF": "{:,.0f}", "UF lalu": "{:,.0f}", "Porsi AF %": "{:.1f}",
    "YoY AF %": "{:+.1f}", "YoY UF %": "{:+.1f}", "Per kontrak (jt)": "{:,.1f}",
    "Rate %": "{:.2f}", "Tenor": "{:.1f}", "Sumber aktif": "{:,.0f}", "Sumber lalu": "{:,.0f}",
    "Kontrak/sumber": "{:.2f}", "Porsi 10% teratas": "{:.1f}", "Sekali order %": "{:.1f}",
    "Porsi NEW %": "{:.1f}", "Ubah NEW (poin)": "{:+.1f}", "TAC/AF %": "{:.2f}",
    "Ticket (jt)": "{:,.2f}", "Ticket lalu (jt)": "{:,.2f}", "Ubah ticket %": "{:+.1f}",
    "UF dengan LTV": "{:,.0f}", "Total PH - angsuran": "{:,.0f}", "Harga unit": "{:,.0f}",
    "LTV Final %": "{:.2f}", "PH/harga %": "{:.2f}",
}


def warnai_selisih(v):
    if pd.isna(v) or v == 0:
        return ""
    return f"color: {'#1a9c4b' if v > 0 else '#e34948'}"


def tabel(df: pd.DataFrame, nama_berkas: str, tinggi: int | None = None):
    """Tabel berformat dengan tombol unduh CSV."""
    fmt = {k: v for k, v in FORMAT_KOLOM.items() if k in df.columns}
    gaya = df.style.format(fmt, na_rep="–")
    berwarna = [k for k in ["Selisih AF", "YoY AF %", "YoY UF %", "Ubah NEW (poin)", "Ubah ticket %"] if k in df.columns]
    if berwarna:
        # pandas < 2.1 belum punya Styler.map (namanya applymap)
        warnai = gaya.map if hasattr(gaya, "map") else gaya.applymap
        gaya = warnai(warnai_selisih, subset=berwarna)
    ekstra = {"height": tinggi} if tinggi and len(df) > 10 else {}
    if "placeholder" in inspect.signature(st.dataframe).parameters:
        ekstra["placeholder"] = "–"
    st.dataframe(gaya, width="stretch", **ekstra)
    st.download_button("⬇ Unduh CSV", df.to_csv().encode("utf-8-sig"), f"{nama_berkas}.csv",
                       "text/csv", key=f"unduh_{nama_berkas}")


def peta_warna(dim: str, nilai) -> dict:
    """Warna tetap untuk tiap kategori pada suatu dimensi."""
    tetap = {"channel": WARNA_CHANNEL, "vehicle": WARNA_KENDARAAN, "apptype": WARNA_APP}.get(dim, {})
    hasil, sisa = {}, [w for w in PALET if w not in tetap.values()] or PALET
    j = 0
    for n in sorted(map(str, nilai)):
        if n == "LAINNYA":
            hasil[n] = ABU
        elif n in tetap:
            hasil[n] = tetap[n]
        elif j < len(sisa):
            hasil[n] = sisa[j]
            j += 1
        else:
            hasil[n] = ABU
    return hasil


def lipat_lainnya(df: pd.DataFrame, dim: str, maksimum=7) -> pd.DataFrame:
    """Gabungkan kategori kecil menjadi 'LAINNYA' agar warna tetap terbaca."""
    total = df.groupby(dim)["af"].sum().sort_values(ascending=False)
    if len(total) <= maksimum:
        return df
    utama = set(total.head(maksimum).index)
    out = df.copy()
    out.loc[~out[dim].isin(utama), dim] = "LAINNYA"
    return out


# =============================================================================
# 7. GRAFIK
# =============================================================================
def grafik_tren_tahun(df: pd.DataFrame, tahun: list[int], ukuran: str, kumulatif=False) -> go.Figure:
    kolom, skala = UKURAN[ukuran]
    g = agregat(df, ["year", "m"])
    fig = go.Figure()
    ramp = RAMP_TAHUN[-len(tahun):] if len(tahun) <= 3 else px.colors.sample_colorscale("Blues", np.linspace(.35, 1, len(tahun)))
    for warna, y in zip(ramp, tahun):
        if y not in g.index.get_level_values(0):
            continue
        s = g.loc[y]
        if kumulatif and kolom in ("af", "uf"):
            v = s[kolom].cumsum()
        else:
            v = s[kolom]
        fig.add_scatter(x=[BULAN[m - 1] for m in s.index], y=v / skala, name=str(y), mode="lines+markers",
                        line=dict(color=warna, width=2.4), marker=dict(size=7),
                        hovertemplate=f"%{{x}} {y}: %{{y:,.1f}}<extra></extra>")
    fig.update_xaxes(categoryorder="array", categoryarray=BULAN)
    fig.update_yaxes(title=ukuran, rangemode="tozero" if kolom in ("af", "uf") else "normal")
    fig.update_layout(hovermode="x unified")
    return fig


def grafik_jembatan(awal: float, langkah: dict, akhir: float, label_awal: str, label_akhir: str,
                    kolom: str = "af", rinci: list[str] | None = None) -> go.Figure:
    """Waterfall: AF dalam Rp miliar, UF dalam jumlah kontrak."""
    skala = 1e9 if kolom == "af" else 1
    nama = [label_awal, *langkah.keys(), label_akhir]
    nilai = [awal / skala, *[v / skala for v in langkah.values()], akhir / skala]
    ukur_w = ["absolute", *["relative"] * len(langkah), "total"]
    teks = [f"{nilai[0]:,.0f}", *[f"{v:+,.0f}" for v in nilai[1:-1]], f"{nilai[-1]:,.0f}"]
    fig = go.Figure(go.Waterfall(
        x=nama, y=nilai, measure=ukur_w, text=teks, textposition="outside",
        increasing=dict(marker_color=NAIK), decreasing=dict(marker_color=TURUN),
        totals=dict(marker_color=ABU), connector=dict(line=dict(color=ABU, width=1)),
        hovertemplate="%{x}: %{y:,.1f} M<extra></extra>" if kolom == "af"
        else "%{x}: %{y:,.0f} kontrak<extra></extra>"))
    if rinci:
        fig.update_traces(customdata=rinci, hovertemplate="%{customdata}<extra></extra>")
    fig.update_xaxes(type="category")   # tahun tidak boleh dibaca sebagai angka
    fig.update_yaxes(title="Rp miliar" if kolom == "af" else "kontrak")
    return fig


def grafik_batang_selisih(t: pd.DataFrame, n=8) -> go.Figure:
    """Penyumbang kenaikan & penurunan terbesar."""
    urut = t.sort_values("Selisih AF")
    pilih = pd.concat([urut.head(n), urut.tail(n)])
    pilih = pilih[~pilih.index.duplicated()]
    fig = go.Figure(go.Bar(
        x=pilih["Selisih AF"] / 1e9, y=pilih.index.astype(str), orientation="h",
        marker_color=np.where(pilih["Selisih AF"] < 0, TURUN, NAIK),
        text=[f"{v / 1e9:+,.0f}" for v in pilih["Selisih AF"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:+,.1f} M<extra></extra>"))
    fig.update_xaxes(title="Selisih AF (Rp miliar)")
    return fig


def grafik_komposisi(df: pd.DataFrame, dim: str, kolom="af") -> go.Figure:
    """Komposisi bulanan 100% menurut dimensi."""
    d = lipat_lainnya(df, dim)
    g = d.groupby(["year", "m", dim], as_index=False)[kolom].sum()
    g["porsi"] = g[kolom] / g.groupby(["year", "m"])[kolom].transform("sum") * 100
    g["periode"] = [f"{BULAN[m - 1]} {str(y)[2:]}" for y, m in zip(g.year, g.m)]
    urutan = list(dict.fromkeys(g.sort_values(["year", "m"]).periode))
    fig = px.bar(g, x="periode", y="porsi", color=dim, color_discrete_map=peta_warna(dim, g[dim].unique()),
                 labels={"porsi": "% " + kolom.upper(), "periode": "", dim: DIMENSI[dim]})
    fig.update_xaxes(categoryorder="array", categoryarray=urutan)
    fig.update_yaxes(range=[0, 100])
    fig.update_traces(marker_line_width=1, marker_line_color="rgba(255,255,255,.7)")
    return fig


def grafik_heatmap(m: pd.DataFrame, beda=False, format_teks=".0f", label="") -> go.Figure:
    if beda:
        batas = float(np.nanmax(np.abs(m.to_numpy()))) if m.size else 1
        skala = dict(color_continuous_scale=[[0, TURUN], [.5, "#f1f1f1"], [1, NAIK]],
                     range_color=[-(batas or 1), batas or 1])
    else:
        skala = dict(color_continuous_scale=["#eef4fd", "#5b9be8", "#0d2f63"])
    fig = px.imshow(m, text_auto=format_teks, aspect="auto", labels=dict(color=label, x="", y=""), **skala)
    fig.update_xaxes(side="bottom", tickangle=-30)
    return fig


def grafik_kuadran(t: pd.DataFrame, label_dim: str, beri_nama=12) -> go.Figure:
    """Porsi (sumbu x) vs pertumbuhan (sumbu y), ukuran = kontrak."""
    d = t.dropna(subset=["YoY AF %"]).copy()
    d = d[(d.AF > 0) & (d["AF lalu"] > 0)]
    fig = go.Figure()
    if d.empty:
        return fig
    utama = set(d.sort_values("AF", ascending=False).head(beri_nama).index)
    ukuran = np.sqrt(d.UF.clip(lower=0) / max(d.UF.max(), 1)) * 34 + 7
    fig.add_scatter(
        x=d["Porsi AF %"], y=d["YoY AF %"], mode="markers+text",
        text=[str(i) if i in utama else "" for i in d.index], textposition="top center", textfont=dict(size=10),
        marker=dict(size=ukuran, color=np.where(d["YoY AF %"] >= 0, NAIK, TURUN), opacity=.72,
                    line=dict(width=1.5, color="#fff")),
        customdata=np.stack([d.index.astype(str), d.AF / 1e9, d.UF], axis=1),
        hovertemplate="<b>%{customdata[0]}</b><br>Porsi %{x:.1f}%<br>YoY %{y:+.1f}%<br>"
                      "AF %{customdata[1]:.1f} M<br>UF %{customdata[2]}<extra></extra>")
    fig.add_hline(y=0, line_width=1, line_color=ABU)
    fig.add_vline(x=float(d["Porsi AF %"].median()), line_width=1, line_dash="dot", line_color=ABU)
    fig.update_xaxes(title=f"Porsi AF {label_dim.lower()} (%)")
    fig.update_yaxes(title="Pertumbuhan AF (%)")
    return fig


def grafik_pareto(s: pd.DataFrame) -> go.Figure:
    urut = s.af.sort_values(ascending=False).to_numpy()
    kum = np.cumsum(urut) / urut.sum() * 100
    x = np.arange(1, len(urut) + 1) / len(urut) * 100
    langkah = max(1, len(x) // 400)
    fig = go.Figure()
    fig.add_scatter(x=np.r_[0, x[::langkah], 100], y=np.r_[0, kum[::langkah], 100], fill="tozeroy",
                    line=dict(color=NAIK, width=2.4), name="Kumulatif AF",
                    hovertemplate="%{x:.0f}% sumber → %{y:.0f}% AF<extra></extra>")
    fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color=ABU, dash="dot"),
                    name="Jika merata", hoverinfo="skip")
    fig.update_xaxes(title="Sumber, dari terbesar (%)")
    fig.update_yaxes(title="Kumulatif AF (%)")
    return fig


def grafik_donat(df: pd.DataFrame, dim: str, kolom: str = "af") -> go.Figure:
    d = lipat_lainnya(df, dim)
    g = d.groupby(dim)[kolom].sum().clip(lower=0).sort_values(ascending=False)
    warna = peta_warna(dim, g.index)
    fig = go.Figure(go.Pie(labels=g.index, values=g.values, hole=.62, sort=False,
                           marker=dict(colors=[warna[str(i)] for i in g.index], line=dict(color="#fff", width=2)),
                           textinfo="percent", hovertemplate="%{label}: %{percent}<extra></extra>"))
    fig.add_annotation(text=f"<b>{rupiah(g.sum()) if kolom == 'af' else f'{g.sum():,.0f} kontrak'}</b>", showarrow=False, font=dict(size=15))
    return fig


# =============================================================================
# 8. KONTEKS & FILTER
# =============================================================================
@dataclass
class Konteks:
    """Semua data yang sudah difilter, dipakai oleh setiap halaman."""
    meta: dict
    cube: pd.DataFrame          # semua tahun, sudah difilter dimensi (belum periode)
    src: pd.DataFrame
    tahun: int
    banding_tahun: int | None
    dari: int
    sampai: int
    cur: pd.DataFrame
    prv: pd.DataFrame
    scur: pd.DataFrame
    sprv: pd.DataFrame
    filter_aktif: dict = field(default_factory=dict)
    area_disatukan: bool = False
    sebaran: pd.DataFrame | None = None   # semua tahun, sudah difilter dimensi

    @property
    def tahun_tersedia(self) -> list[int]:
        return sorted(int(y) for y in self.cube.year.unique())

    @property
    def periode(self) -> str:
        return BULAN[self.dari - 1] if self.dari == self.sampai else f"{BULAN[self.dari - 1]}–{BULAN[self.sampai - 1]}"

    @property
    def label_cur(self) -> str:
        return f"{self.periode} {self.tahun}"

    @property
    def label_prv(self) -> str:
        return f"{self.periode} {self.banding_tahun}" if self.banding_tahun else "tanpa pembanding"

    def jendela(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[(df.m >= self.dari) & (df.m <= self.sampai)]


def reset_filter():
    for k in list(st.session_state.keys()):
        if k.startswith("f_"):
            del st.session_state[k]


def bangun_konteks(cube: pd.DataFrame, src: pd.DataFrame, meta: dict, seb: pd.DataFrame | None = None) -> Konteks:
    """Gambar filter di sidebar dan hasilkan Konteks."""
    sb = st.sidebar
    sb.markdown("### Periode")
    tahun_ada = sorted(int(y) for y in cube.year.unique())
    tahun = sb.selectbox("Tahun", tahun_ada, index=len(tahun_ada) - 1, key="f_tahun")
    lebih_lama = [y for y in tahun_ada if y < tahun]
    banding_tahun = sb.selectbox("Dibandingkan dengan", lebih_lama[::-1], key="f_banding") if lebih_lama else None

    maks = int(cube.loc[cube.year == tahun, "m"].max())
    if banding_tahun:
        maks = min(maks, int(cube.loc[cube.year == banding_tahun, "m"].max()))
    awal = min(maks, int(meta.get("bulan_banding", maks)))
    if maks > 1:
        dari, sampai = sb.select_slider("Rentang bulan", options=list(range(1, maks + 1)), value=(1, awal),
                                        format_func=lambda i: BULAN[i - 1], key="f_bulan")
    else:
        dari = sampai = 1

    sb.markdown("### Filter")
    disatukan = False
    baru = area_baru(cube)
    if baru:
        disatukan = sb.toggle("Pakai struktur area terbaru", value=True, key="f_area_baru",
                              help="Setiap cabang dipetakan ke areanya pada tahun terbaru, di semua tahun. "
                                   f"Area baru: {', '.join(baru)}.")
    if disatukan:
        peta = petakan_area_terbaru(cube)
        cube = cube.assign(area=cube.branch.map(peta))
        src = src.assign(area=src.branch.map(peta).fillna(src.area))
        if seb is not None:
            seb = seb.assign(area=seb.branch.map(peta).fillna(seb.area))

    pilih = {}
    pilih["area"] = sb.multiselect("Area", sorted(cube.area.unique()), key="f_area")
    ruang = cube[cube.area.isin(pilih["area"])] if pilih["area"] else cube
    pilih["branch"] = sb.multiselect("Cabang", sorted(ruang.branch.unique()), key="f_branch")
    for dim in ["channel", "vehicle", "program", "apptype"]:
        pilih[dim] = sb.multiselect(DIMENSI[dim], sorted(cube[dim].unique()), key=f"f_{dim}")
    sb.button("↺ Atur ulang filter", on_click=reset_filter, width="stretch")

    for dim, nilai in pilih.items():
        if nilai:
            cube = cube[cube[dim].isin(nilai)]
            src = src[src[dim].isin(nilai)]
            if seb is not None:
                seb = seb[seb[dim].isin(nilai)]

    def potong(df, y):
        return df[(df.year == y) & (df.m >= dari) & (df.m <= sampai)]

    return Konteks(meta=meta, cube=cube, src=src, tahun=tahun, banding_tahun=banding_tahun, dari=dari, sampai=sampai,
                   cur=potong(cube, tahun), prv=potong(cube, banding_tahun or -1),
                   scur=potong(src, tahun), sprv=potong(src, banding_tahun or -1),
                   filter_aktif={k: v for k, v in pilih.items() if v}, area_disatukan=disatukan, sebaran=seb)


def kepala(k: Konteks, judul_halaman: str):
    pembanding = f"dibandingkan {k.label_prv}" if k.banding_tahun else "tanpa tahun pembanding"
    saring = " · ".join(f"{DIMENSI[d]}: {', '.join(v[:3])}{'…' if len(v) > 3 else ''}" for d, v in k.filter_aktif.items())
    st.markdown(f'<div class="hero"><h1>{judul_halaman}</h1><p>Cashloan Channeling · {k.label_cur} {pembanding} · '
                f'neto pembatalan{" · " + saring if saring else ""}</p></div>', unsafe_allow_html=True)


# =============================================================================
# 9. SOROTAN OTOMATIS
# =============================================================================
def susun_sorotan(k: Konteks) -> list[tuple[str, str]]:
    """Fakta yang dihitung langsung dari data terfilter: (teks, jenis)."""
    hasil = []
    a, b = ukur(k.cur), ukur(k.prv)
    if not k.banding_tahun or not b["af"]:
        return [(f"AF {rupiah(a['af'])} dari {angka(a['uf'])} kontrak.", "")]
    g_af, g_uf, g_avg = tumbuh(a["af"], b["af"]), tumbuh(a["uf"], b["uf"]), tumbuh(a["avg"], b["avg"])
    hasil.append((f"<b>AF {teks_tumbuh(g_af)}</b> menjadi {rupiah(a['af'])}; kontrak {teks_tumbuh(g_uf)} dan "
                  f"nilai per kontrak {teks_tumbuh(g_avg)}.", "good" if g_af >= 0 else "bad"))
    for dim in ["channel", "area", "vehicle"]:
        t = banding(k.cur, k.prv, dim)
        if len(t) < 2:
            continue
        atas, bawah = t["Selisih AF"].idxmax(), t["Selisih AF"].idxmin()
        bagian = []
        if t.loc[atas, "Selisih AF"] > 0:
            bagian.append(f"penambah terbesar <b>{atas}</b> ({rupiah(t.loc[atas, 'Selisih AF'])})")
        if t.loc[bawah, "Selisih AF"] < 0:
            bagian.append(f"pengurang terbesar <b>{bawah}</b> ({rupiah(t.loc[bawah, 'Selisih AF'])})")
        if bagian:
            hasil.append((f"{DIMENSI[dim]}: " + "; ".join(bagian) + ".", ""))
    s1, s0 = per_sumber(k.scur), per_sumber(k.sprv)
    if len(s1) and len(s0):
        hilang = s0.index.difference(s1.index)
        porsi = len(hilang) / len(s0) * 100
        hasil.append((f"<b>{porsi:.0f}%</b> sumber order {k.banding_tahun} tidak lagi mengirim kontrak "
                      f"({angka(len(hilang))} sumber, {rupiah(s0.loc[hilang].af.sum())}).",
                      "warn" if porsi > 30 else ""))
    if not kosong(a["new"]) and not kosong(b["new"]):
        hasil.append((f"Porsi kontrak NEW {persen(a['new'])} ({a['new'] - b['new']:+.1f} poin).", ""))
    return hasil


# =============================================================================
# 10. HALAMAN: RINGKASAN
# =============================================================================
def deret_bulanan(k: Konteks, kunci: str) -> list:
    g = agregat(k.cur, "m")
    return list(g[kunci]) if len(g) else []


def baris_kpi(k: Konteks):
    a, b = ukur(k.cur), ukur(k.prv)
    ada = bool(k.banding_tahun) and b["uf"] != 0
    s1, s0 = statistik_sumber(per_sumber(k.scur)), statistik_sumber(per_sumber(k.sprv))

    def d(kunci):
        return tumbuh(a[kunci], b[kunci]) if ada else None

    def p(kunci):
        return a[kunci] - b[kunci] if ada else None

    l1, l0 = k.label_cur, (k.label_prv if ada else None)

    def bagi(x, y):
        return f"{x} ÷ {y}"

    c = st.columns(4)
    kartu(c[0], "Nilai pembiayaan (AF)", rupiah(a["af"]), d("af"), tren=deret_bulanan(k, "af"),
          rinci=rinci_kpi("AF = Σ HUTANG_POKOK (pembatalan bernilai minus)", l1, a["af"], penuh, "", l0, b["af"]))
    kartu(c[1], "Jumlah kontrak (UF)", angka(a["uf"]), d("uf"), tren=deret_bulanan(k, "uf"),
          rinci=rinci_kpi("UF = Σ UNIT (pembatalan = −1)", l1, a["uf"], angka, "", l0, b["uf"]))
    kartu(c[2], "Rata-rata per kontrak", rupiah(a["avg"]), d("avg"), tren=deret_bulanan(k, "avg"),
          rinci=rinci_kpi("AF ÷ UF", l1, a["avg"], penuh, bagi(penuh(a["af"]), angka(a["uf"])),
                          l0, b["avg"], bagi(penuh(b["af"]), angka(b["uf"]))))
    kartu(c[3], "Porsi AXI (termasuk Binaan)", persen(a["axi"]), p("axi"), "poin",
          rinci=rinci_kpi("AF semua channel AXI ÷ AF total", l1, a["axi"], lambda x: persen(x, 2),
                          bagi(penuh(a["af_axi"]), penuh(a["af"])),
                          l0, b["axi"], bagi(penuh(b["af_axi"]), penuh(b["af"])), "poin"))
    c = st.columns(4)
    kartu(c[0], "Sumber order aktif", angka(s1["aktif"]), tumbuh(s1["aktif"], s0["aktif"]) if ada else None,
          rinci=rinci_kpi("Jumlah AXI_CODE unik (channel AXI & Partnership) dengan kontrak neto > 0",
                          l1, s1["aktif"], angka, "", l0, s0["aktif"]))
    kartu(c[1], "Kontrak per sumber", angka(s1["uf_per"], 2), tumbuh(s1["uf_per"], s0["uf_per"]) if ada else None,
          rinci=rinci_kpi("UF dari sumber aktif ÷ jumlah sumber aktif", l1, s1["uf_per"], lambda x: angka(x, 2),
                          bagi(angka(s1["uf_total"]), angka(s1["aktif"])),
                          l0, s0["uf_per"], bagi(angka(s0["uf_total"]), angka(s0["aktif"]))))
    kartu(c[2], "Porsi kontrak NEW", persen(a["new"]), p("new"), "poin",
          rinci=rinci_kpi("UF jenis aplikasi NEW ÷ UF total", l1, a["new"], lambda x: persen(x, 2),
                          bagi(angka(a["uf_new"]), angka(a["uf"])),
                          l0, b["new"], bagi(angka(b["uf_new"]), angka(b["uf"])), "poin"))
    kartu(c[3], "Rate tertimbang", persen(a["rate"], 2), p("rate"), "poin", tren=deret_bulanan(k, "rate"),
          rinci=rinci_kpi("Σ (rate × AF) ÷ Σ AF yang punya rate", l1, a["rate"], lambda x: persen(x, 2),
                          bagi(angka(a["rs"]), angka(a["rw"])),
                          l0, b["rate"], bagi(angka(b["rs"]), angka(b["rw"])), "poin"))


def tabel_tahunan(k: Konteks) -> pd.DataFrame:
    kolom = {}
    for y in k.tahun_tersedia:
        d = k.jendela(k.cube[k.cube.year == y])
        u = ukur(d)
        s = statistik_sumber(per_sumber(k.jendela(k.src[k.src.year == y])))
        kolom[y] = {"AF (Rp)": u["af"], "UF (kontrak)": u["uf"], "Rata-rata per kontrak (Rp)": u["avg"],
                    "Sumber aktif": s["aktif"], "Kontrak per sumber": s["uf_per"], "Porsi AXI (% AF)": u["axi"],
                    "Porsi MOBIL (% AF)": u["mobil"], "Porsi NEW (% UF)": u["new"], "Rate (%)": u["rate"],
                    "Tenor (bulan)": u["tenor"], "TAC/AF (%)": u["tac"]}
    return pd.DataFrame(kolom)


def tampilkan_tahunan(k: Konteks):
    t = tabel_tahunan(k)
    tahun = list(t.columns)
    out = pd.DataFrame(index=t.index)
    for y in tahun:
        out[str(y)] = [persen(v, 2) if "%" in n else angka(v, 2) if n in ("Kontrak per sumber", "Tenor (bulan)")
                       else angka(v) for n, v in t[y].items()]
    for p, q in zip(tahun[:-1], tahun[1:]):
        out[f"{p} → {q}"] = [(f"{b - a:+.2f} poin" if not kosong(b - a) else "–") if "%" in n else teks_tumbuh(tumbuh(b, a))
                             for n, a, b in zip(t.index, t[p], t[q])]
    st.dataframe(out, width="stretch")
    st.download_button("⬇ Unduh CSV", t.to_csv().encode("utf-8-sig"), "kpi_tahunan.csv", key="unduh_tahunan")

    meta = k.meta
    if "kpi" in meta and not k.filter_aktif and k.dari == 1 and k.sampai == meta.get("bulan_banding"):
        beda = []
        for y in tahun:
            acuan = meta["kpi"].get(str(y))
            if not acuan:
                continue
            for baris, kunci in [("AF (Rp)", "AF"), ("UF (kontrak)", "UF"), ("Sumber aktif", "sumber_aktif")]:
                if abs(t.loc[baris, y] - acuan[kunci]) > 1:
                    beda.append(f"{y} {baris}")
        if beda:
            catatan("Tidak cocok dengan notebook: " + ", ".join(beda), "bad")
        else:
            catatan("✓ AF, UF, dan sumber aktif cocok dengan tabel bagian 3 notebook untuk semua tahun.", "good")


def halaman_ringkasan(k: Konteks):
    kepala(k, "Ringkasan Eksekutif")
    baris_kpi(k)

    kiri, kanan = st.columns([1.55, 1])
    with kiri:
        judul("Tren bulanan")
        ukuran = st.radio("Ukuran", list(UKURAN)[:3], horizontal=True, label_visibility="collapsed", key="r_ukuran")
        tampil(rapi(grafik_tren_tahun(k.cube, k.tahun_tersedia, ukuran), 380), "r_tren")
    with kanan:
        judul("Sorotan", "Dihitung langsung dari data yang sedang difilter.")
        for teks, jenis in susun_sorotan(k):
            catatan(teks, jenis)

    if k.banding_tahun:
        kiri, kanan = st.columns([1.55, 1])
        with kiri:
            wadah = st.container()   # judul di atas sakelar
            pilih = st.radio("Ukuran jembatan", ["AF", "UF"], horizontal=True, key="r_ukuran_jembatan",
                             label_visibility="collapsed")
            with wadah:
                judul(f"Jembatan {pilih} per channel", f"{k.label_prv} → {k.label_cur}")
            if pilih == "AF":
                t = banding(k.cur, k.prv, "channel").sort_values("Selisih AF")
                selisih, awal, akhir, batas = t["Selisih AF"], t["AF lalu"].sum(), t.AF.sum(), 1e9
            else:
                baru, lalu = k.cur.groupby("channel").uf.sum(), k.prv.groupby("channel").uf.sum()
                selisih = baru.sub(lalu, fill_value=0).sort_values()
                awal, akhir, batas = lalu.sum(), baru.sum(), 100   # channel kecil digabung
            langkah = {str(i).split(". ", 1)[-1]: v for i, v in selisih.items() if abs(v) >= batas}
            lain = selisih.sum() - sum(langkah.values())
            if abs(lain) >= (5e8 if pilih == "AF" else 1):
                langkah["Lainnya"] = lain
            fig = grafik_jembatan(awal, langkah, akhir, str(k.banding_tahun), str(k.tahun), pilih.lower())
            tampil(rapi(fig, 400, legenda=False), "r_jembatan")
        with kanan:
            judul("Komposisi channel", k.label_cur)
            pilih_d = st.radio("Ukuran komposisi", ["AF", "UF"], horizontal=True, key="r_ukuran_donat",
                               label_visibility="collapsed")
            tampil(rapi(grafik_donat(k.cur, "channel", pilih_d.lower()), 400), "r_donat")

    judul("Perbandingan antar tahun", f"Periode setara: {k.periode} tiap tahun.")
    tampilkan_tahunan(k)


# =============================================================================
# 11. HALAMAN: TREN
# =============================================================================
def halaman_tren(k: Konteks):
    kepala(k, "Tren & Musiman")
    c1, c2 = st.columns([3, 1])
    ukuran = c1.selectbox("Ukuran", list(UKURAN), key="t_ukuran")
    kumulatif = c2.toggle("Kumulatif (YTD)", key="t_kum", disabled=UKURAN[ukuran][0] not in ("af", "uf"))
    tampil(rapi(grafik_tren_tahun(k.cube, k.tahun_tersedia, ukuran, kumulatif), 420), "t_tren")

    kiri, kanan = st.columns(2)
    with kiri:
        judul("Peta musiman", "AF per bulan, Rp miliar")
        m = k.cube.pivot_table(index="year", columns="m", values="af", aggfunc="sum") / 1e9
        m.index = m.index.astype(str)
        m.columns = [BULAN[i - 1] for i in m.columns]
        fig = grafik_heatmap(m, label="Rp M")
        fig.update_yaxes(type="category")
        tampil(rapi(fig, 300, legenda=False), "t_musim")
    with kanan:
        judul("Perubahan bulan ke bulan", f"AF {k.tahun}, persen terhadap bulan sebelumnya")
        s = k.cube[k.cube.year == k.tahun].groupby("m").af.sum()
        mom = s.pct_change().mul(100).dropna()
        fig = go.Figure(go.Bar(x=[BULAN[i - 1] for i in mom.index], y=mom.values,
                               marker_color=np.where(mom < 0, TURUN, NAIK),
                               hovertemplate="%{x}: %{y:+.1f}%<extra></extra>"))
        fig.update_yaxes(title="MoM (%)")
        tampil(rapi(fig, 300, legenda=False), "t_mom")

    judul("Komposisi bulanan", "Seluruh tahun yang tersedia, mengikuti filter dimensi.")
    c1, c2 = st.columns([3, 1])
    dim = c1.radio("Menurut", ["channel", "vehicle", "apptype", "program", "area"], horizontal=True,
                   format_func=DIMENSI.get, key="t_dim")
    basis = c2.radio("Basis", ["af", "uf"], horizontal=True, format_func=str.upper, key="t_basis")
    tampil(rapi(grafik_komposisi(k.cube, dim, basis), 430), "t_komposisi")

    judul("Tabel bulanan")
    g = agregat(k.cube, ["year", "m"])
    out = pd.DataFrame({"AF": g.af, "UF": g.uf, "Per kontrak (jt)": g.avg / 1e6, "Rate %": g.rate, "Tenor": g.tenor})
    r = rasio_ltv(k.sebaran, ["year", "m"]).reindex(g.index)
    out["LTV Final %"], out["PH/harga %"] = r["LTV Final %"].to_numpy(), r["PH/harga %"].to_numpy()
    out.index = [f"{y} {BULAN[m - 1]}" for y, m in out.index]
    tabel(out, "tren_bulanan", 360)
    st.caption("LTV Final = (total PH − angsuran) ÷ harga unit; kosong bila kolomnya tidak ada pada tahun itu. "
               "PH/harga = hutang pokok ÷ harga unit.")


# =============================================================================
# 12. HALAMAN: PERTUMBUHAN
# =============================================================================
def halaman_pertumbuhan(k: Konteks):
    kepala(k, "Sumber Pertumbuhan & Penurunan")
    if not k.banding_tahun:
        catatan("Pilih tahun yang memiliki pembanding.", "warn")
        return

    judul("Volume, bauran, atau nilai per kontrak?",
          "Ketiga efek berjumlah persis sama dengan selisih AF.")
    dasar = st.radio("Bauran dihitung atas", ["vehicle", "channel", "program"], horizontal=True,
                     format_func=DIMENSI.get, key="p_dasar")
    efek = volume_mix_ticket(k.prv, k.cur, dasar)
    if efek:
        kiri, kanan = st.columns([1.7, 1])
        rt, info = rincian_vmt(k.prv, k.cur, dasar)
        n0, n1, rata0 = info["n0"], info["n1"], info["rata0"]
        af0, af1 = k.prv.af.sum(), k.cur.af.sum()
        hover = [
            f"<b>AF {k.label_prv}</b><br>{angka(n0)} kontrak × {rupiah(rata0, 2)}<br>= {rupiah(af0)}",
            f"<b>Volume kontrak</b><br>({angka(n1)} − {angka(n0)}) × {rupiah(rata0, 2)}<br>= {rupiah(efek['Volume kontrak'])}",
            f"<b>Bauran</b><br>Pergeseran porsi {DIMENSI[dasar].lower()}<br>dihitung pada ticket lama<br>= {rupiah(efek['Bauran'])}",
            f"<b>Nilai per kontrak</b><br>Σ kontrak kini × perubahan ticket<br>= {rupiah(efek['Nilai per kontrak'])}",
            f"<b>AF {k.label_cur}</b><br>{angka(n1)} kontrak × {rupiah(af1 / n1, 2)}<br>= {rupiah(af1)}",
        ]
        fig = grafik_jembatan(af0, efek, af1, str(k.banding_tahun), str(k.tahun), rinci=hover)
        tampil(rapi(fig, 390, legenda=False), "p_vmt", kiri)
        with kanan:
            st.write("")
            utama = max(efek, key=lambda n: abs(efek[n]))
            for nama, v in efek.items():
                catatan(f"<b>{nama}</b>: {rupiah(v)}", "good" if v > 0 else "bad")
            catatan(f"Faktor paling berpengaruh: <b>{utama.lower()}</b>.")

        with st.expander("🔍 Lihat selengkapnya: cara menghitung"):
            st.caption("Angka ini adalah perubahan nilai pembiayaan (AF), bukan laba.")
            t1, t2, t3 = st.tabs(["Volume kontrak", "Bauran", "Nilai per kontrak"])
            with t1:
                rumus("Efek volume = (UF kini − UF lalu) × ticket rata-rata lalu",
                      f"= ({angka(n1)} − {angka(n0)}) × {rupiah(rata0, 3)}",
                      f"= {angka(n1 - n0)} × {rupiah(rata0, 3)}",
                      f"= <b>{rupiah(efek['Volume kontrak'])}</b>")
                st.write(f"Artinya: seandainya ticket dan bauran sama seperti {k.label_prv}, selisih "
                         f"{angka(n1 - n0)} kontrak saja sudah mengubah AF sebesar {rupiah(efek['Volume kontrak'])}.")
                tabel_rinci(rt[["UF lalu", "UF", "Volume (Rp M)"]])
            with t2:
                rumus("Efek bauran = Σ UF kini total × (porsi kini − porsi lalu) × (ticket lalu kategori − ticket rata-rata lalu)",
                      f"UF kini total = {angka(n1)} · ticket rata-rata lalu = {rupiah(rata0, 3)}",
                      f"Jumlah semua kategori = <b>{rupiah(efek['Bauran'])}</b>")
                st.write("Negatif berarti porsi kontrak bergeser ke kategori bertiket di bawah rata-rata.")
                tabel_rinci(rt[["Porsi lalu %", "Porsi kini %", "Ticket lalu (jt)", "Bauran (Rp M)"]])
            with t3:
                rumus("Efek nilai = Σ UF kini kategori × (ticket kini − ticket lalu)",
                      f"Jumlah semua kategori = <b>{rupiah(efek['Nilai per kontrak'])}</b>")
                tabel_rinci(rt[["UF", "Ticket lalu (jt)", "Ticket (jt)", "Nilai (Rp M)"]])
            rumus(f"Cek: {rupiah(af0)} + ({rupiah(efek['Volume kontrak'])}) + ({rupiah(efek['Bauran'])}) + "
                  f"({rupiah(efek['Nilai per kontrak'])}) = <b>{rupiah(af0 + sum(efek.values()))}</b>")

    judul("Penyumbang selisih terbesar")
    dim = st.selectbox("Dimensi", list(DIMENSI), format_func=DIMENSI.get, key="p_dim")
    t = banding(k.cur, k.prv, dim)
    kiri, kanan = st.columns(2)
    tampil(rapi(grafik_batang_selisih(t), 470, f"Selisih AF menurut {DIMENSI[dim].lower()}", False), "p_selisih", kiri)
    tampil(rapi(grafik_kuadran(t, DIMENSI[dim]), 470, "Porsi vs pertumbuhan", False), "p_kuadran", kanan)
    tabel(t, f"pertumbuhan_{dim}", 420)

    judul("Matriks dua dimensi", "Selisih AF dalam Rp miliar")
    c1, c2 = st.columns(2)
    baris = c1.selectbox("Baris", list(DIMENSI), index=0, format_func=DIMENSI.get, key="p_baris")
    lajur = c2.selectbox("Kolom", list(DIMENSI), index=2, format_func=DIMENSI.get, key="p_lajur")
    if baris == lajur:
        catatan("Pilih dua dimensi yang berbeda.", "warn")
        return
    m1 = k.cur.pivot_table(index=baris, columns=lajur, values="af", aggfunc="sum", fill_value=0)
    m0 = k.prv.pivot_table(index=baris, columns=lajur, values="af", aggfunc="sum", fill_value=0)
    m1, m0 = m1.align(m0, fill_value=0)
    beda = (m1 - m0) / 1e9
    if len(beda) > 30:
        beda = beda.loc[beda.sum(axis=1).abs().sort_values(ascending=False).head(30).index]
        st.caption("Ditampilkan 30 baris dengan perubahan terbesar.")
    tampil(rapi(grafik_heatmap(beda, beda=True, label="Rp M"), max(340, 30 * len(beda) + 120), legenda=False), "p_matriks")


# =============================================================================
# 13. HALAMAN: CHANNEL & SUMBER ORDER
# =============================================================================
def kartu_channel(k: Konteks) -> pd.DataFrame:
    t = banding(k.cur, k.prv, "channel")
    baris = []
    for c in t.index:
        s1 = statistik_sumber(per_sumber(k.scur[k.scur.channel == c]))
        s0 = statistik_sumber(per_sumber(k.sprv[k.sprv.channel == c]))
        d = k.cur[k.cur.channel == c]
        u = ukur(d)
        baris.append({"channel": c, "Sumber aktif": s1["aktif"] or np.nan, "Sumber lalu": s0["aktif"] or np.nan,
                      "Kontrak/sumber": s1["uf_per"], "Porsi 10% teratas": s1["top10pct"],
                      "Sekali order %": s1["sekali"], "Porsi NEW %": u["new"], "TAC/AF %": u["tac"]})
    tambah = pd.DataFrame(baris).set_index("channel")
    kolom = ["AF", "Porsi AF %", "YoY AF %", "UF", "YoY UF %", "Per kontrak (jt)", "Rate %", "Tenor"]
    return tambah_ltv(t[kolom].join(tambah), sebaran_periode(k), "channel")


def halaman_channel(k: Konteks):
    kepala(k, "Channel & Sumber Order")
    catatan("Statistik sumber order hanya tersedia untuk channel yang punya identitas sumber "
            "(AXI, AXI Binaan, Partnership). Channel lain tampil tanpa angka sumber.")
    judul("Scorecard channel", k.label_cur)
    tabel(kartu_channel(k), "scorecard_channel")

    kiri, kanan = st.columns(2)
    with kiri:
        judul("AF per channel per tahun", f"{k.periode}, Rp miliar")
        d = k.jendela(k.cube).groupby(["channel", "year"], as_index=False).af.sum()
        d["AF"] = d.af / 1e9
        d["year"] = d.year.astype(str)
        tahun = [str(y) for y in k.tahun_tersedia]
        fig = px.bar(d, y="channel", x="AF", color="year", barmode="group", orientation="h",
                     category_orders={"year": tahun}, color_discrete_sequence=RAMP_TAHUN[-len(tahun):],
                     labels={"channel": "", "AF": "Rp miliar"})
        fig.update_yaxes(categoryorder="total ascending")
        tampil(rapi(fig, 430), "c_tahun", kiri)
    with kanan:
        judul("Sumber aktif per bulan", str(k.tahun))
        d = k.src[k.src.year == k.tahun]
        g = d.groupby(["m", "channel", "sumber"], as_index=False).uf.sum()
        g = g[g.uf > 0].groupby(["m", "channel"], as_index=False).size()
        if len(g):
            g["Bulan"] = g.m.map(lambda i: BULAN[i - 1])
            fig = px.line(g, x="Bulan", y="size", color="channel", markers=True,
                          color_discrete_map=peta_warna("channel", g.channel.unique()),
                          labels={"size": "Sumber aktif", "channel": ""})
            fig.update_xaxes(categoryorder="array", categoryarray=BULAN)
            tampil(rapi(fig, 430), "c_aktif", kanan)
        else:
            st.info("Tidak ada data sumber pada filter ini.")

    s = per_sumber(k.scur)
    if s.empty:
        return
    judul("Konsentrasi & produktivitas", k.label_cur)
    st_ = statistik_sumber(s)
    kiri, kanan = st.columns(2)
    tampil(rapi(grafik_pareto(s), 370, "Kurva konsentrasi"), "c_pareto", kiri)
    kelompok = pd.cut(s.uf, BATAS_SUMBER, labels=KELOMPOK_SUMBER)
    p = s.groupby(kelompok, observed=False).agg(Sumber=("uf", "size"), AF=("af", "sum"))
    p = p / p.sum() * 100
    fig = go.Figure()
    fig.add_bar(x=KELOMPOK_SUMBER, y=p.Sumber, name="% sumber", marker_color=ABU)
    fig.add_bar(x=KELOMPOK_SUMBER, y=p.AF, name="% AF", marker_color=NAIK)
    fig.update_xaxes(title="Kontrak per sumber dalam periode")
    fig.update_yaxes(title="%")
    tampil(rapi(fig, 370, "Produktivitas sumber"), "c_produktif", kanan)
    catatan(f"<b>{persen(st_['sekali'])}</b> sumber hanya mengirim 1 kontrak. 10% sumber teratas menghasilkan "
            f"<b>{persen(st_['top10pct'])}</b> AF sumber; 10 sumber terbesar {persen(st_['top10'])}.", "warn")


# =============================================================================
# 14. HALAMAN: AXI
# =============================================================================
ARTI_MUTASI = {
    "Baru": "Aktif sekarang, tidak aktif pada pembanding",
    "Naik": "Aktif di dua periode dan AF-nya naik",
    "Turun/tetap": "Aktif di dua periode dan AF-nya turun atau sama",
    "Tidak aktif": "Aktif pada pembanding, tidak aktif sekarang",
}


def mutasi_sumber(lama: pd.DataFrame, baru: pd.DataFrame) -> pd.DataFrame:
    """Klasifikasi sumber: baru, tidak aktif, naik, turun/tetap."""
    idx = lama.index.union(baru.index)
    a = lama.af.reindex(idx)
    b = baru.af.reindex(idx)
    status = np.select([a.isna(), b.isna(), b > a], ["Baru", "Tidak aktif", "Naik"], "Turun/tetap")
    d = pd.DataFrame({"status": status, "lama": a.fillna(0), "baru": b.fillna(0),
                      "selisih": b.fillna(0) - a.fillna(0)}, index=idx)
    g = d.groupby("status").agg(size=("selisih", "size"), sum=("selisih", "sum"),
                                lama=("lama", "sum"), baru=("baru", "sum"))
    return g.reindex(list(ARTI_MUTASI)).fillna(0)


def bagian_mutasi(k: Konteks, s0: pd.DataFrame, s1: pd.DataFrame):
    """Kartu, waterfall, dan cara menghitung mutasi sumber."""
    mut = mutasi_sumber(s0, s1)
    v0, v1 = s0.af.sum(), s1.af.sum()
    hover = [f"<b>AF {k.label_prv}</b><br>{penuh(v0)}"]
    c = st.columns(4)
    for kol, (nama, r) in zip(c, mut.iterrows()):
        hitung = f"{penuh(r['baru'])} − {penuh(r['lama'])}"
        kartu(kol, nama, angka(r["size"]), pembanding=False, rinci=[
            f"<i>{ARTI_MUTASI[nama]}</i>",
            f"Jumlah AXI: <b>{angka(r['size'])}</b>",
            f"AF {k.label_cur} mereka: {penuh(r['baru'])}",
            f"AF {k.label_prv} mereka: {penuh(r['lama'])}",
            f"Selisih AF: {hitung} = <b>{penuh(r['sum'])}</b>"])
        kol.caption(f"Selisih AF: {rupiah(r['sum'])}")
        hover.append(f"<b>{nama}</b> ({angka(r['size'])} AXI)<br>AF kini − AF lalu<br>{hitung}<br>= {penuh(r['sum'])}")
    hover.append(f"<b>AF {k.label_cur}</b><br>{penuh(v1)}")
    fig = grafik_jembatan(v0, dict(zip(mut.index, mut["sum"])), v1, str(k.banding_tahun), str(k.tahun), rinci=hover)
    tampil(rapi(fig, 370, legenda=False), "x_mutasi")

    with st.expander("🔍 Lihat selengkapnya: cara menghitung mutasi"):
        st.caption("Tiap AXI_CODE dibandingkan AF-nya di dua periode, lalu dimasukkan ke tepat satu kelompok.")
        tab = st.tabs(list(ARTI_MUTASI))
        for t, (nama, r) in zip(tab, mut.iterrows()):
            with t:
                rumus(f"Selisih AF {nama} = Σ AF {k.label_cur} − Σ AF {k.label_prv} (AXI kelompok ini)",
                      f"= {penuh(r['baru'])} − {penuh(r['lama'])}",
                      f"= <b>{penuh(r['sum'])}</b>")
                rata = r["sum"] / r["size"] if r["size"] else np.nan
                st.write(f"{ARTI_MUTASI[nama]}. Ada {angka(r['size'])} AXI, rata-rata selisih {penuh(rata)} per AXI.")
        t = pd.DataFrame({"Jumlah AXI": mut["size"], f"AF {k.banding_tahun}": mut["lama"],
                          f"AF {k.tahun}": mut["baru"], "Selisih AF": mut["sum"]})
        t.loc["TOTAL"] = t.sum()
        st.dataframe(t.style.format("{:,.0f}"), width="stretch")
        rumus(f"Cek: AF {k.banding_tahun} + Baru + Naik + Turun/tetap + Tidak aktif = AF {k.tahun}",
              f"{penuh(v0)} " + " ".join(f"+ ({penuh(x)})" for x in mut['sum']),
              f"= <b>{penuh(v0 + mut['sum'].sum())}</b>")
        n = mut["size"]
        rumus(f"AXI aktif {k.banding_tahun} = Naik + Turun/tetap + Tidak aktif = "
              f"{angka(n['Naik'])} + {angka(n['Turun/tetap'])} + {angka(n['Tidak aktif'])} = <b>{angka(len(s0))}</b>",
              f"AXI aktif {k.tahun} = Baru + Naik + Turun/tetap = "
              f"{angka(n['Baru'])} + {angka(n['Naik'])} + {angka(n['Turun/tetap'])} = <b>{angka(len(s1))}</b>")


def rincian_dekomposisi(k: Konteks, a: dict, b: dict, scur: pd.DataFrame, sprv: pd.DataFrame,
                        s1: pd.DataFrame, s0: pd.DataFrame, dek: pd.DataFrame):
    """Cara menghitung dekomposisi AXI, satu tab per faktor."""
    v0, v1 = s0.af.sum(), s1.af.sum()
    n0, n1, u0, u1 = len(s0), len(s1), s0.uf.sum(), s1.uf.sum()
    d, lt = v1 - v0, np.log(v1 / v0)
    th0, th1 = k.banding_tahun, k.tahun
    st.caption("Angka ini adalah perubahan nilai pembiayaan (AF) dari kontrak yang punya AXI_CODE, bukan laba.")
    rumus("AF = jumlah AXI aktif × kontrak per AXI × nilai per kontrak",
          f"{th0}: {angka(n0)} × {angka(u0 / n0, 4)} × {penuh(v0 / u0)} ≈ {penuh(v0)}",
          f"{th1}: {angka(n1)} × {angka(u1 / n1, 4)} × {penuh(v1 / u1)} ≈ {penuh(v1)}",
          f"Selisih AF = {penuh(v1)} − {penuh(v0)} = <b>{penuh(d)}</b>")
    for th, v, semua in [(th0, v0, b["af"]), (th1, v1, a["af"])]:
        if round(semua - v):
            st.caption(f"AF {th} di sini {penuh(v)}, sedangkan kartu AF di atas {penuh(semua)}. Selisih "
                       f"{penuh(semua - v)} adalah kontrak tanpa AXI_CODE atau AXI dengan kontrak neto ≤ 0.")
    if not lt:
        st.write("AF kedua periode sama, sehingga bobot tidak dapat dihitung.")
        return

    def sumbangan(i, x0, x1):
        r = np.log(x1 / x0)
        rumus(f"Sumbangan = selisih AF × ln(faktor {th1} ÷ faktor {th0}) ÷ ln(AF {th1} ÷ AF {th0})",
              f"= {penuh(d)} × ln({x1:,.4f} ÷ {x0:,.4f}) ÷ ln({angka(v1)} ÷ {angka(v0)})",
              f"= {penuh(d)} × {r:+.6f} ÷ {lt:+.6f}",
              f"= {penuh(d)} × {r / lt:+.6f}",
              f"= <b>{penuh(dek['Sumbangan AF'].iloc[i])}</b>")

    def tabel_dua(t):
        st.dataframe(t.style.format({c: "{:,.2f}" if "(jt)" in c or "per AXI" in c else "{:,.0f}" for c in t.columns},
                                    na_rep="–"), width="stretch")

    t1, t2, t3 = st.tabs(["Jumlah AXI aktif", "Kontrak per AXI", "Nilai per kontrak"])
    with t1:
        keluar, masuk = len(s0.index.difference(s1.index)), len(s1.index.difference(s0.index))
        rumus(f"AXI aktif {th0} = {angka(n0)}",
              f"AXI aktif {th1} = {angka(n0)} − {angka(keluar)} tidak aktif + {angka(masuk)} baru = <b>{angka(n1)}</b>",
              f"Perubahan = {angka(n1)} ÷ {angka(n0)} − 1 = <b>{tumbuh(n1, n0):+.2f}%</b>")
        sumbangan(0, n0, n1)
        st.write(f"Artinya: perubahan jumlah AXI aktif menyumbang {rupiah(dek['Sumbangan AF'].iloc[0])} "
                 f"dari selisih AF {rupiah(d)}.")
        tabel_dua(pd.DataFrame({"Jumlah AXI": [n0, -keluar, masuk, n1]},
                               index=[f"Aktif {th0}", "Dikurangi: tidak aktif", "Ditambah: baru", f"Aktif {th1}"]))
    with t2:
        rumus("Kontrak per AXI = UF AXI aktif ÷ jumlah AXI aktif",
              f"{th0}: {angka(u0)} ÷ {angka(n0)} = <b>{angka(u0 / n0, 4)}</b>",
              f"{th1}: {angka(u1)} ÷ {angka(n1)} = <b>{angka(u1 / n1, 4)}</b>",
              f"Perubahan = {angka(u1 / n1, 4)} ÷ {angka(u0 / n0, 4)} − 1 = <b>{tumbuh(u1 / n1, u0 / n0):+.2f}%</b>")
        sumbangan(1, u0 / n0, u1 / n1)
        kel = {}
        for th, x in [(th0, s0), (th1, s1)]:
            g = x.groupby(pd.cut(x.uf, BATAS_SUMBER, labels=KELOMPOK_SUMBER), observed=False).uf.agg(["size", "sum"])
            kel[f"AXI {th}"], kel[f"UF {th}"] = g["size"], g["sum"]
        t = pd.DataFrame(kel)
        t.index = t.index.astype(str)
        t.loc["TOTAL"] = t.sum()
        for th in (th0, th1):
            t[f"Kontrak per AXI {th}"] = t[f"UF {th}"] / t[f"AXI {th}"].replace(0, np.nan)
        t.index.name = "Kontrak per AXI dalam periode"
        tabel_dua(t)
    with t3:
        rumus("Nilai per kontrak = AF AXI aktif ÷ UF AXI aktif",
              f"{th0}: {penuh(v0)} ÷ {angka(u0)} = <b>{penuh(v0 / u0)}</b>",
              f"{th1}: {penuh(v1)} ÷ {angka(u1)} = <b>{penuh(v1 / u1)}</b>",
              f"Perubahan = {penuh(v1 / u1)} ÷ {penuh(v0 / u0)} − 1 = <b>{tumbuh(v1 / u1, v0 / u0):+.2f}%</b>")
        sumbangan(2, v0 / u0, v1 / u1)
        x0 = sprv[sprv.sumber.isin(s0.index)].groupby("program")[["uf", "af"]].sum()
        x1 = scur[scur.sumber.isin(s1.index)].groupby("program")[["uf", "af"]].sum()
        idx = x0.index.union(x1.index)
        x0, x1 = x0.reindex(idx, fill_value=0), x1.reindex(idx, fill_value=0)
        t = pd.DataFrame({f"UF {th0}": x0.uf, f"UF {th1}": x1.uf, f"AF {th0}": x0.af, f"AF {th1}": x1.af})
        t.loc["TOTAL"] = t.sum()
        for th in (th0, th1):
            t[f"Ticket {th} (jt)"] = t[f"AF {th}"] / t[f"UF {th}"].replace(0, np.nan) / 1e6
        t.index.name = "Program produk"
        tabel_dua(t)
    rumus(f"Cek: {penuh(v0)} " + " ".join(f"+ ({penuh(x)})" for x in dek["Sumbangan AF"]),
          f"= <b>{penuh(v0 + dek['Sumbangan AF'].sum())}</b> (AF {k.label_cur})")
    st.caption("Metode LMDI: ketiga sumbangan berjumlah persis sama dengan selisih AF, tanpa sisa.")


def halaman_axi(k: Konteks):
    kepala(k, "AXI Deep Dive")
    pilihan = st.segmented_control("Cakupan AXI", ["Semua AXI", "AXI", "AXI Binaan CBD"],
                                   default="Semua AXI", key="x_cakupan",
                                   help="Semua AXI = setiap channel yang memuat kata AXI (AXI, AXI Binaan CBD, "
                                        "AXI Dealer), sama dengan notebook.") or "Semua AXI"
    semua_axi = sorted(c for c in k.cube.channel.unique() if "AXI" in c)
    pola = {"Semua AXI": semua_axi, "AXI": ["02. AXI"], "AXI Binaan CBD": ["03. AXI BINAAN CBD"]}[pilihan]
    cur, prv = k.cur[k.cur.channel.isin(pola)], k.prv[k.prv.channel.isin(pola)]
    scur, sprv = k.scur[k.scur.channel.isin(pola)], k.sprv[k.sprv.channel.isin(pola)]
    if cur.empty:
        catatan("Tidak ada data AXI pada filter ini.", "warn")
        return

    a, b = ukur(cur), ukur(prv)
    s1, s0 = per_sumber(scur), per_sumber(sprv)
    t1, t0 = statistik_sumber(s1), statistik_sumber(s0)
    ada = bool(k.banding_tahun) and b["uf"] != 0
    l1, l0 = k.label_cur, (k.label_prv if ada else None)
    c = st.columns(5)
    kartu(c[0], "AF", rupiah(a["af"]), tumbuh(a["af"], b["af"]) if ada else None,
          rinci=rinci_kpi("Σ HUTANG_POKOK channel AXI terpilih", l1, a["af"], penuh, "", l0, b["af"]))
    kartu(c[1], "Kontrak", angka(a["uf"]), tumbuh(a["uf"], b["uf"]) if ada else None,
          rinci=rinci_kpi("Σ UNIT channel AXI terpilih", l1, a["uf"], angka, "", l0, b["uf"]))
    kartu(c[2], "AXI aktif", angka(t1["aktif"]), tumbuh(t1["aktif"], t0["aktif"]) if ada else None,
          rinci=rinci_kpi("Jumlah AXI_CODE unik dengan kontrak neto > 0", l1, t1["aktif"], angka, "", l0, t0["aktif"]))
    kartu(c[3], "Kontrak per AXI", angka(t1["uf_per"], 2), tumbuh(t1["uf_per"], t0["uf_per"]) if ada else None,
          rinci=rinci_kpi("UF AXI aktif ÷ jumlah AXI aktif", l1, t1["uf_per"], lambda x: angka(x, 2),
                          f"{angka(t1['uf_total'])} ÷ {angka(t1['aktif'])}",
                          l0, t0["uf_per"], f"{angka(t0['uf_total'])} ÷ {angka(t0['aktif'])}"))
    kartu(c[4], "Per kontrak", rupiah(a["avg"]), tumbuh(a["avg"], b["avg"]) if ada else None,
          rinci=rinci_kpi("AF ÷ UF", l1, a["avg"], penuh, f"{penuh(a['af'])} ÷ {angka(a['uf'])}",
                          l0, b["avg"], f"{penuh(b['af'])} ÷ {angka(b['uf'])}"))

    judul("AXI dan AXI Binaan sepanjang waktu", "AF bulanan, Rp miliar. Perhatikan arah keduanya secara terpisah.")
    g = k.cube[k.cube.channel.isin(semua_axi)].groupby(["year", "m", "channel"], as_index=False).af.sum()
    g["tanggal"] = pd.to_datetime(dict(year=g.year, month=g.m, day=1))
    g["AF"] = g.af / 1e9
    fig = px.line(g, x="tanggal", y="AF", color="channel", markers=True, color_discrete_map=WARNA_CHANNEL,
                  labels={"tanggal": "", "AF": "Rp miliar", "channel": ""})
    fig.update_layout(hovermode="x unified")
    tampil(rapi(fig, 350), "x_waktu")

    if not ada:
        return

    judul("Mengapa berubah?", "AF = AXI aktif × kontrak per AXI × nilai per kontrak. Arahkan kursor ke batang untuk hitungannya.")
    dek = lmdi_sumber(s0, s1)
    kiri, kanan = st.columns([1.5, 1])
    if dek is not None:
        langkah = dict(zip(dek.Faktor, dek["Sumbangan AF"]))
        v0, v1 = s0.af.sum(), s1.af.sum()
        lt = np.log(v1 / v0)
        satuan = [lambda x: angka(x), lambda x: angka(x, 2), lambda x: rupiah(x, 2)]
        hover = [f"<b>AF {k.label_prv}</b><br>{rupiah(v0)}"]
        hitung = []
        for f, (_, r) in zip(satuan, dek.iterrows()):
            bobot = np.log(r.Sekarang / r.Pembanding) / lt * 100 if lt else 0.0
            hover.append(f"<b>{r.Faktor}</b><br>{f(r.Pembanding)} → {f(r.Sekarang)} ({teks_tumbuh(r['Perubahan %'])})<br>"
                         f"Bobot {bobot:+.1f}% × selisih {rupiah(v1 - v0)}<br>= {rupiah(r['Sumbangan AF'])}")
            hitung.append((r.Faktor, f(r.Pembanding), f(r.Sekarang), r.Pembanding, r.Sekarang, bobot, r["Sumbangan AF"]))
        hover.append(f"<b>AF {k.label_cur}</b><br>{rupiah(v1)}")
        fig = grafik_jembatan(v0, langkah, v1, str(k.banding_tahun), str(k.tahun), rinci=hover)
        tampil(rapi(fig, 390, "Dekomposisi (kontrak dengan kode AXI)", False), "x_dek", kiri)
        with kanan:
            st.write("")
            for _, r in dek.iterrows():
                catatan(f"<b>{r.Faktor}</b> {teks_tumbuh(r['Perubahan %'])} → {rupiah(r['Sumbangan AF'])}",
                        "good" if r["Sumbangan AF"] >= 0 else "bad")
        with st.expander("🔍 Lihat selengkapnya: cara menghitung dekomposisi"):
            rincian_dekomposisi(k, a, b, scur, sprv, s1, s0, dek)

    judul("Mutasi AXI", f"AXI {k.banding_tahun} dibandingkan {k.tahun}")
    bagian_mutasi(k, s0, s1)

    judul("Di mana perubahannya?")
    dim = st.radio("Menurut", ["area", "branch", "vehicle", "program", "apptype"], horizontal=True,
                   format_func=DIMENSI.get, key="x_dim")
    t = banding(cur, prv, dim)
    kiri, kanan = st.columns(2)
    tampil(rapi(grafik_batang_selisih(t), 450, "Selisih AF AXI", False), "x_selisih", kiri)
    tampil(rapi(grafik_kuadran(t, DIMENSI[dim]), 450, "Porsi vs pertumbuhan", False), "x_kuadran", kanan)
    tabel(t, f"axi_{dim}", 380)

    catatan("<b>Fakta vs hipotesis.</b> Halaman ini menunjukkan komponen dan lokasi perubahan. Penyebabnya "
            "(insentif, harga, SLA, kebijakan kredit, perpindahan ke pesaing) perlu diuji lewat data penolakan "
            "dan wawancara cabang/AXI pada segmen dengan penurunan terbesar.", "warn")


# =============================================================================
# 15. HALAMAN: AREA & CABANG
# =============================================================================
def scorecard_wilayah(k: Konteks, dim: str) -> pd.DataFrame:
    t = banding(k.cur, k.prv, dim)

    def aktif(src):
        g = src.groupby([dim, "sumber"]).uf.sum()
        return g[g > 0].groupby(level=0).size()

    new = k.cur[k.cur.apptype == "NEW"].groupby(dim).uf.sum()
    new0 = k.prv[k.prv.apptype == "NEW"].groupby(dim).uf.sum()
    t["Sumber aktif"] = aktif(k.scur).reindex(t.index)
    t["Sumber lalu"] = aktif(k.sprv).reindex(t.index)
    porsi = new.reindex(t.index).fillna(0) / t.UF.replace(0, np.nan) * 100
    porsi0 = new0.reindex(t.index).fillna(0) / t["UF lalu"].replace(0, np.nan) * 100
    t["Porsi NEW %"] = porsi
    t["Ubah NEW (poin)"] = porsi - porsi0
    return t


def halaman_wilayah(k: Konteks):
    kepala(k, "Area & Cabang")
    if k.area_disatukan:
        catatan("Struktur area terbaru dipakai untuk semua tahun. Angka per area dapat berbeda dari notebook, "
                "yang memakai area sesuai tahun booking. Total tetap sama.")
    elif area_baru(k.cube):
        catatan("Ada area baru pada tahun terakhir; pertumbuhan per area tidak sepenuhnya setara.", "warn")

    judul("Scorecard area", k.label_cur)
    a = scorecard_wilayah(k, "area")
    tabel(tambah_ltv(a, sebaran_periode(k), "area"), "scorecard_area")

    kiri, kanan = st.columns(2)
    tampil(rapi(grafik_kuadran(a, "Area"), 440, "Porsi vs pertumbuhan area", False), "w_kuadran", kiri)
    m = k.cur.pivot_table(index="area", columns="channel", values="af", aggfunc="sum", fill_value=0)
    porsi = m.div(m.sum(axis=1).replace(0, np.nan), axis=0) * 100
    porsi.columns = [str(c).split(". ", 1)[-1] for c in porsi.columns]
    tampil(rapi(grafik_heatmap(porsi, label="% AF"), 440, "Porsi channel di tiap area (%)", False), "w_heat", kanan)

    judul("Peringkat cabang")
    cb = tambah_ltv(scorecard_wilayah(k, "branch"), sebaran_periode(k), "branch")
    c1, c2, c3 = st.columns([2, 1, 1])
    urut = c1.selectbox("Urutkan menurut", ["AF", "Selisih AF", "YoY AF %", "UF", "Porsi NEW %", "Sumber aktif"], key="w_urut")
    n = c2.slider("Jumlah cabang", 5, 30, 12, key="w_n")
    minimum = c3.number_input("Minimum UF", 0, 10000, 50, 10, key="w_min",
                              help="Menghindari pertumbuhan ekstrem dari basis kecil.")
    layak = cb[(cb.UF + cb["UF lalu"]) >= minimum]

    kiri, kanan = st.columns(2)
    for wadah, naik, nama in [(kiri, False, "Tertinggi"), (kanan, True, "Terendah")]:
        d = layak.dropna(subset=[urut]).sort_values(urut, ascending=naik).head(n).iloc[::-1]
        skala = 1e9 if urut in ("AF", "Selisih AF") else 1
        fig = go.Figure(go.Bar(x=d[urut] / skala, y=d.index, orientation="h",
                               marker_color=NAIK if not naik else TURUN,
                               hovertemplate="%{y}: %{x:,.1f}<extra></extra>"))
        fig.update_xaxes(title=urut + (" (Rp miliar)" if skala > 1 else ""))
        tampil(rapi(fig, max(330, 25 * len(d) + 110), f"{n} {nama.lower()}", False), f"w_{nama}", wadah)

    konsentrasi = cb.AF.sort_values(ascending=False)
    if konsentrasi.sum() > 0:
        lima = max(1, len(konsentrasi) // 5)
        catatan(f"20% cabang teratas ({lima} cabang) menghasilkan "
                f"<b>{konsentrasi.head(lima).sum() / konsentrasi.sum() * 100:.1f}%</b> AF.")
    with st.expander("Tabel seluruh cabang"):
        tabel(cb, "scorecard_cabang", 460)

    judul("Profil satu cabang")
    nama = st.selectbox("Cabang", list(cb.index), key="w_cabang")
    if not nama:
        return
    d = k.cube[k.cube.branch == nama]
    r = cb.loc[nama]
    u1, u0 = ukur(k.cur[k.cur.branch == nama]), ukur(k.prv[k.prv.branch == nama])
    ada = bool(k.banding_tahun) and u0["uf"] != 0
    lb1, lb0 = k.label_cur, (k.label_prv if ada else None)
    c = st.columns(4)
    kartu(c[0], "AF", rupiah(r.AF), r["YoY AF %"],
          rinci=rinci_kpi(f"Σ HUTANG_POKOK cabang {nama}", lb1, u1["af"], penuh, "", lb0, u0["af"]))
    kartu(c[1], "Kontrak", angka(r.UF), r["YoY UF %"],
          rinci=rinci_kpi("Σ UNIT cabang ini", lb1, u1["uf"], angka, "", lb0, u0["uf"]))
    kartu(c[2], "Sumber aktif", angka(r["Sumber aktif"]), tumbuh(r["Sumber aktif"], r["Sumber lalu"]),
          rinci=rinci_kpi("AXI_CODE unik dengan kontrak neto > 0", lb1, r["Sumber aktif"], angka, "",
                          lb0, r["Sumber lalu"]))
    kartu(c[3], "Porsi NEW", persen(r["Porsi NEW %"]), r["Ubah NEW (poin)"], "poin",
          rinci=rinci_kpi("UF NEW ÷ UF", lb1, u1["new"], lambda x: persen(x, 2),
                          f"{angka(u1['uf_new'])} ÷ {angka(u1['uf'])}",
                          lb0, u0["new"], f"{angka(u0['uf_new'])} ÷ {angka(u0['uf'])}", "poin"))

    s1, s0 = sebaran_periode(k), sebaran_periode(k, k.banding_tahun) if k.banding_tahun else None
    b1 = None if s1 is None else s1[s1.branch == nama]
    b0 = None if s0 is None else s0[s0.branch == nama]
    l1, l0 = rasio_total(b1), rasio_total(b0)
    c = st.columns(4)
    kartu(c[0], "LTV Final", persen(l1[0], 2), l1[0] - l0[0], "poin",
          rinci=rinci_ltv("LTV Final", "ltv", lb1, b1, lb0, b0))
    kartu(c[1], "PH/harga", persen(l1[1], 2), l1[1] - l0[1], "poin",
          rinci=rinci_ltv("PH/harga", "ph", lb1, b1, lb0, b0))
    kartu(c[2], "Tenor (bulan)", angka(u1["tenor"], 1), u1["tenor"] - u0["tenor"], "bulan",
          rinci=rinci_kpi("Σ (tenor × AF) ÷ Σ AF", lb1, u1["tenor"], lambda x: angka(x, 2),
                          f"{angka(u1['tn'])} ÷ {angka(u1['tw'])}",
                          lb0, u0["tenor"], f"{angka(u0['tn'])} ÷ {angka(u0['tw'])}", "bulan"))
    kartu(c[3], "Ticket size", rupiah(u1["avg"], 2), tumbuh(u1["avg"], u0["avg"]),
          rinci=rinci_kpi("AF ÷ UF", lb1, u1["avg"], penuh, f"{penuh(u1['af'])} ÷ {angka(u1['uf'])}",
                          lb0, u0["avg"], f"{penuh(u0['af'])} ÷ {angka(u0['uf'])}"))
    kiri, kanan = st.columns([1.6, 1])
    tampil(rapi(grafik_tren_tahun(d, sorted(d.year.unique()), "AF (Rp miliar)"), 340, "Tren AF"), "w_cab_tren", kiri)
    tampil(rapi(grafik_donat(k.cur[k.cur.branch == nama], "channel"), 340, "Channel"), "w_cab_donat", kanan)


# =============================================================================
# 16. HALAMAN: PRODUK & HARGA
# =============================================================================
def baca_pesaing(berkas) -> pd.DataFrame | None:
    """CSV pesaing: vehicle, competitor, rate, tenor (opsional: area)."""
    try:
        d = pd.read_csv(berkas, sep=None, engine="python")
    except (ValueError, pd.errors.ParserError) as e:
        st.error(f"File tidak dapat dibaca: {e}")
        return None
    d.columns = [c.strip().lower() for c in d.columns]
    if not {"vehicle", "competitor", "rate"} <= set(d.columns):
        st.error("Kolom wajib: vehicle, competitor, rate.")
        return None
    d["vehicle"] = d.vehicle.astype(str).str.upper().str.strip()
    d["rate"] = pd.to_numeric(d.rate, errors="coerce")
    return d.dropna(subset=["rate"])


def halaman_produk(k: Konteks):
    kepala(k, "Produk, Harga & Daya Saing")
    judul("2W vs 4W")
    g = agregat(k.jendela(k.cube), ["vehicle", "year"]).reset_index()
    g["year"] = g.year.astype(str)
    g["AF_M"] = g.af / 1e9
    g["avg_jt"] = g.avg / 1e6
    panel = [("AF_M", "AF (Rp miliar)"), ("uf", "Kontrak"), ("avg_jt", "Per kontrak (Rp juta)"),
             ("rate", "Rate (%)"), ("tenor", "Tenor (bulan)"), ("tac_pct", "TAC/AF (%)")]
    lv = rasio_ltv(None if k.sebaran is None else k.jendela(k.sebaran), ["vehicle", "year"]).reset_index()
    if len(lv):
        lv["year"] = lv.year.astype(str)
        g = g.merge(lv, on=["vehicle", "year"], how="left")
        panel += [("LTV Final %", "LTV Final (%)"), ("PH/harga %", "PH/harga (%)")]
    for i in range(0, len(panel), 3):
        for wadah, (kol, nama) in zip(st.columns(3), panel[i:i + 3]):
            fig = px.bar(g, x="year", y=kol, color="vehicle", barmode="group",
                         color_discrete_map=WARNA_KENDARAAN, labels={"year": "", kol: "", "vehicle": ""})
            fig.update_xaxes(type="category")
            tampil(rapi(fig, 280, nama), f"h_{kol}", wadah)

    judul("Program produk", k.label_cur)
    t = banding(k.cur, k.prv, "program")
    tabel(tambah_ltv(t[t.AF + t["AF lalu"] > 0], sebaran_periode(k), "program"), "program")

    judul("Harga menurut segmen", "Rate, tenor, dan nilai pencairan rata-rata")
    c1, c2 = st.columns(2)
    kendaraan = c1.radio("Kendaraan", sorted(k.cube.vehicle.unique()), horizontal=True, key="h_kend")
    dim = c2.radio("Segmen", ["area", "channel", "program"], horizontal=True, format_func=DIMENSI.get, key="h_dim")
    a = agregat(k.cur[k.cur.vehicle == kendaraan], dim)
    b = agregat(k.prv[k.prv.vehicle == kendaraan], dim)
    a = a[a.uf >= 20]
    if a.empty:
        st.info("Volume terlalu kecil untuk dibandingkan (minimum 20 kontrak).")
    else:
        h = pd.DataFrame({"rate": a.rate, "rate_lalu": b.rate.reindex(a.index), "uf": a.uf,
                          "yoy": (a.uf / b.uf.reindex(a.index) - 1) * 100, "avg": a.avg / 1e6, "tenor": a.tenor})
        kiri, kanan = st.columns(2)
        fig = go.Figure()
        fig.add_bar(y=h.index, x=h.rate_lalu, name=str(k.banding_tahun), orientation="h", marker_color=RAMP_TAHUN[0])
        fig.add_bar(y=h.index, x=h.rate, name=str(k.tahun), orientation="h", marker_color=RAMP_TAHUN[2])
        fig.update_xaxes(title="Rate tertimbang (%)")
        tampil(rapi(fig, max(360, 34 * len(h) + 100), "Rate per segmen"), "h_rate_segmen", kiri)
        z = h.dropna(subset=["rate_lalu", "yoy"])
        fig = go.Figure(go.Scatter(
            x=z.rate - z.rate_lalu, y=z.yoy, mode="markers+text", text=z.index, textposition="top center",
            textfont=dict(size=9), marker=dict(size=13, color=WARNA_KENDARAAN.get(kendaraan, NAIK)),
            hovertemplate="%{text}<br>Δrate %{x:+.2f} poin<br>ΔUF %{y:+.1f}%<extra></extra>"))
        fig.add_hline(y=0, line_color=ABU, line_width=1)
        fig.add_vline(x=0, line_color=ABU, line_width=1)
        fig.update_xaxes(title="Perubahan rate (poin)")
        fig.update_yaxes(title="Perubahan kontrak (%)")
        tampil(rapi(fig, max(360, 34 * len(h) + 100), "Rate vs volume", False), "h_elastis", kanan)
        st.caption("Hubungan rate dan volume bersifat deskriptif, bukan bukti sebab-akibat.")
        sv = sebaran_periode(k)
        rinci = pd.DataFrame({"UF": a.uf, "Rate %": a.rate, "Tenor": a.tenor, "Ticket (jt)": a.avg / 1e6})
        rinci = tambah_ltv(rinci, None if sv is None else sv[sv.vehicle == kendaraan], dim)
        tabel(rinci.sort_values("UF", ascending=False), "harga_segmen", 360)

    judul("Pembanding pesaing", "Unggah hasil survei pasar. Dashboard tidak mengisi angka pesaing sendiri.")
    contoh = "vehicle,competitor,area,rate,tenor\nMOBIL,Nama pesaing,AREA JATIM,,\nMOTOR,Nama pesaing,AREA JATIM,,\n"
    c1, c2 = st.columns([1, 3])
    c1.download_button("⬇ Template CSV", contoh, "template_pesaing.csv", key="h_template")
    berkas = c2.file_uploader("Data pesaing", type="csv", key="h_pesaing", label_visibility="collapsed")
    if berkas:
        p = baca_pesaing(berkas)
        if p is not None and len(p):
            sendiri = agregat(k.cur, "vehicle").rate
            gab = p.groupby(["vehicle", "competitor"], as_index=False).rate.mean()
            gab = pd.concat([gab, pd.DataFrame({"vehicle": sendiri.index, "competitor": "Internal", "rate": sendiri.values})])
            fig = px.bar(gab, x="competitor", y="rate", color="vehicle", barmode="group",
                         color_discrete_map=WARNA_KENDARAAN, labels={"rate": "Rate (%)", "competitor": "", "vehicle": ""})
            tampil(rapi(fig, 360), "h_banding_pesaing")
            st.caption("Pastikan jenis rate (efektif/flat), tenor, dan biaya setara sebelum menyimpulkan.")
    else:
        catatan("Untuk menilai daya saing diperlukan: (1) total biaya nasabah pesaing (rate efektif, provisi, admin, "
                "asuransi), (2) plafon/LTV dan tenor, (3) SLA dan tingkat persetujuan, (4) insentif sumber order.", "warn")


# =============================================================================
# 17. HALAMAN: NEW CUSTOMER
# =============================================================================
def halaman_new(k: Konteks):
    kepala(k, "New Customer")
    baru, lama = k.cur[k.cur.apptype == "NEW"], k.prv[k.prv.apptype == "NEW"]
    a, b = ukur(baru), ukur(baru.iloc[0:0] if lama.empty else lama)
    total, total0 = ukur(k.cur), ukur(k.prv)
    ada = bool(k.banding_tahun) and b["uf"] != 0
    lb1, lb0 = k.label_cur, (k.label_prv if ada else None)
    c = st.columns(4)
    kartu(c[0], "Kontrak NEW", angka(a["uf"]), tumbuh(a["uf"], b["uf"]) if ada else None,
          rinci=rinci_kpi("Σ UNIT jenis aplikasi NEW", lb1, a["uf"], angka, "", lb0, b["uf"]))
    kartu(c[1], "AF NEW", rupiah(a["af"]), tumbuh(a["af"], b["af"]) if ada else None,
          rinci=rinci_kpi("Σ HUTANG_POKOK jenis aplikasi NEW", lb1, a["af"], penuh, "", lb0, b["af"]))
    kartu(c[2], "Porsi NEW", persen(total["new"]), total["new"] - total0["new"] if ada else None, "poin",
          rinci=rinci_kpi("UF NEW ÷ UF total", lb1, total["new"], lambda x: persen(x, 2),
                          f"{angka(total['uf_new'])} ÷ {angka(total['uf'])}",
                          lb0, total0["new"], f"{angka(total0['uf_new'])} ÷ {angka(total0['uf'])}", "poin"))
    kartu(c[3], "Per kontrak NEW", rupiah(a["avg"]), tumbuh(a["avg"], b["avg"]) if ada else None,
          rinci=rinci_kpi("AF NEW ÷ UF NEW", lb1, a["avg"], penuh, f"{penuh(a['af'])} ÷ {angka(a['uf'])}",
                          lb0, b["avg"], f"{penuh(b['af'])} ÷ {angka(b['uf'])}"))
    sc = sebaran_periode(k)
    sp = sebaran_periode(k, k.banding_tahun) if k.banding_tahun else None
    sc_new = None if sc is None else sc[sc.apptype == "NEW"]
    l1 = rasio_total(sc_new)
    sp_new = None if sp is None else sp[sp.apptype == "NEW"]
    l0 = rasio_total(sp_new)
    c = st.columns(4)
    kartu(c[0], "LTV Final NEW", persen(l1[0], 2), l1[0] - l0[0], "poin",
          rinci=rinci_ltv("LTV Final NEW", "ltv", lb1, sc_new, lb0, sp_new))
    kartu(c[1], "PH/harga NEW", persen(l1[1], 2), l1[1] - l0[1], "poin",
          rinci=rinci_ltv("PH/harga NEW", "ph", lb1, sc_new, lb0, sp_new))
    if "apptype" in k.filter_aktif:
        catatan("Filter jenis aplikasi aktif, sehingga porsi NEW tidak bermakna.", "warn")

    kiri, kanan = st.columns([1.4, 1])
    d = k.cube[k.cube.apptype == "NEW"]
    if len(d):
        tampil(rapi(grafik_tren_tahun(d, k.tahun_tersedia, "Kontrak (UF)"), 360, "Kontrak NEW per bulan"), "n_tren", kiri)
    tampil(rapi(grafik_donat(baru, "channel"), 360, "AF NEW per channel"), "n_donat", kanan)

    judul("Dari mana New Customer datang?")
    dim = st.radio("Menurut", ["channel", "area", "branch", "vehicle", "program"], horizontal=True,
                   format_func=DIMENSI.get, key="n_dim")
    semua = k.cur.groupby(dim).uf.sum()
    semua0 = k.prv.groupby(dim).uf.sum()
    t = banding(baru, lama, dim)
    t["Porsi NEW %"] = t.UF / semua.reindex(t.index).replace(0, np.nan) * 100
    t["Ubah NEW (poin)"] = t["Porsi NEW %"] - t["UF lalu"] / semua0.reindex(t.index).replace(0, np.nan) * 100
    urut = t.sort_values("UF", ascending=False).head(15).iloc[::-1]
    kiri, kanan = st.columns(2)
    fig = go.Figure()
    if ada:
        fig.add_bar(y=urut.index, x=urut["UF lalu"], name=str(k.banding_tahun), orientation="h", marker_color=RAMP_TAHUN[0])
    fig.add_bar(y=urut.index, x=urut.UF, name=str(k.tahun), orientation="h", marker_color=RAMP_TAHUN[2])
    tampil(rapi(fig, 460, "Kontrak NEW"), "n_uf", kiri)
    fig = go.Figure(go.Bar(y=urut.index, x=urut["Porsi NEW %"], orientation="h", marker_color=WARNA_APP["NEW"]))
    if not kosong(total["new"]):
        fig.add_vline(x=total["new"], line_dash="dot", line_color=ABU, annotation_text="rata-rata")
    tampil(rapi(fig, 460, "Porsi NEW (%)", False), "n_porsi", kanan)
    tabel(tambah_ltv(t[["UF", "UF lalu", "YoY UF %", "AF", "Porsi NEW %", "Ubah NEW (poin)", "Per kontrak (jt)"]],
                     sc_new, dim), f"new_{dim}", 380)

    simulator_new(k, a, total)


def simulator_new(k: Konteks, new: dict, total: dict):
    judul("Simulator tiga aktivitas New Customer", "Skenario dengan asumsi yang bisa diubah, bukan prediksi.")
    s = per_sumber(k.scur[k.scur.channel.str.contains("AXI")])
    sekali = int((s.uf == 1).sum()) if len(s) else 0
    porsi_new = 0 if kosong(total["new"]) else total["new"] / 100
    rata_new = 0 if kosong(new["avg"]) else new["avg"]

    c = st.columns(3)
    with c[0]:
        st.markdown("**1. Naikkan produktivitas AXI**")
        st.caption(f"{angka(sekali)} AXI hanya mengirim 1 kontrak pada periode ini.")
        p1 = st.slider("AXI yang menambah 1 kontrak (%)", 0, 50, 10, key="n_s1")
        h1 = sekali * p1 / 100 * porsi_new
        st.caption("Tambahan NEW mengikuti porsi NEW saat ini.")
    with c[1]:
        st.markdown("**2. Rekrut sumber order baru**")
        n_sumber = st.number_input("Sumber baru", 0, 50000, 500, 100, key="n_s2a")
        per = st.number_input("Kontrak per sumber baru", 0.0, 50.0, 2.0, 0.5, key="n_s2b")
        porsi = st.slider("Di antaranya NEW (%)", 0, 100, int(round(porsi_new * 100)), key="n_s2c")
        h2 = n_sumber * per * porsi / 100
    with c[2]:
        st.markdown("**3. Aktivasi lokal / referral**")
        cabang = st.number_input("Cabang peserta", 0, 1000, 50, 10, key="n_s3a")
        acara = st.number_input("Lead per cabang per bulan", 0, 1000, 20, 5, key="n_s3b")
        konversi = st.slider("Konversi lead → cair (%)", 0, 60, 10, key="n_s3c")
        h3 = cabang * acara * (k.sampai - k.dari + 1) * konversi / 100

    hasil = pd.DataFrame({
        "Aktivitas": ["Produktivitas AXI", "Sumber order baru", "Aktivasi lokal/referral"],
        "Tambahan kontrak NEW": [h1, h2, h3],
        "Tambahan AF (Rp)": [h1 * rata_new, h2 * rata_new, h3 * rata_new],
        "KPI utama": ["Kontrak per AXI aktif", "Sumber baru aktif & kontrak NEW", "Lead, konversi, biaya per kontrak"],
        "Cara ukur": ["Bulanan, dibanding kelompok AXI tanpa program", "Kohort bulan rekrut, keaktifan 3 bulan",
                      "Cabang peserta vs cabang pembanding"],
    })
    st.dataframe(hasil.style.format({"Tambahan kontrak NEW": "{:,.0f}", "Tambahan AF (Rp)": "{:,.0f}"}),
                 width="stretch", hide_index=True)
    jumlah = h1 + h2 + h3
    catatan(f"Total skenario: <b>{angka(jumlah)}</b> kontrak NEW tambahan (≈ {rupiah(jumlah * rata_new)}), "
            f"{persen(jumlah / new['uf'] * 100 if new['uf'] else np.nan)} dari kontrak NEW periode ini.", "good")


# =============================================================================
# 18. HALAMAN: TARGET & A/R
# =============================================================================
def baca_target(berkas) -> pd.DataFrame | None:
    """CSV target: year, month, area, target_af."""
    try:
        d = pd.read_csv(berkas, sep=None, engine="python")
    except (ValueError, pd.errors.ParserError) as e:
        st.error(f"File tidak dapat dibaca: {e}")
        return None
    d.columns = [c.strip().lower() for c in d.columns]
    wajib = {"year", "month", "area", "target_af"}
    if not wajib <= set(d.columns):
        st.error("Kolom wajib: " + ", ".join(sorted(wajib)))
        return None
    d["area"] = d.area.astype(str).str.upper().str.strip()
    for c in ["year", "month", "target_af"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna(subset=list(wajib))


def bagian_target(k: Konteks):
    judul("Pencapaian target", "Unggah target per bulan dan area.")
    areas = sorted(k.cube.area.unique())
    contoh = pd.DataFrame([(k.tahun, m, a, "") for m in range(1, 13) for a in areas],
                          columns=["year", "month", "area", "target_af"])
    c1, c2 = st.columns([1, 3])
    c1.download_button("⬇ Template target", contoh.to_csv(index=False), "template_target.csv", key="g_template")
    berkas = c2.file_uploader("Target", type="csv", key="g_target", label_visibility="collapsed")
    if not berkas:
        return
    t = baca_target(berkas)
    if t is None:
        return
    if set(k.filter_aktif) - {"area"}:
        catatan("Target hanya tersedia per bulan dan area. Kosongkan filter selain Area.", "warn")
        return
    t = t[(t.year == k.tahun) & (t.month >= k.dari) & (t.month <= k.sampai)]
    if k.filter_aktif.get("area"):
        t = t[t.area.isin(k.filter_aktif["area"])]
    if t.target_af.sum() <= 0:
        catatan("Tidak ada target untuk periode ini.", "warn")
        return
    aktual = k.cur.groupby("area").af.sum()
    target = t.groupby("area").target_af.sum()
    d = pd.DataFrame({"Aktual": aktual, "Target": target}).fillna(0)
    d["Pencapaian %"] = d.Aktual / d.Target.replace(0, np.nan) * 100
    total = d.Aktual.sum() / d.Target.sum() * 100
    c = st.columns(3)
    kartu(c[0], "Aktual", rupiah(d.Aktual.sum()), pembanding=False,
          rinci=rinci_kpi("Σ AF aktual semua area", k.label_cur, d.Aktual.sum(), penuh))
    kartu(c[1], "Target", rupiah(d.Target.sum()), pembanding=False,
          rinci=rinci_kpi("Σ target AF area pada bulan terpilih", k.label_cur, d.Target.sum(), penuh))
    kartu(c[2], "Pencapaian", persen(total), total - 100, "poin vs 100%", rinci=[
        "<i>AF aktual ÷ target AF</i>",
        f"{penuh(d.Aktual.sum())} ÷ {penuh(d.Target.sum())} = <b>{total:.2f}%</b>",
        f"Aktual − target = <b>{penuh(d.Aktual.sum() - d.Target.sum())}</b>"])
    d = d.sort_values("Pencapaian %")
    fig = go.Figure(go.Bar(x=d["Pencapaian %"], y=d.index, orientation="h",
                           marker_color=np.where(d["Pencapaian %"] >= 100, NAIK, TURUN)))
    fig.add_vline(x=100, line_dash="dot", line_color=ABU)
    tampil(rapi(fig, max(320, 30 * len(d) + 80), "Pencapaian per area (%)", False), "g_capai")
    st.dataframe(d.style.format({"Aktual": "{:,.0f}", "Target": "{:,.0f}", "Pencapaian %": "{:.1f}"}), width="stretch")


def bagian_ar(k: Konteks):
    th = k.tahun_tersedia[-1]
    judul(f"Simulator A/R {th + 1}", "Booking yang dibutuhkan agar saldo piutang tumbuh sesuai target.")
    catatan("Saldo di bawah adalah <b>estimasi indikatif sisa pokok</b> dari jadwal anuitas rata-rata. Tidak "
            "memuat pelunasan dipercepat, tunggakan, write-off, atau kontrak sebelum data tersedia. "
            "Ganti dengan A/R resmi bila sudah ada.", "warn")
    akhir = sisa_pokok_kubus(k.cube, th, 12)
    lanjut = sisa_pokok_kubus(k.cube, th + 1, 12)
    terakhir = k.cube[(k.cube.year == th) & (k.cube.af > 0)]
    if terakhir.empty or akhir <= 0:
        st.info("Data belum cukup.")
        return

    faktor = {}
    for v, g in terakhir.groupby("vehicle"):
        rencana = pd.concat([g.assign(year=th + 1, m=b) for b in range(1, 13)])
        faktor[v] = sisa_pokok_kubus(rencana, th + 1, 12) / rencana.af.sum()
    porsi_kini = terakhir.groupby("vehicle").af.sum() / terakhir.af.sum()

    c = st.columns(4)
    ar_awal = c[0].number_input(f"A/R akhir {th} (Rp miliar)", 0.0, value=round(akhir / 1e9, 1), step=100.0, key="g_ar")
    runoff = c[1].number_input(f"Angsuran & pelunasan {th + 1} (Rp miliar)", 0.0,
                               value=round((akhir - lanjut) / 1e9, 1), step=100.0, key="g_runoff")
    target = c[2].slider("Target pertumbuhan A/R (%)", -10.0, 30.0, 10.0, 0.5, key="g_tumbuh")
    hapus = c[3].number_input("Write-off (Rp miliar)", 0.0, value=0.0, step=10.0, key="g_wo")
    mobil = st.slider("Porsi booking MOBIL (%)", 0, 100, int(round(porsi_kini.get("MOBIL", 0) * 100)), key="g_mobil",
                      help="Sisanya dianggap MOTOR.")
    f_mobil, f_motor = faktor.get("MOBIL", np.nan), faktor.get("MOTOR", np.nan)
    f = np.nansum([f_mobil * mobil / 100, f_motor * (100 - mobil) / 100])
    if f <= 0:
        st.info("Faktor sisa pokok tidak dapat dihitung pada filter ini.")
        return
    ar_target = ar_awal * (1 + target / 100)
    perlu = (ar_target - ar_awal + runoff + hapus) / f
    bulan_data = int(k.cube.loc[k.cube.year == th, "m"].max())
    setahun = terakhir.af.sum() / 1e9 / bulan_data * 12

    c = st.columns(3)
    kartu(c[0], f"A/R target akhir {th + 1}", rupiah(ar_target * 1e9), target, rinci=[
        "<i>A/R awal × (1 + target pertumbuhan)</i>",
        f"{penuh(ar_awal * 1e9)} × (1 + {target:.1f}%) = <b>{penuh(ar_target * 1e9)}</b>"])
    kartu(c[1], f"Booking dibutuhkan {th + 1}", rupiah(perlu * 1e9), tumbuh(perlu, setahun), rinci=[
        "<i>(A/R target − A/R awal + angsuran + write-off) ÷ faktor sisa pokok</i>",
        f"({penuh(ar_target * 1e9)} − {penuh(ar_awal * 1e9)} + {penuh(runoff * 1e9)} + {penuh(hapus * 1e9)}) "
        f"÷ {f:.4f} = <b>{penuh(perlu * 1e9)}</b>",
        f"Dibanding booking {th} disetahunkan {penuh(setahun * 1e9)}: <b>{tumbuh(perlu, setahun):+.2f}%</b>"])
    kartu(c[2], "Rata-rata per bulan", rupiah(perlu / 12 * 1e9), pembanding=False, rinci=[
        "<i>Booking dibutuhkan ÷ 12</i>",
        f"{penuh(perlu * 1e9)} ÷ 12 = <b>{penuh(perlu / 12 * 1e9)}</b>"])
    st.caption(f"Persentase booking dibandingkan booking {th} disetahunkan ({rupiah(setahun * 1e9)}).")

    kiri, kanan = st.columns(2)
    fig = grafik_jembatan(ar_awal * 1e9, {"Piutang baru tersisa": perlu * f * 1e9, "Angsuran/pelunasan": -runoff * 1e9,
                                          "Write-off": -hapus * 1e9}, ar_target * 1e9, f"A/R {th}", f"A/R {th + 1}")
    tampil(rapi(fig, 390, "Roll-forward", False), "g_roll", kiri)
    tumbuh_list = [0, 5, 10, 15, 20]
    bauran = [30, 40, 50, 60, 70]
    m = pd.DataFrame(
        [[(ar_awal * t / 100 + runoff + hapus) / np.nansum([f_mobil * p / 100, f_motor * (100 - p) / 100])
          for p in bauran] for t in tumbuh_list],
        index=[f"A/R +{t}%" for t in tumbuh_list], columns=[f"Mobil {p}%" for p in bauran])
    tampil(rapi(grafik_heatmap(m, format_teks=",.0f", label="Rp M"), 390, "Booking dibutuhkan (Rp miliar)", False),
           "g_sensitif", kanan)
    st.dataframe(pd.DataFrame({"Sisa pokok akhir tahun per Rp1 booking": faktor, "Porsi booking saat ini": porsi_kini})
                 .style.format({"Sisa pokok akhir tahun per Rp1 booking": "{:.2f}", "Porsi booking saat ini": "{:.1%}"}),
                 width="stretch")


def halaman_target(k: Konteks):
    kepala(k, "Target & A/R")
    bagian_target(k)
    bagian_ar(k)


# =============================================================================
# 19. HALAMAN: DATA & DEFINISI
# =============================================================================
DEFINISI_KPI = [
    ("AF", "Nilai pembiayaan neto", "Σ HUTANG_POKOK", "Harian"),
    ("UF", "Kontrak neto", "Σ UNIT (batal = −1)", "Harian"),
    ("Rata-rata per kontrak", "Ukuran tiket", "AF ÷ UF", "Mingguan"),
    ("YoY", "Pertumbuhan periode setara", "(ini ÷ pembanding) − 1", "Bulanan"),
    ("Pencapaian target", "Aktual terhadap target", "AF ÷ target AF", "Harian"),
    ("Rate & tenor", "Rata-rata tertimbang", "Σ(nilai × AF) ÷ Σ AF", "Bulanan"),
    ("Sumber aktif", "AXI/partner dengan UF neto > 0", "hitung unik per periode", "Mingguan"),
    ("Kontrak per sumber", "Produktivitas", "UF sumber ÷ sumber aktif", "Mingguan"),
    ("Porsi 10% teratas", "Konsentrasi", "AF 10% sumber teratas ÷ AF sumber", "Bulanan"),
    ("Porsi NEW", "Kontribusi nasabah baru", "UF NEW ÷ UF", "Bulanan"),
    ("TAC/AF", "Biaya akuisisi (arti TAC perlu dikonfirmasi)", "Σ TAC_ACTUAL ÷ AF", "Bulanan"),
    ("Funnel & SLA", "Belum tersedia di data", "tahap ÷ tahap sebelumnya", "Harian"),
    ("Kualitas portofolio", "Belum tersedia di data", "saldo menunggak ÷ A/R", "Bulanan"),
]


def halaman_data(k: Konteks):
    kepala(k, "Data & Definisi")
    judul("Cakupan data", "Kontrak neto per tahun dan bulan")
    m = k.cube.pivot_table(index="year", columns="m", values="uf", aggfunc="sum")
    m.index = m.index.astype(str)
    m.columns = [BULAN[i - 1] for i in m.columns]
    fig = grafik_heatmap(m, format_teks=",.0f", label="UF")
    fig.update_yaxes(type="category")
    tampil(rapi(fig, 260, legenda=False), "d_cakupan")

    cara = k.meta.get("penentuan_channeling")
    if cara:
        judul("Cara menentukan Channeling")
        st.table(pd.DataFrame({"Tahun": list(cara), "Sumber": list(cara.values())}).set_index("Tahun"))

    judul("Definisi KPI")
    st.dataframe(pd.DataFrame(DEFINISI_KPI, columns=["KPI", "Arti", "Rumus", "Frekuensi"]),
                 width="stretch", hide_index=True)

    judul("Asumsi yang perlu dikonfirmasi")
    for teks in ["Arti AO, RO, dan NEW pada jenis aplikasi.",
                 "Arti TAC_ACTUAL (di sini dianggap biaya insentif).",
                 "Autodirect dan Bursa Motor dikeluarkan karena dianggap pembiayaan barang, bukan cashloan.",
                 "Identitas sumber order memakai AXI_CODE, hanya untuk channel AXI dan Partnership."]:
        st.markdown(f"- {teks}")

    judul("Unduh data terfilter")
    c1, c2 = st.columns(2)
    out = k.cur.assign(sisi="periode ini")
    if k.banding_tahun:
        out = pd.concat([out, k.prv.assign(sisi="pembanding")])
    c1.download_button("⬇ Agregat (CSV)", out.to_csv(index=False).encode("utf-8-sig"), "agregat_terfilter.csv",
                       key="d_unduh", width="stretch")
    c2.download_button("⬇ KPI tahunan (CSV)", tabel_tahunan(k).to_csv().encode("utf-8-sig"), "kpi_tahunan.csv",
                       key="d_unduh2", width="stretch")


# =============================================================================
# HALAMAN: TICKET SIZE & LTV
# =============================================================================
URUTAN_KELAS = ["≤10 jt", "10–20 jt", "20–30 jt", "30–50 jt", "50–100 jt", "100–200 jt", ">200 jt"]


def efek_ticket(prv: pd.DataFrame, cur: pd.DataFrame, dim: str) -> tuple[float, float, float, float]:
    """(ticket lalu, efek bauran, efek nilai, ticket sekarang) dalam Rp juta."""
    x = prv.groupby(dim)[["uf", "af"]].sum()
    z = cur.groupby(dim)[["uf", "af"]].sum()
    idx = x.index.union(z.index)
    x, z = x.reindex(idx, fill_value=0), z.reindex(idx, fill_value=0)
    t0 = x.af / x.uf.replace(0, np.nan)
    t1 = z.af / z.uf.replace(0, np.nan)
    t0, t1 = t0.fillna(t1), t1.fillna(t0)
    s0, s1 = x.uf / x.uf.sum(), z.uf / z.uf.sum()
    return (x.af.sum() / x.uf.sum() / 1e6, ((s1 - s0) * t0).sum() / 1e6,
            (s1 * (t1 - t0)).sum() / 1e6, z.af.sum() / z.uf.sum() / 1e6)


def tabel_ltv(seb: pd.DataFrame, dim: str) -> pd.DataFrame:
    g = seb.groupby(dim)[["uf", "ltv_uf", "ltv_pembilang", "ltv_harga", "ph_pembilang", "ph_harga"]].sum()
    t = pd.DataFrame(index=g.index)
    t["UF"] = g.uf
    t["UF dengan LTV"] = g.ltv_uf
    t["Total PH - angsuran"] = g.ltv_pembilang
    t["Harga unit"] = g.ltv_harga
    t["LTV Final %"] = g.ltv_pembilang / g.ltv_harga.replace(0, np.nan) * 100
    t["PH/harga %"] = g.ph_pembilang / g.ph_harga.replace(0, np.nan) * 100
    return t


def halaman_ticket(k: Konteks):
    kepala(k, "Ticket Size & LTV")
    a, b = ukur(k.cur), ukur(k.prv)
    ada = bool(k.banding_tahun) and b["uf"] != 0

    seb_cur = None
    if k.sebaran is not None:
        seb_cur = k.jendela(k.sebaran[k.sebaran.year == k.tahun])
    ada_kolom = seb_cur is not None and "ltv_harga" in seb_cur.columns
    ltv = np.nan
    if ada_kolom and seb_cur.ltv_harga.sum():
        ltv = seb_cur.ltv_pembilang.sum() / seb_cur.ltv_harga.sum() * 100

    lb1, lb0 = k.label_cur, (k.label_prv if ada else None)
    c = st.columns(4)
    kartu(c[0], "Ticket size (AF ÷ UF)", rupiah(a["avg"], 2), tumbuh(a["avg"], b["avg"]) if ada else None,
          rinci=rinci_kpi("AF ÷ UF", lb1, a["avg"], penuh, f"{penuh(a['af'])} ÷ {angka(a['uf'])}",
                          lb0, b["avg"], f"{penuh(b['af'])} ÷ {angka(b['uf'])}"))
    kartu(c[1], "Nilai pembiayaan (AF)", rupiah(a["af"]), tumbuh(a["af"], b["af"]) if ada else None,
          rinci=rinci_kpi("Σ HUTANG_POKOK", lb1, a["af"], penuh, "", lb0, b["af"]))
    kartu(c[2], "Jumlah kontrak (UF)", angka(a["uf"]), tumbuh(a["uf"], b["uf"]) if ada else None,
          rinci=rinci_kpi("Σ UNIT", lb1, a["uf"], angka, "", lb0, b["uf"]))
    kartu(c[3], "LTV Final", persen(ltv, 2), pembanding=False,
          rinci=rinci_ltv("LTV Final", "ltv", lb1, seb_cur if ada_kolom else None, None, None))

    judul("Ticket size per bulan", "Rp juta per kontrak")
    tampil(rapi(grafik_tren_tahun(k.cube, k.tahun_tersedia, "Rata-rata per kontrak (Rp juta)"), 360), "tk_tren")

    judul("Ticket size per kategori", k.label_cur + (f" dibandingkan {k.label_prv}" if ada else ""))
    dim = st.selectbox("Dimensi", list(DIMENSI), format_func=DIMENSI.get, key="tk_dim")
    g = agregat(k.cur, dim)
    g = g[g.uf > 0]
    t = pd.DataFrame({"UF": g.uf, "AF": g.af, "Ticket (jt)": g.avg / 1e6})
    if ada:
        lalu = agregat(k.prv, dim).reindex(t.index)
        t["Ticket lalu (jt)"] = lalu.avg.where(lalu.uf > 0) / 1e6
        t["Ubah ticket %"] = (t["Ticket (jt)"] / t["Ticket lalu (jt)"] - 1) * 100
    t = t.sort_values("UF", ascending=False)
    t.index.name = DIMENSI[dim]
    atas = t.head(15).sort_values("Ticket (jt)")
    fig = go.Figure(go.Bar(y=atas.index.astype(str), x=atas["Ticket (jt)"], orientation="h", marker_color=PALET[0],
                           text=[f"{v:,.1f}" for v in atas["Ticket (jt)"]], textposition="outside",
                           hovertemplate="%{y}: %{x:,.2f} jt<extra></extra>"))
    fig.update_xaxes(title="Rp juta")
    fig.update_yaxes(type="category")
    tampil(rapi(fig, max(300, 30 * len(atas) + 80), legenda=False), "tk_bar")
    if len(t) > 15:
        st.caption("Grafik menampilkan 15 kategori dengan kontrak terbanyak; tabel memuat semuanya.")
    tabel(t, "ticket_size", 420)

    if ada:
        judul("Kenapa ticket size berubah?",
              "Bauran = porsi kontrak antar kategori bergeser. Nilai = rata-rata di dalam kategori berubah.")
        dasar = st.radio("Dihitung atas", ["vehicle", "channel", "program"], horizontal=True,
                         format_func=DIMENSI.get, key="tk_dasar")
        awal, bauran, nilai, akhir = efek_ticket(k.prv, k.cur, dasar)
        fig = go.Figure(go.Waterfall(
            x=[str(k.banding_tahun), "Efek bauran", "Efek nilai", str(k.tahun)],
            y=[awal, bauran, nilai, akhir], measure=["absolute", "relative", "relative", "total"],
            text=[f"{awal:,.2f}", f"{bauran:+,.2f}", f"{nilai:+,.2f}", f"{akhir:,.2f}"], textposition="outside",
            customdata=[
                f"<b>Ticket {k.label_prv}</b><br>{rupiah(b['af'])} ÷ {angka(b['uf'])} kontrak<br>= {awal:,.2f} jt",
                f"<b>Efek bauran</b><br>Σ (porsi kini − porsi lalu) × ticket lalu<br>= {bauran:+,.2f} jt",
                f"<b>Efek nilai</b><br>Σ porsi kini × (ticket kini − ticket lalu)<br>= {nilai:+,.2f} jt",
                f"<b>Ticket {k.label_cur}</b><br>{rupiah(a['af'])} ÷ {angka(a['uf'])} kontrak<br>= {akhir:,.2f} jt"],
            increasing=dict(marker_color=NAIK), decreasing=dict(marker_color=TURUN),
            totals=dict(marker_color=ABU), connector=dict(line=dict(color=ABU, width=1)),
            hovertemplate="%{customdata}<extra></extra>"))
        fig.update_xaxes(type="category")
        fig.update_yaxes(title="Rp juta")
        tampil(rapi(fig, 360, legenda=False), "tk_efek")

        with st.expander("🔍 Lihat selengkapnya: cara menghitung"):
            rt, _ = rincian_vmt(k.prv, k.cur, dasar)
            s0, s1 = rt["UF lalu"] / rt["UF lalu"].sum(), rt["UF"] / rt["UF"].sum()
            rt["Efek bauran (jt)"] = (s1 - s0) * rt["Ticket lalu (jt)"]
            rt["Efek nilai (jt)"] = s1 * (rt["Ticket (jt)"] - rt["Ticket lalu (jt)"])
            rumus(f"Ticket {k.label_prv} = {rupiah(b['af'])} ÷ {angka(b['uf'])} = <b>{awal:,.2f} jt</b>",
                  f"Efek bauran = Σ (porsi kini − porsi lalu) × ticket lalu = <b>{bauran:+,.2f} jt</b>",
                  f"Efek nilai = Σ porsi kini × (ticket kini − ticket lalu) = <b>{nilai:+,.2f} jt</b>",
                  f"Ticket {k.label_cur} = {awal:,.2f} {bauran:+,.2f} {nilai:+,.2f} = <b>{akhir:,.2f} jt</b>")
            tabel_rinci(rt[["Porsi lalu %", "Porsi kini %", "Ticket lalu (jt)", "Ticket (jt)",
                            "Efek bauran (jt)", "Efek nilai (jt)"]])

    if seb_cur is None:
        catatan("Sebaran pinjaman dan LTV belum tersedia: mart.zip ini dibuat oleh notebook lama. "
                "Jalankan notebook v3 (Restart &amp; Run All), lalu pakai mart.zip yang baru.", "warn")
        return

    judul("Sebaran kontrak menurut besar pinjaman", "Porsi UF, %")
    fig = go.Figure()
    ramp = RAMP_TAHUN[-2:]
    tahun_pakai = [k.banding_tahun, k.tahun] if ada else [k.tahun]
    for warna, y in zip(ramp[-len(tahun_pakai):], tahun_pakai):
        d = k.jendela(k.sebaran[k.sebaran.year == y]).groupby("kelas").uf.sum().reindex(URUTAN_KELAS, fill_value=0)
        if d.sum():
            fig.add_bar(x=URUTAN_KELAS, y=d / d.sum() * 100, name=str(y), marker_color=warna,
                        customdata=d, hovertemplate="%{x}: %{y:.1f}% (%{customdata:,.0f} kontrak)<extra></extra>")
    fig.update_xaxes(type="category")
    fig.update_yaxes(title="%")
    tampil(rapi(fig, 340), "tk_sebaran")

    judul("LTV per bulan", "Satu garis per tahun, mengikuti filter dimensi.")
    ukuran_ltv = st.radio("Ukuran LTV", ["PH/harga %", "LTV Final %"], horizontal=True, key="tk_ltv_bulan")
    r = rasio_ltv(k.sebaran, ["year", "m"])
    fig = go.Figure()
    kosong_thn = []
    tahun_semua = sorted(int(y) for y in k.sebaran.year.unique())
    for warna, y in zip(["#f2a600", "#00b894", "#257de0"][-len(tahun_semua):], tahun_semua):
        v = r.loc[y, ukuran_ltv].dropna() if len(r) and y in r.index.get_level_values(0) else pd.Series(dtype=float)
        if v.empty:
            kosong_thn.append(str(y))
            continue
        fig.add_scatter(x=[BULAN[m - 1] for m in v.index], y=v.values, name=str(y), mode="lines+markers",
                        line=dict(color=warna, width=2.6), marker=dict(size=7),
                        hovertemplate=f"%{{x}} {y}: %{{y:.2f}}%<extra></extra>")
    fig.update_xaxes(categoryorder="array", categoryarray=BULAN)
    fig.update_yaxes(title=ukuran_ltv)
    fig.update_layout(hovermode="x unified")
    tampil(rapi(fig, 380), "tk_ltv_tren")
    if kosong_thn:
        catatan(f"{ukuran_ltv.replace(' %', '')} tidak tersedia untuk {', '.join(kosong_thn)} karena kolom sumbernya "
                "tidak ada di data tahun itu. Pilih PH/harga untuk melihat semua tahun.", "warn")

    judul("Loan to value (LTV)", "LTV Final = (total PH − angsuran) ÷ harga unit. PH/harga = hutang pokok ÷ harga unit.")
    if not ada_kolom or not seb_cur.ph_harga.sum():
        catatan("Harga unit belum ada di mart.zip ini. Jalankan notebook v4 (Restart &amp; Run All), "
                "lalu pakai mart.zip yang baru.", "warn")
        return
    if seb_cur.ltv_harga.sum():
        catatan(f"LTV Final bisa dihitung untuk {persen(seb_cur.ltv_uf.sum() / seb_cur.uf.sum() * 100, 2)} kontrak periode ini.")
    else:
        catatan(f"Data {k.tahun} tidak punya kolom total ph dan angsuran; hanya PH/harga yang tersedia.", "warn")
    pilihan = {"vehicle": DIMENSI["vehicle"], "channel": DIMENSI["channel"], "area": DIMENSI["area"],
               "branch": DIMENSI["branch"], "program": DIMENSI["program"], "tenor_bln": "Tenor (bulan)"}
    dl = st.selectbox("LTV menurut", list(pilihan), format_func=pilihan.get, key="tk_ltv_dim")
    tl = tabel_ltv(seb_cur, dl)
    tl.index.name = pilihan[dl]
    tabel(tl.sort_index() if dl == "tenor_bln" else tl.sort_values("UF", ascending=False), "ltv", 420)


# =============================================================================
# 20. PROGRAM UTAMA
# =============================================================================
HALAMAN = {
    "🏠 Ringkasan": halaman_ringkasan,
    "📈 Tren & musiman": halaman_tren,
    "🧩 Pertumbuhan": halaman_pertumbuhan,
    "🤝 Channel & sumber": halaman_channel,
    "🔎 AXI deep dive": halaman_axi,
    "🗺️ Area & cabang": halaman_wilayah,
    "💰 Produk & harga": halaman_produk,
    "🙋 New Customer": halaman_new,
    "📐 Ticket size & LTV": halaman_ticket,
    "🎯 Target & A/R": halaman_target,
    "📚 Data & definisi": halaman_data,
}


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    cek_sandi()
    st.sidebar.markdown("## 📊 Channeling")
    halaman = st.sidebar.radio("Halaman", list(HALAMAN), label_visibility="collapsed", key="halaman")

    with st.sidebar.expander("Sumber data"):
        unggah = st.file_uploader("mart.zip", type="zip", key="unggah_mart")
        if unggah:
            isi, asal = unggah.getvalue(), unggah.name + " (diunggah)"
        else:
            isi, asal = ambil_mart()
        if asal:
            st.caption(asal)

    if not isi:
        st.title("Sales Performance · Cashloan Channeling")
        st.info("`mart.zip` belum ditemukan. Jalankan notebook analisis, lalu letakkan app.py di folder yang sama "
                "dengan folder `hasil_analisis`, atau unggah mart.zip lewat sidebar.")
        st.stop()
    try:
        cube, src, meta = muat_mart(isi)
    except (KeyError, zipfile.BadZipFile, json.JSONDecodeError) as e:
        st.error(f"mart.zip tidak valid: {e}. Jalankan ulang notebook.")
        st.stop()

    konteks = bangun_konteks(cube, src, meta, muat_sebaran(isi))
    if meta.get("dibuat"):
        st.sidebar.caption(f"Data dibuat {meta['dibuat'].replace('T', ' ')}")
    if len(cube.year.unique()) < 3:
        catatan(f"Data hanya berisi tahun {', '.join(map(str, sorted(cube.year.unique())))}.", "warn")
    if konteks.cur.empty:
        catatan("Tidak ada data untuk kombinasi filter ini. Atur ulang filter di sidebar.", "warn")
        st.stop()
    HALAMAN[halaman](konteks)


if __name__ == "__main__":
    main()