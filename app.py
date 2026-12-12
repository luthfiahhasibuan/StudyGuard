import os
import joblib
import pandas as pd
import streamlit as st

# Aturan Akademik 
TOTAL_SKS = 144
TARGET_SEMESTER = 8
BOBOT = {"A": 4.0, "B+": 3.5, "B": 3.0, "C+": 2.5, "C": 2.0, "D": 1.0, "E": 0.0}
NILAI_LULUS = 2.0          # minimal C
BATAS_SEDANG, BATAS_TINGGI = 0.33, 0.66

def maks_sks(ips):
    return 24 if ips >= 3.0 else 21 if ips >= 2.5 else 18 if ips >= 2.0 else 15

st.set_page_config(page_title="StudyGuard", page_icon="🎓", layout="wide")
st.title("🎓 StudyGuard")

# Memuat custom CSS
def load_css(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        css = f.read()

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )

load_css("style.css")


mk = pd.read_csv("matakuliah.csv").fillna({"prasyarat": ""})
nama_mk = dict(zip(mk.kode, mk.nama))
sks_mk = dict(zip(mk.kode, mk.sks))

# Input Data
st.header("1. Data Akademik")
st.caption("Isi satu baris untuk setiap mata kuliah dengan nilai yang sudah keluar.")
berkas = st.file_uploader("Punya data tersimpan? Unggah di sini", type="csv")
awal = pd.read_csv(berkas) if berkas else pd.DataFrame(columns=["semester", "kode", "nilai"])
awal = awal.astype({"semester": "float", "kode": "object", "nilai": "object"})

with st.expander("Daftar kode mata kuliah"):
    st.dataframe(mk, hide_index=True)

isian = st.data_editor(
    awal, num_rows="dynamic", hide_index=True,
    key=f"editor_{berkas.file_id if berkas else 'baru'}",
    column_config={
        "semester": st.column_config.NumberColumn("Semester", min_value=1, max_value=14, step=1),
        "kode": st.column_config.SelectboxColumn("Kode MK", options=list(mk.kode)),
        "nilai": st.column_config.SelectboxColumn("Nilai", options=list(BOBOT)),
    })

d = isian.dropna().copy()
d = d[d.kode.isin(sks_mk) & d.nilai.isin(BOBOT)]
if d.empty:
    st.info("Tambahkan minimal satu mata kuliah untuk melihat hasil.")
    st.stop()
if d.duplicated(["semester", "kode"]).any():
    st.error("Ada mata kuliah yang diisi dua kali pada semester yang sama.")
    st.stop()

st.download_button("Simpan data saya", d.to_csv(index=False), "data_saya.csv", "text/csv")

d["semester"] = d.semester.astype(int)
d["sks"] = d.kode.map(sks_mk)
d["bobot"] = d.nilai.map(BOBOT)
d["mutu"] = d.sks * d.bobot

def indeks(x):
    return x.mutu.sum() / x.sks.sum()

# Nilai terakhir dipakai jika mata kuliah diulang
terakhir = d.sort_values("semester").drop_duplicates("kode", keep="last")
lulus = set(terakhir[terakhir.bobot >= NILAI_LULUS].kode)
gagal = [k for k in terakhir.kode if k not in lulus]

riwayat = []
for s in sorted(d.semester.unique()):
    sampai = d[d.semester <= s].drop_duplicates("kode", keep="last")
    riwayat.append({"Semester": f"Sem {s:02d}", "IPS": indeks(d[d.semester == s]), "IPK": indeks(sampai)})
riwayat = pd.DataFrame(riwayat).set_index("Semester")

ipk = indeks(terakhir)
ips_akhir = riwayat.IPS.iloc[-1]
semester_kini = d.semester.max()
sks_lulus = int(sum(sks_mk[k] for k in lulus))

# Monitoring
st.header("2. Monitoring Akademik Mahasiswa")
a, b, c, e = st.columns(4)
a.metric("IPK", f"{ipk:.2f}")
b.metric("IPS terakhir", f"{ips_akhir:.2f}")
c.metric("SKS lulus", f"{sks_lulus} / {TOTAL_SKS}")
e.metric("SKS tersisa", max(TOTAL_SKS - sks_lulus, 0))
st.line_chart(riwayat, y_label="Indeks")

target_sks = TOTAL_SKS * min(semester_kini, TARGET_SEMESTER) / TARGET_SEMESTER
st.progress(min(sks_lulus / TOTAL_SKS, 1.0), text="Kemajuan menuju kelulusan")
if gagal:
    st.write("**Perlu diulang:** " + ", ".join(nama_mk[k] for k in gagal))

# Prediksi
st.header("3. Prediksi Risiko")
tingkat = None
if not os.path.exists("model.joblib"):
    st.warning("Model belum ada.")
elif not {1, 2}.issubset(set(d.semester)):
    st.info("Prediksi memerlukan data semester 1 dan semester 2.")
else:
    paket = joblib.load("model.joblib")
    fitur = {}
    for s in (1, 2):
        x = d[d.semester == s]
        ok = x[x.bobot >= NILAI_LULUS]
        fitur[f"rasio_lulus_{s}"] = len(ok) / len(x)
        # Konversi bobot 1-4 ke skala 10-20 seperti pada dataset UCI (asumsi)
        fitur[f"nilai_{s}"] = (10 + (ok.bobot - 1) * 10 / 3).mean() if len(ok) else 0.0
    peluang = paket["model"].predict_proba(pd.DataFrame([fitur])[paket["fitur"]])[0, 1]
    tingkat = "Rendah" if peluang < BATAS_SEDANG else "Sedang" if peluang < BATAS_TINGGI else "Tinggi"
    kotak = {"Rendah": st.success, "Sedang": st.warning, "Tinggi": st.error}[tingkat]
    kotak(f"Risiko keterlambatan atau DO: **{tingkat}** (skor model {peluang:.0%})")
    st.caption(f"Model: {paket['nama']}. Hanya memakai data semester 1 dan 2, dilatih dari data "
               "mahasiswa Portugal. Ini perkiraan untuk bahan pertimbangan, bukan kepastian.")

# Fitur Rekomendasi
st.header("4. Rekomendasi dan Peringatan Dini")
st.caption("Berdasarkan aturan akademik, bukan penjelasan dari model AI.")
saran = []
if tingkat in ("Sedang", "Tinggi"):
    saran.append("Konsultasikan rencana studi dengan dosen wali.")
if len(riwayat) > 1 and riwayat.IPS.iloc[-1] < riwayat.IPS.iloc[-2]:
    saran.append("IPS turun dibanding semester sebelumnya. Evaluasi beban dan cara belajar.")
if gagal:
    saran.append("Prioritaskan mengulang: " + ", ".join(nama_mk[k] for k in gagal) + ".")
if sks_lulus < target_sks:
    saran.append(f"SKS lulus ({sks_lulus}) di bawah target semester ini ({target_sks:.0f}).")
saran.append(f"Batas SKS semester depan berdasarkan IPS: {maks_sks(ips_akhir)} SKS.")
for s in saran:
    st.write("• " + s)

# Rencana Studi
st.header("5. Rencana Mata Kuliah")
rencana = st.multiselect("Mata kuliah yang ingin diambil",
                         [k for k in mk.kode if k not in lulus],
                         format_func=lambda k: f"{k} - {nama_mk[k]}")
for k in rencana:
    syarat = [p for p in mk.loc[mk.kode == k, "prasyarat"].iloc[0].split(";") if p]
    kurang = [nama_mk[p] for p in syarat if p not in lulus]
    if kurang:
        st.error(f"{nama_mk[k]}: belum bisa diambil. Belum lulus {', '.join(kurang)}.")
    else:
        st.success(f"{nama_mk[k]}: bisa diambil.")
if rencana:
    total = int(sum(sks_mk[k] for k in rencana))
    if total > maks_sks(ips_akhir):
        st.error(f"Total {total} SKS melebihi batas {maks_sks(ips_akhir)} SKS.")
    else:
        st.write(f"Total rencana: {total} SKS (batas {maks_sks(ips_akhir)}).")
