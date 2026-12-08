"""PCA dan independent component analysis (ICA) pada data muon spin rotation (muSR) lambda-(BETS)2GaCl4.

Pemakaian:  python analisis.py FOLDER_DATA
FOLDER_DATA berisi data_b1, data_b3, data_b5 (isi lambda-Ga_forBRIN.zip). Data tidak disertakan di repositori.

Masukan analisis hanya kurva asimetri A(t) tiap suhu beserta galatnya. Suhu, hasil fitting, dan model fisika
TIDAK dipakai oleh PCA maupun ICA. Keduanya hanya dipakai untuk menafsirkan hasil.
"""
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import FastICA

DATA = sys.argv[1]
KELUAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot")
os.makedirs(KELUAR, exist_ok=True)
BUNCH_UTAMA, TMAX_UTAMA = 3, 12.0          # galat membesar cepat di atas sekitar 12 mikrodetik
GAMMA_MU = 2 * np.pi * 0.0135538817        # rad per (mikrodetik gauss)
BIRU, MERAH, HITAM, ABU = "#2b6cb0", "#c0392b", "#111111", "#9a9a9a"
plt.rcParams.update({"font.size": 10, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False})


def baca_kurva(path):
    teks = open(path, encoding="latin-1").read()
    suhu = float(re.search(r"Temperature\s*:\s*([\d.]+)", teks).group(1))
    run = int(re.search(r"Run number\s*:\s*(\d+)", teks).group(1))
    angka = [[float(v) for v in baris.split()] for baris in teks.splitlines()
             if baris.strip() and not baris.startswith("!")]
    return suhu, np.array(angka), run


def muat(bunch, tmax):
    """Matriks asimetri [suhu x waktu] dan galatnya. Kolom ke-4 berkas (hasil fitting) tidak dibaca."""
    berkas = [p for p in glob.glob(os.path.join(DATA, f"data_b{bunch}", "*")) if p.endswith(f"K_b{bunch}")]
    kurva = sorted((baca_kurva(p) for p in berkas), key=lambda k: k[0])
    n = min(len(a) for _, a, _ in kurva)
    suhu = np.array([s for s, _, _ in kurva])
    waktu = kurva[0][1][:n, 0]
    pakai = waktu <= tmax
    A = np.array([a[:n, 1][pakai] for _, a, _ in kurva])
    E = np.array([a[:n, 2][pakai] for _, a, _ in kurva])
    return suhu, waktu[pakai], A, E, [run for _, _, run in kurva]


def muat_fit(bunch, urutan_run):
    """Hasil fitting yang disertakan bersama data, dipakai hanya sebagai pembanding.
    Dicocokkan lewat nomor run karena suhu pada berkas fitting b3 berbeda untuk run 64765 dan 64768."""
    path = os.path.join(DATA, f"data_b{bunch}", f"lambda-Ga_forML_b{bunch}_fit1.dat")
    baris = [b.split() for b in open(path, encoding="latin-1") if b.strip() and not b.startswith("!")]
    t = np.array([[float(v) for v in b] for b in baris])
    baris_run = {int(v[0]): v for v in t}
    t = np.array([baris_run[run] for run in urutan_run])
    return dict(suhu=t[:, 3], dasar=t[:, 4], amp=t[:, 6], medan=t[:, 8], fasa=t[:, 10], sigma=t[:, 12], galat=t[:, 13])


def pca(A, E, bobot=True):
    """PCA dengan SVD. Bila bobot=True, tiap titik waktu dibagi galat khasnya sehingga derau bervarians satu."""
    se = np.sqrt((E ** 2).mean(0)) if bobot else np.ones(A.shape[1])
    X = (A - A.mean(0)) / se
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return X, U * S, S, Vt, se


def batas_derau(E, se, ulangan=500, seed=0):
    """Nilai singular persentil 99 bila data hanya berisi derau sebesar galat pengukuran."""
    rng = np.random.default_rng(seed)
    nilai = []
    for _ in range(ulangan):
        N = rng.standard_normal(E.shape) * E / se
        nilai.append(np.linalg.svd(N - N.mean(0), compute_uv=False))
    return np.quantile(nilai, 0.99, axis=0)


def ica(X, seed=0):
    """Dua komponen independen dari matriks [suhu x waktu] berbobot."""
    return FastICA(2, random_state=seed, max_iter=20000, tol=1e-7, whiten="unit-variance").fit_transform(X)


def urutkan(S, sigma, medan):
    """Menamai komponen sesudah ICA selesai: yang lebih dekat ke redaman dan yang lebih dekat ke frekuensi."""
    beda = [abs(np.corrcoef(S[:, i], sigma)[0, 1]) - abs(np.corrcoef(S[:, i], medan)[0, 1]) for i in range(2)]
    j = int(np.argmax(beda))
    return S[:, j], S[:, 1 - j]


def cos_sim(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


# ------------------------------------------------------------------ analisis utama
suhu, waktu, A, E, runs = muat(BUNCH_UTAMA, TMAX_UTAMA)
fit = muat_fit(BUNCH_UTAMA, runs)
fit["suhu"] = suhu                              # suhu diambil dari header data mentah
X, skor, S, Vt, se = pca(A, E)
porsi = 100 * S ** 2 / (S ** 2).sum()
noise99 = batas_derau(E, se)
if np.corrcoef(skor[:, 0], suhu)[0, 1] < 0:          # tanda komponen bebas, dibuat naik terhadap suhu
    skor[:, 0], Vt[0] = -skor[:, 0], -Vt[0]

r = lambda a, b: np.corrcoef(a, b)[0, 1]
print(f"Data utama: bunching {BUNCH_UTAMA}, t <= {TMAX_UTAMA:g} us, {A.shape[0]} suhu x {A.shape[1]} titik waktu")
print("Porsi varians PC1-PC4 (%):", np.round(porsi[:4], 1))
print("Nilai singular / batas derau 99% (PC1-PC4):", np.round(S[:4] / noise99[:4], 2))
for k in range(2):
    print(f"PC{k + 1}: r dengan medan {r(skor[:, k], fit['medan']):+.2f}, dengan sigma {r(skor[:, k], fit['sigma']):+.2f}, "
          f"dengan baseline {r(skor[:, k], fit['dasar']):+.2f}")
print(f"r antara medan dan sigma hasil fitting: {r(fit['medan'], fit['sigma']):+.2f}")

# Turunan model fitting terhadap sigma dan medan, untuk menafsirkan bentuk komponen
s0, B0, p0, a0 = fit["sigma"].mean(), fit["medan"].mean(), np.deg2rad(fit["fasa"].mean()), fit["amp"].mean()
arg, redam = GAMMA_MU * B0 * waktu + p0, np.exp(-(s0 * waktu) ** 2)
d_sigma = -a0 * np.cos(arg) * 2 * s0 * waktu ** 2 * redam
d_medan = -a0 * np.sin(arg) * GAMMA_MU * waktu * redam
print(f"Kemiripan bentuk PC1 dengan perubahan medan {abs(cos_sim(Vt[0], d_medan / se)):.2f}, "
      f"dengan perubahan sigma {abs(cos_sim(Vt[0], d_sigma / se)):.2f}")
# ------------------------------------------------------------------ ICA
ic_redam, ic_frek = urutkan(ica(X), fit["sigma"], fit["medan"])
if r(ic_redam, suhu) < 0:
    ic_redam = -ic_redam
if r(ic_frek, suhu) < 0:
    ic_frek = -ic_frek
for nama, v in (("IC redaman", ic_redam), ("IC frekuensi", ic_frek)):
    print(f"{nama}: r dengan sigma {r(v, fit['sigma']):+.2f}, dengan medan {r(v, fit['medan']):+.2f}, "
          f"dengan baseline {r(v, fit['dasar']):+.2f}")


def mutu(S, sigma, medan):
    a, b = urutkan(S, sigma, medan)
    return abs(r(a, sigma)), abs(r(b, medan))


rng = np.random.default_rng(1)
ulang = []
for _ in range(300):                                  # derau tambahan sebesar galat pengukuran
    A_u = A + rng.standard_normal(A.shape) * E
    ulang.append(mutu(ica((A_u - A_u.mean(0)) / se), fit["sigma"], fit["medan"]))
print("Dengan derau tambahan, median |r| (redaman-sigma, frekuensi-medan):", np.round(np.median(ulang, 0), 2),
      " persentil 10:", np.round(np.quantile(ulang, 0.1, axis=0), 2))
buang = []
for i in range(len(suhu)):                            # satu suhu dibuang bergantian
    m = np.arange(len(suhu)) != i
    buang.append(mutu(ica((A[m] - A[m].mean(0)) / se), fit["sigma"][m], fit["medan"][m]))
print("Buang satu suhu, |r| terendah:", np.round(np.min(buang, 0), 2))
seed = np.array([mutu(ica(X, k), fit["sigma"], fit["medan"]) for k in range(20)])
print("20 nilai awal acak, |r| terendah:", np.round(seed.min(0), 2), " tertinggi:", np.round(seed.max(0), 2))

print("\nUji kepekaan: |r| PC1-sigma, PC1-medan, ICredaman-sigma, ICredaman-medan, ICfrekuensi-medan (rata-rata 10 nilai awal)")
for b in (1, 3, 5):
    for tmax in (8.0, 12.0, 33.0):
        _, _, A_b, E_b, runs_b = muat(b, tmax)
        f_b = muat_fit(b, runs_b)
        X_b, sk_b, _, _, _ = pca(A_b, E_b)
        v = []
        for k in range(10):
            a1, a2 = urutkan(ica(X_b, k), f_b["sigma"], f_b["medan"])
            v.append((abs(r(a1, f_b["sigma"])), abs(r(a1, f_b["medan"])), abs(r(a2, f_b["medan"]))))
        m = np.mean(v, 0)
        print(f"  b{b} t<={tmax:>4.0f}: {abs(r(sk_b[:, 0], f_b['sigma'])):.2f} {abs(r(sk_b[:, 0], f_b['medan'])):.2f} "
              f"{m[0]:.2f} {m[1]:.2f} {m[2]:.2f}")
    for tmax in (33.0,):
        _, _, A_b, E_b, runs_b = muat(b, tmax)
        f_b = muat_fit(b, runs_b)
        _, sk_b, _, _, _ = pca(A_b, E_b, bobot=False)
        print(f"  b{b} t<=  33 tanpa bobot galat: PC1-sigma {abs(r(sk_b[:, 0], f_b['sigma'])):.2f}")

# ------------------------------------------------------------------ plot
warna = plt.cm.coolwarm(np.linspace(0, 1, len(suhu)))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
for i, off in zip((0, 12, 20), (16, 0, -16)):
    m = waktu <= 6
    ax[0].errorbar(waktu[m], A[i, m] + off, E[i, m], fmt=".", ms=3, lw=0.6, color=warna[i], label=f"{suhu[i]:g} K")
ax[0].set(xlabel="waktu (µs)", ylabel="asimetri (%), digeser", title="(a) Contoh data mentah"); ax[0].legend(ncol=3, fontsize=8)
ax[0].set_ylim(-24, 31)
ax[1].errorbar(fit["suhu"], fit["sigma"], fit["galat"], fmt="o", color=HITAM, ms=4)
ax[1].set(xlabel="suhu (K)", ylabel="σ (µs⁻¹)", title="(b) σ hasil fitting (pembanding)")
fig.savefig(os.path.join(KELUAR, "1_data.png")); plt.close(fig)

fig, ax = plt.subplots(2, 2, figsize=(11, 7.4), constrained_layout=True)
k = np.arange(1, 9)
ax[0, 0].plot(k, S[:8], "o-", color=BIRU, label="data")
ax[0, 0].plot(k, noise99[:8], "s--", color=ABU, label="derau saja (persentil 99)")
ax[0, 0].set(xlabel="komponen", ylabel="nilai singular", title="(a) Komponen di atas tingkat derau"); ax[0, 0].legend()
ax[0, 1].plot(suhu, skor[:, 0], "o-", color=BIRU)
ax[0, 1].set(xlabel="suhu (K)", ylabel="skor PC1", title=f"(b) PC1 ({porsi[0]:.0f}% varians)")
kanan = ax[0, 1].twinx(); kanan.spines["right"].set_visible(True)
kanan.plot(suhu, fit["medan"], "x:", color=MERAH); kanan.set_ylabel("medan lokal hasil fitting (G)", color=MERAH)
pola = d_medan / se                              # perubahan frekuensi, dalam satuan galat
skala = (Vt[0] @ pola) / (pola @ pola)
ax[1, 0].plot(waktu, Vt[0], color=BIRU, lw=1.1, label="bentuk PC1")
ax[1, 0].plot(waktu, skala * pola, "--", color=MERAH, lw=0.9, label="pola pergeseran frekuensi")
ax[1, 0].set(xlabel="waktu (µs)", ylabel="muatan (loading) berbobot", title="(c) Bentuk PC1 terhadap waktu"); ax[1, 0].legend(fontsize=8)
ax[1, 1].plot(suhu, skor[:, 1], "o-", color=BIRU)
ax[1, 1].set(xlabel="suhu (K)", ylabel="skor PC2", title=f"(d) PC2 ({porsi[1]:.0f}% varians)")
kanan = ax[1, 1].twinx(); kanan.spines["right"].set_visible(True)
kanan.plot(suhu, fit["dasar"], "x:", color=MERAH); kanan.set_ylabel("baseline hasil fitting (%)", color=MERAH)
kanan.invert_yaxis()
fig.savefig(os.path.join(KELUAR, "2_pca.png")); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
for a_, v, kunci, nama_kanan, judul in ((ax[0], ic_redam, "sigma", "σ hasil fitting (µs⁻¹), dibalik", "(a) IC yang mengikuti redaman"),
                                        (ax[1], ic_frek, "medan", "medan hasil fitting (G)", "(b) IC yang mengikuti frekuensi")):
    a_.plot(suhu, v, "o-", color=BIRU)
    a_.set(xlabel="suhu (K)", ylabel="nilai komponen", title=judul)
    kanan = a_.twinx(); kanan.spines["right"].set_visible(True)
    kanan.plot(suhu, fit[kunci], "x:", color=MERAH); kanan.set_ylabel(nama_kanan, color=MERAH)
    if kunci == "sigma":
        kanan.invert_yaxis()
x = np.arange(2)
for geser, (v, nama, warna) in zip((-0.26, 0, 0.26), ((skor[:, 0], "PC1", ABU), (ic_redam, "IC redaman", BIRU), (ic_frek, "IC frekuensi", MERAH))):
    ax[2].bar(x + geser, [abs(r(v, fit["sigma"])), abs(r(v, fit["medan"]))], 0.25, label=nama, color=warna)
ax[2].set_xticks(x, ["dengan σ", "dengan medan"]); ax[2].set(ylabel="|korelasi|", title="(c) Apa yang ditangkap tiap komponen", ylim=(0, 1.28))
ax[2].legend(fontsize=8, ncol=3, loc="upper center")
fig.savefig(os.path.join(KELUAR, "3_ica.png")); plt.close(fig)
print("\nPlot disimpan di", KELUAR)
