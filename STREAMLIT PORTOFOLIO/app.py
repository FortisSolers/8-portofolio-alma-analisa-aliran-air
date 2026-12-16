"""
Dashboard Streamlit - Analisis Aliran Air pada Jaringan Pipa di Sekitar Taman Kota
Portofolio Aljabar Matriks (7 tugas + dashboard)

Jalankan:  streamlit run app.py
"""
from decimal import Decimal

import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp

st.set_page_config(
    page_title="Aliran Air Jaringan Pipa | Aljabar Matriks",
    page_icon="💧",
    layout="wide",
)

# =====================================================================
# DATA DASAR STUDI KASUS
# =====================================================================
NODES = ["A", "B", "C", "D"]
SUB = ["₁", "₂", "₃", "₄"]
PIPES = ["x₁ (A→C)", "x₂ (A→D)", "x₃ (B→C)", "x₄ (D→B)"]
EDGES = [("A", "C"), ("A", "D"), ("B", "C"), ("D", "B")]

# Baris = titik sambungan A, B, C, D ; kolom = pipa x1..x4
#   (pipa keluar) - (pipa masuk) = (masuk dari luar) - (keluar ke luar)
A = sp.Matrix([
    [1, 1, 0, 0],     # A:  x1 + x2 = 500
    [0, 0, 1, -1],    # B:  x3 - x4 = 200
    [-1, 0, -1, 0],   # C: -x1 - x3 = -700
    [0, -1, 0, 1],    # D: -x2 + x4 = 0
])

DEFAULTS = {"A": (500.0, 0.0), "B": (300.0, 100.0), "C": (0.0, 700.0), "D": (200.0, 200.0)}


# =====================================================================
# FUNGSI BANTU: FORMAT ANGKA / LATEX
# =====================================================================
def _desimal(x):
    """Rational berpenyebut 2^a 5^b -> string desimal; selain itu None."""
    q = int(x.q)
    while q % 2 == 0:
        q //= 2
    while q % 5 == 0:
        q //= 5
    if q == 1:
        return format(Decimal(int(x.p)) / Decimal(int(x.q)), "f")
    return None


def tex(x):
    """Angka/ekspresi sympy -> string LaTeX (desimal pakai koma)."""
    x = sp.sympify(x)
    if x.is_Integer:
        return str(int(x))
    if x.is_Rational:
        d = _desimal(x)
        return d.replace(".", "{,}") if d else sp.latex(x)
    return sp.latex(sp.simplify(x))


def txt(x):
    """Angka/ekspresi sympy -> teks biasa (desimal pakai koma)."""
    x = sp.sympify(x)
    if x.is_Integer:
        return str(int(x))
    if x.is_Rational:
        d = _desimal(x)
        return d.replace(".", ",") if d else f"{x.p}/{x.q}"
    return (str(sp.simplify(x)).replace("sqrt(2)", "√2")
            .replace("**2", "²").replace("*", "·"))


def bmat(M):
    M = sp.Matrix(M)
    rows = [" & ".join(tex(M[i, j]) for j in range(M.cols)) for i in range(M.rows)]
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"


def vtxt(v):
    return "(" + ", ".join(txt(e) for e in v) + ")"


def num(v):
    """float dari number_input -> Rational persis."""
    return sp.Rational(str(round(float(v), 6)))


def lin_expr(pi, ni, var="t"):
    """pi + ni*var sebagai string LaTeX."""
    if ni == 0:
        return tex(pi)
    koef = "" if abs(ni) == 1 else tex(abs(ni))
    if pi == 0:
        return ("-" if ni < 0 else "") + koef + var
    return f"{tex(pi)} {'-' if ni < 0 else '+'} {koef}{var}"


def lincomb_tex(coefs, nama="K"):
    suku = []
    for i, c in enumerate(coefs):
        if c == 0:
            continue
        mag = "" if abs(c) == 1 else tex(abs(c))
        s = f"{mag}{nama}_{i + 1}"
        if not suku:
            suku.append(("-" if c < 0 else "") + s)
        else:
            suku.append(("- " if c < 0 else "+ ") + s)
    return " ".join(suku) if suku else "0"


def rr(i):
    return "R" + "".join("₀₁₂₃₄₅₆₇₈₉"[int(d)] for d in str(i + 1))


# =====================================================================
# ALGORITMA: OBE, LU, CSR
# =====================================================================
def obe(M, ncoef=None):
    """Eliminasi Gauss (bentuk eselon baris) + catatan langkah OBE.
    Pivot hanya dicari di ncoef kolom pertama (bagian koefisien)."""
    M = sp.Matrix(M)
    ncoef = ncoef or M.cols
    rows = [list(M.row(i)) for i in range(M.rows)]
    steps, pivots, r = [], [], 0
    for c in range(ncoef):
        if r >= M.rows:
            break
        p = next((i for i in range(r, M.rows) if rows[i][c] != 0), None)
        if p is None:
            continue
        if p != r:
            rows[r], rows[p] = rows[p], rows[r]
            steps.append(f"tukar {rr(r)} dan {rr(p)}")
        pivots.append(c)
        for i in range(r + 1, M.rows):
            if rows[i][c] != 0:
                f = rows[i][c] / rows[r][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
                if f == -1:
                    steps.append(f"{rr(i)} + {rr(r)}")
                elif f == 1:
                    steps.append(f"{rr(i)} − {rr(r)}")
                else:
                    tanda = "−" if f > 0 else "+"
                    steps.append(f"{rr(i)} {tanda} {txt(abs(f))}·{rr(r)}")
        r += 1
    return sp.Matrix(rows), steps, pivots


def lu_pivot(M):
    """PA = LU. Baris hanya ditukar kalau pivotnya nol."""
    n = M.rows
    U, L, perm, log = M.copy(), sp.eye(n), list(range(n)), []
    for k in range(n):
        p = next((i for i in range(k, n) if U[i, k] != 0), None)
        if p is None:
            log.append(f"Pivot ke-{k + 1} bernilai 0 dan tidak ada baris di bawahnya "
                       f"yang bisa ditukar, jadi pivot ke-{k + 1} tetap 0.")
            continue
        if p != k:
            log.append(f"Pivot ke-{k + 1} bernilai 0, tukar baris {k + 1} dan {p + 1}.")
            rk, rp = list(U.row(k)), list(U.row(p))
            for j in range(n):
                U[k, j], U[p, j] = rp[j], rk[j]
            for j in range(k):
                L[k, j], L[p, j] = L[p, j], L[k, j]
            perm[k], perm[p] = perm[p], perm[k]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            for j in range(n):
                U[i, j] = U[i, j] - L[i, k] * U[k, j]
    P = sp.zeros(n, n)
    for i, pi in enumerate(perm):
        P[i, pi] = 1
    return P, L, U, log


def csr(M):
    vals, cols, ptr = [], [], [0]
    for i in range(M.rows):
        for j in range(M.cols):
            if M[i, j] != 0:
                vals.append(M[i, j])
                cols.append(j)
        ptr.append(len(vals))
    return vals, cols, ptr


# =====================================================================
# HITUNGAN YANG DI-CACHE (tidak bergantung pada b)
# =====================================================================
@st.cache_resource(show_spinner="Menghitung nilai eigen ...")
def eigen_data():
    lam = sp.Symbol("lambda")
    cp = sp.expand(A.charpoly(lam).as_expr())
    fac = sp.factor(cp)
    mentah = []
    for val, _m, vecs in A.eigenvects():
        v = vecs[0]
        if v[3] != 0:
            v = v / v[3]
        v = v.applyfunc(lambda e: sp.radsimp(sp.simplify(e)))
        mentah.append((sp.simplify(val), v))
    target = [sp.Integer(0), sp.Integer(1), sp.sqrt(2), -sp.sqrt(2)]
    urut = []
    for t in target:
        for val, v in mentah:
            if sp.simplify(val - t) == 0:
                urut.append((t, v))
                break
    if len(urut) != 4:
        urut = sorted(mentah, key=lambda it: -float(it[0]))
    P = sp.Matrix.hstack(*[v for _, v in urut])
    D = sp.diag(*[val for val, _ in urut])
    AtA = A.T * A
    sv = []
    for ev, mult in AtA.eigenvals().items():
        sv += [sp.sqrt(ev)] * int(mult)
    sv = sorted(sv, key=lambda s: -float(s))
    return {"cp": cp, "fac": fac, "pairs": urut, "P": P, "D": D,
            "AtA": AtA, "sv": sv, "pinv": A.pinv()}


@st.cache_resource
def null_basis():
    ns = A.nullspace()[0]
    return ns / ns[3]


# =====================================================================
# ANALISIS SISTEM A x = b
# =====================================================================
def analisis(b):
    n = null_basis()
    rA = A.rank()
    rAb = A.row_join(b).rank()
    hasil = {"rA": rA, "rAb": rAb, "n": n, "konsisten": rA == rAb,
             "p": None, "lo": None, "hi": None, "tstar": None}
    if hasil["konsisten"]:
        sol, _ = A[:, :3].gauss_jordan_solve(b)      # x4 = 0 (variabel bebas)
        p = sol.col_join(sp.Matrix([0]))
        lo, hi = -sp.oo, sp.oo
        for pi, ni in zip(p, n):
            if ni > 0:
                lo = max(lo, -pi / ni)
            elif ni < 0:
                hi = min(hi, -pi / ni)
        tstar = -sum(ni * pi for ni, pi in zip(n, p)) / sum(ni ** 2 for ni in n)
        hasil.update(p=p, lo=lo, hi=hi, tstar=tstar)
    return hasil


def kuadrat_terkecil(b):
    x = eigen_data()["pinv"] * b
    r = b - A * x
    return x, r


# =====================================================================
# KOMPONEN TAMPILAN
# =====================================================================
def pipe_dot(masuk, keluar, x=None):
    d = ["digraph G {", "rankdir=LR;", 'bgcolor="transparent";',
         'node [shape=circle, style=filled, fillcolor="#dbeafe", color="#1d4ed8", '
         'fontname="Helvetica", fontsize=16, width=0.6, fixedsize=true];',
         'edge [fontname="Helvetica", fontsize=12];']
    for i, nm in enumerate(NODES):
        d.append(f"{nm};")
        if masuk[i] != 0:
            d.append(f'in{nm} [shape=plaintext, style="solid", fixedsize=false, width=0, '
                     f'label="masuk {txt(masuk[i])}", fontcolor="#15803d"]; '
                     f'in{nm} -> {nm} [color="#15803d", style=dashed];')
        if keluar[i] != 0:
            d.append(f'out{nm} [shape=plaintext, style="solid", fixedsize=false, width=0, '
                     f'label="keluar {txt(keluar[i])}", fontcolor="#b91c1c"]; '
                     f'{nm} -> out{nm} [color="#b91c1c", style=dashed];')
    for j, (s, t) in enumerate(EDGES):
        lab = f"x{SUB[j]}" + (f" = {txt(x[j])}" if x is not None else "")
        d.append(f'{s} -> {t} [label="{lab}", penwidth=2, color="#1d4ed8"];')
    d.append("}")
    return "\n".join(d)


def flow_explorer(key, p, n, lo, hi, tstar):
    """Slider t + grafik batang debit tiap pipa. Mengembalikan (t, x)."""
    layak = lo <= hi
    if not layak:
        st.warning("Tidak ada nilai t yang membuat semua debit ≥ 0 untuk data ini. "
                   "Ada pipa yang pasti bernilai negatif (arah aliran sebenarnya berlawanan "
                   "dengan arah pipa).")
        lo_f, hi_f = -1000.0, 1000.0
    else:
        lo_f, hi_f = float(lo), float(hi)
    if hi_f - lo_f < 1e-9:
        t = sp.Rational(str(round(lo_f, 6)))
        st.info(f"Hanya ada satu nilai t yang mungkin: t = {txt(t)}.")
    else:
        default = min(max(float(tstar), lo_f), hi_f)
        tv = st.slider("t = debit lewat jalur bypass A → D → B → C (liter/menit)",
                       lo_f, hi_f, default, step=1.0, key=f"{key}_{lo_f}_{hi_f}")
        t = sp.Rational(str(round(tv, 6)))
    x = p + t * null_basis()
    df = pd.DataFrame({"Debit (liter/menit)": [float(v) for v in x]}, index=PIPES)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.bar_chart(df)
    with c2:
        st.dataframe(pd.DataFrame({"Pipa": PIPES, "Debit": [txt(v) for v in x]}),
                     hide_index=True)
        if any(v < 0 for v in x):
            st.error("Ada debit negatif: tidak mungkin untuk pipa satu arah.")
    return t, x


# =====================================================================
# SIDEBAR: DATA MASUK / KELUAR
# =====================================================================
for nm, (i0, o0) in DEFAULTS.items():
    st.session_state.setdefault(f"in_{nm}", i0)
    st.session_state.setdefault(f"out_{nm}", o0)


def reset_data():
    for nm, (i0, o0) in DEFAULTS.items():
        st.session_state[f"in_{nm}"] = i0
        st.session_state[f"out_{nm}"] = o0


with st.sidebar:
    st.header("💧 Data masuk dan keluar")
    st.caption("Debit dari/ke luar jaringan (liter per menit). Ubah angkanya, "
               "semua tab ikut berubah.")
    for nm in NODES:
        st.markdown(f"**Titik {nm}**")
        c1, c2 = st.columns(2)
        c1.number_input("Masuk", min_value=0.0, step=10.0, format="%g", key=f"in_{nm}")
        c2.number_input("Keluar", min_value=0.0, step=10.0, format="%g", key=f"out_{nm}")
    st.button("↺ Kembalikan ke data PPT", on_click=reset_data)

masuk = [num(st.session_state[f"in_{nm}"]) for nm in NODES]
keluar = [num(st.session_state[f"out_{nm}"]) for nm in NODES]
b = sp.Matrix([m - k for m, k in zip(masuk, keluar)])
info = analisis(b)
n_vec = info["n"]
E = eigen_data()

with st.sidebar:
    st.divider()
    st.caption("b = masuk − keluar tiap titik.")
    st.latex("b=" + bmat(b))

st.title("Analisis Aliran Air pada Jaringan Pipa di Sekitar Taman Kota")
st.caption("Penerapan Sistem Persamaan Linear dan Konsep Aljabar Matriks · "
           "Portofolio Aljabar Matriks · S1 Kecerdasan Artifisial, Universitas Negeri Surabaya")

tabs = st.tabs([
    "📊 Dashboard",
    "1 · Dependensi Kolom",
    "2 · Konsistensi & Ruang Null",
    "3 · Ortogonalitas & Norma Minimum",
    "4 · Kuadrat Terkecil",
    "5 · Eigen & Diagonalisasi",
    "6 · Transformasi Linier",
    "7 · LU, Singular & Sparsitas",
])


# =====================================================================
# DASHBOARD
# =====================================================================
with tabs[0]:
    st.subheader("Sistem persamaan dan ringkasan")
    xs = sp.Matrix(sp.symbols("x1:5"))
    st.latex(bmat(A) + bmat(xs) + "=" + bmat(b) + r"\qquad (A\,x=b)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rank A", info["rA"])
    m2.metric("Rank [A | b]", info["rAb"])
    m3.metric("Status sistem", "Konsisten ✅" if info["konsisten"] else "Tidak konsisten ⚠️")
    m4.metric("Total masuk / keluar", f"{txt(sum(masuk))} / {txt(sum(keluar))}")

    if info["konsisten"]:
        st.success("rank A = rank [A | b], jadi sistem punya solusi (air masuk = air keluar).")
    else:
        st.warning("rank [A | b] > rank A, jadi tidak ada solusi yang pas. "
                   "Total air masuk ≠ total air keluar. Yang bisa dicari: solusi kuadrat terkecil.")

    st.divider()
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Diagram jaringan pipa")
        dot_slot = st.empty()
    with right:
        st.subheader("Debit tiap pipa")
        if info["konsisten"]:
            t_d, x_d = flow_explorer("t_dash", info["p"], n_vec, info["lo"], info["hi"],
                                     info["tstar"])
        else:
            x_d, r_d = kuadrat_terkecil(b)
            st.caption("Karena data tidak seimbang, ditampilkan solusi kuadrat terkecil "
                       "(norma minimum).")
            st.bar_chart(pd.DataFrame({"Debit (liter/menit)": [float(v) for v in x_d]},
                                      index=PIPES))
    dot_slot.graphviz_chart(pipe_dot(masuk, keluar, x_d))

    st.divider()
    st.subheader("Solusi yang dipilih")
    if info["konsisten"]:
        xmin = info["p"] + info["tstar"] * n_vec
        st.markdown("**Solusi norma minimum** (Tugas 3): "
                    f"x = {vtxt(xmin)} dengan t = {txt(info['tstar'])}")
        if info["lo"] <= info["tstar"] <= info["hi"]:
            st.caption("Semua debit ≥ 0, jadi solusi ini layak secara fisik.")
        else:
            st.caption("Ada debit negatif pada solusi ini, jadi tidak layak untuk pipa satu arah.")
    else:
        xl, rl = kuadrat_terkecil(b)
        st.markdown(f"**Solusi kuadrat terkecil** (Tugas 4): x = {vtxt(xl)}")
        st.markdown(f"Residual r = {vtxt(rl)}, panjang ‖r‖ = "
                    f"{txt(sp.sqrt(sum(e ** 2 for e in rl)))}")

    st.divider()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Ruang null**")
        st.latex(r"\text{basis}=" + bmat(n_vec) + r",\; \dim=1")
    with c2:
        st.markdown("**Nilai eigen**")
        st.latex(",\\; ".join(tex(v) for v, _ in E["pairs"]))
    with c3:
        st.markdown("**Nilai singular**")
        st.latex(",\\; ".join(tex(s) for s in E["sv"]))


# =====================================================================
# TUGAS 1 - DEPENDENSI KOLOM
# =====================================================================
with tabs[1]:
    st.subheader("Tugas 1 · Dependensi Kolom")
    st.markdown("Kolom-kolom A dianggap vektor K₁ … K₄. Mencari c yang membuat "
                "c₁K₁ + c₂K₂ + c₃K₃ + c₄K₄ = 0 sama saja dengan menyelesaikan **A c = 0**, "
                "jadi cukup dilakukan OBE pada A.")
    cs = st.columns(4)
    for j, c in enumerate(cs):
        c.latex(f"K_{j + 1}=" + bmat(A[:, j]))

    ref, steps, piv = obe(A)
    st.markdown("**OBE:** " + (", ".join(steps) if steps else "tidak perlu"))
    st.latex(r"A \;\xrightarrow{\text{OBE}}\; " + bmat(ref))

    bebas = [j for j in range(4) if j not in piv]
    st.markdown(f"Pivot ada di kolom {', '.join(str(j + 1) for j in piv)}; "
                f"kolom {', '.join(str(j + 1) for j in bebas) or '-'} tanpa pivot, "
                "sehingga kolom-kolom A **bergantung linier**.")
    c = n_vec
    st.latex(lincomb_tex(list(c)) + "=0 \\quad\\Rightarrow\\quad c=" + bmat(c))
    st.markdown(f"Rank = **{len(piv)}**, basis ruang kolom = "
                f"{', '.join('K' + SUB[j] for j in piv)}, dimensi = **{len(piv)}**.")

    with st.expander("Bentuk eselon tereduksi (RREF)"):
        st.latex(r"\mathrm{RREF}(A)=" + bmat(A.rref()[0]))
    with st.expander("Coba koefisien c sendiri"):
        cc = st.columns(4)
        cv = [num(cc[j].number_input(f"c{SUB[j]}", value=float(c[j]), step=1.0, format="%g",
                                     key=f"t1_c{j}")) for j in range(4)]
        hasil = A * sp.Matrix(cv)
        st.latex(lincomb_tex(cv) + "=" + bmat(hasil))
        if hasil.is_zero_matrix and any(v != 0 for v in cv):
            st.success("Kombinasi nol dengan koefisien tidak semuanya nol, jadi kolom bergantung linier.")
        elif hasil.is_zero_matrix:
            st.info("Semua c nol memang selalu menghasilkan 0 (solusi trivial).")
        else:
            st.error("Hasilnya bukan vektor nol, jadi c ini bukan relasi dependensi.")


# =====================================================================
# TUGAS 2 - KONSISTENSI, SOLUSI UMUM, RUANG NULL
# =====================================================================
with tabs[2]:
    st.subheader("Tugas 2 · Konsistensi, Solusi Umum, dan Ruang Null")
    st.markdown("Sistem punya solusi jika **rank A = rank [A | b]**.")
    Ab = A.row_join(b)
    refb, stepsb, pivb = obe(Ab, ncoef=4)
    st.markdown("**OBE pada [A | b]:** " + (", ".join(stepsb) if stepsb else "tidak perlu"))
    st.latex(r"[A\,|\,b] \;\xrightarrow{\text{OBE}}\; " + bmat(refb))
    st.markdown(f"rank A = **{info['rA']}**, rank [A | b] = **{info['rAb']}**.")
    st.markdown(f"Syarat umum konsisten: b₁ + b₂ + b₃ + b₄ = 0, artinya total masuk = total keluar. "
                f"Di sini total masuk = **{txt(sum(masuk))}**, total keluar = **{txt(sum(keluar))}**, "
                f"jumlah b = **{txt(sum(b))}**.")

    if not info["konsisten"]:
        st.error("Sistem tidak konsisten (ada baris 0 = bilangan tak nol). Tidak ada solusi pas; "
                 "lihat Tugas 4 untuk solusi kuadrat terkecil.")
    else:
        st.success("Sistem konsisten.")
        p = info["p"]
        st.markdown(f"Variabel bebas = 4 − {info['rA']} = **1**. Misalkan x₄ = t.")
        komp = ", ".join(lin_expr(pi, ni) for pi, ni in zip(p, n_vec))
        st.latex(f"x=({komp})=" + bmat(p) + "+t" + bmat(n_vec))

        st.markdown("#### Ruang null dan maknanya")
        st.latex(r"\text{basis ruang null}=" + bmat(n_vec) + r",\quad \dim = 1")
        st.markdown("Artinya sebanyak **t liter per menit** air dialirkan lewat jalur "
                    "**A → D → B → C** (pipa bypass), bukan lewat pipa langsung A → C, "
                    "dan keseimbangan di semua titik tetap terjaga.")
        lo, hi = info["lo"], info["hi"]
        ketidak = [f"{lin_expr(pi, ni)} \\ge 0" for pi, ni in zip(p, n_vec)]
        st.markdown("Debit tidak boleh negatif (pipa satu arah):")
        st.latex(r",\quad ".join(f"x_{j + 1}: " + s for j, s in enumerate(ketidak)))
        if lo <= hi:
            st.latex(f"{tex(lo)} \\le t \\le {tex(hi)}")
        else:
            st.warning("Tidak ada t yang memenuhi semua syarat debit ≥ 0.")

        st.markdown("#### Contoh nilai t")
        if lo <= hi:
            ts = sorted({lo, info["tstar"] if lo <= info["tstar"] <= hi else lo, hi})
            baris = []
            for tv in ts:
                xv = p + tv * n_vec
                baris.append([txt(tv)] + [txt(v) for v in xv])
            st.dataframe(pd.DataFrame(baris, columns=["t", "x₁", "x₂", "x₃", "x₄"]),
                         hide_index=True)
            st.caption("t = batas bawah berarti tidak ada air lewat D; "
                       "t = batas atas berarti semua air dari A lewat D (untuk data PPT).")
        st.markdown("#### Atur t sendiri")
        flow_explorer("t_t2", p, n_vec, lo, hi, info["tstar"])


# =====================================================================
# TUGAS 3 - ORTOGONALITAS DAN NORMA MINIMUM
# =====================================================================
with tabs[3]:
    st.subheader("Tugas 3 · Ortogonalitas dan Norma Minimum")
    v = n_vec
    st.markdown("Vektor yang tegak lurus semua baris A adalah vektor di ruang null:")
    st.latex("v=" + bmat(v))
    dot = []
    for i in range(4):
        row = A.row(i)
        dot.append([f"Baris {i + 1}", vtxt(row), txt((row * v)[0])])
    st.dataframe(pd.DataFrame(dot, columns=["Baris A", "Vektor baris", "Hasil kali titik dengan v"]),
                 hide_index=True)
    st.caption("Semua hasil kali titik = 0, jadi v tegak lurus semua baris A.")

    st.markdown("#### Solusi dengan norma terkecil")
    if not info["konsisten"]:
        st.warning("Sistem tidak konsisten, jadi solusi norma minimum untuk A x = b tidak ada. "
                   "Lihat Tugas 4 (kuadrat terkecil).")
    else:
        p = info["p"]
        parts = []
        for pi, ni in zip(p, v):
            e = lin_expr(pi, ni)
            parts.append(f"({e})^2" if (pi != 0 and ni != 0) or e.startswith("-") else f"{e}^2")
        st.latex("f(t)=\\|x(t)\\|^2=" + " + ".join(parts))
        a_koef = 2 * sum(ni ** 2 for ni in v)
        b_koef = 2 * sum(ni * pi for ni, pi in zip(v, p))
        tstar = info["tstar"]
        st.latex(f"f'(t)={tex(a_koef)}t {'-' if b_koef < 0 else '+'} {tex(abs(b_koef))}=0"
                 f"\\;\\Rightarrow\\; t={tex(tstar)}")
        xmin = p + tstar * v
        fmin = sum(e ** 2 for e in xmin)
        st.latex("x_{\\min}=" + bmat(xmin) + r",\quad \|x_{\min}\|=" +
                 tex(sp.sqrt(fmin)) + r"\approx " + f"{float(sp.sqrt(fmin)):.1f}".replace(".", "{,}"))
        st.markdown(f"Cek tegak lurus ruang null: x_min · v = **{txt(sum(a * c for a, c in zip(xmin, v)))}** "
                    "(solusi norma minimum selalu tegak lurus ruang null).")
        if info["lo"] <= tstar <= info["hi"]:
            st.success("Semua komponen ≥ 0, jadi solusi ini layak secara fisik.")
        else:
            st.warning("Ada komponen negatif, jadi solusi norma minimum ini tidak layak untuk pipa satu arah.")

        lo_g = float(info["lo"]) if info["lo"] <= info["hi"] else float(tstar) - 100
        hi_g = float(info["hi"]) if info["lo"] <= info["hi"] else float(tstar) + 100
        ts = np.linspace(lo_g, hi_g, 101)
        pf = [float(e) for e in p]
        nf = [float(e) for e in v]
        fv = [sum((pf[i] + nf[i] * t) ** 2 for i in range(4)) for t in ts]
        st.markdown("Grafik f(t); titik terendah ada di t = " + txt(tstar) + ":")
        st.line_chart(pd.DataFrame({"f(t)": fv}, index=np.round(ts, 2)))


# =====================================================================
# TUGAS 4 - KUADRAT TERKECIL
# =====================================================================
with tabs[4]:
    st.subheader("Tugas 4 · Kuadrat Terkecil")
    pilihan = st.radio("Data yang dipakai", ["Contoh PPT (debit keluar di D diubah)", "Data dari sidebar"],
                       horizontal=True)
    if pilihan.startswith("Contoh"):
        kD = st.number_input("Debit keluar di titik D (liter/menit)", min_value=0.0, value=100.0,
                             step=10.0, format="%g", key="t4_outD")
        b4 = sp.Matrix([500, 200, -700, 200 - num(kD)])
    else:
        b4 = b
    st.latex("b=" + bmat(b4))
    rA4, rAb4 = A.rank(), A.row_join(b4).rank()
    st.markdown(f"Total masuk = {txt(sum(m for m in b4 if m > 0))} dan jumlah b = {txt(sum(b4))}. "
                f"rank A = **{rA4}**, rank [A | b] = **{rAb4}**.")
    if rAb4 > rA4:
        st.warning("rank [A | b] > rank A, jadi tidak ada solusi yang pas. Dicari x yang "
                   "meminimalkan ‖b − A x‖.")
    else:
        st.info("Sistem ini sebenarnya konsisten, jadi solusi kuadrat terkecil sama dengan solusi "
                "norma minimum dan residualnya 0.")
    st.markdown("Dipakai **persamaan normal**: AᵀA x = Aᵀb")
    AtA, Atb = E["AtA"], A.T * b4
    c1, c2 = st.columns(2)
    c1.latex(r"A^TA=" + bmat(AtA))
    c2.latex(r"A^Tb=" + bmat(Atb))
    st.caption("AtA singular (rank 3), jadi persamaan normal punya tak hingga solusi. "
               "Diambil yang bernorma minimum (pakai pseudoinvers).")
    x4, r4 = kuadrat_terkecil(b4)
    cek = (AtA * x4 - Atb).is_zero_matrix
    st.latex("x=" + bmat(x4) + (r"\quad \checkmark\ A^TAx=A^Tb" if cek else ""))
    st.latex("r=b-Ax=" + bmat(r4) + r",\quad \|r\|=" + tex(sp.sqrt(sum(e ** 2 for e in r4))))
    st.markdown(f"Cek: Aᵀr = **{vtxt(A.T * r4)}** (residual tegak lurus ruang kolom A).")
    kom = ", ".join(lin_expr(xv, nv, "s") for xv, nv in zip(x4, n_vec))
    st.markdown("Semua solusi kuadrat terkecil:")
    st.latex(f"x=({kom})")
    st.bar_chart(pd.DataFrame({"Debit (liter/menit)": [float(e) for e in x4]}, index=PIPES))


# =====================================================================
# TUGAS 5 - NILAI & VEKTOR EIGEN, DIAGONALISASI
# =====================================================================
with tabs[5]:
    st.subheader("Tugas 5 · Nilai dan Vektor Eigen, Diagonalisasi")
    st.markdown("Nilai eigen dicari dari det(A − λI) = 0.")
    st.latex(r"\det(A-\lambda I)=" + sp.latex(E["cp"]) + "=" + sp.latex(E["fac"]) + "=0")
    nilai = [v for v, _ in E["pairs"]]
    st.latex(r"\lambda=" + ",\\; ".join(tex(v) for v in nilai))
    st.markdown(f"Cek trace: {' + '.join(txt(v) for v in nilai).replace('+ -', '− ')} = **{txt(sum(nilai))}** "
                f"= trace A = **{txt(A.trace())}**. Cek determinan: hasil kali nilai eigen = "
                f"**{txt(sp.simplify(sp.Mul(*nilai)))}** = det A = **{txt(A.det())}**.")
    st.markdown("**Vektor eigen** (diskalakan agar komponen terakhir = 1):")
    for val, vec in E["pairs"]:
        ok = sp.simplify(A * vec - val * vec).is_zero_matrix
        st.latex(r"\lambda=" + tex(val) + r":\quad v=" + bmat(vec) +
                 (r"\quad \checkmark\ Av=\lambda v" if ok else r"\quad \times"))

    st.markdown("#### Diagonalisasi")
    st.markdown("Ada 4 nilai eigen berbeda, jadi 4 vektor eigennya bebas linier dan "
                "A bisa didiagonalisasi: **A = P D P⁻¹** (kolom P = vektor eigen, diagonal D = nilai eigen).")
    c1, c2 = st.columns([3, 2])
    c1.latex("P=" + bmat(E["P"]))
    c2.latex("D=" + bmat(E["D"]))
    Pn = np.array(E["P"].evalf().tolist(), dtype=float)
    Dn = np.array(E["D"].evalf().tolist(), dtype=float)
    An = np.array(A.tolist(), dtype=float)
    err = np.abs(Pn @ Dn @ np.linalg.inv(Pn) - An).max()
    st.markdown(f"det P ≈ {np.linalg.det(Pn):.4f} (tidak nol, P punya invers). "
                f"Selisih terbesar |P D P⁻¹ − A| ≈ {err:.1e}.")
    st.markdown("Nilai eigen 0 menunjukkan **A tidak punya invers**.")

    st.markdown("#### Pangkat A lewat diagonalisasi")
    k = st.number_input("Pangkat k", min_value=1, max_value=30, value=3, step=1, key="t5_k")
    Ak = Pn @ np.diag(np.diag(Dn) ** int(k)) @ np.linalg.inv(Pn)
    direct = np.linalg.matrix_power(An, int(k))
    st.latex(f"A^{{{int(k)}}}=P D^{{{int(k)}}} P^{{-1}}")
    st.dataframe(pd.DataFrame(np.round(Ak, 4), columns=[f"kolom {j + 1}" for j in range(4)]),
                 hide_index=True)
    st.caption(f"Cocok dengan perkalian langsung A × A × … (selisih terbesar {np.abs(Ak - direct).max():.1e}).")


# =====================================================================
# TUGAS 6 - TRANSFORMASI LINIER
# =====================================================================
with tabs[6]:
    st.subheader("Tugas 6 · Transformasi Linier")
    st.markdown("Pemetaan **T(x) = A x**: dari debit 4 pipa (x ∈ ℝ⁴) menjadi selisih "
                "keluar−masuk di 4 titik sambungan (b ∈ ℝ⁴).")
    ref6, _, piv6 = obe(A)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Kernel** = ruang null")
        st.latex(r"\ker T=\{s" + bmat(n_vec) + r"\},\quad \text{nullity}=1")
    with c2:
        st.markdown("**Range** = ruang kolom A")
        st.latex(r"\text{basis}=" + ",\\;".join(f"K_{j + 1}" for j in piv6) +
                 f",\\quad \\text{{rank}}={len(piv6)}")
    st.markdown("Range berisi semua b yang jumlah komponennya 0 (sama dengan syarat konsisten di Tugas 2).")
    st.latex(f"\\text{{rank-nullity: }} {len(piv6)} + {4 - len(piv6)} = 4 = \\text{{jumlah kolom }}A")

    st.markdown("#### Coba T(x)")
    cx = st.columns(4)
    awal = [500.0, 0.0, 200.0, 0.0]
    xin = sp.Matrix([num(cx[j].number_input(f"x{SUB[j]}", value=awal[j], step=10.0, format="%g",
                                            key=f"t6_x{j}")) for j in range(4)])
    out = A * xin
    st.latex("T(x)=Ax=" + bmat(A) + bmat(xin) + "=" + bmat(out))
    st.markdown(f"Jumlah komponen hasil = **{txt(sum(out))}** "
                "(selalu 0, karena T(x) pasti berada di range).")
    st.markdown("#### Apakah b dari sidebar ada di range?")
    if sum(b) == 0:
        st.success("Jumlah b = 0, jadi b ∈ range T: ada debit pipa yang menghasilkan b tersebut.")
    else:
        st.warning(f"Jumlah b = {txt(sum(b))} ≠ 0, jadi b ∉ range T: tidak ada debit pipa yang menghasilkan b.")


# =====================================================================
# TUGAS 7 - LU, SINGULAR, SPARSITAS
# =====================================================================
with tabs[7]:
    st.subheader("Tugas 7 · Dekomposisi LU, Nilai Singular, dan Sparsitas")
    st.markdown("#### Dekomposisi LU")
    P7, L7, U7, log = lu_pivot(A)
    for s in log:
        st.markdown("- " + s)
    st.latex("P=" + bmat(P7))
    c1, c2 = st.columns(2)
    c1.latex("L=" + bmat(L7))
    c2.latex("U=" + bmat(U7))
    ok = (P7 * A - L7 * U7).is_zero_matrix
    st.latex("PA=" + bmat(P7 * A) + "=" + ("LU" if ok else r"\neq LU"))
    diag = [U7[i, i] for i in range(4)]
    st.markdown(f"Diagonal U (pivot): {vtxt(diag)}. Banyak pivot tak nol = "
                f"**{sum(1 for d in diag if d != 0)}** = rank A.")

    st.markdown("#### Nilai singular dan pseudoinvers")
    st.markdown("Nilai singular = akar nilai eigen dari AᵀA.")
    st.latex(r"\sigma=" + ",\\; ".join(tex(s) for s in E["sv"]))
    sv_np = np.linalg.svd(np.array(A.tolist(), dtype=float), compute_uv=False)
    st.caption("Cek numerik (numpy SVD): " + ", ".join(f"{s:.4f}" for s in sv_np) +
               f". Ada {sum(1 for s in E['sv'] if s == 0)} nilai singular 0, cocok dengan rank {A.rank()}.")
    st.latex(r"A^{+}=" + bmat(E["pinv"]))
    xpb = E["pinv"] * b
    st.latex(r"A^{+}b=" + bmat(xpb))
    if info["konsisten"]:
        st.markdown("Karena sistem konsisten, A⁺b sama dengan **solusi norma minimum** di Tugas 3.")
    else:
        st.markdown("Karena sistem tidak konsisten, A⁺b sama dengan **solusi kuadrat terkecil** di Tugas 4.")

    st.markdown("#### Sparsitas")
    nnz = sum(1 for e in A if e != 0)
    st.markdown(f"{nnz} dari {A.rows * A.cols} elemen tidak nol, jadi "
                f"**{100 * (A.rows * A.cols - nnz) // (A.rows * A.cols)}%** elemen bernilai nol.")
    vals, cols_, ptr = csr(A)
    st.markdown("Format sparse **CSR**:")
    st.dataframe(pd.DataFrame({
        "Larik": ["nilai", "indeks kolom", "penunjuk baris"],
        "Isi": [vtxt(vals), vtxt(cols_), vtxt(ptr)],
        "Jumlah": [len(vals), len(cols_), len(ptr)],
    }), hide_index=True)
    st.caption(f"CSR menyimpan {len(vals) + len(cols_) + len(ptr)} angka, matriks penuh {A.rows * A.cols} angka. "
               "Untuk matriks sekecil ini belum hemat, tetapi untuk jaringan pipa yang besar sangat berguna.")
