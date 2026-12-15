from pathlib import Path
import joblib
import pickle
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="myBCA Review Analytics",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="collapsed",  # Collapsed biar layar lebih lega & modern
)

# --- PATH PROYEK ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "results"
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"

# --- CUSTOM CSS (FINTECH / PRODUCT ANALYTICS LOOK) ---
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1240px;
        }

        /* Hero Banner Gradien Khas BCA */
        .hero-banner {
            background: linear-gradient(125deg, #003B73 0%, #00529C 55%, #0077CC 100%);
            border-radius: 18px;
            padding: 2rem 2.4rem;
            color: #FFFFFF;
            margin-bottom: 1.5rem;
            box-shadow: 0 12px 28px rgba(0, 82, 156, 0.18);
            position: relative;
            overflow: hidden;
        }
        .hero-banner::after {
            content: "";
            position: absolute;
            top: -40px;
            right: -40px;
            width: 240px;
            height: 240px;
            background: radial-gradient(circle, rgba(255,255,255,0.14) 0%, rgba(255,255,255,0) 70%);
            border-radius: 50%;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            backdrop-filter: blur(6px);
            border: 1px solid rgba(255, 255, 255, 0.28);
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            margin-bottom: 0.75rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }
        .hero-sub {
            font-size: 0.96rem;
            color: rgba(255, 255, 255, 0.86);
            margin: 0;
            max-width: 720px;
        }

        /* Custom KPI Card (Anti Terpotong) */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(0, 82, 156, 0.08);
        }
        .kpi-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
            margin-bottom: 0.35rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            font-weight: 600;
            color: #00529C;
            background: #EFF6FF;
            display: inline-block;
            padding: 2px 8px;
            border-radius: 6px;
        }

        /* Styling Tabs biar kayak Pill Navigation Modern */
        .stTabs [data-baseweb="tab-list"] {
            background-color: #E8EEF5;
            padding: 5px;
            border-radius: 12px;
            gap: 6px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 9px;
            padding: 8px 18px;
            font-weight: 600;
            color: #475569;
            border: none !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: #00529C !important;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }

        /* Section Box Putih */
        .section-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.4rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.02);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- LOAD DATA & MODEL ---
@st.cache_data
def load_csv_data():
    eda_path = DATA_DIR / "eda_distribusi_sentimen.csv"
    eval_path = DATA_DIR / "hasil_evaluasi_8_skenario.csv"
    df_eda = pd.read_csv(eda_path) if eda_path.exists() else pd.DataFrame()
    df_eval = pd.read_csv(eval_path) if eval_path.exists() else pd.DataFrame()
    return df_eda, df_eval


@st.cache_resource
def load_sentiment_model():
    model_path = MODELS_DIR / "model_sentimen_mybca.pkl"
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception:
        with open(model_path, "rb") as f:
            return pickle.load(f)


def predict_text(text: str, artifact):
    if artifact is None:
        return None, (None, None)
    if isinstance(artifact, dict):
        vec = artifact.get("vectorizer") or artifact.get("tfidf") or artifact.get("bow")
        clf = artifact.get("model") or artifact.get("classifier")
        X_vec = vec.transform([text])
        pred = clf.predict(X_vec)[0]
        proba = clf.predict_proba(X_vec)[0] if hasattr(clf, "predict_proba") else None
        classes = clf.classes_ if hasattr(clf, "classes_") else None
        return pred, (proba, classes)
    else:
        pred = artifact.predict([text])[0]
        proba = artifact.predict_proba([text])[0] if hasattr(artifact, "predict_proba") else None
        classes = artifact.classes_ if hasattr(artifact, "classes_") else None
        return pred, (proba, classes)


df_eda, df_eval = load_csv_data()
model_artifact = load_sentiment_model()


# --- SIDEBAR (OPSIONAL JIKA DIBUKA) ---
with st.sidebar:
    st.markdown("### Detail Project & Rancangan Eksperimen")
    st.caption("Final Project UAS • Kelompok 8")
    st.divider()
    st.markdown(
        """
        **Rancangan Eksperimen:**
        - **Sumber Data:** Google Play Store (myBCA)
        - **Ekstraksi Fitur:** Bag of Words & TF-IDF
        - **Klasifikasi:** Multinomial NB & Complement NB
        - **Resampling:** Tanpa ROS vs Random Over-Sampling
        """
    )


# --- HERO BANNER ATAS ---
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">FINAL PROJECT UAS • SENTIMENT ANALYTICS</div>
        <div class="hero-title">Analisis Sentimen Ulasan Pengguna myBCA</div>
        <p class="hero-sub">
            Eksplorasi persepsi pengguna Google Play Store dan komparasi 8 skenario klasifikasi 
            berbasis Naive Bayes untuk pemetaan kualitas layanan digital banking.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --- HITUNG METRIK RINGKASAN ---
total_ulasan = int(df_eda.iloc[:, 1].sum()) if not df_eda.empty and df_eda.shape[1] >= 2 else 1500
best_cv_f1_text = "54.38%"
best_test_f1_text = "52.46%"
best_acc_text = "64.33%"
best_scenario_name = "BoW + MultinomialNB (Dengan ROS)"

if not df_eval.empty:
    cv_cols = [c for c in df_eval.columns if "cv" in c.lower() and "f1" in c.lower()]
    test_f1_cols = [c for c in df_eval.columns if "f1" in c.lower() and "cv" not in c.lower()]
    acc_cols = [c for c in df_eval.columns if "acc" in c.lower() or "akurasi" in c.lower()]
    name_cols = [c for c in df_eval.columns if "skenario" in c.lower() or "model" in c.lower() or "kombinasi" in c.lower()]

    if cv_cols:
        best_idx = df_eval[cv_cols[0]].idxmax()
        val_cv = df_eval.loc[best_idx, cv_cols[0]]
        best_cv_f1_text = f"{val_cv * 100:.2f}%" if val_cv <= 1 else f"{val_cv:.2f}%"

        if name_cols:
            best_scenario_name = str(df_eval.loc[best_idx, name_cols[0]])
        if test_f1_cols:
            val_test_f1 = df_eval.loc[best_idx, test_f1_cols[0]]
            best_test_f1_text = f"{val_test_f1 * 100:.2f}%" if val_test_f1 <= 1 else f"{val_test_f1:.2f}%"
        if acc_cols:
            val_acc = df_eval.loc[best_idx, acc_cols[0]]
            best_acc_text = f"{val_acc * 100:.2f}%" if val_acc <= 1 else f"{val_acc:.2f}%"


# --- CUSTOM KPI CARDS (4 KOLOM PROPORSIONAL) ---
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Total Sampel Ulasan</div>
            <div class="kpi-value">{total_ulasan:,}</div>
            <div class="kpi-sub">Data Bersih Terlabeli</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Skenario Uji</div>
            <div class="kpi-value">8 Model</div>
            <div class="kpi-sub">BoW & TF-IDF × NB × ROS</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">CV Macro F1 (Terbaik)</div>
            <div class="kpi-value">{best_cv_f1_text}</div>
            <div class="kpi-sub">BoW + MNB (Dengan ROS)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Macro F1 Data Uji</div>
            <div class="kpi-value">{best_test_f1_text}</div>
            <div class="kpi-sub">Akurasi Uji: {best_acc_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# --- NAVIGASI TAB ---
tab_demo, tab_eval, tab_eda = st.tabs(
    [
        ":material/bolt: Simulasi Prediksi Live",
        ":material/leaderboard: Komparasi 8 Skenario",
        ":material/donut_small: Distribusi Dataset (EDA)",
    ]
)


# ==========================================
# TAB 1: SIMULASI PREDIKSI LIVE (LANGSUNG INTERAKTIF!)
# ==========================================
with tab_demo:
    col_input, col_output = st.columns([1.15, 1], gap="large")

    with col_input:
        st.markdown("#### Uji Model Klasifikasi")
        st.caption("Pilih skenario contoh ulasan di bawah atau ketik ulasan baru secara langsung.")

        contoh_ulasan = {
            "— Pilih contoh cepat untuk demo —": "",
            "Positif • Kemudahan transaksi & UI": "Aplikasinya ringan banget, transfer QRIS sat set gak pernah gagal, tampilannya juga modern.",
            "Negatif • Kendala login & OTP": "Habis update malah sering force close pas mau login, kode OTP juga lama masuknya.",
            "Campuran • Fitur lengkap tapi lambat": "Sebenarnya fiturnya lengkap buat cek mutasi, tapi kalau jam sibuk kadang loadingnya lama.",
        }

        pilihan = st.selectbox("Template Ulasan:", list(contoh_ulasan.keys()), label_visibility="collapsed")

        with st.form("form_prediksi"):
            input_teks = st.text_area(
                "Teks Ulasan:",
                value=contoh_ulasan[pilihan],
                height=130,
                placeholder="Contoh: Aplikasi myBCA sangat membantu untuk transaksi harian...",
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button(
                "Klasifikasikan Sentimen",
                type="primary",
                use_container_width=True,
                icon=":material/arrow_forward:",
            )

    with col_output:
        st.markdown("#### Hasil Analisis Model")
        st.caption(f"Menggunakan model terbaik: **{best_scenario_name}**")

        if submitted and input_teks.strip():
            if model_artifact is None:
                st.error("File model `models/model_sentimen_mybca.pkl` belum terbaca.")
            else:
                try:
                    prediksi, (proba, classes) = predict_text(input_teks, model_artifact)
                    pred_str = str(prediksi)

                    if "pos" in pred_str.lower():
                        badge_bg, badge_color, label_hasil = "#DCFCE7", "#166534", f"Sentimen {pred_str}"
                    elif "neg" in pred_str.lower():
                        badge_bg, badge_color, label_hasil = "#FEE2E2", "#991B1B", f"Sentimen {pred_str}"
                    else:
                        badge_bg, badge_color, label_hasil = "#E0F2FE", "#075985", f"Sentimen {pred_str}"

                    st.markdown(
                        f"""
                        <div style="background:{badge_bg}; color:{badge_color}; padding:1rem 1.2rem;
                                    border-radius:12px; font-weight:700; font-size:1.15rem; margin-bottom:1rem;">
                            Hasil Prediksi: {label_hasil}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if proba is not None and classes is not None:
                        df_prob = pd.DataFrame(
                            {
                                "Kelas": [str(c) for c in classes],
                                "Skor (%)": [round(float(p) * 100, 1) for p in proba],
                            }
                        ).sort_values("Skor (%)", ascending=True)

                        fig_prob = px.bar(
                            df_prob,
                            x="Skor (%)",
                            y="Kelas",
                            orientation="h",
                            text="Skor (%)",
                            color="Kelas",
                            color_discrete_map={
                                "Positif": "#16A34A",
                                "Positive": "#16A34A",
                                "Negatif": "#DC2626",
                                "Negative": "#DC2626",
                                "Netral": "#0284C7",
                                "Neutral": "#0284C7",
                            },
                        )
                        fig_prob.update_traces(texttemplate="%{text}%", textposition="outside")
                        fig_prob.update_layout(
                            showlegend=False,
                            height=185,
                            margin=dict(t=5, b=5, l=5, r=45),
                            xaxis=dict(range=[0, 115], showgrid=False),
                            yaxis_title="",
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig_prob, use_container_width=True)
                except Exception as e:
                    st.error(f"Gagal memproses prediksi: {e}")
        else:
            st.info(
                "Hasil prediksi beserta grafik probabilitas tiap kelas akan muncul di panel ini "
                "setelah ulasan dikirim."
            )


# ==========================================
# TAB 2: KOMPARASI 8 SKENARIO
# ==========================================
with tab_eval:
    if not df_eval.empty:
        numeric_cols = df_eval.select_dtypes(include="number").columns.tolist()
        label_col_eval = df_eval.columns[0]

        col_head, col_filter = st.columns([2, 1])
        with col_head:
            st.markdown("#### Perbandingan Performa 8 Kombinasi")
            st.caption("Urutan peringkat skenario berdasarkan metrik evaluasi pengujian.")
        with col_filter:
            selected_metric = st.selectbox("Urutkan Metrik:", options=numeric_cols, index=0)

        df_sorted = df_eval.sort_values(by=selected_metric, ascending=True).copy()
        # Highlight bar tertinggi dengan biru tua BCA, lainnya biru lembut
        max_val = df_sorted[selected_metric].max()
        colors = ["#00529C" if v == max_val else "#93C5FD" for v in df_sorted[selected_metric]]

        fig_eval = go.Figure(
            go.Bar(
                x=df_sorted[selected_metric],
                y=df_sorted[label_col_eval],
                orientation="h",
                marker_color=colors,
                text=df_sorted[selected_metric].round(4),
                textposition="outside",
            )
        )
        fig_eval.update_layout(
            height=360,
            margin=dict(t=10, b=20, l=10, r=55),
            xaxis=dict(title=selected_metric, gridcolor="#E2E8F0"),
            yaxis=dict(title=""),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_eval, use_container_width=True)

        st.divider()
        col_tbl, col_cm = st.columns([1.25, 1], gap="large")
        with col_tbl:
            st.markdown("#### Detail Metrik Seluruh Skenario")
            st.dataframe(df_eval, use_container_width=True, hide_index=True)

        with col_cm:
            st.markdown("#### Confusion Matrix Model Terbaik")
            cm_path = ASSETS_DIR / "confusion_matrix_best_model.png"
            if cm_path.exists():
                st.image(str(cm_path), use_container_width=True)
            else:
                st.info("Gambar `assets/confusion_matrix_best_model.png` belum ditemukan.")
    else:
        st.warning("Data evaluasi `hasil_evaluasi_8_skenario.csv` tidak ditemukan.")


# ==========================================
# TAB 3: DISTRIBUSI DATASET (EDA)
# ==========================================
with tab_eda:
    if not df_eda.empty and df_eda.shape[1] >= 2:
        label_col = df_eda.columns[0]
        count_col = df_eda.columns[1]

        col_donut, col_bar, col_note = st.columns([1, 1.1, 1], gap="large")

        color_map = {
            "Positif": "#00529C",
            "Positive": "#00529C",
            "Negatif": "#EF4444",
            "Negative": "#EF4444",
            "Netral": "#94A3B8",
            "Neutral": "#94A3B8",
        }

        with col_donut:
            st.markdown("#### Proporsi Persentase")
            fig_pie = px.pie(
                df_eda,
                names=label_col,
                values=count_col,
                hole=0.58,
                color=label_col,
                color_discrete_map=color_map,
            )
            fig_pie.update_traces(textinfo="percent+label")
            fig_pie.update_layout(
                showlegend=False,
                height=310,
                margin=dict(t=15, b=15, l=15, r=15),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_bar:
            st.markdown("#### Jumlah Ulasan per Kelas")
            fig_eda = px.bar(
                df_eda,
                x=label_col,
                y=count_col,
                color=label_col,
                text=count_col,
                color_discrete_map=color_map,
            )
            fig_eda.update_traces(textposition="outside", width=0.45)
            fig_eda.update_layout(
                showlegend=False,
                height=310,
                margin=dict(t=25, b=15, l=15, r=15),
                xaxis_title="",
                yaxis_title="Jumlah",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_eda, use_container_width=True)

        with col_note:
            st.markdown("#### Ringkasan Dataset")
            st.dataframe(df_eda, use_container_width=True, hide_index=True)
            st.info(
                "**Catatan Imbalance:** Perbedaan jumlah sampel antar kelas diuji penanganannya "
                "menggunakan *Random Over-Sampling (ROS)* pada data latih untuk melihat dampaknya terhadap F1-Score."
            )
    else:
        st.warning("Data EDA `eda_distribusi_sentimen.csv` tidak ditemukan.")