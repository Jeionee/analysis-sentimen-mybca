from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --- PATH PROYEK ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "results"
ASSETS_DIR = BASE_DIR / "assets"

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="myBCA Sentiment Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS (TEMA MODERN BCA BLUE) ---
st.markdown("""
<style>
    /* Header Banner Gradien */
    .hero-banner {
        background: linear-gradient(135deg, #003366 0%, #0066B3 60%, #00A8E8 100%);
        padding: 2rem 2.2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 20px rgba(0, 82, 156, 0.18);
    }
    .hero-banner h1 {
        color: white;
        font-size: 2rem;
        margin-bottom: 0.4rem;
        font-weight: 700;
    }
    .hero-banner p {
        color: #E6F2FA;
        font-size: 1rem;
        margin: 0;
    }
    /* Kartu KPI Metrik */
    .kpi-card {
        background-color: #FFFFFF;
        border-left: 5px solid #0066B3;
        padding: 1.1rem 1.3rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
        border-top: 1px solid #EEF2F6;
        border-right: 1px solid #EEF2F6;
        border-bottom: 1px solid #EEF2F6;
    }
    .kpi-title {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-value {
        font-size: 1.55rem;
        color: #0F172A;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #0066B3;
        margin-top: 0.2rem;
    }
    /* Highlight Box Insight */
    .insight-box {
        background-color: #F0F7FF;
        border: 1px solid #BAE0FF;
        border-radius: 12px;
        padding: 1.2rem;
        color: #003366;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD DATA ---
try:
    df_eda = pd.read_csv(DATA_DIR / "eda_distribusi_sentimen.csv")
    df_eval = pd.read_csv(DATA_DIR / "hasil_evaluasi_8_skenario.csv")
except FileNotFoundError:
    st.error("File `eda_distribusi_sentimen.csv` atau `hasil_evaluasi_8_skenario.csv` belum ditemukan di folder `data/results/`.")
    st.stop()

# Urutkan df_eval berdasarkan Macro F1-Score tertinggi
df_eval = df_eval.sort_values(by='Macro F1-Score', ascending=False).reset_index(drop=True)
best_row = df_eval.iloc[0]
total_data = int(df_eda['Jumlah'].sum())

# --- SIDEBAR INTERAKTIF ---
with st.sidebar:
    st.markdown("## 🎛️ Panel Filter & Info")
    st.caption("Sesuaikan tampilan visualisasi perbandingan model:")

    # Filter skenario di sidebar
    all_scenarios = df_eval['Skenario'].tolist()
    selected_scenarios = st.multiselect(
        "Pilih Skenario Model:",
        options=all_scenarios,
        default=all_scenarios
    )

    # Pilih metrik utama untuk grafik perbandingan
    available_metrics = [c for c in ['Macro F1-Score', 'Accuracy', 'Macro Precision', 'Macro Recall'] if c in df_eval.columns]
    selected_metric = st.selectbox("Metrik Grafik Utama:", available_metrics, index=0)

    st.divider()
    st.markdown("### 📌 Ringkasan Metodologi")
    st.markdown("""
    - **Objek:** Ulasan Aplikasi myBCA (Play Store)
    - **Algoritma:** Multinomial NB & Complement NB
    - **Ekstraksi Fitur:** BoW & TF-IDF
    - **Penanganan Imbalance:** Tanpa ROS vs Random Over Sampling (ROS)
    """)

df_eval_filtered = df_eval[df_eval['Skenario'].isin(selected_scenarios)]

# --- HERO BANNER ---
st.markdown("""
<div class="hero-banner">
    <h1>💳 Dashboard Analisis Sentimen Ulasan myBCA</h1>
    <p>Eksplorasi Data Ulasan Pengguna & Evaluasi Komparatif 8 Skenario Klasifikasi Naive Bayes</p>
</div>
""", unsafe_allow_html=True)

# --- KPI CARDS ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Total Dataset Ulasan</div>
        <div class="kpi-value">{total_data:,}</div>
        <div class="kpi-sub">Ulasan Google Play Store</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card" style="border-left-color: #00A8E8;">
        <div class="kpi-title">Skenario Diuji</div>
        <div class="kpi-value">{len(df_eval)} Model</div>
        <div class="kpi-sub">Kombinasi Fitur, NB & ROS</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card" style="border-left-color: #10B981;">
        <div class="kpi-title">Macro F1-Score Tertinggi</div>
        <div class="kpi-value">{best_row['Macro F1-Score']:.4f}</div>
        <div class="kpi-sub">Performa Keseimbangan Kelas</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="kpi-card" style="border-left-color: #F59E0B;">
        <div class="kpi-title">Model Terbaik</div>
        <div class="kpi-value" style="font-size: 1.05rem; line-height: 1.3;">{best_row['Skenario']}</div>
        <div class="kpi-sub">Peringkat #1 Evaluasi</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# --- TABS NAVIGASI ---
tab1, tab2, tab3 = st.tabs([
    "📊 Eksplorasi Data (EDA)",
    "🏆 Komparasi 8 Skenario Model",
    "🎯 Evaluasi Detail Model Terbaik"
])

# === TAB 1: EDA INTERAKTIF ===
with tab1:
    st.subheader("Distribusi Kelas Sentimen Ulasan Pengguna")
    col_donut, col_bar = st.columns(2)

    color_map = {'Positif': '#10B981', 'Netral': '#F59E0B', 'Negatif': '#EF4444'}

    with col_donut:
        fig_donut = px.pie(
            df_eda,
            names='Sentimen',
            values='Jumlah',
            hole=0.52,
            color='Sentimen',
            color_discrete_map=color_map,
            title="Proporsi Sentimen (%)"
        )
        fig_donut.update_traces(textposition='inside', textinfo='percent+label', textfont_size=13)
        fig_donut.update_layout(showlegend=False, margin=dict(t=50, b=20, l=20, r=20))
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_bar:
        fig_bar_eda = px.bar(
            df_eda,
            x='Sentimen',
            y='Jumlah',
            color='Sentimen',
            color_discrete_map=color_map,
            text='Jumlah',
            title="Jumlah Ulasan per Kategori Sentimen"
        )
        fig_bar_eda.update_traces(textposition='outside', cliponaxis=False)
        fig_bar_eda.update_layout(showlegend=False, margin=dict(t=50, b=20, l=20, r=20))
        st.plotly_chart(fig_bar_eda, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
        <b>💡 Insight Eksplorasi Data:</b> Distribusi kelas menunjukkan ketimpangan data (<i>class imbalance</i>) yang cukup signifikan,
        di mana kelas minoritas (<b>Netral</b>) memiliki jumlah jauh lebih sedikit dibanding kelas mayoritas. Hal ini menjadi alasan utama
        penggunaan algoritma <b>Complement Naive Bayes</b>, teknik <b>Random Over Sampling (ROS)</b>, serta metrik evaluasi <b>Macro F1-Score</b>.
    </div>
    """, unsafe_allow_html=True)

# === TAB 2: KOMPARASI 8 SKENARIO ===
with tab2:
    st.subheader(f"Perbandingan {selected_metric} Antar Skenario")

    if df_eval_filtered.empty:
        st.warning("Pilih minimal satu skenario pada panel filter di sebelah kiri.")
    else:
        fig_comp = px.bar(
            df_eval_filtered.sort_values(by=selected_metric, ascending=True),
            x=selected_metric,
            y='Skenario',
            orientation='h',
            text=df_eval_filtered.sort_values(by=selected_metric, ascending=True)[selected_metric].apply(lambda x: f"{x:.4f}"),
            color=selected_metric,
            color_continuous_scale='Blues',
            title=f"Peringkat Model Berdasarkan {selected_metric}"
        )
        fig_comp.update_traces(textposition='outside', cliponaxis=False)
        fig_comp.update_layout(
            xaxis_range=[0, min(1.05, df_eval_filtered[selected_metric].max() + 0.12)],
            coloraxis_showscale=False,
            height=420,
            margin=dict(t=50, b=20, l=20, r=40)
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        # Grafik multi-metrik grouped bar jika semua metrik tersedia
        if len(available_metrics) > 1:
            st.subheader("Perbandingan Multi-Metrik (Accuracy, Precision, Recall, F1)")
            df_melt = df_eval_filtered.melt(
                id_vars='Skenario',
                value_vars=available_metrics,
                var_name='Metrik',
                value_name='Skor'
            )
            fig_multi = px.bar(
                df_melt,
                x='Skenario',
                y='Skor',
                color='Metrik',
                barmode='group',
                color_discrete_sequence=['#003366', '#0066B3', '#00A8E8', '#10B981']
            )
            fig_multi.update_layout(xaxis_tickangle=-25, height=400)
            st.plotly_chart(fig_multi, use_container_width=True)

        st.subheader("Tabel Rekapitulasi Lengkap")
        st.dataframe(
            df_eval_filtered.style.highlight_max(subset=available_metrics, color='#D1FAE5'),
            use_container_width=True,
            hide_index=True
        )

# === TAB 3: EVALUASI MODEL TERBAIK ===
with tab3:
    st.subheader(f"Analisis Performa Model Terbaik: {best_row['Skenario']}")
    col_cm, col_detail = st.columns([1.1, 1])

    with col_cm:
        cm_path = ASSETS_DIR / "confusion_matrix_best_model.png"
        if cm_path.exists():
            st.image(str(cm_path), caption=f"Confusion Matrix: {best_row['Skenario']}", use_container_width=True)
        else:
            st.warning("File `confusion_matrix_best_model.png` belum ditemukan di folder `assets/`.")

    with col_detail:
        st.markdown("#### Spesifikasi & Skor Evaluasi")
        metrics_data = []
        for col in ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1-Score']:
            if col in best_row:
                metrics_data.append({'Metrik': col, 'Nilai': round(float(best_row[col]), 4)})

        if metrics_data:
            df_best_metrics = pd.DataFrame(metrics_data)
            fig_best = px.bar(
                df_best_metrics,
                x='Metrik',
                y='Nilai',
                text='Nilai',
                color='Metrik',
                color_discrete_sequence=['#003366', '#0066B3', '#00A8E8', '#10B981']
            )
            fig_best.update_traces(textposition='outside')
            fig_best.update_layout(yaxis_range=[0, 1.1], showlegend=False, height=300, margin=dict(t=20, b=20))
            st.plotly_chart(fig_best, use_container_width=True)

        if 'Best Params' in best_row:
            st.info(f"**Hyperparameter Optimal (GridSearchCV):** `{best_row['Best Params']}`")

        st.markdown("""
        <div class="insight-box">
            <b>Kesimpulan Evaluasi:</b> Model terbaik dipilih berdasarkan nilai <b>Macro F1-Score</b> tertinggi karena mampu menjaga
            keseimbangan prediksi antara kelas mayoritas dan kelas minoritas tanpa bias terhadap salah satu sentimen saja.
        </div>
        """, unsafe_allow_html=True)