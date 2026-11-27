from pathlib import Path
import base64
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).parent
ASSET = ROOT / 'assets'
RED = '#850b21'
DARK = '#57000a'
PINK = '#efa6ad'
PALE = '#fff4f4'

st.set_page_config(page_title='Prediksi Anemia | RSU Al Islam Mawardi', page_icon='🩸', layout='wide', initial_sidebar_state='expanded')
st.markdown(f'''<style>
:root {{ --maroon:{RED}; }}
[data-testid="stSidebar"] {{background:linear-gradient(160deg,{DARK},{RED});}}
[data-testid="stSidebar"] * {{color:#fff!important;}}
.block-container {{padding-top:3.2rem; padding-bottom:2rem; max-width:1750px;}}
.brand {{background:linear-gradient(100deg,{DARK},{RED});color:#fff;border-radius:13px;padding:16px 20px;display:flex;align-items:center;gap:16px;margin-top:0.4rem;margin-bottom:18px;box-shadow:0 3px 12px #50000822;overflow:visible;flex-wrap:wrap;}}
.brand img {{height:64px;max-width:82px;object-fit:contain;background:#fff;padding:6px;border-radius:8px;display:block;}}
.brand strong {{font-size:clamp(18px,2vw,27px);line-height:1.2;display:block;letter-spacing:.2px;}}
.brand small {{font-size:13px;opacity:.92;}}
h1,h2,h3 {{color:{RED}!important;}}
[data-testid="stMetric"] {{background:{PALE};border:1px solid #f0d5d7;border-radius:12px;padding:13px;}}
[data-testid="stMetricLabel"] {{color:{RED}!important;}}
.stButton button,.stFormSubmitButton button {{background:{RED};color:#fff;border:0;border-radius:9px;font-weight:700;}}
.stButton button:hover,.stFormSubmitButton button:hover {{background:{DARK};color:#fff;border:0;}}
.result-card {{border:1px solid #efd5d8;background:linear-gradient(135deg,#fffafa,#fff0f1);border-radius:14px;padding:20px 22px;}}
.small-muted {{color:#777;font-size:12px;}}
section[data-testid="stSidebar"] .stRadio label {{padding:5px 0;}}
@media (max-width: 768px) {{
    .brand {{
        padding: 14px 16px;
        gap: 12px;
    }}
    .brand img {{
        height: 54px;
        max-width: 72px;
    }}
    .brand strong {{
        font-size: 20px;
    }}
    .brand small {{
        font-size: 12px;
    }}
}}
</style>''', unsafe_allow_html=True)

def img_b64(filename):
    p = ASSET / filename
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ''

st.markdown(f'''<div class="brand">
<img src="data:image/png;base64,{img_b64('telkom.png')}">
<img src="data:image/png;base64,{img_b64('rsim.png')}">
<div><strong>DASHBOARD PREDIKSI KLASIFIKASI ANEMIA</strong><small>RSU Al Islam Mawardi Krian · Telkom University · Machine Learning</small></div>
</div>''', unsafe_allow_html=True)

MODEL_PATH = ROOT / 'rf_model.joblib'
RESULT_PATH = ROOT / 'best.csv'
KFold_PATH = ROOT / 'kfold.csv'

@st.cache_resource(show_spinner=False)
def load_bundle(path, mtime):
    return joblib.load(path)

bundle = None
if MODEL_PATH.exists():
    try:
        bundle = load_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    except Exception as exc:
        st.error(f'File model ditemukan tetapi gagal dibaca: {exc}')

with st.sidebar:
    st.markdown('## MENU DASHBOARD')
    page = st.radio('Navigasi', ['Prediksi Pasien', 'Performa Model', 'Informasi Dataset', 'Tentang'], label_visibility='collapsed')
    st.markdown('---')
    st.caption('Model prediksi utama')
    st.markdown('**Random Forest (RF)**')
    st.caption('Dipilih berdasarkan hasil evaluasi terbaik pada eksperimen hold-out.')


def add_features(age_months, sex, wbc, rbc, hgb, mcv, pcv, plt):
    jk = int(sex == 'Laki-laki')
    if age_months < 60:
        group = 'Balita'
    elif age_months < 144:
        group = 'Anak'
    elif age_months < 180:
        group = 'Remaja'
    elif jk == 1:
        group = 'DewasaL'
    else:
        group = 'DewasaP'
    row = {
        'RBC': rbc,
        'HGB': hgb,
        'MCV': mcv,
        'PCV': pcv,
        'MCH': hgb / rbc * 10,
        'MCHC': hgb / pcv * 100,
        'Mentzer': mcv / rbc,
        'logPLT': np.log1p(plt),
        'logWBC': np.log1p(wbc),
        'logUmur': np.log1p(age_months),
        'JK': jk,
        'G_Balita': int(group == 'Balita'),
        'G_Anak': int(group == 'Anak'),
        'G_Remaja': int(group == 'Remaja'),
        'G_DewasaL': int(group == 'DewasaL'),
    }
    return row


def prediction_page():
    st.title('Prediksi Status Anemia Pasien')
    st.write('Masukkan hasil pemeriksaan hematologi pasien. Sistem akan memproses fitur turunan secara otomatis dan menghasilkan prediksi menggunakan model terbaik dari eksperimen.')
    if bundle is None:
        st.warning('Model Random Forest belum tersedia. Jalankan sel ekspor model pada notebook Colab, lalu salin file `rf_model.joblib` ke folder yang sama dengan `app.py`.')
    left, right = st.columns([1.35, 1], gap='large')
    with left:
        st.markdown('### Input data pasien')
        with st.form('patient_form', clear_on_submit=False):
            a, b = st.columns(2)
            age_years = a.number_input('Usia (tahun)', min_value=0, max_value=120, value=25, step=1)
            age_month_extra = b.number_input('Tambahan usia (bulan)', min_value=0, max_value=11, value=0, step=1)
            sex = st.selectbox('Jenis kelamin', ['Perempuan', 'Laki-laki'])
            st.markdown('**Parameter hematologi**')
            c1, c2 = st.columns(2)
            wbc = c1.number_input('WBC (10³/µL)', min_value=0.3, max_value=100.0, value=7.0, step=0.1, format='%.2f')
            rbc = c2.number_input('RBC (10⁶/µL)', min_value=0.5, max_value=9.0, value=4.25, step=0.01, format='%.2f')
            hgb = c1.number_input('HGB (g/dL)', min_value=2.0, max_value=25.0, value=12.0, step=0.1, format='%.2f')
            mcv = c2.number_input('MCV (fL)', min_value=40.0, max_value=130.0, value=85.0, step=0.1, format='%.2f')
            pcv = c1.number_input('PCV (%)', min_value=5.0, max_value=70.0, value=38.0, step=0.1, format='%.2f')
            plt = c2.number_input('PLT (10³/µL)', min_value=5.0, max_value=1500.0, value=250.0, step=1.0, format='%.2f')
            st.caption('Masukkan angka berdasarkan hasil laboratorium. Usia dikonversi otomatis ke bulan mengikuti format data penelitian.')
            confirmed = st.checkbox('Saya telah memeriksa kembali seluruh data input.')
            submitted = st.form_submit_button('PREDIKSI STATUS ANEMIA', use_container_width=True)

    with right:
        st.markdown('### Hasil prediksi')
        if submitted:
            if not confirmed:
                st.error('Centang konfirmasi setelah memastikan seluruh data sudah benar.')
            elif bundle is None:
                st.error('Model belum tersedia. Ekspor model dari Colab terlebih dahulu.')
            elif rbc <= 0 or pcv <= 0:
                st.error('RBC dan PCV harus lebih besar dari nol untuk menghitung fitur turunan.')
            else:
                try:
                    import sklearn
                    if bundle.get('sklearn_version') and bundle['sklearn_version'] != sklearn.__version__:
                        st.error(f"Versi scikit-learn tidak sesuai. Model: {bundle['sklearn_version']} | Aplikasi: {sklearn.__version__}. Samakan versi library terlebih dahulu.")
                    else:
                        age_months = age_years * 12 + age_month_extra
                        row = add_features(age_months, sex, wbc, rbc, hgb, mcv, pcv, plt)
                        features = bundle['features']
                        x_raw = np.asarray([[row[f] for f in features]], dtype=float)
                        x_scaled = bundle['scaler'].transform(x_raw)
                        model = bundle['model']
                        pred = int(model.predict(x_scaled)[0])
                        classes = list(model.classes_)
                        prob_anemia = float(model.predict_proba(x_scaled)[0, classes.index(1)])
                        prob_non = 1.0 - prob_anemia
                        st.session_state['last_prediction'] = {
                            'pred': pred, 'prob_anemia': prob_anemia, 'prob_non': prob_non,
                            'age_months': age_months, 'sex': sex, 'row': row,
                            'split': bundle.get('split', 'Hold-out'),
                            'technique': bundle.get('technique', 'Tanpa resampling'),
                            'accuracy': bundle.get('accuracy', None),
                        }
                except Exception as exc:
                    st.error(f'Prediksi gagal dijalankan: {exc}')

        result = st.session_state.get('last_prediction')
        if result:
            status = 'ANEMIA' if result['pred'] == 1 else 'TIDAK ANEMIA'
            color = RED if result['pred'] == 1 else '#26734d'
            st.markdown(f'''<div class="result-card">
            <div style="font-size:12px;color:#7b2633;font-weight:700;letter-spacing:.6px">STATUS PREDIKSI MODEL</div>
            <div style="font-size:clamp(26px,3vw,38px);font-weight:800;color:{color};margin:6px 0 2px">{status}</div>
            <div style="font-size:13px;color:#555">Random Forest · Hasil klasifikasi pasien</div>
            </div>''', unsafe_allow_html=True)
            st.markdown('')
            m1, m2 = st.columns(2)
            m1.metric('Probabilitas anemia', f"{result['prob_anemia']:.1%}")
            m2.metric('Probabilitas tidak anemia', f"{result['prob_non']:.1%}")
            fig = go.Figure(go.Pie(labels=['Anemia', 'Tidak Anemia'], values=[result['prob_anemia'], result['prob_non']], hole=.68, sort=False, marker_colors=[RED, PINK], textinfo='none'))
            fig.update_layout(height=235, margin=dict(l=0,r=0,t=5,b=0), showlegend=True, legend=dict(orientation='h',y=-.08), annotations=[dict(text=f"{result['prob_anemia']:.0%}",x=.5,y=.5,font_size=27,showarrow=False)])
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Model: Random Forest | Skenario evaluasi: {result['split']} | Resampling: {result['technique']}")
            if result['accuracy'] is not None:
                st.caption(f"Akurasi uji pada skenario terpilih: {result['accuracy']:.2f}%")
            st.info('Probabilitas merupakan keluaran model dan belum tentu terkalibrasi. Hasil ini adalah dukungan penelitian, bukan diagnosis medis atau pengganti penilaian tenaga kesehatan.')
        else:
            st.markdown(f'''<div class="result-card" style="min-height:230px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center">
            <div style="font-size:42px;color:{RED}">＋</div><div style="font-size:20px;font-weight:700;color:{RED}">Hasil prediksi akan tampil di sini</div>
            <div style="font-size:13px;color:#777;margin-top:8px">Lengkapi data hematologi, lalu tekan tombol prediksi.</div></div>''', unsafe_allow_html=True)
            st.markdown('')
            st.metric('Model utama', 'Random Forest')
            st.caption('Model dipilih dari hasil evaluasi eksperimen yang tersedia.')


def performance_page():
    st.title('Performa Model Terpilih')
    st.write('Dashboard menggunakan Random Forest sebagai model utama karena model ini memperoleh hasil tertinggi pada ringkasan eksperimen yang tersedia.')
    if RESULT_PATH.exists():
        best = pd.read_csv(RESULT_PATH)
        rf = best[best['Model'].astype(str).str.upper().isin(['RF','RANDOM FOREST'])].copy()
        if not rf.empty:
            rf['Akurasi'] = pd.to_numeric(rf['Akurasi'], errors='coerce')
            rf = rf.sort_values('Akurasi', ascending=False)
            top = rf.iloc[0]
            a,b,c = st.columns(3)
            a.metric('Model prediksi utama', 'Random Forest')
            b.metric('Akurasi tertinggi tercatat', f"{top['Akurasi']:.2f}%")
            c.metric('Skenario terbaik', str(top['Metode']))
            st.markdown('**Konfigurasi hasil terbaik Random Forest**')
            st.dataframe(rf, hide_index=True, use_container_width=True)
            st.caption('Angka di atas adalah hasil evaluasi pada eksperimen notebook, bukan jaminan akurasi pada pasien baru.')
    if KFold_PATH.exists():
        k = pd.read_csv(KFold_PATH)
        if {'Model','K','Teknik','Akurasi'}.issubset(k.columns):
            st.markdown('**Perbandingan Stratified K-Fold**')
            k['Akurasi'] = pd.to_numeric(k['Akurasi'], errors='coerce')
            kval = st.selectbox('Jumlah fold', sorted(k['K'].dropna().unique().tolist()))
            tech = st.selectbox('Teknik penanganan imbalance', sorted(k['Teknik'].dropna().unique().tolist()))
            d = k[(k['K']==kval)&(k['Teknik']==tech)].sort_values('Akurasi', ascending=True)
            if not d.empty:
                fig=px.bar(d,x='Akurasi',y='Model',orientation='h',text='Akurasi',color_discrete_sequence=[RED])
                fig.update_layout(template='plotly_white',height=390,margin=dict(l=10,r=10,t=20,b=10))
                st.plotly_chart(fig,use_container_width=True)
                st.dataframe(d,hide_index=True,use_container_width=True)


def dataset_page():
    st.title('Informasi Dataset dan Variabel')
    a,b,c,d = st.columns(4)
    a.metric('Data setelah cleaning', '1.712')
    b.metric('Anemia', '890')
    c.metric('Tidak anemia', '822')
    d.metric('Fitur model', '15')
    st.markdown('**Parameter yang diinput pengguna**')
    st.dataframe(pd.DataFrame([
        ['WBC','10³/µL','Input'],['RBC','10⁶/µL','Input'],['HGB','g/dL','Input'],['MCV','fL','Input'],['PCV','%','Input'],['PLT','10³/µL','Input'],['Umur','Bulan','Input'],['Jenis kelamin','Kategori','Input'],
        ['MCH','pg','Dihitung otomatis'],['MCHC','g/dL','Dihitung otomatis'],['Mentzer','Rasio','Dihitung otomatis'],['logPLT','Transformasi log','Dihitung otomatis'],['logWBC','Transformasi log','Dihitung otomatis'],['logUmur','Transformasi log','Dihitung otomatis'],['Kelompok umur/JK','One-hot encoding','Dihitung otomatis']
    ],columns=['Variabel','Satuan/Representasi','Sumber']),hide_index=True,use_container_width=True)
    st.caption('Fitur mengikuti definisi FITUR_PLUS pada notebook penelitian. Label anemia tidak dimasukkan sebagai input prediksi.')


def about_page():
    st.title('Tentang Dashboard')
    st.write('Aplikasi ini merupakan antarmuka prediksi hasil klasifikasi anemia berbasis machine learning yang dikembangkan dari eksperimen komparasi model pada notebook penelitian.')
    st.markdown('**Model yang digunakan untuk prediksi: Random Forest (RF).**')
    st.write('Pada ringkasan hasil yang tersedia, Random Forest mencatat hasil tertinggi pada skenario hold-out 90:10 tanpa resampling, dengan akurasi 99,42%. Model final yang digunakan aplikasi perlu diekspor dari runtime Colab menggunakan data dan konfigurasi eksperimen yang sama.')
    st.warning('Catatan metodologis: pemilihan model berdasarkan nilai terbaik dari beberapa skenario hold-out dapat menghasilkan estimasi yang optimistis. Akurasi evaluasi tidak otomatis mencerminkan kinerja klinis. Label penelitian berkaitan erat dengan HGB, sehingga hasil prediksi perlu ditafsirkan sesuai batasan penelitian.')
    st.caption('Aplikasi untuk demonstrasi dan penelitian, bukan alat diagnosis klinis.')

if page == 'Prediksi Pasien':
    prediction_page()
elif page == 'Performa Model':
    performance_page()
elif page == 'Informasi Dataset':
    dataset_page()
else:
    about_page()
