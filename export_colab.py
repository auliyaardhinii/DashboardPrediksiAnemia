# Jalankan di SEL PALING AKHIR notebook Colab setelah seluruh eksperimen selesai.
# Model utama: Random Forest (RF), dipilih dari hasil hold-out terbaik yang tercatat.
from pathlib import Path
import shutil
import joblib
import sklearn
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from google.colab import files

out = Path('dashboard_export')
out.mkdir(exist_ok=True)

# Simpan tabel evaluasi yang menjadi sumber halaman performa dashboard.
HASIL_HO.to_csv(out / 'holdout.csv', index=False)
KF_RINGKAS.reset_index().to_csv(out / 'kfold.csv', index=False)

# Ringkasan hasil hold-out untuk pemilihan RF dengan akurasi tertinggi.
rf_rows = HASIL_HO[HASIL_HO['Model'].astype(str).str.upper().isin(['RF', 'RANDOM FOREST'])].copy()
if rf_rows.empty:
    raise RuntimeError('Hasil RF tidak ditemukan dalam HASIL_HO.')
rf_rows['Akurasi'] = pd.to_numeric(rf_rows['Akurasi'], errors='coerce')
rf_rows = rf_rows.sort_values(['Akurasi', 'F1'], ascending=False)
selected = rf_rows.iloc[0]
split_terpilih = selected['Split']
teknik_terpilih = selected['Teknik']

# Model dilatih ulang pada data latih skenario terpilih, bukan pada data uji.
X_train_resampled, y_train_resampled, _ = CACHE[(split_terpilih, teknik_terpilih)]
scaler_final = StandardScaler().fit(DSPLIT[split_terpilih]['Xtr_raw'])
rf_final = clone(BEST[split_terpilih]['RF'])
rf_final.fit(X_train_resampled, y_train_resampled)

bundle = {
    'model': rf_final,
    'scaler': scaler_final,
    'features': FITUR_PLUS,
    'model_name': 'Random Forest',
    'split': split_terpilih,
    'technique': teknik_terpilih,
    'accuracy': float(selected['Akurasi']),
    'precision': float(selected['Precision']),
    'recall': float(selected['Recall']),
    'f1': float(selected['F1']),
    'auc': float(selected['AUC']),
    'sklearn_version': sklearn.__version__,
    'random_state': RANDOM_STATE,
}
joblib.dump(bundle, out / 'rf_model.joblib')

# File pendukung ringkas; tidak mengekspor identitas pasien maupun data mentah.
df[FITUR_ASLI].describe().T.to_csv(out / 'statistics.csv')
pd.DataFrame({
    'Jenis Kelamin': ['Perempuan', 'Laki-laki'],
    'Jumlah': [(df.JK == 0).sum(), (df.JK == 1).sum()]
}).to_csv(out / 'gender.csv', index=False)

cm_rows = []
for (sp, tk, model_name), pred in PRED_HO.items():
    if str(model_name).upper() not in ['RF', 'RANDOM FOREST']:
        continue
    tn, fp, fn, tp = confusion_matrix(DSPLIT[sp]['yte'], pred, labels=[0, 1]).ravel()
    cm_rows.append({'Split': sp, 'Teknik': tk, 'Model': model_name, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})
pd.DataFrame(cm_rows).to_csv(out / 'cm_random_forest.csv', index=False)

zip_path = shutil.make_archive('dashboard_export', 'zip', out)
print('Model terpilih:', bundle['model_name'])
print('Skenario:', split_terpilih, '| Resampling:', teknik_terpilih)
print('Akurasi hold-out:', round(float(selected['Akurasi']), 2), '%')
print('Versi scikit-learn:', sklearn.__version__)
files.download(zip_path)
