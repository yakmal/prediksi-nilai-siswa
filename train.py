"""Latih, evaluasi, dan simpan pipeline prediksi nilai akhir siswa."""
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIK = ["G1", "G2", "studytime", "failures", "absences"]
KATEGORI = ["school", "higher"]
FITUR = NUMERIK + KATEGORI

df = pd.read_csv("data/student-por.csv", sep=";")
df = df.drop_duplicates()

X, y = df[FITUR], df["G3"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


def buat_pipeline(model):
    angka = Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())])
    teks = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", angka, NUMERIK),
                              ("kat", teks, KATEGORI)])
    return Pipeline([("prep", prep), ("model", model)])


kandidat = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100, max_depth=2, learning_rate=0.05, random_state=42),
}

# Model dipilih dari cross-validation pada data latih saja
cv = KFold(n_splits=5, shuffle=True, random_state=42)
hasil = {}
for nama, model in kandidat.items():
    pipe = buat_pipeline(model)
    skor_cv = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2").mean()
    pred = pipe.fit(X_train, y_train).predict(X_test)
    hasil[nama] = {
        "cv_r2": float(skor_cv),
        "r2": float(r2_score(y_test, pred)),
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
    }

terbaik = max(hasil, key=lambda n: hasil[n]["cv_r2"])
pipeline = buat_pipeline(kandidat[terbaik]).fit(X_train, y_train)
joblib.dump(pipeline, "model.joblib", compress=3)

# Permutation importance berlaku untuk semua jenis model
penting = permutation_importance(pipeline, X_test, y_test, n_repeats=20,
                                 random_state=42)

info = {
    "algoritma": terbaik,
    "jumlah_data": len(df),
    "hasil": hasil,
    "rentang": {f: [float(X_train[f].min()), float(X_train[f].max()),
                    float(X_train[f].median())] for f in NUMERIK},
    "kepentingan": dict(zip(FITUR, map(float, penting.importances_mean))),
    "versi": {"python": platform.python_version(),
              "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
              "numpy": np.__version__, "joblib": joblib.__version__},
}
with open("model_info.json", "w") as f:
    json.dump(info, f, indent=2)

print(pd.DataFrame(hasil).T.round(3))
print("Model terpilih:", terbaik)
print("Versi:", info["versi"])
