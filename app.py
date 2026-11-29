import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from bson.objectid import ObjectId

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

import streamlit as st
from pymongo import MongoClient

@st.cache_resource
def init_connection():
    try:
        uri = st.secrets["MONGODB_URI"].strip()
        client = MongoClient(uri, serverSelectionTimeoutMS=10000)
        client.admin.command("ping")
        return client
    except Exception as e:
        st.error(f"Error asli: {e}")
        return None

client = init_connection()
if client is not None:
    db = client["tas_ai_db"]  # sesuaikan dengan nama database Anda ("tas_ai_db" atau "ta_streamlit_anjelina")
    iris_col = db["iris_retrain"]
    comment_col = db["public_comments"]
else:
    db = None
    iris_col = None
    comment_col = None
@st.cache_data
def load_sklearn_data(task, name):
    if task == "Regresi":
        data = datasets.load_diabetes(as_frame=True) if name == "Diabetes" else datasets.fetch_california_housing(as_frame=True)
        return data.data, data.target, data.feature_names
    else:
        if name == "Iris":
            data = datasets.load_iris(as_frame=True)
        elif name == "Wine":
            data = datasets.load_wine(as_frame=True)
        else:
            data = datasets.load_breast_cancer(as_frame=True)
        return data.data, data.target, data.feature_names, data.target_names

@st.cache_data(ttl=5)
def fetch_mongo_docs(_collection):
    if _collection is None:
        return []
    return list(_collection.find().sort("_id", -1))

st.title("🤖 Aplikasi Web Machine Learning & MongoDB Integration")
st.markdown("Implementasi **Regresi Linear, Klasifikasi, Clustering, Retraining Model via MongoDB Atlas, & Komentar Publik**.")

if client is None:
    st.warning("⚠️ Koneksi MongoDB belum terkonfigurasi. Pastikan `MONGODB_URI` sudah diatur pada `.streamlit/secrets.toml`.")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 1. Regresi Linear",
    "🎯 2. Klasifikasi",
    "🧩 3. Clustering",
    "🗄️ 4. MongoDB CRUD, Retrain & Komentar"
])

with tab1:
    st.subheader("📈 Pemodelan Regresi (Prediksi Nilai Kontinu)")
    col_ctrl, col_res = st.columns([1, 2.5])
    with col_ctrl:
        reg_dataset = st.selectbox("Pilih Dataset Regresi:", ["Diabetes", "California Housing"], key="reg_ds")
        reg_model_name = st.selectbox("Pilih Algoritma Regresi:", ["Linear Regression", "Ridge Regression", "Lasso Regression", "Random Forest Regressor"], key="reg_mod")
        reg_test_size = st.slider("Proporsi Data Uji (Test Size):", 0.1, 0.4, 0.2, 0.05, key="reg_ts")
        reg_btn = st.button("🚀 Latih Model Regresi", type="primary", width="stretch")

    with col_res:
        if reg_btn or "reg_trained" in st.session_state:
            st.session_state["reg_trained"] = True
            X, y, _ = load_sklearn_data("Regresi", reg_dataset)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=reg_test_size, random_state=42)

            if reg_model_name == "Linear Regression":
                model = LinearRegression()
            elif reg_model_name == "Ridge Regression":
                model = Ridge(alpha=1.0)
            elif reg_model_name == "Lasso Regression":
                model = Lasso(alpha=0.1)
            else:
                model = RandomForestRegressor(n_estimators=100, random_state=42)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.3f}")
            m2.metric("MSE", f"{mean_squared_error(y_test, y_pred):.3f}")
            m3.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")
            m4.metric("R² Score", f"{r2_score(y_test, y_pred):.3f}")

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.scatter(y_test, y_pred, alpha=0.6, color="#0F4C81", edgecolors="k")
            ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2, label="Prediksi Ideal")
            ax.set_xlabel("Nilai Aktual (Actual)")
            ax.set_ylabel("Nilai Prediksi (Predicted)")
            ax.set_title(f"Actual vs Predicted - {reg_model_name} ({reg_dataset})")
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig)

with tab2:
    st.subheader("🎯 Pemodelan Klasifikasi (Prediksi Kategori)")
    col_c1, col_c2 = st.columns([1, 2.5])
    with col_c1:
        clf_dataset = st.selectbox("Pilih Dataset Klasifikasi:", ["Iris", "Wine", "Breast Cancer"], key="clf_ds")
        clf_model_name = st.selectbox("Pilih Algoritma Klasifikasi:", ["Logistic Regression", "K-Nearest Neighbors (KNN)", "Decision Tree", "Random Forest", "SVM"], key="clf_mod")
        clf_test_size = st.slider("Proporsi Data Uji (Test Size):", 0.1, 0.4, 0.2, 0.05, key="clf_ts")
        clf_btn = st.button("🚀 Latih Model Klasifikasi", type="primary", width="stretch")

    with col_c2:
        if clf_btn or "clf_trained" in st.session_state:
            st.session_state["clf_trained"] = True
            X, y, _, target_names = load_sklearn_data("Klasifikasi", clf_dataset)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=clf_test_size, random_state=42)

            if clf_model_name == "Logistic Regression":
                clf = LogisticRegression(max_iter=1000)
            elif clf_model_name == "K-Nearest Neighbors (KNN)":
                clf = KNeighborsClassifier(n_neighbors=5)
            elif clf_model_name == "Decision Tree":
                clf = DecisionTreeClassifier(random_state=42)
            elif clf_model_name == "Random Forest":
                clf = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                clf = SVC(kernel="rbf", random_state=42)

            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Accuracy", f"{accuracy_score(y_test, y_pred)*100:.2f}%")
            k2.metric("Precision", f"{precision_score(y_test, y_pred, average='weighted', zero_division=0)*100:.2f}%")
            k3.metric("Recall", f"{recall_score(y_test, y_pred, average='weighted', zero_division=0)*100:.2f}%")
            k4.metric("F1-Score", f"{f1_score(y_test, y_pred, average='weighted', zero_division=0)*100:.2f}%")

            c_left, c_right = st.columns(2)
            with c_left:
                cm = confusion_matrix(y_test, y_pred)
                fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names, ax=ax_cm)
                ax_cm.set_xlabel("Prediksi")
                ax_cm.set_ylabel("Aktual")
                ax_cm.set_title("Confusion Matrix")
                st.pyplot(fig_cm)
            with c_right:
                st.markdown("**Classification Report:**")
                report_df = pd.DataFrame(classification_report(y_test, y_pred, target_names=target_names, output_dict=True)).transpose()
                st.dataframe(report_df.style.format("{:.2f}"), width="stretch")

with tab3:
    st.subheader("🧩 Pemodelan Clustering (Pengelompokan Data Tanpa Label)")
    col_cl1, col_cl2 = st.columns([1, 2.5])
    with col_cl1:
        clu_dataset = st.selectbox("Pilih Dataset Clustering:", ["Iris", "Wine", "Breast Cancer"], key="clu_ds")
        clu_algo = st.selectbox("Algoritma Clustering:", ["K-Means", "Agglomerative Hierarchical"], key="clu_algo")
        n_clusters = st.slider("Jumlah Cluster (K):", 2, 6, 3, key="clu_k")
        clu_btn = st.button("🔍 Jalankan Clustering", type="primary", width="stretch")

    with col_cl2:
        if clu_btn or "clu_done" in st.session_state:
            st.session_state["clu_done"] = True
            X, _, _, _ = load_sklearn_data("Klasifikasi", clu_dataset)
            X_scaled = StandardScaler().fit_transform(X)

            if clu_algo == "K-Means":
                clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            else:
                clusterer = AgglomerativeClustering(n_clusters=n_clusters)

            labels = clusterer.fit_predict(X_scaled)
            st.metric("Silhouette Score (Kualitas Pemisahan Cluster)", f"{silhouette_score(X_scaled, labels):.4f}")

            X_pca = PCA(n_components=2).fit_transform(X_scaled)
            df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
            df_pca["Cluster"] = [f"Cluster {c}" for c in labels]

            fig_clu, ax_clu = plt.subplots(figsize=(8, 4))
            sns.scatterplot(data=df_pca, x="PC1", y="PC2", hue="Cluster", palette="viridis", s=70, ax=ax_clu)
            ax_clu.set_title(f"Visualisasi PCA 2D Hasil {clu_algo} (K={n_clusters}) - Dataset {clu_dataset}")
            ax_clu.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig_clu)

with tab4:
    st.subheader("🗄️ Manajemen Dataset MongoDB, Retraining Model & Komentar Publik")
    if db is None:
        st.error("Fitur ini memerlukan koneksi aktif ke MongoDB Atlas.")
    else:
        col_db, col_com = st.columns([1.3, 1])
        with col_db:
            st.markdown("### 1. Tambah Data Baru ke MongoDB (`iris_retrain`)")
            with st.form("form_iris", clear_on_submit=True):
                c1, c2 = st.columns(2)
                sl = c1.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1, 0.1)
                sw = c2.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5, 0.1)
                pl = c1.number_input("Petal Length (cm)", 0.0, 10.0, 1.4, 0.1)
                pw = c2.number_input("Petal Width (cm)", 0.0, 10.0, 0.2, 0.1)
                sp = st.selectbox("Species", ["setosa", "versicolor", "virginica"])
                submit_iris = st.form_submit_button("💾 Simpan Data ke MongoDB")

                if submit_iris:
                    doc_new = {
                        "sepal_length": float(sl),
                        "sepal_width": float(sw),
                        "petal_length": float(pl),
                        "petal_width": float(pw),
                        "species": sp,
                        "timestamp": datetime.now()
                    }
                    iris_col.insert_one(doc_new)
                    fetch_mongo_docs.clear()
                    st.success("Data Iris baru berhasil ditambahkan ke MongoDB!")
                    st.rerun()

            mongo_iris = fetch_mongo_docs(iris_col)
            st.metric("Total Data Tambahan di MongoDB", f"{len(mongo_iris)} Dokumen")

            if len(mongo_iris) > 0:
                df_mongo = pd.DataFrame(mongo_iris)
                df_mongo["_id"] = df_mongo["_id"].astype(str)
                st.dataframe(df_mongo, width="stretch", height=200)

                del_id = st.selectbox("Pilih ID Dokumen untuk Dihapus:", df_mongo["_id"].tolist())
                if st.button("🗑️ Hapus Dokumen Terpilih"):
                    iris_col.delete_one({"_id": ObjectId(del_id)})
                    st.warning(f"Dokumen {del_id} telah dihapus.")
                    st.rerun()

            st.markdown("### 2. Retraining Model (Sklearn + MongoDB)")
            if st.button("🔄 Retrain Random Forest Sekarang", type="primary"):
                iris_base = datasets.load_iris(as_frame=True)
                X_base = iris_base.data.copy()
                X_base.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
                y_base = iris_base.target.copy()

                if len(mongo_iris) > 0:
                    df_m = pd.DataFrame(mongo_iris)
                    mapping = {"setosa": 0, "versicolor": 1, "virginica": 2}
                    df_m["target"] = df_m["species"].map(mapping)
                    df_m = df_m.dropna(subset=["target"])

                    X_comb = pd.concat([X_base, df_m[["sepal_length", "sepal_width", "petal_length", "petal_width"]]], ignore_index=True)
                    y_comb = pd.concat([y_base, df_m["target"].astype(int)], ignore_index=True)
                else:
                    X_comb, y_comb = X_base, y_base

                X_tr, X_te, y_tr, y_te = train_test_split(X_comb, y_comb, test_size=0.2, random_state=42)
                rf_retrain = RandomForestClassifier(n_estimators=100, random_state=42)
                rf_retrain.fit(X_tr, y_tr)
                acc_retrain = accuracy_score(y_te, rf_retrain.predict(X_te))

                st.success(f"✅ Retraining Selesai! Total Sampel: {len(X_comb)} | Akurasi Baru: {acc_retrain*100:.2f}%")
                imp_df = pd.DataFrame({
                    "Fitur": X_comb.columns,
                    "Importance": rf_retrain.feature_importances_
                }).sort_values("Importance", ascending=False)
                st.bar_chart(imp_df.set_index("Fitur"))

        with col_com:
            st.markdown("### 💬 Buku Tamu & Komentar Publik")
            with st.form("form_komentar", clear_on_submit=True):
                nama_user = st.text_input("Nama Pengunjung:", placeholder="Contoh: Budi Santoso")
                isi_komentar = st.text_area("Tulis Komentar / Masukan:", placeholder="Aplikasi sangat interaktif dan informatif!")
                kirim_komen = st.form_submit_button("📨 Kirim Komentar")

                if kirim_komen:
                    if nama_user.strip() and isi_komentar.strip():
                        comment_col.insert_one({
                            "nama": nama_user.strip(),
                            "komentar": isi_komentar.strip(),
                            "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        })
                        st.success("Terima kasih! Komentar Anda telah tersimpan di MongoDB.")
                        st.rerun()
                    else:
                        st.error("Nama dan komentar tidak boleh kosong.")

            st.markdown("#### Daftar Komentar Masuk:")
            daftar_komen = fetch_mongo_docs(comment_col)
            if len(daftar_komen) == 0:
                st.info("Belum ada komentar. Jadilah yang pertama berkomentar!")
            else:
                for k in daftar_komen:
                    with st.container(border=True):
                        st.markdown(f"**👤 {k.get('nama', 'Anonim')}** · *{k.get('waktu', '')}*")
                        st.write(k.get("komentar", ""))
