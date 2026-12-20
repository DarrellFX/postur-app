# 🪑 Deteksi Postur Bungkuk Pengguna Laptop (Deep Learning)

Aplikasi web berbasis **Streamlit** dan **PyTorch Deep Learning** untuk mendeteksi postur duduk (*Forward Head Posture* / FHP) dari webcam laptop menjadi tiga kelas: **Tegak**, **Agak Bungkuk**, dan **Bungkuk**.

- **Live Deployment:** https://postur-app.streamlit.app/
- **Repository:** https://github.com/DarrellFX/postur-app
- **Mata Kuliah:** IS794 Deep Learning — Kelompok 10 (A+) — Universitas Multimedia Nusantara

---

## 🎯 Arsitektur Deep Learning (PyTorch)
Sistem klasifikasi postur duduk ini dibangun menggunakan arsitektur **Deep Learning berbasis PyTorch**:
- **`MultiTaskPoseNet` (`FS_C`, 62 fitur biomekanik):** Residual MLP dengan *BatchNorm1d*, aktivasi *SiLU*, *Dropout*, dan dua *head* keluaran (klasifikasi 3 kelas + regresi bantu sudut CVA).
- **`CalibratedPoseResMLP` (`FS_Cal`, 86 fitur):** Jaringan Residual terkalibrasi yang memanfaatkan **1–3 foto postur Tegak di awal** untuk menyesuaikan proporsi leher, jarak duduk, dan kemiringan kamera tiap pengguna.
- **Visual CNN Transfer Learning (PyTorch):** `AlexNet`, `VGG16`, `ResNet18`, `ResNet50`, dan `DenseNet121` sebagai pembanding citra langsung dan visualisasi **Grad-CAM** opsional.

---

## 👥 Persebaran Demografi Dataset (Laki-laki vs Perempuan)

Dataset primer terdiri dari **325 foto tampak depan** (1280 × 720 piksel) dari **10 subjek mahasiswa**:

| Gender | Jumlah Subjek | Persentase Subjek | Jumlah Foto | Persentase Foto |
|---|---:|---:|---:|---:|
| **Laki-laki** | 10 | 100% | 325 | 100% |
| **Perempuan** | 0 | 0% | 0 | 0% |
| **Total** | **10** | **100%** | **325** | **100%** |

> **Catatan Demografi:** Seluruh 10 subjek (`azriel`, `darrell`, `fauzan`, `jerald`, `kevin`, `matthew`, `radja`, `revan`, `rio`, `zhafran`) berjenis kelamin laki-laki. Hal ini kami catat secara terbuka sebagai keterbatasan dataset karena acuan ambang CVA Han et al. (2026) berasal dari 135 pekerja manufaktur perempuan. Sebagai pembanding, penelitian Nawal et al. (2025) pada 180 mahasiswa (51,7% laki-laki, 48,3% perempuan) menemukan tidak ada perbedaan signifikan keparahan FHP berdasarkan jenis kelamin (*p* = 0,407).

<p align="center">
  <img src="assets/eda_demografi_gender.png" alt="Persebaran Gender Dataset" width="90%">
</p>

---

## 📸 Cara Pengambilan Foto Dataset & Bukti Foto Tampak Samping

Pengambilan data dilakukan secara langsung oleh tim dengan protokol **dua kamera serentak**:
1. Subjek duduk di depan laptop dalam salah satu dari tiga pose target (`Tegak`, `Agak_Bungkuk`, atau `Bungkuk`).
2. Dua foto diambil **bersamaan** tanpa mengubah posisi tubuh: foto **tampak samping** memakai kamera ponsel dan foto **tampak depan** memakai webcam laptop (`1280 × 720` piksel).
3. Sudut *Craniovertebral Angle* (**CVA**) diukur pada foto samping menggunakan software **Kinovea** dengan menarik garis horizontal melalui tulang belakang C7 dan garis dari C7 menuju tragus telinga.
4. Nilai sudut CVA menentukan label kelas:
   - **`Tegak`:** CVA > 51,54°
   - **`Agak_Bungkuk`:** 42,27° < CVA ≤ 51,54°
   - **`Bungkuk`:** CVA ≤ 42,27°
5. Foto depan disimpan dengan format `{nomor}_{nama_subjek}_{CVA}deg.jpg`.

<p align="center">
  <img src="assets/bukti_pengambilan_foto_samping.png" alt="Bukti Pengambilan Foto Samping Kinovea dan Depan Webcam" width="95%">
</p>

---

## 🔧 Mitigasi Bias Pencahayaan Ruangan & Kalibrasi Postur Awal

1. **Tantangan Bias Pencahayaan pada CNN Citra Mentah:** Pada data latih, 80,6% foto `Tegak` diambil di lab komputer redup, sedangkan 60,9% foto `Bungkuk` diambil di ruangan berdinding putih terang. Model CNN berbasis piksel mentah seperti `ResNet50` rentan terpengaruh kecerahan latar dinding saat dipakai di ruangan terang.
2. **Arsitektur Utama — `MultiTaskPoseNet` + `FS_C` (62 Fitur Biomekanik):** Deteksi utama memanfaatkan 62 fitur geometris dan *pitch* kepala hasil ekstraksi MediaPipe Pose Landmarker (dilatih dengan augmentasi *Gaussian Noise*, *Feature Mixup*, dan *auxiliary CVA loss*) sehingga prediksi **kebal terhadap warna dinding dan pencahayaan ruangan**.
3. **Kalibrasi Postur Tegak di Awal:** Pengguna cukup mengambil 1–3 foto saat duduk tegak normal sebelum mulai deteksi. Model `CalibratedPoseResMLP` menghitung *delta* dan rasio fitur terhadap pose tegak pribadi tersebut sehingga hasil lebih stabil di berbagai tinggi kursi, proporsi tubuh, dan sudut webcam.

---

## 📊 7 Komponen Evaluasi (Konsisten di Kode, Laporan & Deployment)

1. **Accuracy** — proporsi prediksi benar keseluruhan (gambaran umum).
2. **Balanced Accuracy** — rata-rata *recall* tiap kelas agar kelas minoritas (`Tegak` 22,2%, `Agak_Bungkuk` 22,8%) adil.
3. **F1-Macro** — rata-rata harmonik *precision* & *recall* per kelas (**metrik utama** seleksi model).
4. **Precision Macro (& per kelas)** — menekan peringatan palsu (*false alarm*) saat pengguna duduk tegak.
5. **ROC-AUC (OvR Macro)** — daya pisah probabilitas antar kelas di semua *threshold* (presisi `float64`).
6. **Cohen's Kappa & Quadratic Weighted Kappa (QWK)** — kesepakatan terkoreksi kebetulan; QWK menghukum salah ekstrem `Tegak ↔ Bungkuk`.
7. **Matthews Correlation Coefficient (MCC)** — korelasi menyeluruh dari seluruh sel *confusion matrix* pada data tidak seimbang.

Visualisasi hasil evaluasi lengkap tersedia langsung di tab **📊 Evaluasi & Metrik Model** pada aplikasi Streamlit maupun folder `evaluation/`.

---

## 🚀 Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📚 Referensi Utama
- Choi, B. Y. (2025). *Investigating CNN-based Deep Learning and Traditional Machine Learning Algorithms for Posture Identification Using Real and Synthetic Images*. NHSJS.
- Han, S.-Y., et al. (2026). *The cervicovertebral angle as an associated factor of neck pain in female manufacturing workers*. BMC Musculoskeletal Disorders, 27:759.
- Nawal, A., et al. (2025). *Screening of Forward Head Posture Through Measurement of Craniovertebral Angle in Medical Students*. JHWCR, III(I).
- Xu, M., et al. (2023). *A Comprehensive Survey of Image Augmentation Techniques for Deep Learning*. Pattern Recognition.
- Bassi, P. R. A. S., et al. (2024). *Improving deep neural network generalization and robustness to background bias*. Nature Communications.
