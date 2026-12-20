"""
Aplikasi Streamlit: Deteksi Postur Duduk (Forward Head Posture) Berbasis Deep Learning.
Arsitektur Utama:
- MultiTaskPoseNet (PyTorch Residual MLP + Auxiliary CVA Regression, FS_C 62 fitur biomekanik)
- CalibratedPoseResMLP (PyTorch Multi-Anchor Calibrated ResMLP, FS_Cal 86 fitur setelah kalibrasi)
- Visual CNN pendamping (ResNet50) opsional hanya untuk visualisasi Grad-CAM.

Fitur utama aplikasi:
1. Bebas bias warna dinding / pencahayaan ruangan (fitur koordinat MediaPipe ternormalisasi).
2. Dilengkapi Kalibrasi Postur Tegak di awal (1–3 foto) agar akurasi lebih personal & stabil.
3. Tab Evaluasi & Metrik Model yang 100% sama dengan notebook Colab & laporan (7 metrik lengkap).
4. Tab Tentang & Demografi yang memuat sebaran gender (100% laki-laki) & bukti foto samping Kinovea.
"""

import glob
import os

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models as tv_models, transforms

# ---------------------------------------------------------------------------
# Konfigurasi global
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_PATH = os.path.join(BASE_DIR, "pose_landmarker_full.task")
BUNDLE_PATH = os.path.join(BASE_DIR, "model", "model_final_DeepLearning_Postur.pth")
CNN_PATH = os.path.join(BASE_DIR, "model", "model_final.pth")
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

MIN_VISIBILITY = 0.5
MAX_SISI_GAMBAR = 1600
DEVICE = torch.device("cpu")

KP = {
    "nose": 0, "eye_l": 2, "eye_r": 5,
    "ear_l": 7, "ear_r": 8, "mouth_l": 9, "mouth_r": 10,
    "shoulder_l": 11, "shoulder_r": 12,
}

INFO_KELAS = {
    "Tegak": ("Postur Anda sudah baik dan sejajar. Pertahankan posisi ini.", "success"),
    "Agak_Bungkuk": ("Kepala mulai condong ke depan. Tegakkan punggung dan tarik dagu sedikit ke belakang.", "warning"),
    "Bungkuk": ("Postur membungkuk terdeteksi. Luruskan punggung, rapatkan bahu ke belakang, dan istirahat sejenak.", "error"),
}

PENJELASAN_METRIK = [
    ("Accuracy", "Proporsi total prediksi yang benar dari seluruh foto uji.", "Memberi gambaran umum seberapa sering model menebak benar, tetapi kurang adil bila dipakai sendiri karena kelas Bungkuk mendominasi 55,1% data."),
    ("Balanced Accuracy", "Rata-rata recall dari ketiga kelas postur (Tegak, Agak Bungkuk, Bungkuk).", "Menjamin kelas minoritas (Tegak 22,2% dan Agak Bungkuk 22,8%) dihitung setara dengan kelas mayoritas Bungkuk."),
    ("F1-Macro", "Rata-rata harmonik precision dan recall yang dihitung merata per kelas.", "Menjadi metrik utama pemilihan model karena langsung menghukum model yang mengabaikan kelas transisi Agak Bungkuk."),
    ("Precision Macro (& per kelas)", "Persentase ketepatan ketika model memprediksi suatu kelas tertentu.", "Penting untuk menekan false alarm (peringatan palsu) agar pengguna yang duduk tegak tidak terus-menerus dianggap membungkuk."),
    ("ROC-AUC (OvR Macro)", "Luas di bawah kurva ROC untuk mengukur daya pisah antar kelas di semua threshold.", "Menilai kualitas pemeringkatan probabilitas model terlepas dari satu angka batas tertentu (dihitung presisi float64)."),
    ("Cohen's Kappa & QWK", "Kesepakatan prediksi terhadap label asli setelah mengoreksi faktor kebetulan.", "Quadratic Weighted Kappa (QWK) memberi penalti jauh lebih berat untuk salah ekstrem Tegak ↔ Bungkuk dibanding geser 1 tingkat ke Agak Bungkuk."),
    ("Matthews Correlation Coefficient (MCC)", "Korelasi menyeluruh antara label aktual dan prediksi dari seluruh sel confusion matrix.", "Tetap stabil dan objektif pada dataset tidak seimbang karena memperhitungkan TP, TN, FP, dan FN sekaligus."),
]


# ---------------------------------------------------------------------------
# Arsitektur PyTorch (identik dengan notebook Colab)
# ---------------------------------------------------------------------------
class MultiTaskPoseNet(nn.Module):
    def __init__(self, in_dim, n_classes=3, hidden=64, drop=0.35):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(drop)
        )
        self.res = nn.Sequential(
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden)
        )
        self.act = nn.SiLU()
        self.cls_head = nn.Linear(hidden, n_classes)
        self.reg_head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.inp(x)
        h = self.act(h + self.res(h))
        return self.cls_head(h), self.reg_head(h).squeeze(-1)


def bangun_cnn(arch_name, n_classes):
    if arch_name == "AlexNet":
        m = tv_models.alexnet(weights=None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, n_classes)
    elif arch_name == "VGG16":
        m = tv_models.vgg16(weights=None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, n_classes)
    elif arch_name == "ResNet18":
        m = tv_models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch_name == "ResNet50":
        m = tv_models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch_name == "DenseNet121":
        m = tv_models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, n_classes)
    else:
        raise ValueError(f"Arsitektur tidak dikenali: {arch_name}")
    return m


# ---------------------------------------------------------------------------
# Pemuatan model (di-cache agar cepat)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model Deep Learning Postur...")
def muat_bundle_dl():
    if not os.path.exists(BUNDLE_PATH):
        raise FileNotFoundError(f"Bundle model tidak ditemukan di {BUNDLE_PATH}")
    ckpt = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)

    base_model = MultiTaskPoseNet(int(ckpt["base_in_dim"]), len(ckpt["class_names"]))
    base_model.load_state_dict(ckpt["base_state_dict"])
    base_model.eval().to(DEVICE)

    cal_model = MultiTaskPoseNet(int(ckpt["cal_in_dim"]), len(ckpt["class_names"]))
    cal_model.load_state_dict(ckpt["cal_state_dict"])
    cal_model.eval().to(DEVICE)

    return base_model, cal_model, ckpt


@st.cache_resource(show_spinner="Memuat model CNN Grad-CAM...")
def muat_cnn_gradcam():
    if not os.path.exists(CNN_PATH):
        return None, None
    ckpt = torch.load(CNN_PATH, map_location="cpu", weights_only=False)
    m = bangun_cnn(ckpt["model_architecture"], len(ckpt["class_names"]))
    state = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in ckpt["state_dict"].items()}
    m.load_state_dict(state)
    m.eval().to(DEVICE)
    meta = {
        "arsitektur": ckpt["model_architecture"],
        "class_names": ckpt["class_names"],
        "input_size": tuple(ckpt.get("input_size", (224, 224))),
        "mean": ckpt.get("mean", [0.485, 0.456, 0.406]),
        "std": ckpt.get("std", [0.229, 0.224, 0.225]),
    }
    return m, meta


@st.cache_resource(show_spinner="Memuat MediaPipe Pose Landmarker...")
def muat_landmarker():
    if not os.path.exists(TASK_PATH):
        raise FileNotFoundError("File pose_landmarker_full.task tidak ditemukan.")
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=TASK_PATH),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(opts)


# ---------------------------------------------------------------------------
# Ekstraksi Landmark & Feature Engineering FS_C (identik dengan notebook!)
# ---------------------------------------------------------------------------
def euclidean(p1, p2):
    return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


def calc_angle(p1, p2):
    dx = p2[0] - p1[0]
    dy = -(p2[1] - p1[1])
    return float(np.degrees(np.arctan2(dy, dx)))


def hitung_crop_tubuh_atas(coords, w, h):
    xs = [c[0] for c in coords.values()]
    ys = [c[1] for c in coords.values()]
    cx = float(np.mean([coords["shoulder_l"][0], coords["shoulder_r"][0], coords["nose"][0]]))
    cy = float(0.5 * (min(ys) + max(ys)))
    sh_w = euclidean(coords["shoulder_l"][:2], coords["shoulder_r"][:2])
    span = max(max(xs) - min(xs), max(ys) - min(ys), sh_w)
    side = int(min(max(span * 1.45, 224), min(w, h)))
    half = side // 2
    x1 = int(np.clip(cx - half, 0, max(0, w - side)))
    y1 = int(np.clip(cy - half, 0, max(0, h - side)))
    return (x1, y1, min(w, x1 + side), min(h, y1 + side))


def ekstrak_fitur_fsc(img_rgb):
    """Mendeteksi landmark MediaPipe dan membentuk dictionary 62 fitur biomekanik FS_C."""
    h, w = img_rgb.shape[:2]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
    hasil = muat_landmarker().detect(mp_image)
    if not hasil.pose_landmarks:
        return None, None, None, "Pose tidak terdeteksi. Pastikan kepala dan kedua bahu terlihat jelas."

    lm = hasil.pose_landmarks[0]
    min_vis = min(lm[i].visibility for i in KP.values())
    if min_vis < MIN_VISIBILITY:
        return None, None, None, f"Visibilitas titik tubuh rendah ({min_vis:.2f}). Perbaiki pencahayaan atau posisi duduk."

    coords = {n: np.array([lm[i].x * w, lm[i].y * h, lm[i].z], dtype=np.float64) for n, i in KP.items()}
    if any(not (0 <= c[0] <= w and 0 <= c[1] <= h) for c in coords.values()):
        return None, None, None, "Ada titik tubuh di luar bingkai. Mundurkan sedikit posisi duduk atau kamera."

    pt_sh_l = coords["shoulder_l"]
    pt_sh_r = coords["shoulder_r"]
    pt_sh_mid = (pt_sh_l + pt_sh_r) / 2.0
    coords["eye_mid"] = (coords["eye_l"] + coords["eye_r"]) / 2.0
    coords["ear_mid"] = (coords["ear_l"] + coords["ear_r"]) / 2.0
    coords["mouth_mid"] = (coords["mouth_l"] + coords["mouth_r"]) / 2.0

    sh_w = euclidean(pt_sh_l[:2], pt_sh_r[:2])
    if sh_w < 10.0:
        return None, None, None, "Lebar bahu tidak valid. Pastikan kedua bahu terlihat menghadap kamera."

    sh_w_norm = sh_w / float(w)
    feat = {}
    for part in ["nose", "eye_l", "eye_r", "eye_mid", "ear_l", "ear_r", "ear_mid", "mouth_mid"]:
        pt = coords[part]
        d_px = euclidean(pt[:2], pt_sh_mid[:2])
        if part == "nose":
            feat["normalized_nose_distance"] = d_px / sh_w
        else:
            feat[f"dist_mid_{part}"] = d_px / sh_w
        if part in ["nose", "eye_mid", "ear_mid", "mouth_mid"]:
            feat[f"dy_{part}"] = (pt_sh_mid[1] - pt[1]) / sh_w
        if part in ["nose", "eye_mid", "ear_mid"]:
            feat[f"dz_{part}"] = float(pt_sh_mid[2] - pt[2]) / sh_w_norm

    for part in ["nose", "eye_l", "eye_r", "ear_l", "ear_r", "mouth_l", "mouth_r"]:
        pt = coords[part]
        feat[f"dist_{part}_to_sh_l"] = euclidean(pt[:2], pt_sh_l[:2]) / sh_w
        feat[f"dist_{part}_to_sh_r"] = euclidean(pt[:2], pt_sh_r[:2]) / sh_w
        feat[f"angle_{part}_to_sh_l"] = calc_angle(pt_sh_l[:2], pt[:2])
        feat[f"angle_{part}_to_sh_r"] = calc_angle(pt_sh_r[:2], pt[:2])

    feat["shoulder_tilt_deg"] = calc_angle(pt_sh_r[:2], pt_sh_l[:2])
    feat["head_tilt_deg"] = calc_angle(coords["ear_r"][:2], coords["ear_l"][:2])
    feat["head_angle"] = 90.0 - calc_angle(pt_sh_mid[:2], coords["nose"][:2])
    feat["inter_ear_ratio"] = euclidean(coords["ear_l"][:2], coords["ear_r"][:2]) / sh_w
    feat["inter_eye_ratio"] = euclidean(coords["eye_l"][:2], coords["eye_r"][:2]) / sh_w

    # 14 fitur biomekanik tambahan (FS_C)
    feat["ratio_dy_nose_dist"] = feat["dy_nose"] / (feat["normalized_nose_distance"] + 1e-6)
    feat["ratio_dy_mouth_nose"] = feat["dy_mouth_mid"] / (feat["dy_nose"] + 1e-6)
    feat["ratio_dy_ear_nose"] = feat["dy_ear_mid"] / (feat["dy_nose"] + 1e-6)
    feat["pitch_eye_ear"] = feat["dy_eye_mid"] - feat["dy_ear_mid"]
    feat["pitch_nose_ear"] = feat["dy_nose"] - feat["dy_ear_mid"]
    feat["pitch_mouth_ear"] = feat["dy_mouth_mid"] - feat["dy_ear_mid"]
    feat["face_height_ratio"] = feat["dy_eye_mid"] - feat["dy_mouth_mid"]
    feat["face_area_ratio"] = feat["inter_eye_ratio"] * feat["face_height_ratio"]
    feat["mean_angle_mouth_sh"] = 0.5 * (feat["angle_mouth_l_to_sh_l"] + (180.0 - feat["angle_mouth_r_to_sh_r"]))
    feat["mean_angle_nose_sh"] = 0.5 * (feat["angle_nose_to_sh_l"] + (180.0 - feat["angle_nose_to_sh_r"]))
    feat["mean_angle_ear_sh"] = 0.5 * (feat["angle_ear_l_to_sh_l"] + (180.0 - feat["angle_ear_r_to_sh_r"]))
    feat["mean_dist_mouth_sh"] = 0.5 * (feat["dist_mouth_l_to_sh_l"] + feat["dist_mouth_r_to_sh_r"])
    feat["asym_angle_mouth"] = abs(feat["angle_mouth_l_to_sh_l"] - (180.0 - feat["angle_mouth_r_to_sh_r"]))
    feat["asym_dist_ear"] = abs(feat["dist_ear_l_to_sh_l"] - feat["dist_ear_r_to_sh_r"])

    crop_box = hitung_crop_tubuh_atas(coords, w, h)
    return feat, coords, crop_box, None


def prediksi_postur(feat_dict, base_model, cal_model, ckpt, cal_baseline=None):
    """Menjalankan inferensi MultiTaskPoseNet (+ CalibratedPoseResMLP bila sudah dikalibrasi)."""
    feat_names = ckpt["base_feat_names"]
    x_abs = np.array([feat_dict[f] for f in feat_names], dtype=np.float64)

    # 1. Base MultiTaskPoseNet (FS_C -> corr filter)
    x_base_sel = x_abs[ckpt["base_selected_idx"]]
    x_base_scaled = (x_base_sel - ckpt["base_scaler_mean"]) / (ckpt["base_scaler_scale"] + 1e-8)
    with torch.no_grad():
        logits_b, cva_b_norm = base_model(torch.tensor(x_base_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE))
        probs_b = torch.softmax(logits_b.float(), dim=1)[0].cpu().numpy()
        cva_est = float(cva_b_norm.item() * 15.0 + 45.0)

    if cal_baseline is None:
        return probs_b, cva_est, "MultiTaskPoseNet (Tanpa Kalibrasi)"

    # 2. CalibratedPoseResMLP (FS_Cal: 62 abs + 12 delta + 12 ratio)
    key_feats = ckpt["cal_key_features"]
    cur_k = np.array([feat_dict[f] for f in key_feats], dtype=np.float64)
    anc_k = np.array([cal_baseline[f] for f in key_feats], dtype=np.float64)
    rel_d = cur_k - anc_k
    rel_r = cur_k / (np.abs(anc_k) + 1e-4)
    x_cal_raw = np.concatenate([x_abs, rel_d, rel_r])
    x_cal_scaled = (x_cal_raw - ckpt["cal_scaler_mean"]) / (ckpt["cal_scaler_scale"] + 1e-8)

    with torch.no_grad():
        logits_c, cva_c_norm = cal_model(torch.tensor(x_cal_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE))
        probs_c = torch.softmax(logits_c.float(), dim=1)[0].cpu().numpy()
        cva_c = float(cva_c_norm.item() * 15.0 + 45.0)

    # Blend terkalibrasi (65% CalibratedPoseResMLP + 35% MultiTaskPoseNet)
    probs_final = 0.65 * probs_c + 0.35 * probs_b
    cva_final = 0.65 * cva_c + 0.35 * cva_est
    return probs_final, cva_final, "Ensemble Terkalibrasi (CalibratedPoseResMLP + MultiTaskPoseNet)"


# ---------------------------------------------------------------------------
# Grad-CAM Opsional (dari model CNN pendamping)
# ---------------------------------------------------------------------------
def buat_gradcam_cnn(img_rgb, crop_box, cnn_model, cnn_meta, target_class):
    x1, y1, x2, y2 = crop_box
    crop = cv2.resize(img_rgb[y1:y2, x1:x2], cnn_meta["input_size"][::-1], interpolation=cv2.INTER_AREA)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=cnn_meta["mean"], std=cnn_meta["std"]),
    ])
    tensor = tf(Image.fromarray(crop)).unsqueeze(0).to(DEVICE)

    for p in cnn_model.parameters():
        p.requires_grad = True
    layer = cnn_model.layer4[-1] if cnn_meta["arsitektur"] in ("ResNet18", "ResNet50") else cnn_model.features[-1]
    acts, grads = [], []
    fh = layer.register_forward_hook(lambda m, i, o: acts.append(o.detach()))
    bh = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0].detach()))
    try:
        cnn_model.zero_grad()
        with torch.enable_grad():
            out = cnn_model(tensor)
            out[0, target_class].backward()
        w = torch.mean(grads[0], dim=[2, 3], keepdim=True)
        cam = F.relu(torch.sum(w * acts[0], dim=1).squeeze())
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-7)
        peta = cv2.resize(cam.cpu().numpy(), (crop.shape[1], crop.shape[0]))
    finally:
        fh.remove()
        bh.remove()

    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * peta), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.clip(heat * 0.4 + crop * 0.6, 0, 255).astype(np.uint8), crop


# ---------------------------------------------------------------------------
# Utilitas Tampilan
# ---------------------------------------------------------------------------
def baca_gambar(file_obj):
    img = ImageOps.exif_transpose(Image.open(file_obj)).convert("RGB")
    if max(img.size) > MAX_SISI_GAMBAR:
        img.thumbnail((MAX_SISI_GAMBAR, MAX_SISI_GAMBAR))
    return np.array(img)


def gambar_anotasi(img_rgb, coords, crop_box):
    out = img_rgb.copy()
    t = max(2, out.shape[1] // 300)
    x1, y1, x2, y2 = crop_box
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), t)
    # Garis bahu & hidung -> bahu
    sh_l = (int(coords["shoulder_l"][0]), int(coords["shoulder_l"][1]))
    sh_r = (int(coords["shoulder_r"][0]), int(coords["shoulder_r"][1]))
    sh_m = ((sh_l[0] + sh_r[0]) // 2, (sh_l[1] + sh_r[1]) // 2)
    nose = (int(coords["nose"][0]), int(coords["nose"][1]))
    cv2.line(out, sh_l, sh_r, (0, 255, 120), t)
    cv2.line(out, sh_m, nose, (255, 220, 0), t)
    for k in ["nose", "eye_l", "eye_r", "ear_l", "ear_r", "mouth_l", "mouth_r", "shoulder_l", "shoulder_r"]:
        cv2.circle(out, (int(coords[k][0]), int(coords[k][1])), t * 2, (255, 60, 60), -1)
    return out


def tampilkan_hasil_deteksi(img_rgb, base_model, cal_model, ckpt, tampilkan_cam):
    feat, coords, crop_box, err = ekstrak_fitur_fsc(img_rgb)
    if err:
        st.error(err)
        return

    cal_samples = st.session_state.get("cal_samples", [])
    cal_baseline = None
    if cal_samples:
        cal_baseline = {
            k: float(np.mean([s[k] for s in cal_samples]))
            for k in ckpt["cal_key_features"]
        }

    probs, cva_est, mode_label = prediksi_postur(feat, base_model, cal_model, ckpt, cal_baseline)
    idx = int(np.argmax(probs))
    kelas = ckpt["class_names"][idx]
    pesan, tipe = INFO_KELAS[kelas]

    getattr(st, tipe)(
        f"**Hasil: {kelas.replace('_', ' ')}** (keyakinan {probs[idx]*100:.1f}%)\n\n"
        f"{pesan}\n\n"
        f"*Model aktif:* `{mode_label}`"
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimasi CVA Relatif", f"{np.clip(cva_est, 5, 75):.1f}°")
    if cal_baseline:
        delta_nose = feat["dy_nose"] - cal_baseline["dy_nose"]
        delta_ang = feat["mean_angle_mouth_sh"] - cal_baseline["mean_angle_mouth_sh"]
        m2.metric("Δ Tinggi Hidung (vs Tegak)", f"{delta_nose:+.3f}")
        m3.metric("Δ Sudut Mulut–Bahu", f"{delta_ang:+.1f}°")
    else:
        m2.metric("Tinggi Hidung Ternormalisasi", f"{feat['dy_nose']:.3f}")
        m3.metric("Sudut Mulut–Bahu", f"{feat['mean_angle_mouth_sh']:.1f}°")
        st.info("💡 **Tips:** Lakukan **Kalibrasi Postur Tegak** di atas terlebih dahulu agar prediksi menyesuaikan panjang leher, posisi kursi, dan kemiringan layar Anda.")

    kol1, kol2 = st.columns(2)
    kol1.image(gambar_anotasi(img_rgb, coords, crop_box), caption="9 Landmark MediaPipe & Area Tubuh Atas", use_container_width=True)
    if tampilkan_cam:
        cnn_m, cnn_meta = muat_cnn_gradcam()
        if cnn_m is not None:
            cam_img, _ = buat_gradcam_cnn(img_rgb, crop_box, cnn_m, cnn_meta, idx)
            kol2.image(cam_img, caption="Grad-CAM CNN Pendamping (area perhatian visual)", use_container_width=True)
        else:
            kol2.info("File CNN Grad-CAM opsional tidak tersedia.")
    else:
        x1, y1, x2, y2 = crop_box
        kol2.image(img_rgb[y1:y2, x1:x2], caption="Crop Tubuh Atas", use_container_width=True)

    df_p = pd.DataFrame({
        "Kelas": [c.replace("_", " ") for c in ckpt["class_names"]],
        "Probabilitas (%)": probs * 100.0,
    })
    st.bar_chart(df_p.set_index("Kelas"), y="Probabilitas (%)", horizontal=True)


# ---------------------------------------------------------------------------
# Antarmuka Utama
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Deteksi Postur Bungkuk (Deep Learning)", page_icon="🪑", layout="wide")
    st.title("🪑 Deteksi Postur Bungkuk Pengguna Laptop (Deep Learning)")
    st.caption("Proyek UAS IS794 Deep Learning — Kelompok 10 (A+) | PyTorch Deep Learning + MediaPipe Pose Landmarker")

    if "cal_samples" not in st.session_state:
        st.session_state["cal_samples"] = []

    try:
        base_model, cal_model, ckpt = muat_bundle_dl()
        muat_landmarker()
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        st.stop()

    # Sidebar status
    with st.sidebar:
        st.header("Status Sistem")
        n_cal = len(st.session_state["cal_samples"])
        if n_cal > 0:
            st.success(f"✅ Terkalibrasi ({n_cal} foto postur Tegak)")
            if st.button("🔄 Reset Kalibrasi", use_container_width=True):
                st.session_state["cal_samples"] = []
                st.rerun()
        else:
            st.warning("⚠️ Belum dikalibrasi")
            st.caption("Disarankan ambil 1–3 foto pose Tegak agar prediksi lebih akurat di tubuh dan kamera Anda.")

        st.divider()
        st.write("**Arsitektur Utama:** `MultiTaskPoseNet` & `CalibratedPoseResMLP` (PyTorch)")
        st.write("**Fitur:** `FS_C` (62 fitur biomekanik MediaPipe) — bebas bias warna dinding ruangan.")
        st.write("**Ambang CVA (Han et al., 2026):** Tegak > 51,54° | Agak Bungkuk 42,27°–51,54° | Bungkuk ≤ 42,27°")
        tampilkan_cam = st.toggle("Tampilkan Grad-CAM CNN (opsional)", value=False)
        st.divider()
        st.markdown("[GitHub Repository](https://github.com/DarrellFX/postur-app)")

    tab_deteksi, tab_eval, tab_tentang = st.tabs([
        "🎯 Kalibrasi & Deteksi",
        "📊 Evaluasi & Metrik Model",
        "ℹ️ Tentang, Demografi & Dataset",
    ])

    # ------------------------------------------------------------------ TAB 1
    with tab_deteksi:
        st.subheader("Langkah 1 — Kalibrasi Awal Postur Tegak (Sangat Disarankan)")
        st.write(
            "Kalibrasi awal menyesuaikan deteksi dengan tinggi kursi, sudut kamera, serta proporsi tubuh dan leher Anda agar hasil prediksi lebih stabil dan akurat. "
            "Duduklah **tegak normal menghadap kamera** lalu simpan **1–3 foto referensi** sebagai patokan pribadi Anda."
        )

        with st.expander("Klik untuk melakukan / menambah foto Kalibrasi Postur Tegak", expanded=(len(st.session_state["cal_samples"]) == 0)):
            c_cam, c_up = st.columns(2)
            with c_cam:
                cal_cam = st.camera_input("Ambil foto saat duduk TEGAK", key="cal_cam_input")
                if cal_cam is not None and st.button("💾 Simpan Foto Kamera sebagai Kalibrasi Tegak"):
                    feat_c, _, _, err_c = ekstrak_fitur_fsc(baca_gambar(cal_cam))
                    if err_c:
                        st.error(err_c)
                    else:
                        st.session_state["cal_samples"].append({k: feat_c[k] for k in ckpt["cal_key_features"]})
                        st.success(f"Foto kalibrasi tersimpan! Total referensi Tegak: {len(st.session_state['cal_samples'])}.")
                        st.rerun()
            with c_up:
                cal_file = st.file_uploader("Atau unggah foto saat duduk TEGAK", type=["jpg", "jpeg", "png"], key="cal_file_input")
                if cal_file is not None and st.button("💾 Simpan File sebagai Kalibrasi Tegak"):
                    feat_c, _, _, err_c = ekstrak_fitur_fsc(baca_gambar(cal_file))
                    if err_c:
                        st.error(err_c)
                    else:
                        st.session_state["cal_samples"].append({k: feat_c[k] for k in ckpt["cal_key_features"]})
                        st.success(f"Foto kalibrasi tersimpan! Total referensi Tegak: {len(st.session_state['cal_samples'])}.")
                        st.rerun()

        st.divider()
        st.subheader("Langkah 2 — Cek Postur Duduk Anda")
        sub_cam, sub_up = st.tabs(["📷 Kamera Webcam", "🖼️ Unggah Foto"])
        with sub_cam:
            foto = st.camera_input("Ambil foto postur duduk yang ingin dicek", key="det_cam_input")
            if foto is not None:
                tampilkan_hasil_deteksi(baca_gambar(foto), base_model, cal_model, ckpt, tampilkan_cam)
        with sub_up:
            berkas = st.file_uploader("Pilih foto tampak depan", type=["jpg", "jpeg", "png"], key="det_file_input")
            if berkas is not None:
                tampilkan_hasil_deteksi(baca_gambar(berkas), base_model, cal_model, ckpt, tampilkan_cam)

    # ------------------------------------------------------------------ TAB 2
    with tab_eval:
        st.subheader("7 Komponen Evaluasi Model (Sama dengan Kode Colab & Laporan)")
        st.write("Seluruh angka di bawah ini berasal langsung dari evaluasi **10-Fold Leave-One-Subject-Out (LOSO)** pada model **Deep Learning** berbasis PyTorch.")

        df_penj = pd.DataFrame(PENJELASAN_METRIK, columns=["Metrik Evaluasi", "Tujuan / Apa yang Diukur", "Alasan Dipakai pada Kasus Postur FHP"])
        st.dataframe(df_penj, use_container_width=True, hide_index=True)

        loso_csv = os.path.join(EVAL_DIR, "laporan_metrik_LOSO_DL.csv")
        pool_csv = os.path.join(EVAL_DIR, "laporan_metrik_pooled_DL.csv")
        opt_csv = os.path.join(EVAL_DIR, "perbandingan_sebelum_sesudah_optimasi.csv")
        cal_csv = os.path.join(EVAL_DIR, "evaluasi_kalibrasi_awal.csv")

        if os.path.exists(loso_csv):
            st.markdown("### Hasil 10-Fold LOSO (Skema 3 Kelas — Mean ± Std antar Subjek)")
            df_l = pd.read_csv(loso_csv)
            st.dataframe(df_l[df_l["skema"] == "3kelas"].drop(columns=["skema"]), use_container_width=True, hide_index=True)

        if os.path.exists(pool_csv):
            with st.expander("Lihat Tabel Agregasi Pooled (Gabungan Seluruh OOF)"):
                df_p = pd.read_csv(pool_csv)
                st.dataframe(df_p[df_p["skema"] == "3kelas"].drop(columns=["skema"]), use_container_width=True, hide_index=True)

        if os.path.exists(opt_csv):
            st.markdown("### Perbandingan Sebelum vs Sesudah Optimasi")
            st.dataframe(pd.read_csv(opt_csv), use_container_width=True, hide_index=True)

        if os.path.exists(cal_csv):
            st.markdown("### Dampak Kalibrasi Awal 1-Foto (Before vs After Calibration)")
            st.dataframe(pd.read_csv(cal_csv), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        for col, fname, cap in [
            (c1, "eval_perbandingan_optimasi_DL.png", "Grafik Sebelum vs Sesudah Optimasi"),
            (c2, "eval_learning_curves_DL.png", "Kurva Pelatihan & Validasi (Loss & F1-Macro)"),
        ]:
            fp = os.path.join(EVAL_DIR, fname)
            if os.path.exists(fp):
                col.image(fp, caption=cap, use_container_width=True)

        cm_p = os.path.join(EVAL_DIR, "eval_confusion_matrix_DL.png")
        if os.path.exists(cm_p):
            st.image(cm_p, caption="Confusion Matrix Ternormalisasi (Pooled OOF, 3 Kelas)", use_container_width=True)

    # ------------------------------------------------------------------ TAB 3
    with tab_tentang:
        st.subheader("Persebaran Demografi Dataset Primer")
        st.write(
            "Dataset terdiri dari **325 foto tampak depan** (`1280 × 720` piksel) dari **10 subjek mahasiswa**. "
            "Seluruh subjek berjenis kelamin **laki-laki (10 subjek / 100%, 0 perempuan / 0%)** karena pengumpulan data dilakukan di lingkungan tim proyek. "
            "Ini dicatat sebagai keterbatasan penelitian, terutama karena ambang CVA Han et al. (2026) berasal dari 135 pekerja perempuan; "
            "namun penelitian Nawal et al. (2025) pada 180 mahasiswa menunjukkan tidak ada perbedaan signifikan FHP antar gender (`p = 0,407`)."
        )
        demo_img = os.path.join(ASSETS_DIR, "eda_demografi_gender.png")
        if os.path.exists(demo_img):
            st.image(demo_img, caption="Persebaran Gender dan Komposisi Kelas per Subjek", use_container_width=True)

        st.subheader("Cara Pengambilan Foto Dataset & Bukti Foto Tampak Samping")
        st.markdown(
            """
            1. Subjek duduk di depan laptop dalam pose target (**Tegak**, **Agak Bungkuk**, atau **Bungkuk**).
            2. Dua kamera memotret **bersamaan**: kamera ponsel dari **sisi samping** dan webcam laptop dari **depan**.
            3. Sudut **CVA** diukur pada foto samping memakai **Kinovea** (garis horizontal C7 ke tragus telinga).
            4. Hasil sudut CVA menentukan folder label: `Tegak` (> 51,54°), `Agak_Bungkuk` (42,27°–51,54°), `Bungkuk` (≤ 42,27°).
            5. Foto depan disimpan dengan format `{nomor}_{subjek}_{CVA}deg.jpg`.
            """
        )
        side_img = os.path.join(ASSETS_DIR, "bukti_pengambilan_foto_samping.png")
        if os.path.exists(side_img):
            st.image(side_img, caption="Bukti Foto Tampak Samping (Kinovea CVA) & Foto Depan Webcam Serentak", use_container_width=True)

        st.info("Catatan: Aplikasi ini bersifat edukatif/skrining awal dan bukan alat diagnosis medis.")


if __name__ == "__main__":
    main()
