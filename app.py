"""
Aplikasi Streamlit: Deteksi Postur Duduk (Forward Head Posture) dari webcam.

Alur inferensi (sama persis dengan notebook Colab):
1. MediaPipe PoseLandmarker mendeteksi 9 titik wajah dan bahu.
2. Dibuat kotak persegi tubuh bagian atas (upper-body crop).
3. Hasil crop di-resize ke 224 x 224 lalu dinormalisasi ImageNet.
4. CNN hasil pelatihan (checkpoint .pth) memprediksi 3 kelas postur.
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
MIN_VISIBILITY = 0.5
MAX_SISI_GAMBAR = 1600  # gambar yang terlalu besar diperkecil agar proses cepat
DEVICE = torch.device("cpu")  # Streamlit Cloud tidak menyediakan GPU

# Indeks landmark MediaPipe yang dipakai pada notebook
KP = {
    "nose": 0, "eye_l": 2, "eye_r": 5,
    "ear_l": 7, "ear_r": 8, "mouth_l": 9, "mouth_r": 10,
    "shoulder_l": 11, "shoulder_r": 12,
}

# Informasi tampilan untuk tiap kelas
INFO_KELAS = {
    "Tegak": ("Postur Anda sudah baik. Pertahankan posisi ini.", "success"),
    "Agak_Bungkuk": ("Kepala mulai condong ke depan. Coba tegakkan punggung dan mundurkan dagu.", "warning"),
    "Bungkuk": ("Postur membungkuk terdeteksi. Luruskan punggung, rapatkan bahu ke belakang, dan istirahat sejenak.", "error"),
}


# ---------------------------------------------------------------------------
# Pemuatan model (di-cache agar tidak dimuat ulang pada setiap interaksi)
# ---------------------------------------------------------------------------
def cari_checkpoint():
    """Mencari file checkpoint .pth di folder model/ atau folder utama aplikasi."""
    kandidat = sorted(glob.glob(os.path.join(BASE_DIR, "model", "*.pth")))
    kandidat += sorted(glob.glob(os.path.join(BASE_DIR, "*.pth")))
    return kandidat[0] if kandidat else None


def bangun_model(arch_name, n_classes):
    """
    Membangun arsitektur CNN kosong tanpa mengunduh bobot ImageNet.
    Bobot hasil pelatihan akan dimuat dari checkpoint sesudahnya.
    """
    if arch_name == "AlexNet":
        model = tv_models.alexnet(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, n_classes)
    elif arch_name == "VGG16":
        model = tv_models.vgg16(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, n_classes)
    elif arch_name == "ResNet18":
        model = tv_models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    elif arch_name == "ResNet50":
        model = tv_models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    elif arch_name == "DenseNet121":
        model = tv_models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, n_classes)
    else:
        raise ValueError(f"Arsitektur tidak dikenali: {arch_name}")
    return model


@st.cache_resource(show_spinner="Memuat model CNN...")
def muat_model():
    """
    Memuat checkpoint, membangun arsitektur, mengisi bobot, lalu mengembalikan
    model dalam mode eval beserta metadata prapemrosesan.
    """
    path = cari_checkpoint()
    if path is None:
        raise FileNotFoundError("File checkpoint .pth tidak ditemukan di folder model/.")

    # weights_only=False karena checkpoint berisi metadata (dict) selain tensor.
    # Hanya muat checkpoint milik sendiri yang dipercaya.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
    model = bangun_model(ckpt["model_architecture"], len(class_names))

    # Bobot boleh tersimpan dalam float16 (hasil ekspor ringan), ubah ke float32
    state = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state)
    model.eval().to(DEVICE)

    meta = {
        "arsitektur": ckpt["model_architecture"],
        "strategi": ckpt.get("strategi", "-"),
        "class_names": class_names,
        "input_size": tuple(ckpt.get("input_size", (224, 224))),
        "use_crop": bool(ckpt.get("use_upper_body_crop", True)),
        "mean": ckpt.get("mean", [0.485, 0.456, 0.406]),
        "std": ckpt.get("std", [0.229, 0.224, 0.225]),
        "best_val_f1": ckpt.get("best_val_f1"),
    }
    return model, meta


@st.cache_resource(show_spinner="Memuat MediaPipe Pose...")
def muat_landmarker():
    """Membuat PoseLandmarker mode gambar tunggal (satu pose per gambar)."""
    if not os.path.exists(TASK_PATH):
        raise FileNotFoundError("File pose_landmarker_full.task tidak ditemukan.")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=TASK_PATH),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


# ---------------------------------------------------------------------------
# Prapemrosesan gambar (disalin dari notebook agar identik dengan saat training)
# ---------------------------------------------------------------------------
def euclidean(p1, p2):
    """Jarak Euclidean dua titik 2D."""
    return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


def hitung_crop_tubuh_atas(coords, w, h):
    """
    Membentuk kotak persegi yang melingkupi kepala hingga bahu.
    Kotak dipusatkan pada rata-rata hidung dan kedua bahu, dengan margin 1,45 kali
    rentang titik, dan dibatasi agar tidak keluar dari bingkai gambar.
    """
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


def deteksi_landmark(img_rgb):
    """
    Menjalankan MediaPipe lalu memvalidasi hasilnya dengan aturan yang sama seperti
    pada notebook: pose harus terdeteksi, visibilitas minimal 0,5, titik berada di
    dalam bingkai, dan lebar bahu valid. Mengembalikan (coords, crop_box, pesan_error).
    """
    h, w = img_rgb.shape[:2]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
    hasil = muat_landmarker().detect(mp_image)

    if not hasil.pose_landmarks:
        return None, None, "Pose tidak terdeteksi. Pastikan kepala dan kedua bahu terlihat jelas."

    lm = hasil.pose_landmarks[0]
    min_vis = min(lm[i].visibility for i in KP.values())
    if min_vis < MIN_VISIBILITY:
        return None, None, f"Visibilitas titik tubuh rendah ({min_vis:.2f}). Perbaiki pencahayaan atau posisi duduk."

    coords = {n: np.array([lm[i].x * w, lm[i].y * h, lm[i].z], dtype=np.float64) for n, i in KP.items()}
    if any(not (0 <= c[0] <= w and 0 <= c[1] <= h) for c in coords.values()):
        return None, None, "Ada titik tubuh yang berada di luar bingkai. Mundurkan kamera atau geser posisi duduk."

    if euclidean(coords["shoulder_l"][:2], coords["shoulder_r"][:2]) < 10.0:
        return None, None, "Lebar bahu tidak valid. Pastikan kedua bahu terlihat."

    return coords, hitung_crop_tubuh_atas(coords, w, h), None


def siapkan_tensor(img_rgb, crop_box, meta):
    """
    Memotong area tubuh atas, resize ke ukuran input (INTER_AREA seperti training),
    lalu mengubahnya menjadi tensor ternormalisasi berbentuk (1, 3, H, W).
    """
    if meta["use_crop"] and crop_box is not None:
        x1, y1, x2, y2 = crop_box
        img_rgb = img_rgb[y1:y2, x1:x2]
    h_in, w_in = meta["input_size"]
    img_rgb = cv2.resize(img_rgb, (w_in, h_in), interpolation=cv2.INTER_AREA)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=meta["mean"], std=meta["std"]),
    ])
    return img_rgb, tf(Image.fromarray(img_rgb)).unsqueeze(0).to(DEVICE)


def prediksi(model, tensor):
    """Menghitung probabilitas softmax tiap kelas tanpa menghitung gradien."""
    with torch.no_grad():
        return torch.softmax(model(tensor), dim=1)[0].cpu().numpy()


# ---------------------------------------------------------------------------
# Grad-CAM (opsional) untuk melihat area gambar yang memengaruhi keputusan model
# ---------------------------------------------------------------------------
class GradCAM:
    """Grad-CAM memakai forward hook dan full backward hook pada satu layer target."""

    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self.fh = target_layer.register_forward_hook(self._simpan_aktivasi)
        self.bh = target_layer.register_full_backward_hook(self._simpan_gradien)

    def _simpan_aktivasi(self, module, inp, out):
        """Menyimpan keluaran layer saat forward."""
        self.activations = out.detach()

    def _simpan_gradien(self, module, grad_in, grad_out):
        """Menyimpan gradien keluaran layer saat backward."""
        self.gradients = grad_out[0].detach()

    def buat_peta(self, tensor, target_class):
        """Menghitung peta aktivasi ternormalisasi (0 sampai 1) untuk kelas target."""
        self.model.zero_grad()
        output = self.model(tensor)
        output[0, target_class].backward()
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = F.relu(torch.sum(weights * self.activations, dim=1).squeeze())
        cmin, cmax = cam.min(), cam.max()
        if cmax - cmin > 1e-7:
            cam = (cam - cmin) / (cmax - cmin)
        return cam.cpu().numpy()

    def lepas(self):
        """Melepas hook agar tidak menumpuk pada pemanggilan berikutnya."""
        self.fh.remove()
        self.bh.remove()


def layer_target_gradcam(model, arch_name):
    """Memilih layer konvolusi terakhir sesuai arsitektur."""
    if arch_name in ("ResNet18", "ResNet50"):
        return model.layer4[-1]
    if arch_name == "DenseNet121":
        return model.features.denseblock4
    return model.features[-1]  # AlexNet dan VGG16


def gambar_gradcam(model, meta, tensor, img_crop_rgb, target_class):
    """Menumpuk peta Grad-CAM berwarna jet di atas gambar crop."""
    for p in model.parameters():
        p.requires_grad = True  # diperlukan agar gradien mengalir ke layer target
    cam_obj = GradCAM(model, layer_target_gradcam(model, meta["arsitektur"]))
    try:
        with torch.enable_grad():
            peta = cam_obj.buat_peta(tensor, target_class)
    finally:
        cam_obj.lepas()
    peta = cv2.resize(peta, (img_crop_rgb.shape[1], img_crop_rgb.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * peta), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.clip(heat * 0.4 + img_crop_rgb * 0.6, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Utilitas tampilan
# ---------------------------------------------------------------------------
def baca_gambar(file_obj):
    """
    Membaca file dari kamera atau unggahan menjadi array RGB.
    Orientasi EXIF diperbaiki dan gambar raksasa diperkecil agar proses ringan.
    """
    img = ImageOps.exif_transpose(Image.open(file_obj)).convert("RGB")
    if max(img.size) > MAX_SISI_GAMBAR:
        img.thumbnail((MAX_SISI_GAMBAR, MAX_SISI_GAMBAR))
    return np.array(img)


def gambar_anotasi(img_rgb, coords, crop_box):
    """Menggambar titik landmark dan kotak crop di atas salinan gambar asli."""
    out = img_rgb.copy()
    tebal = max(2, out.shape[1] // 300)
    x1, y1, x2, y2 = crop_box
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), tebal)
    for c in coords.values():
        cv2.circle(out, (int(c[0]), int(c[1])), tebal * 2, (255, 60, 60), -1)
    return out


def tampilkan_hasil(img_rgb, model, meta, tampilkan_cam):
    """Menjalankan seluruh pipeline pada satu gambar lalu menampilkan hasilnya."""
    coords, crop_box, err = deteksi_landmark(img_rgb)
    if err:
        st.error(err)
        return

    img_crop, tensor = siapkan_tensor(img_rgb, crop_box, meta)
    probs = prediksi(model, tensor)
    idx = int(np.argmax(probs))
    kelas = meta["class_names"][idx]
    pesan, tipe = INFO_KELAS.get(kelas, ("", "info"))

    getattr(st, tipe)(f"**Hasil: {kelas.replace('_', ' ')}** (keyakinan {probs[idx] * 100:.1f}%)\n\n{pesan}")
    if probs[idx] < 0.5:
        st.caption("Keyakinan model rendah. Coba ulangi dengan posisi, jarak, atau pencahayaan yang lebih jelas.")

    kol1, kol2 = st.columns(2)
    kol1.image(gambar_anotasi(img_rgb, coords, crop_box), caption="Landmark dan area crop", use_container_width=True)
    if tampilkan_cam:
        cam_img = gambar_gradcam(model, meta, tensor, img_crop, idx)
        kol2.image(cam_img, caption="Grad-CAM (area yang memengaruhi prediksi)", use_container_width=True)
    else:
        kol2.image(img_crop, caption="Input yang masuk ke CNN", use_container_width=True)

    df = pd.DataFrame({"Kelas": [c.replace("_", " ") for c in meta["class_names"]], "Probabilitas": probs})
    st.bar_chart(df.set_index("Kelas"), y="Probabilitas", horizontal=True)


# ---------------------------------------------------------------------------
# Antarmuka utama
# ---------------------------------------------------------------------------
def main():
    """Menyusun halaman Streamlit: sidebar info, input kamera atau unggahan, dan hasil."""
    st.set_page_config(page_title="Deteksi Postur Bungkuk", page_icon="🪑", layout="centered")
    st.title("🪑 Deteksi Postur Bungkuk Pengguna Laptop")
    st.write("Ambil foto tampak depan dari webcam saat Anda duduk, lalu sistem akan mengklasifikasikan postur menjadi **Tegak**, **Agak Bungkuk**, atau **Bungkuk**.")

    try:
        model, meta = muat_model()
        muat_landmarker()
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        st.stop()

    with st.sidebar:
        st.header("Informasi Model")
        st.write(f"Arsitektur: **{meta['arsitektur']}**")
        st.write(f"Strategi: {meta['strategi']}")
        st.write("Ambang CVA acuan (Han et al.): Tegak di atas 51,54 derajat, Bungkuk 42,27 derajat ke bawah.")
        tampilkan_cam = st.toggle("Tampilkan Grad-CAM", value=False, help="Menambah waktu proses sedikit.")
        st.divider()
        st.caption("Tips: duduk menghadap kamera, kepala dan kedua bahu terlihat penuh, cahaya cukup, dan jarak duduk mirip saat pengambilan data.")

    tab_kamera, tab_unggah = st.tabs(["📷 Kamera", "🖼️ Unggah Foto"])
    with tab_kamera:
        foto = st.camera_input("Ambil foto postur duduk Anda")
        if foto is not None:
            tampilkan_hasil(baca_gambar(foto), model, meta, tampilkan_cam)
    with tab_unggah:
        berkas = st.file_uploader("Pilih foto tampak depan", type=["jpg", "jpeg", "png"])
        if berkas is not None:
            tampilkan_hasil(baca_gambar(berkas), model, meta, tampilkan_cam)

    with st.expander("Keterbatasan sistem"):
        st.write(
            "Label pelatihan berasal dari sudut CVA foto samping pada 10 subjek, sehingga performa pada "
            "pengguna baru, kamera, jarak, atau pencahayaan yang berbeda dapat menurun. Hasil ini bersifat "
            "indikatif dan bukan diagnosis medis."
        )


if __name__ == "__main__":
    main()
