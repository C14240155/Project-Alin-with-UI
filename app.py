import os
import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from mtcnn import MTCNN 

#streamlit run app.py untuk menjalankan aplikasi di terminal

# Konfigurasi Halaman Streamlit
st.set_page_config(page_title="PCA Face Recognition", layout="wide")

@st.cache_resource
def load_face_detector():
    return MTCNN()

detector = load_face_detector()

# 1. FUNGSI INTI 

def detect_and_crop_face(img_gray):
    """Menerima gambar grayscale, mendeteksi dengan MTCNN, dan mengembalikan wajah yang di-crop"""
    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    
    faces = detector.detect_faces(img_rgb)
    
    if len(faces) == 0:
        return None

    faces = sorted(faces, key=lambda f: f['box'][2] * f['box'][3], reverse=True)
    x, y, w, h = faces[0]['box']
    
    # Cegah error koordinat negatif jika wajah berada di ujung frame
    x, y = max(0, x), max(0, y)
    
    margin = int(w * 0.1)
    y_start = max(0, y + margin)
    y_end = min(img_gray.shape[0], y + h - margin)
    x_start = max(0, x + margin)
    x_end = min(img_gray.shape[1], x + w - margin)
    
    return img_gray[y_start:y_end, x_start:x_end]

@st.cache_data 
def load_and_train_model(folder_path, height=64, width=64, variance_target=0.95):
    images = []
    valid_filenames = [] 

    if not os.path.exists(folder_path):
        return None, None, None, None, None

    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            img_path = os.path.join(folder_path, filename)
            img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if img_gray is not None:
                cropped_face = detect_and_crop_face(img_gray)

                # Fallback: Jika deteksi gagal, gunakan gambar aslinya
                if cropped_face is None or cropped_face.size == 0:
                    cropped_face = img_gray
                
                img_resized = cv2.resize(cropped_face, (width, height))
                img_flattened = img_resized.flatten() / 255.0 
                images.append(img_flattened)
                valid_filenames.append(filename)

    X = np.array(images, dtype=np.float64)
    if len(X) == 0:
        return None, None, None, None, None

    mean_face = np.mean(X, axis=0)
    X_centered = X - mean_face

    L = np.dot(X_centered, X_centered.T)
    eigenvalues, eigenvectors_L = np.linalg.eigh(L)
    
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors_L = eigenvectors_L[:, idx]

    total_variance = np.sum(eigenvalues)
    cumulative_variance = np.cumsum(eigenvalues) / total_variance
    k_components = np.argmax(cumulative_variance >= variance_target) + 1
    
    eigenfaces = np.dot(X_centered.T, eigenvectors_L[:, :k_components]).T

    for i in range(eigenfaces.shape[0]):
        norm = np.linalg.norm(eigenfaces[i])
        if norm > 0:
            eigenfaces[i] /= norm

    weights = np.dot(X_centered, eigenfaces.T)

    return mean_face, eigenfaces, weights, valid_filenames, X

def recognize_face(test_face, mean_face, eigenfaces, weights, threshold):
    test_centered = test_face - mean_face
    test_weight = np.dot(test_centered, eigenfaces.T)
    distances = np.linalg.norm(weights - test_weight, axis=1)

    best_match_idx = np.argmin(distances)
    min_distance = distances[best_match_idx]

    if min_distance > threshold:
        return -1, min_distance
    return best_match_idx, min_distance

# 2. UI WEBSITE

st.title("🧮 Sistem Biometrik Wajah Berbasis PCA")
st.markdown("**Dot Product, Vector Spaces dan Subspace, Euclidean Vector Spaces, Eigenvalues & Eigenvectors**")
st.markdown("---")

H, W = 64, 64
folder_dataset = "dataset_wajah" 

st.sidebar.header("⚙️ Pengaturan Parameter")
threshold_val = st.sidebar.slider("Batas Toleransi (Threshold)", min_value=1.0, max_value=30.0, value=15.0, step=0.5)
variance_val = st.sidebar.slider("Target Variansi PCA", min_value=0.80, max_value=0.99, value=0.95, step=0.01)

# Status Training
mean_face, eigenfaces, train_weights, valid_filenames, X_train = load_and_train_model(folder_dataset, H, W, variance_val)

if X_train is None:
    st.error(f"❌ Folder dataset '{folder_dataset}' tidak ditemukan atau kosong. Siapkan dataset terlebih dahulu!")
else:
    st.success(f"✅ Model Terlatih! Memproses {X_train.shape[0]} gambar dan menghasilkan {eigenfaces.shape[0]} Eigenfaces utama.")
    
    with st.expander("👁️ Tampilkan Mean Face & Eigenfaces"):
        col_m, col_e = st.columns([1, 3])
        
        with col_m:
            st.markdown("**Mean Face (Wajah Rata-rata)**")
            fig_mean, ax_mean = plt.subplots(figsize=(3, 3))
            ax_mean.imshow(mean_face.reshape(H, W), cmap='gray')
            ax_mean.axis('off')
            st.pyplot(fig_mean)
        
        with col_e:
            st.markdown("**Top 5 Eigenfaces (Vektor Basis Utama)**")
            fig_eigen, axes = plt.subplots(1, min(5, eigenfaces.shape[0]), figsize=(15, 3))
            if eigenfaces.shape[0] == 1: axes = [axes] # Handle kasus jika K=1
            for i, ax in enumerate(axes):
                ax.imshow(eigenfaces[i].reshape(H, W), cmap='gray')
                ax.set_title(f"Eigenface {i+1}")
                ax.axis('off')
            st.pyplot(fig_eigen)

    st.markdown("---")
    st.subheader("📸 Uji Coba Pengenalan Wajah")

    img_file_buffer = st.file_uploader("Upload foto wajah", type=["jpg", "jpeg", "png"])

    if img_file_buffer is not None:
        bytes_data = img_file_buffer.getvalue()
        cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_GRAYSCALE)
        
        st.write("Memproses gambar...")
        cropped_test = detect_and_crop_face(cv2_img)

        if cropped_test is not None and cropped_test.size > 0:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Wajah yang Terdeteksi & Dipotong:**")
                st.image(cropped_test, width=150, channels="GRAY")
                
            img_test_resized = cv2.resize(cropped_test, (W, H))
            test_face_vector = img_test_resized.flatten().astype(np.float64) / 255.0

            matched_idx, distance = recognize_face(test_face_vector, mean_face, eigenfaces, train_weights, threshold=threshold_val)

            with col2:
                st.markdown("**Hasil Analisis:**")
                if matched_idx != -1:
                    nama_file_tercocok = valid_filenames[matched_idx]
                    st.success(f"### 🎉 Dikenali!")
                    st.write(f"**Identitas (File):** {nama_file_tercocok}")
                    st.info(f"**Jarak Euclidean:** {distance:.2f} (Batas: {threshold_val})")
                    
                    matched_img_path = os.path.join(folder_dataset, nama_file_tercocok)
                    st.image(matched_img_path, width=150, caption="Foto Terdaftar di Dataset. Lolos Verifikasi")
                else:
                    st.error("### ❌ Tidak Dikenali (Unknown)")
                    st.warning(f"Jarak Euclidean terdekat: {distance:.2f}. Melebihi batas threshold yang diizinkan ({threshold_val}).")
        else:
            st.error("⚠️ Wajah tidak terdeteksi pada gambar. Pastikan pencahayaan cukup dan wajah terlihat.")