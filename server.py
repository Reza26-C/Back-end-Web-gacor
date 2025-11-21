from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import numpy as np
import csv
import os
from datetime import datetime

# Coba import tensorflow, berikan pesan error yang jelas jika belum diinstall
try:
    from tensorflow.keras.models import load_model
except ImportError:
    print("ERROR: Library 'tensorflow' belum terinstall. Jalankan: pip install tensorflow")
    exit()

app = Flask(__name__)

# --- KONFIGURASI CORS (VIP Access) ---
# Mengizinkan akses dari semua origin agar frontend tidak diblokir browser
CORS(app, resources={r"/*": {"origins": "*"}})

# ==============================================================================
# BAGIAN 1: LOAD MODEL & SCALER
# ==============================================================================
model = None
scaler = None

try:
    # Pastikan file 'stunting_model.h5' dan 'scaler.pkl' ada di folder yang sama
    model = load_model('stunting_model.h5')
    scaler = joblib.load('scaler.pkl')
    print("✅ SUCCESS: Model dan Scaler berhasil dimuat!")
except Exception as e:
    print("❌ ERROR Memuat Model:", e)
    print("   Pastikan file 'stunting_model.h5' dan 'scaler.pkl' sudah ada.")

# ==============================================================================
# BAGIAN 2: RUTE PREDIKSI (MACHINE LEARNING)
# ==============================================================================
@app.route('/predict', methods=['POST'])
def predict():
    # Cek apakah model sudah siap
    if model is None or scaler is None:
        return jsonify({'error': 'Model AI belum dimuat. Cek server log.'}), 500

    try:
        data = request.json
        
        # 1. PERSIAPAN DATA INPUT
        # Mapping Gender: Male=1, Female=0 (Sesuai logika training Anda)
        gender_val = 1 if data.get('jenisKelamin') == 'Male' else 0
        
        # Membuat DataFrame input
        df_input = pd.DataFrame({
            'Gender': [gender_val],
            'Age': [float(data['umur'])],
            'Birth Weight': [float(data['beratLahir'])],
            'Birth Length': [float(data['panjangLahir'])],
            'Body Weight': [float(data['beratBadan'])],
            'Body Length': [float(data['panjangBadan'])]
        })

        # 2. SCALING DATA
        # Kolom yang perlu di-scale (Sesuai format training)
        features_to_scale = ['Age', 'Birth Weight', 'Birth Length', 'Body Weight', 'Body Length']
        df_input[features_to_scale] = scaler.transform(df_input[features_to_scale])

        # 3. PROSES PREDIKSI
        prediction = model.predict(df_input)
        hasil_angka = float(prediction[0][0])
        
        # 4. TENTUKAN STATUS (Threshold 0.7 sesuai request)
        status = "Stunting" if hasil_angka < 0.7 else "Normal (Tidak Stunting)"
        
        return jsonify({
            'status': status,
            'score': hasil_angka,
            'message': f"Probabilitas: {hasil_angka:.2f}"
        })

    except Exception as e:
        print(f"Error Prediction: {e}")
        return jsonify({'error': str(e)}), 500

# ==============================================================================
# BAGIAN 3: RUTE FEEDBACK (KRITIK & SARAN)
# ==============================================================================
@app.route('/feedback', methods=['POST'])
def save_feedback():
    try:
        data = request.json
        filename = 'data_feedback.csv'
        
        # Cek apakah file sudah ada
        file_exists = os.path.isfile(filename)
        
        # Buka file mode append ('a')
        with open(filename, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            
            # Tulis Header jika file baru dibuat
            if not file_exists:
                writer.writerow(['Waktu', 'Nama', 'Email', 'Kategori', 'Rating', 'Pesan'])
            
            # Ambil data
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            nama = data.get('nama', '-')
            email = data.get('email', '-')
            kategori = data.get('kategori', '-')
            rating = data.get('rating', '-')
            pesan = data.get('pesan', '-')
            
            writer.writerow([timestamp, nama, email, kategori, rating, pesan])
            
        return jsonify({'status': 'success', 'message': 'Feedback berhasil disimpan'}), 200

    except Exception as e:
        print(f"Error Feedback: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

# ==============================================================================
# MAIN
# ==============================================================================
if __name__ == '__main__':
    print("🚀 Server berjalan di port 5000...")
    app.run(debug=True, port=5000)