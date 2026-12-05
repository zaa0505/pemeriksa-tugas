import os
import re
import io
import json
import base64
import traceback
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
from rapidocr_onnxruntime import RapidOCR
from difflib import SequenceMatcher
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
reader = RapidOCR()

STOPWORDS = {
    'yang', 'dan', 'di', 'ke', 'dari', 'pada', 'dalam', 'untuk', 'dengan',
    'adalah', 'ialah', 'merupakan', 'yaitu', 'yakni', 'itu', 'ini', 'atau',
    'oleh', 'sebagai', 'akan', 'dapat', 'bisa', 'juga', 'karena', 'sehingga',
    'agar', 'supaya', 'bahwa', 'tersebut', 'nya', 'suatu', 'sebuah', 'para'
}

def bersihkan_teks(teks):
    teks = re.sub(r'[^a-zA-Z0-9\s\.\,\-\+\=\/\*]', ' ', teks)
    return ' '.join(teks.lower().split())

def normalisasi_angka(teks):
    peta_mirip = str.maketrans({
        's': '5', 'S': '5',
        'o': '0', 'O': '0', 'q': '0', 'Q': '0',
        'i': '1', 'I': '1', 'l': '1', '|': '1',
        'z': '2', 'Z': '2',
        'a': '4', 'A': '4',
        'b': '6', 'G': '6',
        't': '7', 'T': '7',
        'B': '8',
        'g': '9'
    })
    return teks.translate(peta_mirip)

def ambil_kata_kunci(teks):
    kata_list = re.findall(r'[a-z0-9]+', bersihkan_teks(teks))
    inti = [k for k in kata_list if k not in STOPWORDS and len(k) > 1]
    return inti if inti else kata_list

def hitung_kemiripan(kunci, jawaban_siswa):
    kunci_clean = bersihkan_teks(kunci)
    siswa_clean = bersihkan_teks(jawaban_siswa)

    if not siswa_clean:
        return 0.0

    # 1. Mode Angka / Matematika
    if re.fullmatch(r'[\d\.\,\-\+\=\/\*\s]+', kunci_clean):
        kunci_num = kunci_clean.replace(' ', '')
        siswa_num = normalisasi_angka(siswa_clean).replace(' ', '')
        if kunci_num == siswa_num:
            return 100.0
        rasio_num = SequenceMatcher(None, kunci_num, siswa_num).ratio()
        return round(rasio_num * 100, 1)

    # 2. Mode Teks / Deskripsi / Esai
    if kunci_clean == siswa_clean:
        return 100.0

    skor_urutan = SequenceMatcher(None, kunci_clean, siswa_clean).ratio() * 100
    kata_kunci = ambil_kata_kunci(kunci_clean)
    kata_siswa = ambil_kata_kunci(siswa_clean)

    if kata_kunci and kata_siswa:
        cocok_count = 0.0
        for kk in kata_kunci:
            best_word_sim = max(
                SequenceMatcher(None, kk, ks).ratio() for ks in kata_siswa
            )
            if best_word_sim >= 0.80:
                cocok_count += 1.0
            elif best_word_sim >= 0.65:
                cocok_count += 0.7

        skor_keyword = (cocok_count / len(kata_kunci)) * 100
    else:
        skor_keyword = skor_urutan

    skor_akhir = (skor_keyword * 0.75) + (skor_urutan * 0.25)
    if skor_keyword >= 90:
        skor_akhir = max(skor_akhir, 92.0)

    return round(min(100.0, skor_akhir), 1)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/scan_jawaban', methods=['POST'])
def scan_jawaban():
    try:
        data = request.json
        if not data or 'image' not in data:
            return jsonify({"error": "Data gambar tidak terkirim ke server."}), 400

        raw_kunci = data.get('kunci', {})
        kunci_jawaban = {str(k): v.strip() for k, v in raw_kunci.items() if str(v).strip() != ""}

        if not kunci_jawaban:
            return jsonify({"error": "Kunci jawaban belum diisi! Isi minimal 1 nomor terlebih dahulu."}), 400

        # Preprocessing gambar agar tulisan tangan lebih tajam & kontras
        image_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes = base64.b64decode(image_data)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert('L')
        pil_img = ImageOps.autocontrast(pil_img, cutoff=2)
        pil_img = ImageEnhance.Sharpness(pil_img).enhance(1.5)
        img_np = np.array(pil_img.convert('RGB'))

        # Ekstraksi teks menggunakan RapidOCR
        result, _ = reader(img_np)
        hasil_ocr = [str(line[1]) for line in result] if result else []
        teks_terbaca = "\n".join(hasil_ocr)

        detail_nilai = []
        total_skor = 0

        blok_soal = re.split(r'(?:^|\n)\s*(\d+)[\.\)\-\:\s]\s*', teks_terbaca)
        peta_blok = {}
        for i in range(1, len(blok_soal) - 1, 2):
            no = blok_soal[i].strip()
            isi = blok_soal[i + 1].strip()
            peta_blok[no] = isi

        for nomor, kunci in kunci_jawaban.items():
            isi_blok = peta_blok.get(nomor, "")
            
            if isi_blok:
                baris_list = [b.strip() for b in isi_blok.split('\n') if b.strip()]
                kandidat = []

                gabungan_semua = " ".join(
                    re.sub(r'^(?:jawab(?:an)?|jwb|penyelesaian|hasil)\s*[\:\=\-]?\s*', '', b, flags=re.IGNORECASE).strip()
                    for b in baris_list
                ).strip()
                if gabungan_semua:
                    kandidat.append(gabungan_semua)

                if len(baris_list) > 1:
                    tanpa_baris_soal = " ".join(
                        re.sub(r'^(?:jawab(?:an)?|jwb|penyelesaian|hasil)\s*[\:\=\-]?\s*', '', b, flags=re.IGNORECASE).strip()
                        for b in baris_list[1:]
                    ).strip()
                    if tanpa_baris_soal:
                        kandidat.append(tanpa_baris_soal)

                jawaban_siswa = kandidat[0] if kandidat else ""
                skor = 0.0
                for k in kandidat:
                    s = hitung_kemiripan(kunci, k)
                    if s >= skor:
                        skor = s
                        jawaban_siswa = k
            else:
                jawaban_siswa = "(Tidak terbaca / Nomor tidak ditemukan)"
                skor = 0.0

            total_skor += skor
            detail_nilai.append({
                "nomor": nomor,
                "kunci": kunci,
                "jawaban_siswa": jawaban_siswa,
                "skor": skor,
                "status": "Benar" if skor >= 70 else ("Mendekati" if skor >= 45 else "Salah")
            })

        nilai_akhir = round(total_skor / len(kunci_jawaban), 1) if kunci_jawaban else 0

        return jsonify({
            "teks_mentah": teks_terbaca if teks_terbaca else "(Tidak ada teks yang terdeteksi di gambar)",
            "nilai_akhir": nilai_akhir,
            "detail": detail_nilai
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Server Error: {str(e)}"}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7860))
    app.run(host='0.0.0.0', port=port, debug=False)