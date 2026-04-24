from flask import Flask, render_template, request
import os
import cv2
from ultralytics import YOLO
from datetime import datetime

app = Flask(__name__)

UPLOAD_FOLDER = "static/upload"
HASIL_FOLDER = "static/hasil"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(HASIL_FOLDER, exist_ok=True)

# Load model ONNX / PT
model = YOLO("best.onnx")  # kalau pakai best.pt tinggal ganti


@app.route("/", methods=["GET", "POST"])
def index():
    hasil_path = None
    jumlah_objek = 0

    if request.method == "POST":
        file = request.files["gambar"]

        if file.filename == "":
            return render_template("index.html", hasil_path=None, jumlah_objek=0)

        # buat nama unik file
        filename = datetime.now().strftime("%Y%m%d%H%M%S") + "_" + file.filename
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # deteksi
        results = model(filepath)

        # ambil hasil gambar dari YOLO (plot bounding box)
        img = results[0].plot()

        # hitung jumlah deteksi
        if results[0].boxes is not None:
            jumlah_objek = len(results[0].boxes)

        # simpan hasil gambar
        hasil_filename = "hasil_" + filename
        hasil_filepath = os.path.join(HASIL_FOLDER, hasil_filename)

        cv2.imwrite(hasil_filepath, img)

        hasil_path = hasil_filepath

    return render_template("index.html", hasil_path=hasil_path, jumlah_objek=jumlah_objek)


if __name__ == "__main__":
    app.run(debug=True)