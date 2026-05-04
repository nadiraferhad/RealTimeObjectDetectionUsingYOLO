from flask import Flask, render_template, Response, request, redirect, url_for
import cv2
import os
import shutil
from detector import detect_objects

app = Flask(__name__)

# ---------------- CONFIG ---------------- #

UPLOAD_FOLDER = "static/uploads"
PLOTS_FOLDER = "static/plots"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PLOTS_FOLDER, exist_ok=True)

# 🔥 UPDATE AFTER RUNNING test.py
accuracy = {
    "mAP50": 0.62,
    "mAP": 0.41
}

# ---------------- HELPER FUNCTION ---------------- #

def copy_plots():
    source = "runs/detect/train/"
    dest = PLOTS_FOLDER

    files = [
        "results.png",
        "PR_curve.png",
        "confusion_matrix.png",
        "F1_curve.png"
    ]

    for f in files:
        src_path = os.path.join(source, f)
        dst_path = os.path.join(dest, f)

        if os.path.exists(src_path):
            shutil.copy(src_path, dst_path)

# ---------------- WEB ROUTES ---------------- #

@app.route("/")
def home():
    return render_template("home.html", accuracy=accuracy)


@app.route("/select", methods=["POST"])
def select():
    mode = request.form.get("mode")

    if mode == "webcam":
        return redirect(url_for("webcam_page"))

    elif mode == "image":
        return redirect(url_for("image_page"))

    elif mode == "video":
        return redirect(url_for("video_page"))

    return redirect(url_for("home"))


@app.route("/webcam_page")
def webcam_page():
    return render_template("webcam.html")


@app.route("/image_page")
def image_page():
    return render_template("image.html")


@app.route("/video_page")
def video_page():
    return render_template("video.html")


# ---------------- PLOTS PAGE ---------------- #

@app.route("/plots")
def plots():
    copy_plots()
    return render_template("plots.html", accuracy=accuracy)


# ---------------- WEBCAM STREAM ---------------- #

def generate_webcam():
    camera = cv2.VideoCapture(0)

    while True:
        success, frame = camera.read()

        if not success:
            break

        frame, counts = detect_objects(frame)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame + b'\r\n')

    camera.release()


@app.route("/webcam_feed")
def webcam_feed():
    return Response(generate_webcam(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------- IMAGE DETECTION ---------------- #

@app.route("/upload_image", methods=["POST"])
def upload_image():

    file = request.files.get("file")

    if not file:
        return redirect(url_for("image_page"))

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    frame = cv2.imread(path)

    frame, counts = detect_objects(frame)

    output_path = os.path.join(UPLOAD_FOLDER, "result.jpg")
    cv2.imwrite(output_path, frame)

    return render_template("image.html",
                           result="uploads/result.jpg",
                           counts=counts)


# ---------------- VIDEO STREAM ---------------- #

def generate_video(path):

    cap = cv2.VideoCapture(path)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame, counts = detect_objects(frame)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame + b'\r\n')

    cap.release()


@app.route("/upload_video", methods=["POST"])
def upload_video():

    file = request.files.get("file")

    if not file:
        return redirect(url_for("video_page"))

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    return Response(generate_video(path),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------- RUN ---------------- #

if __name__ == "__main__":
    app.run(debug=True)