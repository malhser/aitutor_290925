import os
import subprocess
from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import tempfile
import re
from faster_whisper import WhisperModel

app = Flask(__name__)
CORS(app)

AVATAR_PATH = "static/avatar.png"
VOICE_PATH = "voices/en_US-amy-medium.onnx"

# Load Whisper STT model once
stt_model = WhisperModel("small", device="cpu", compute_type="int8")


def prepare_text_for_audio(text: str) -> str:
    """
    Clean text for Piper:
    - Remove symbols like * # etc.
    - Add pause simulation: comma → ~1s pause, period → ~2s pause
    """
    clean = re.sub(r"[*#]", "", text)
    clean = clean.replace(",", " ...")      # ~1 sec pause
    clean = clean.replace(".", " ......")   # ~2 sec pause
    return clean


@app.route("/generate", methods=["POST"])
def generate():
    data = request.json
    user_prompt = data.get("prompt", "")

    if not user_prompt:
        return jsonify({"error": "Prompt is required"}), 400

    # Step 1: Generate text from Ollama
    try:
        result = subprocess.run(
            ["ollama", "run", "gemma:2b", user_prompt],
            capture_output=True, text=True, check=True
        )
        answer = result.stdout.strip()
    except Exception as e:
        return jsonify({"error": f"Ollama failed: {str(e)}"}), 500

    # Step 2: Prepare clean text for Piper
    audio_text = prepare_text_for_audio(answer)

    # Step 3: Generate speech with Piper
    try:
        audio_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="/tmp")
        subprocess.run(
            ["piper", "--model", VOICE_PATH, "--output_file", audio_file.name],
            input=audio_text, text=True, check=True
        )
    except Exception as e:
        return jsonify({"error": f"Piper failed: {str(e)}"}), 500

    return {
        "text": answer,
        "audio": f"/audio/{os.path.basename(audio_file.name)}",
        "avatar": "/avatar"
    }


@app.route("/stt", methods=["POST"])
def stt():
    """Convert uploaded audio file to text using Whisper"""
    if "file" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    audio_file = request.files["file"]
    audio_path = "/tmp/input.wav"
    audio_file.save(audio_path)

    segments, _ = stt_model.transcribe(audio_path, beam_size=5)
    text = " ".join([seg.text for seg in segments])
    return jsonify({"text": text})


@app.route("/audio/<filename>")
def get_audio(filename):
    return send_file(f"/tmp/{filename}", mimetype="audio/wav")


@app.route("/avatar")
def get_avatar():
    return send_file(AVATAR_PATH, mimetype="image/png")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

