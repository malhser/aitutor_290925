import os
import subprocess
from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import tempfile

app = Flask(__name__)
CORS(app)

# Avatar path
AVATAR_PATH = "static/avatar.png"
# Piper voice model
VOICE_PATH = "voices/en_US-amy-medium.onnx"

@app.route("/generate", methods=["POST"])
def generate():
    data = request.json
    user_prompt = data.get("prompt", "")

    if not user_prompt:
        return jsonify({"error": "Prompt is required"}), 400

    # Step 1: Generate text using Ollama
    try:
        result = subprocess.run(
            ["ollama", "run", "gemma:2b", user_prompt],
            capture_output=True, text=True, check=True
        )
        answer = result.stdout.strip()
    except Exception as e:
        return jsonify({"error": f"Ollama failed: {str(e)}"}), 500

    # Step 2: Generate speech using Piper
    try:
        audio_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        subprocess.run(
            ["piper", "--model", VOICE_PATH, "--output_file", audio_file.name],
            input=answer, text=True, check=True
        )
    except Exception as e:
        return jsonify({"error": f"Piper failed: {str(e)}"}), 500

    # Step 3: Return combined output
    return {
        "text": answer,
        "audio": f"/audio/{os.path.basename(audio_file.name)}",
        "avatar": "/avatar"
    }

@app.route("/audio/<filename>")
def get_audio(filename):
    return send_file(f"/tmp/{filename}", mimetype="audio/wav")

@app.route("/avatar")
def get_avatar():
    return send_file(AVATAR_PATH, mimetype="image/png")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

