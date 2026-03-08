from flask import Flask, request, jsonify, send_file
import pickle
import librosa
import soundfile
import numpy as np
import os

app = Flask(__name__)

# Load models
with open("Pickle_Voice_Classifier.pkl", "rb") as f:
    voice_classifier = pickle.load(f)

with open("Pickle_RL_Model.pkl", "rb") as f:
    adult_model = pickle.load(f)

with open("Pickle_Baby_Model.pkl", "rb") as f:
    baby_model = pickle.load(f)


# Baby emotion labels
BABY_EMOTIONS = {
    0: 'hungry',
    1: 'tired',
    2: 'pain',
    3: 'discomfort',
    4: 'burping'
}


# ---------------- Feature Extraction ----------------
def extract_feature(file_name, mfcc=True, chroma=True, mel=True):

    with soundfile.SoundFile(file_name) as sound_file:

        X = sound_file.read(dtype="float32")
        sample_rate = sound_file.samplerate

        # Convert stereo to mono
        if len(X.shape) > 1:
            X = np.mean(X, axis=1)

        # Limit audio to first 5 seconds
        max_length = sample_rate * 5
        if len(X) > max_length:
            X = X[:max_length]

        result = np.array([])

        if chroma:
            stft = np.abs(librosa.stft(X))

        if mfcc:
            mfccs = librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40)
            mfccs = np.mean(mfccs, axis=1)
            result = np.hstack((result, mfccs))

        if chroma:
            chroma_feat = librosa.feature.chroma_stft(S=stft, sr=sample_rate)
            chroma_feat = np.mean(chroma_feat, axis=1)
            result = np.hstack((result, chroma_feat))

        if mel:
            mel_feat = librosa.feature.melspectrogram(y=X, sr=sample_rate)
            mel_feat = np.mean(mel_feat, axis=1)
            result = np.hstack((result, mel_feat))

    return result


# ---------------- Prediction API ----------------
@app.route('/predict', methods=['POST'])
def predict():

    temp_path = "temp.wav"

    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400

        audio_file = request.files['audio']

        if audio_file.filename == '':
            return jsonify({'error': 'Empty file uploaded'}), 400

        if not audio_file.filename.endswith('.wav'):
            return jsonify({'error': 'Only .wav files allowed'}), 400

        audio_file.save(temp_path)

        features = extract_feature(temp_path)

        # Step 1: detect voice type
        voice_type = voice_classifier.predict([features])[0]

        # Step 2: classify emotion
        if voice_type == 0:

            emotion_prob = adult_model.predict_proba([features])[0]
            emotion = adult_model.predict([features])[0]

            result = {
                'type': 'adult',
                'emotion': emotion,
                'confidence_scores': emotion_prob.tolist()
            }

        else:

            emotion_code_prob = baby_model.predict_proba([features])[0]
            emotion_code = baby_model.predict([features])[0]

            emotion = BABY_EMOTIONS.get(emotion_code, 'unknown')

            result = {
                'type': 'baby',
                'emotion': emotion,
                'confidence_scores': emotion_code_prob.tolist()
            }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)})

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ---------------- Frontend ----------------
@app.route('/')
def index():
    return send_file('index.html')


# ---------------- Run Server ----------------
if __name__ == '__main__':
    app.run(debug=True, port=5000)