import os
import glob
import pickle
import librosa
import soundfile
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# ---------------- Feature Extraction ----------------
def extract_feature(file_name, mfcc=True, chroma=True, mel=True):
    try:
        with soundfile.SoundFile(file_name) as sound_file:

            X = sound_file.read(dtype="float32")
            sample_rate = sound_file.samplerate

            # Skip extremely short or corrupted audio
            if len(X) < 1000:
                return None

            result = np.array([])

            if chroma:
                stft = np.abs(librosa.stft(X))

            if mfcc:
                mfccs = librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40)
                mfccs = np.mean(mfccs.T, axis=0)
                result = np.hstack((result, mfccs))

            if chroma:
                chroma_feat = librosa.feature.chroma_stft(S=stft, sr=sample_rate)
                chroma_feat = np.mean(chroma_feat.T, axis=0)
                result = np.hstack((result, chroma_feat))

            if mel:
                mel_feat = librosa.feature.melspectrogram(y=X, sr=sample_rate)
                mel_feat = np.mean(mel_feat.T, axis=0)
                result = np.hstack((result, mel_feat))

        return result

    except:
        return None


# ---------------- Adult Emotion Labels ----------------
emotions = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

observed_emotions = ['calm', 'happy', 'fearful', 'disgust']


# ---------------- Baby Cry Labels ----------------
BABY_EMOTIONS = {
    'hungry': 0,
    'tired': 1,
    'pain': 2,
    'discomfort': 3,
    'burping': 4
}


# ---------------- Load Adult Dataset ----------------
def load_adult_data(test_size=0.2):
    x, y = [], []

    for file in glob.glob("Dataset/all_audio/*.wav"):

        feature = extract_feature(file)

        if feature is not None:

            file_name = os.path.basename(file)
            emotion = emotions[file_name.split("-")[2]]

            if emotion in observed_emotions:
                x.append(feature)
                y.append(emotion)

    return train_test_split(np.array(x), y, test_size=test_size, random_state=9)


# ---------------- Load Baby Dataset ----------------
def load_baby_data(test_size=0.2):
    x, y = [], []

    # Dataset 1
    for emotion, code in BABY_EMOTIONS.items():
        for file in glob.glob(f"Dataset/babycrydataset/{emotion}/*.wav"):

            feature = extract_feature(file)

            if feature is not None:
                x.append(feature)
                y.append(code)

    # Dataset 2 (Baby Cry Sence Dataset)
    for emotion, code in BABY_EMOTIONS.items():
        for file in glob.glob(f"Dataset/Baby Cry Sence Dataset/{emotion}/*.wav"):

            feature = extract_feature(file)

            if feature is not None:
                x.append(feature)
                y.append(code)

    return train_test_split(np.array(x), y, test_size=test_size, random_state=9)


# ---------------- Train Voice Classifier ----------------
def train_voice_classifier():

    X, y = [], []

    # Adult voices
    for file in glob.glob("Dataset/all_audio/*.wav"):

        feature = extract_feature(file)

        if feature is not None:
            X.append(feature)
            y.append(0)

    # Baby voices dataset 1
    for emotion in BABY_EMOTIONS.keys():
        for file in glob.glob(f"Dataset/babycrydataset/{emotion}/*.wav"):

            feature = extract_feature(file)

            if feature is not None:
                X.append(feature)
                y.append(1)

    # Baby voices dataset 2
    for emotion in BABY_EMOTIONS.keys():
        for file in glob.glob(f"Dataset/Baby Cry Sence Dataset/{emotion}/*.wav"):

            feature = extract_feature(file)

            if feature is not None:
                X.append(feature)
                y.append(1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=9
    )

    model = MLPClassifier(
        alpha=0.01,
        batch_size=256,
        hidden_layer_sizes=(200,),
        max_iter=500
    )

    model.fit(X_train, y_train)

    print(f"Voice Classifier Accuracy: {accuracy_score(y_test, model.predict(X_test)):.2f}")

    return model


# ---------------- Main Training ----------------
if __name__ == "__main__":

    voice_classifier = train_voice_classifier()
    pickle.dump(voice_classifier, open("Pickle_Voice_Classifier.pkl", "wb"))

    x_train, x_test, y_train, y_test = load_adult_data(test_size=0.25)

    adult_model = MLPClassifier(
        alpha=0.01,
        batch_size=256,
        hidden_layer_sizes=(300,),
        max_iter=500
    )

    adult_model.fit(x_train, y_train)

    bx_train, bx_test, by_train, by_test = load_baby_data(test_size=0.25)

    baby_model = MLPClassifier(
        alpha=0.01,
        batch_size=256,
        hidden_layer_sizes=(300,),
        max_iter=500
    )

    baby_model.fit(bx_train, by_train)

    pickle.dump(adult_model, open("Pickle_RL_Model.pkl", "wb"))
    pickle.dump(baby_model, open("Pickle_Baby_Model.pkl", "wb"))

    print(f"Adult Model Accuracy: {accuracy_score(y_test, adult_model.predict(x_test)):.2f}")
    print(f"Baby Model Accuracy: {accuracy_score(by_test, baby_model.predict(bx_test)):.2f}")