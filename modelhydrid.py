# ===============================
# modelhybrid.py
# Hybrid Model: CNN + KMeans
# ===============================

import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.cluster import KMeans
import numpy as np

# -------------------------------
# 1️⃣ Tạo mô hình CNN cơ bản
# -------------------------------
def create_cnn(input_shape=(48, 48, 1), num_classes=7):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    return model


# -------------------------------
# 2️⃣ Khởi tạo và build model
# -------------------------------
cnn_model = create_cnn(input_shape=(48, 48, 1), num_classes=7)
cnn_model.summary()

# -------------------------------
# 3️⃣ Tạo feature extractor
# -------------------------------
feature_extractor = models.Model(
    inputs=cnn_model.input,
    outputs=cnn_model.layers[-3].output  # Lấy layer Dense(128)
)

print("\n✅ Feature extractor ready!\n")


# -------------------------------
# 4️⃣ Ví dụ: trích xuất đặc trưng
# -------------------------------
# (Thay bằng dữ liệu thật trong dự án)
dummy_images = np.random.rand(10, 48, 48, 1)
features = feature_extractor.predict(dummy_images)

print("Feature shape:", features.shape)


# -------------------------------
# 5️⃣ Áp dụng KMeans để phân cụm
# -------------------------------
kmeans = KMeans(n_clusters=7, random_state=42)
kmeans.fit(features)

print("\n✅ Clustering done!")
print("Cluster labels:", kmeans.labels_)
