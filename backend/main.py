import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import (Input, Dense, Dropout, BatchNormalization, Conv1D, GlobalAveragePooling1D, Add,
                                     Activation, LSTM, Bidirectional, MultiHeadAttention)
from tensorflow.keras.models import Model
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import itertools
from imblearn.over_sampling import SMOTE
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import joblib

# Load the dataset
data_path = r'C:\Users\Aditya\heart_disease_app\backend\Heart_disease_cleveland_new.csv'
data = pd.read_csv(data_path)

# Preprocessing
X = data.drop(columns=['target'])
y = data['target']

# Feature Scaling (reshaping to 2D for MinMaxScaler)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Save the scaler for later use
joblib.dump(scaler, "scaler.pkl")

# Reshape for Conv1D
X_scaled = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)

# Oversampling with SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled.reshape(X_scaled.shape[0], -1), y)
X_resampled = X_resampled.reshape(X_resampled.shape[0], X_scaled.shape[1], 1)

# Stratified Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, stratify=y_resampled, random_state=42)

# Residual Block Function
def residual_block(x, filters, kernel_size, stride=1):
    shortcut = Conv1D(filters, kernel_size=1, strides=stride, padding='same', kernel_initializer="he_normal")(x)
    shortcut = BatchNormalization()(shortcut)

    x = Conv1D(filters, kernel_size=kernel_size, strides=stride, padding='same', kernel_initializer="he_normal")(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv1D(filters, kernel_size=kernel_size, strides=1, padding='same', kernel_initializer="he_normal")(x)
    x = BatchNormalization()(x)

    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    return x

# Updated Model Architecture
input_layer = Input(shape=(X_train.shape[1], 1), name="Input_Layer")

# Initial Convolution
x = Conv1D(64, kernel_size=3, strides=1, padding="same", kernel_initializer="he_normal", kernel_regularizer=l2(0.01))(input_layer)
x = BatchNormalization()(x)
x = Activation("relu")(x)

# Deeper Residual Blocks
x = residual_block(x, filters=64, kernel_size=3)
x = residual_block(x, filters=128, kernel_size=3, stride=2)
x = residual_block(x, filters=128, kernel_size=3, stride=1)
x = residual_block(x, filters=256, kernel_size=3, stride=2)

# CNN Layer
cnn_output = Conv1D(128, kernel_size=3, strides=1, activation="relu", padding="same")(x)

# Bidirectional LSTM Layer
lstm_output = Bidirectional(LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.3))(cnn_output)

# Attention Layer
attention_output = MultiHeadAttention(num_heads=4, key_dim=128)(lstm_output, lstm_output)
attention_output = GlobalAveragePooling1D()(attention_output)

# Fully connected layers
dense1 = Dense(128, activation='relu', kernel_regularizer=l2(0.01))(attention_output)
dropout1 = Dropout(0.4)(dense1)
dense2 = Dense(64, activation='relu', kernel_regularizer=l2(0.01))(dropout1)
dropout2 = Dropout(0.4)(dense2)

# Output layer
output_layer = Dense(1, activation='sigmoid', name="Heart_Disease_Output")(dropout2)

# Compile the model
model = Model(inputs=input_layer, outputs=output_layer)
model.compile(
    loss='binary_crossentropy',
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    metrics=['accuracy']
)

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]

# Train the model
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
    verbose=1
)

# Evaluate the model
results = model.evaluate(X_test, y_test)
print(f"Test Loss and Accuracy: {results}")

# Predictions
y_preds = model.predict(X_test)
y_preds_binary = (y_preds > 0.5).astype(int)

# Confusion matrix and classification report
cm = confusion_matrix(y_test, y_preds_binary)
cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

fig, ax = plt.subplots(figsize=(10, 10))
cax = ax.matshow(cm, cmap=plt.cm.Blues)
fig.colorbar(cax)

# Plot confusion matrix
for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
    plt.text(j, i, f"{cm[i, j]} ({cm_norm[i, j]*100:.1f}%)",
             horizontalalignment="center",
             color="white" if cm[i, j] > cm.max() / 2 else "black")

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix for Heart Disease Prediction")
plt.show()

# Classification report
print("Classification Report:")
print(classification_report(y_test, y_preds_binary))

# Save the model
model.save("backend/my_model.h5")
