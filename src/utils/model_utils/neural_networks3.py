# Imports
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, AlphaDropout
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
import matplotlib.pyplot as plt


def train_and_evaluate_nn_snn(
    X_train, X_test, y_train, y_test,
    validation_split=0.2, random_state=42,
    learning_rate=1e-3, batch_size=32,
    epochs=100, patience=10, dropout_rate=0.2
):
    # 1) SCALE
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # 2) SPLIT OUT A VAL SET
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_scaled, y_train,
        test_size=validation_split,
        stratify=y_train,
        random_state=random_state
    )

    # 3) BUILD the Model (SELU + LeCun + AlphaDropout)
    model = Sequential([
        Dense(
            64,
            activation='selu',
            kernel_initializer='lecun_normal',
            input_shape=(X_train_scaled.shape[1],)
        ),
        AlphaDropout(dropout_rate),

        Dense(32, activation='selu', kernel_initializer='lecun_normal'),
        AlphaDropout(dropout_rate),

        Dense(16, activation='selu', kernel_initializer='lecun_normal'),

        Dense(1, activation='sigmoid')
    ])

    # 4) COMPILE with RMSprop (often pairs well with SELU)
    model.compile(
        optimizer=RMSprop(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # 5) EARLY STOPPING
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True
    )

    # 6) TRAIN
    history = model.fit(
        X_tr, y_tr,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping],
        verbose=1
    )

    # 7) THRESHOLD OPTIMIZATION
    y_val_probs = model.predict(X_val).ravel()
    fpr, tpr, thresholds = roc_curve(y_val, y_val_probs)
    youden_j = tpr - fpr
    optimal_idx = np.argmax(youden_j)
    optimal_threshold = thresholds[optimal_idx]
    print(f"\nOptimal threshold (Youden's J): {optimal_threshold:.3f}")

    # 8) FINAL PREDICTIONS + EVALUATE
    y_test_probs = model.predict(X_test_scaled).ravel()
    nn_predictions = (y_test_probs > optimal_threshold).astype(int)
    print("\nClassification Report (Variant B):")
    print(classification_report(y_test, nn_predictions))

    # Plot training history
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.show()

    report_dict = classification_report(y_test, nn_predictions, output_dict=True)
    return {
        'model': model,
        'history': history,
        'optimal_threshold': optimal_threshold,
        'classification_report': report_dict,
        'predictions': nn_predictions
    }