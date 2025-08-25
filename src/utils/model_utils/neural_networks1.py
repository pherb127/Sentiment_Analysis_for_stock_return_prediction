# Import necessary libraries
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
import matplotlib.pyplot as plt

def train_and_evaluate_nn(
    X_train, X_test, y_train, y_test,
    validation_split=0.2, random_state=42,
    learning_rate=0.001, batch_size=32,
    epochs=100, patience=10, dropout_rate=0.2
):
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Split out a validation set from the training data for threshold optimization
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_scaled, y_train,
        test_size=validation_split,
        stratify=y_train,
        random_state=random_state
    )

    # Build the neural network
    model = Sequential([
        Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(dropout_rate),
        Dense(32, activation='relu'),
        Dropout(dropout_rate),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Add early stopping
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True
    )

    # Train the model using our custom train/validation split
    history = model.fit(
        X_tr, y_tr,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping],
        verbose=1
    )

    # Get predicted probabilities on the validation set
    y_val_probs = model.predict(X_val).ravel()

    # Compute ROC curve on validation set
    fpr, tpr, thresholds = roc_curve(y_val, y_val_probs)

    # Choose the threshold that maximizes Youden's J statistic (tpr - fpr)
    youden_j = tpr - fpr
    optimal_idx = np.argmax(youden_j)
    optimal_threshold = thresholds[optimal_idx]
    print(f"\nOptimal classification threshold (Youden's J): {optimal_threshold:.3f}")

    # Now make predictions on the test set using this optimal threshold
    y_test_probs = model.predict(X_test_scaled).ravel()
    nn_predictions = (y_test_probs > optimal_threshold).astype(int)

    # Evaluate the model
    print("\nNeural Network Classification Report (with optimized threshold):")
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