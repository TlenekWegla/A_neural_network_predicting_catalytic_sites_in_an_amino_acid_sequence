import os
import joblib
import optuna
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, BatchNormalization, LeakyReLU
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import tensorflow.keras.metrics


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from torch.nn import Threshold


# Environment settings -----------------------------------------------------------------

''' Test whether the environment sees and uses the GPU - if, like me, you train the network on the CPU, leave this 
fragment commented

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

'''

DATA_PATH = r" "

df = pd.read_csv(DATA_PATH)

# one-hot encoding before splitting-----------------------------------------------------------
df = pd.get_dummies(df, columns=["Aminoacide"], drop_first=False)

# switch bool to int
for col in df.columns:
    if df[col].dtype == bool:
        df[col] = df[col].astype(int)

X = df.drop(columns=["Protein", "Mass", "If_catalytic"])
y = df["If_catalytic"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# numpy (valid for Keras + class_weight)--------------------------------------------------------
y_train = y_train.to_numpy()
y_test = y_test.to_numpy()


# Class weight ----------------------------------------------------------------------------------

classes = np.unique(y_train)
weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)
class_weight = dict(zip(classes, weights))
print("Class weight:", class_weight)

# MCC implemantaion----------------------------------------------------------------------------


class MCC(tf.keras.metrics.Metric):
    def __init__(self, threshold = 0.4, name="mcc", **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros")
        self.tn = self.add_weight(name="tn", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")
        self.fn = self.add_weight(name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.cast(y_pred > self.threshold, tf.float32)
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        self.tp.assign_add(tf.reduce_sum(y_true * y_pred))
        self.tn.assign_add(tf.reduce_sum((1 - y_true) * (1 - y_pred)))
        self.fp.assign_add(tf.reduce_sum((1 - y_true) * y_pred))
        self.fn.assign_add(tf.reduce_sum(y_true * (1 - y_pred)))

    def result(self):
        numerator = self.tp * self.tn - self.fp * self.fn
        denominator = tf.sqrt(
            (self.tp + self.fp)
            * (self.tp + self.fn)
            * (self.tn + self.fp)
            * (self.tn + self.fn)
        )
        return numerator / (denominator + tf.keras.backend.epsilon())

    def reset_states(self):
        for v in self.variables:
            v.assign(0)


# Model architecture---------------------------------------------------------------------------

def build_model(trial):

    n_hidden = trial.suggest_int("n_hidden", 2, 6)
    n_neurons = trial.suggest_int("n_neurons", 128, 512, step=32)
    dropout_rate = trial.suggest_float("dropout", 0.25, 0.35)
    learning_rate = trial.suggest_float("lr", 4e-4, 1.3e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])

    model = Sequential()
    model.add(Input(shape=(X_train.shape[1],)))

    for _ in range(n_hidden):
        model.add(Dense(n_neurons))
        model.add(BatchNormalization())
        model.add(LeakyReLU(negative_slope=0.01))
        model.add(Dropout(dropout_rate))

    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[MCC(threshold=0.40)]
    )

    return model, batch_size

# Optuna objective------------------------------------------------------------------------------------

def objective(trial):

    model, batch_size = build_model(trial)

    early_stopping = EarlyStopping(
        monitor="val_mcc",
        mode = 'max',
        patience=5,
        restore_best_weights=True
    )


    model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=20,
        batch_size=batch_size,
        verbose=1,
        shuffle=True,
        callbacks=[early_stopping],
        class_weight=class_weight
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=1)
    return acc

# Optuna study------------------------------------------------------------------------------------

study = optuna.create_study(
    direction="maximize",
    pruner=optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=2
    )
)

study.optimize(objective, n_trials=100, n_jobs=1)

print("Best Optuna parameters:")
print(study.best_params)

# Best Model Final Workout -------------------------------------------------------------------------

best_params = study.best_params

def build_best_model(params):

    model = Sequential()
    model.add(Input(shape=(X_train.shape[1],)))

    for _ in range(params["n_hidden"]):
        model.add(Dense(params["n_neurons"]))
        model.add(BatchNormalization())
        model.add(LeakyReLU(negative_slope=0.01))
        model.add(Dropout(params["dropout"]))

    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=Adam(learning_rate=params["lr"]),
        loss="binary_crossentropy",
        metrics=[MCC(threshold=0.4),
                 tf.keras.metrics.AUC(name = "auc")]
    )

    return model


best_model = build_best_model(best_params)

early_stopping = EarlyStopping(
    monitor="val_mcc",
    mode = 'max',
    patience=5,
    restore_best_weights=True
)

lr_scheduler = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-5
)

best_model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=best_params["batch_size"],
    validation_split=0.2,
    shuffle=True,
    verbose=1,
    callbacks=[early_stopping, lr_scheduler],
    class_weight=class_weight
)


# Final evaluation ----------------------------------------------------------------------------

results = best_model.evaluate(X_test, y_test, verbose=1)
test_loss = results[0]
test_mcc = results[1]

print(f"MCC final (test): {test_mcc:.4f}")

y_pred_prob = best_model.predict(X_test)
Threshold = 0.4
y_pred = (y_pred_prob > Threshold).astype(int)

print("\nClassification report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Nie katal", "Katal"]
)
disp.plot(cmap="Blues")
plt.title("Results matrix")
plt.show()


# Save model and scaler ---------------------------------------------------------------------------
best_model.save("best_model_final_08.02.2026.keras")
joblib.dump(scaler, "scaler_final_08.02.2026.pkl")

print("Model and scaler saved succesfully")