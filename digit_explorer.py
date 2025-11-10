import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIS_DIR = os.path.join(BASE_DIR, "visualizations")
os.makedirs(VIS_DIR, exist_ok=True)

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32") / 255.0

x_train_flat = x_train.reshape((x_train.shape[0], 28 * 28))
x_test_flat  = x_test.reshape((x_test.shape[0], 28 * 28))

def build_dense_model(optimizer="RMSprop"):
    model = models.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(256),
        layers.LeakyReLU(alpha=0.1),  
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])
    if optimizer.lower() == "adam":
        opt = optimizers.Adam()
    else:
        opt = optimizers.RMSprop()
    model.compile(optimizer=opt,
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

model = build_dense_model(optimizer="RMSprop")

EPOCHS_BASE = 10
history_base = model.fit(
    x_train_flat, y_train,
    epochs=EPOCHS_BASE,
    batch_size=128,
    validation_data=(x_test_flat, y_test),
    verbose=2
)

test_loss, test_acc = model.evaluate(x_test_flat, y_test, verbose=0)
print(f"[Base Model] Test accuracy: {test_acc:.4f}")

plt.figure(figsize=(8,5))
plt.plot(history_base.history["accuracy"], label="train_acc")
plt.plot(history_base.history["val_accuracy"], label="val_acc")
plt.title("Base Model Accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, "base_model_accuracy.png"))
plt.close()

plt.figure(figsize=(8,5))
plt.plot(history_base.history["loss"], label="train_loss")
plt.plot(history_base.history["val_loss"], label="val_loss")
plt.title("Base Model Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, "base_model_loss.png"))
plt.close()

preds = model.predict(x_test_flat, verbose=0)
plt.figure(figsize=(10,4))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(x_test[i], cmap="gray")
    plt.title(f"Pred: {np.argmax(preds[i])}")
    plt.axis("off")
plt.suptitle("Base Model - Sample Predictions", y=1.05)
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, "base_model_predictions.png"))
plt.close()

print("[Augment] Generating augmented images...")
x_train_4d = x_train[..., None]  # (N, 28, 28, 1)

datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.10
)
datagen.fit(x_train_4d)

aug_iter = datagen.flow(x_train_4d, y_train, batch_size=len(x_train), shuffle=False)
x_aug_4d, y_aug = next(aug_iter)
x_aug = x_aug_4d.squeeze()                       
x_aug_flat = x_aug.reshape((x_aug.shape[0], 28*28))

x_train_mix = np.concatenate([x_train_flat, x_aug_flat], axis=0)
y_train_mix = np.concatenate([y_train, y_aug], axis=0)

print("[Augment] Fine-tuning on augmented+original data...")
history_aug = model.fit(
    x_train_mix, y_train_mix,
    epochs=5,
    batch_size=256,
    validation_data=(x_test_flat, y_test),
    verbose=2
)

test_loss_aug, test_acc_aug = model.evaluate(x_test_flat, y_test, verbose=0)
print(f"[Augmented Model] Test accuracy: {test_acc_aug:.4f}")

plt.figure(figsize=(8,5))
plt.plot(history_aug.history["accuracy"], label="train_acc (aug)")
plt.plot(history_aug.history["val_accuracy"], label="val_acc (aug)")
plt.title("After Augmentation - Accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, "aug_model_accuracy.png"))
plt.close()


preds_aug = model.predict(x_test_flat, verbose=0)
plt.figure(figsize=(10,4))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(x_test[i], cmap="gray")
    plt.title(f"Pred: {np.argmax(preds_aug[i])}")
    plt.axis("off")
plt.suptitle("Augmented Model - Sample Predictions", y=1.05)
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, "aug_model_predictions.png"))
plt.close()

print(f"All plots saved to: {VIS_DIR}")