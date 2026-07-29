
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.applications.efficientnet import preprocess_input
from model import build_model

img_size = 224
batch_size = 32

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_data = train_datagen.flow_from_directory(
    "data/chest_xray_subset/train",
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='binary'
)

val_data = val_datagen.flow_from_directory(
    "data/chest_xray_subset/val",
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='binary'
)

model = build_model()

for layer in model.layers:
    layer.trainable = False

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

checkpoint = ModelCheckpoint(
    "checkpoints/best_model.keras",
    checkpoint = ModelCheckpoint(
    checkpoint_path,
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1,
    save_freq='epoch'
)

history1 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5,
    callbacks=[checkpoint]
)

for layer in model.layers[-30:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

class_weight = {0:1.2, 1:1}

history2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=6,
    class_weight=class_weight,
    callbacks=[checkpoint]
)

model.save("checkpoints/best_model.keras")
model.save("checkpoints/last_model.keras")

print("Training Completed")
