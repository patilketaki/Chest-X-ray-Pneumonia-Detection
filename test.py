
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input

img_size = 224
batch_size = 32

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_data = test_datagen.flow_from_directory(
    "data/chest_xray_subset/test",
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False
)

model = load_model("checkpoints/best_model.keras")
model = load_model("checkpoints/last_model.keras")

best_model = load_model(checkpoint_path)
test_loss, test_accuracy = best_model.evaluate(test_data)

loss, accuracy = model.evaluate(test_data)

print("Test Accuracy:", accuracy)
