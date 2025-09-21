'''This script uses the translation and rotation features of opencv to turn a dataset of 
limited images, 7 in this case to. more than 100 for training a neural network.
While this may not be the best method, as collecting data organically is the best method
in cases such as one i am facing, this is a acceptable solution
'''

# augment_simple.py
import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Paths
input_dir = "digits"       # your raw dataset: digits/0, digits/1, ...
output_dir = "dataset"   # output: augmented/0, augmented/1, ...
img_size = (64, 64)
augmentations_per_image = 20  # how many augmented copies per input image

# Augmentation generator (only rotation + translation)
datagen = ImageDataGenerator(
    rotation_range=10,        # rotate up to ±10 degrees
    width_shift_range=0.1,    # shift horizontally by up to 10%
    height_shift_range=0.1,   # shift vertically by up to 10%
    fill_mode='nearest'
)

os.makedirs(output_dir, exist_ok=True)

for label in os.listdir(input_dir):
    input_class_dir = os.path.join(input_dir, label)
    if not os.path.isdir(input_class_dir):
        continue

    output_class_dir = os.path.join(output_dir, label)
    os.makedirs(output_class_dir, exist_ok=True)

    for i, file in enumerate(os.listdir(input_class_dir)):
        img_path = os.path.join(input_class_dir, file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        # Resize to 64x64
        img_resized = cv2.resize(img, img_size)

        # Save the original resized image too
        base_name = os.path.splitext(file)[0]
        cv2.imwrite(os.path.join(output_class_dir, f"{base_name}_orig.png"), img_resized)

        # Expand dims to (1, H, W, 1) for Keras generator
        img_exp = np.expand_dims(img_resized, axis=(0, -1))

        # Generate augmentations
        aug_iter = datagen.flow(img_exp, batch_size=1, save_prefix=base_name, save_format='png')

        for j in range(augmentations_per_image):
            aug_img = next(aug_iter)[0].astype(np.uint8)
            save_path = os.path.join(output_class_dir, f"{base_name}_aug{j}.png")
            cv2.imwrite(save_path, aug_img)

print("✅ Augmentation complete. Augmented images saved to:", output_dir)
