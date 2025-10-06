# indian_street_food_classifier.py
# 🥘 Indian Street Food Classifier using Fast.ai & Gradio
# -------------------------------------------------------
# This script downloads the dataset from Kaggle, trains a ResNet34 model using Fast.ai,
# and launches a Gradio web app where you can upload food images for classification.

import os
import time
import zipfile
import pathlib
from fastai.vision.all import *
import gradio as gr

# Handle Windows path issue for Fastai
if os.name == 'nt':
    pathlib.PosixPath = pathlib.WindowsPath

# --- Config ---
DATASET_NAME = "saloni1712/indian-street-food-classification"
DATASET_FOLDER = "Indian Street Food Classification"
ZIP_FILE = "indian-street-food-classification.zip"
MODEL_FILE = "export.pkl"

# -------------------------------------------------------
# 1️⃣ Download and extract dataset from Kaggle
# -------------------------------------------------------
def download_dataset():
    """
    Download the Indian Street Food dataset from Kaggle using kaggle.json.
    """
    print("\n📦 Checking for dataset...")

    dataset_path = Path(DATASET_FOLDER)
    if dataset_path.exists():
        print(f"✅ Dataset already exists at '{dataset_path}'. Skipping download.")
        return dataset_path

    try:
        import kaggle
        print(f"⬇️  Downloading dataset: {DATASET_NAME}")
        kaggle.api.dataset_download_files(DATASET_NAME, path=".", unzip=False)

        print("📂 Extracting files...")
        with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
            zip_ref.extractall(dataset_path)

        os.remove(ZIP_FILE)
        print("✅ Dataset downloaded and extracted successfully.")
        return dataset_path

    except Exception as e:
        print("❌ Failed to download dataset.")
        print("Make sure your Kaggle API token (kaggle.json) is properly configured.")
        print("See: https://www.kaggle.com/docs/api")
        print(f"Error: {e}")
        return None


# -------------------------------------------------------
# 2️⃣ Train model with Fastai
# -------------------------------------------------------
def train_model(dataset_path):
    """
    Train a ResNet34 image classifier using Fastai.
    """
    print("\n🧠 Preparing data and training model...")

    train_path = dataset_path / "Indian Street Food" / "Train"

    # Define DataBlock
    dblock = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_items=get_image_files,
        splitter=RandomSplitter(valid_pct=0.2, seed=42),
        get_y=parent_label,
        item_tfms=Resize(224),
        batch_tfms=aug_transforms()
    )

    dls = dblock.dataloaders(train_path)
    print(f"📊 Found {len(dls.vocab)} classes: {dls.vocab}")

    # Create learner
    learn = vision_learner(dls, resnet34, metrics=accuracy)

    # Train
    print("\n🚀 Starting training...")
    start = time.time()
    learn.fine_tune(5)
    print(f"✅ Training complete in {time.time() - start:.2f} seconds.")

    # Export model
    learn.export(MODEL_FILE)
    print(f"💾 Model saved as '{MODEL_FILE}'.")


# -------------------------------------------------------
# 3️⃣ Build Gradio Interface
# -------------------------------------------------------
def launch_gradio(learner):
    """
    Launch a Gradio app for real-time predictions.
    """
    print("\n🌐 Setting up Gradio interface...")

    def predict(image):
        pred, _, probs = learner.predict(image)
        return {learner.dls.vocab[i]: float(probs[i]) for i in range(len(probs))}

    # Example images (if available)
    example_dir = Path(DATASET_FOLDER) / "Indian Street Food" / "Train"
    examples = []
    for food in ["samosa", "jalebi", "pani puri", "vada pav"]:
        img = example_dir / food
        if img.exists():
            files = list(img.glob("*.jpg"))[:1]
            examples.extend(str(f) for f in files)

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="Upload an Image"),
        outputs=gr.Label(num_top_classes=3, label="Predictions"),
        title="🥘 Indian Street Food Classifier",
        description=(
            "Upload an image of an Indian street food item — "
            "this AI model (trained with Fast.ai) will predict what it is!"
        ),
        examples=examples or None,
        allow_flagging="never",
    )

    print("✅ Gradio app ready. Opening in browser...")
    demo.launch()


# -------------------------------------------------------
# 4️⃣ Main execution
# -------------------------------------------------------
if __name__ == "__main__":
    print("=== Indian Street Food Classifier ===")

    # Train model if not already available
    if not Path(MODEL_FILE).exists():
        print(f"Model '{MODEL_FILE}' not found — starting training.")
        data_path = download_dataset()
        if data_path:
            train_model(data_path)
        else:
            print("⚠️  Dataset unavailable. Exiting.")
            exit()
    else:
        print(f"✅ Found existing model: {MODEL_FILE}")

    # Load model and launch app
    try:
        print("📥 Loading trained model...")
        learner = load_learner(MODEL_FILE)
        print("✅ Model loaded successfully.")
        launch_gradio(learner)
    except Exception as e:
        print(f"❌ Error loading model or launching app: {e}")
        print("Try deleting 'export.pkl' and rerun this script.")
