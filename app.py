import streamlit as st
import fitz
import os
import cv2
import zipfile
import tempfile
from ultralytics import YOLO


st.set_page_config(page_title="PDF Figure Extractor", layout="wide")

st.title("PDF Figure Extraction using YOLO")


MODEL_PATH = "models/best.pt"


@st.cache_resource

def load_model():
    return YOLO(MODEL_PATH)


model = load_model()


uploaded_pdf = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)


if uploaded_pdf:

    with tempfile.TemporaryDirectory() as temp_dir:

        pdf_path = os.path.join(temp_dir, uploaded_pdf.name)

        with open(pdf_path, "wb") as f:
            f.write(uploaded_pdf.read())

        output_dir = os.path.join(temp_dir, "extracted_images")
        os.makedirs(output_dir, exist_ok=True)

        doc = fitz.open(pdf_path)

        st.success(f"Total Pages: {len(doc)}")

        progress = st.progress(0)

        total_saved = 0

        for page_num in range(len(doc)):

            page = doc[page_num]

            pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))

            page_image_path = os.path.join(
                temp_dir,
                f"temp_page_{page_num+1}.png"
            )

            pix.save(page_image_path)

            image = cv2.imread(page_image_path)

            results = model.predict(
                source=image,
                conf=0.25,
                verbose=False
            )

            figure_count = 0

            for result in results:

                boxes = result.boxes

                for box in boxes:

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    UP_EXPAND = 30
                    DOWN_REDUCE = 20

                    y1 = max(0, y1 - UP_EXPAND)
                    y2 = max(y1 + 1, y2 - DOWN_REDUCE)

                    if x2 <= x1 or y2 <= y1:
                        continue

                    crop = image[y1:y2, x1:x2]

                    if crop.size == 0:
                        continue

                    figure_count += 1
                    total_saved += 1

                    save_path = os.path.join(
                        output_dir,
                        f"page_{page_num+1}_fig_{figure_count}.png"
                    )

                    cv2.imwrite(save_path, crop)

            progress.progress((page_num + 1) / len(doc))

        st.success(f"Extraction Completed! Total Images Saved: {total_saved}")

        image_files = [
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if f.endswith(".png")
        ]

        st.subheader("Extracted Images")

        cols = st.columns(3)

        for idx, img_path in enumerate(image_files):
            with cols[idx % 3]:
                st.image(img_path, use_container_width=True)
                st.caption(os.path.basename(img_path))

        zip_path = os.path.join(temp_dir, "extracted_images.zip")

        with zipfile.ZipFile(zip_path, "w") as zipf:
            for img in image_files:
                zipf.write(img, os.path.basename(img))

        with open(zip_path, "rb") as f:
            st.download_button(
                label="Download ZIP",
                data=f,
                file_name="extracted_images.zip",
                mime="application/zip"
            )
