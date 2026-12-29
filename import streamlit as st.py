import streamlit as st
import cv2
import numpy as np
from PIL import Image
from io import BytesIO



st.set_page_config(
    page_title="Number Plate Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Number Plate Detection System")
st.subheader("Computer Vision Lab Final Project")
st.write("Upload a vehicle image to detect its number plate.")

st.divider()



def detect_number_plate(img):

    image = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    height, width = image.shape[:2]
    scale = min(1200 / width, 1200 / height, 1.0)

    if scale < 1:
        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale
        )

    original = image.copy()

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blur,
        50,
        150
    )

    # Step 4: Morphological closing
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (15, 5)
    )

    morph = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    # Step 5: Find contours
    contours, _ = cv2.findContours(
        morph,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    img_height, img_width = gray.shape
    total_area = img_height * img_width

    # Step 6: Filter possible number plates
    for contour in contours:

        perimeter = cv2.arcLength(
            contour,
            True
        )

        approx = cv2.approxPolyDP(
            contour,
            0.03 * perimeter,
            True
        )

        x, y, w, h = cv2.boundingRect(approx)

        if h == 0:
            continue

        ratio = w / float(h)
        area = w * h

        # Number plate shape conditions
        if (
            2.0 <= ratio <= 6.5
            and area > total_area * 0.001
            and area < total_area * 0.25
            and w > 50
            and h > 15
        ):

            candidates.append(
                (x, y, w, h)
            )

    # Step 7: Select best candidate
    candidates.sort(
        key=lambda box: box[2] * box[3],
        reverse=True
    )

    # Keep a small number of possible regions
    selected = []

    for box in candidates:

        x, y, w, h = box

        duplicate = False

        for old in selected:

            ox, oy, ow, oh = old

            intersection_x = max(
                0,
                min(x+w, ox+ow) - max(x, ox)
            )

            intersection_y = max(
                0,
                min(y+h, oy+oh) - max(y, oy)
            )

            intersection = (
                intersection_x * intersection_y
            )

            union = (
                w*h + ow*oh - intersection
            )

            iou = intersection / union if union else 0

            if iou > 0.3:
                duplicate = True
                break

        if not duplicate:
            selected.append(box)

        if len(selected) == 3:
            break

    # Step 8: Draw bounding boxes
    result = original.copy()

    for x, y, w, h in selected:

        cv2.rectangle(
            result,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            3
        )

        cv2.putText(
            result,
            "Number Plate",
            (x, max(y-10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Convert BGR to RGB for Streamlit
    result = cv2.cvtColor(
        result,
        cv2.COLOR_BGR2RGB
    )

    original = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2RGB
    )

    return original, gray, edges, morph, result, selected


# ==============================
# 3. UPLOAD VEHICLE IMAGE
# ==============================

uploaded_file = st.file_uploader(
    "Choose Vehicle Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        img = np.array(image)

        # ==============================
        # 4. PROCESS IMAGE
        # ==============================

        original, gray, edges, morph, result, boxes = (
            detect_number_plate(img)
        )

        st.success("Image uploaded and processed successfully!")

        # ==============================
        # 5. DISPLAY RESULTS
        # ==============================

        st.header("Detection Results")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                original,
                caption="Original Vehicle Image",
                use_container_width=True
            )

        with col2:

            st.image(
                result,
                caption="Detected Number Plate",
                use_container_width=True
            )

        # ==============================
        # 6. PREPROCESSING RESULTS
        # ==============================

        st.header("Image Preprocessing")

        c1, c2 = st.columns(2)

        with c1:

            st.image(
                gray,
                caption="Grayscale Image",
                use_container_width=True
            )

            st.image(
                edges,
                caption="Canny Edge Detection",
                use_container_width=True
            )

        with c2:

            st.image(
                morph,
                caption="Morphological Closing",
                use_container_width=True
            )

            st.image(
                result,
                caption="Final Output",
                use_container_width=True
            )


        st.header("Detection Information")

        if len(boxes) > 0:

            st.success(
                f"{len(boxes)} possible plate region(s) found."
            )

            for i, (x, y, w, h) in enumerate(boxes, 1):

                st.write(
                    f"Plate {i}: X={x}, Y={y}, "
                    f"Width={w}, Height={h}"
                )

        else:

            st.warning(
                "No plate-shaped region found. "
                "Try another clear vehicle image."
            )

        # ==============================
        # 8. DOWNLOAD OUTPUT
        # ==============================

        buffer = BytesIO()

        Image.fromarray(result).save(
            buffer,
            format="PNG"
        )

        st.download_button(
            label="Download Detection Result",
            data=buffer.getvalue(),
            file_name="number_plate_result.png",
            mime="image/png"
        )

    except Exception as e:

        st.error(f"Error processing image: {e}")

else:

    st.info(
        "Upload a vehicle image to start number plate detection."
    )