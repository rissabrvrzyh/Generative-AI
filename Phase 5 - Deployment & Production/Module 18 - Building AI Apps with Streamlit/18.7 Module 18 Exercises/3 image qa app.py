
"""
Exercise 3: Image Q&A Assistant
Streamlit application using OpenRouter Vision Models.

Features:
- Upload PNG, JPG, and JPEG images
- Convert images to Base64 Data URLs
- Ask questions about uploaded images
- Stream AI responses
- Handle API and connection errors
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from collections.abc import Generator

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


# ============================================================
# 1. CONFIGURATION
# ============================================================

APP_DIR = Path(__file__).resolve().parent

# Load environment variables from the same folder as this script
load_dotenv()

st.set_page_config(
    page_title="Image Q&A Assistant",
    page_icon="🖼️",
    layout="wide",
)

st.title("🖼️ Image Q&A Assistant")
st.caption(
    "Upload an image and ask an AI vision model to analyze it."
)

MAX_IMAGE_SIZE_MB = 10
MAX_IMAGE_SIZE_BYTES = MAX_IMAGE_SIZE_MB * 1024 * 1024

SUPPORTED_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


# ============================================================
# 2. OPENROUTER CLIENT
# ============================================================

@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY tidak ditemukan. "
            "Periksa file .env kamu."
        )

    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        timeout=90.0,
        max_retries=1,
    )


# ============================================================
# 3. IMAGE PROCESSING
# ============================================================

def encode_image_data_url(
    raw_bytes: bytes,
    filename: str,
) -> str:

    extension = Path(filename).suffix.lower()

    mime_type = SUPPORTED_MIME_TYPES.get(extension)

    if mime_type is None:
        raise ValueError(
            "Format gambar tidak didukung. "
            "Gunakan PNG, JPG, atau JPEG."
        )

    if not raw_bytes:
        raise ValueError("File gambar kosong.")

    if len(raw_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise ValueError(
            f"Ukuran gambar melebihi batas {MAX_IMAGE_SIZE_MB} MB."
        )

    base64_image = base64.b64encode(raw_bytes).decode("utf-8")

    return f"data:{mime_type};base64,{base64_image}"


# ============================================================
# 4. STREAMING RESPONSE
# ============================================================

def stream_text(stream) -> Generator[str, None, None]:

    for chunk in stream:

        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content

        if isinstance(content, str) and content:
            yield content


# ============================================================
# 5. SIDEBAR SETTINGS
# ============================================================

with st.sidebar:

    st.header("Vision Settings")

    vision_model = st.text_input(
        "Vision Model (OpenRouter)",
        value="openrouter/free",
        help=(
            "Enter an OpenRouter model ID that supports "
            "image input."
        ),
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
    )

    st.divider()

    st.caption("Supported image formats: PNG, JPG, JPEG")
    st.caption(f"Maximum image size: {MAX_IMAGE_SIZE_MB} MB")


# ============================================================
# 6. CLIENT INITIALIZATION
# ============================================================

try:
    client = get_client()

except RuntimeError as error:
    st.error(str(error))
    st.info(
        "Tambahkan OPENROUTER_API_KEY ke file .env "
        "di folder aplikasi."
    )
    st.stop()


# ============================================================
# 7. IMAGE UPLOAD
# ============================================================

uploaded_image = st.file_uploader(
    "Upload a PNG or JPG image",
    type=["png", "jpg", "jpeg"],
    help="Select an image to analyze.",
)


# ============================================================
# 8. IMAGE Q&A INTERFACE
# ============================================================

if uploaded_image is not None:

    raw_bytes = uploaded_image.getvalue()

    col_img, col_qa = st.columns([1, 1])

    with col_img:

        st.subheader("Uploaded Image")

        try:
            st.image(
                raw_bytes,
                caption=uploaded_image.name,
                use_container_width=True,
            )

        except Exception as error:
            st.error(f"Cannot display image: {error}")

    with col_qa:

        st.subheader("Ask About Your Image")

        question = st.text_area(
            "Your Question",
            value="Describe what you see in this image in detail.",
            height=120,
            placeholder="Ask anything about the uploaded image...",
        )

        ask_button = st.button(
            "🔍 Ask About Image",
            type="primary",
            use_container_width=True,
            disabled=not question.strip() or not vision_model.strip(),
        )

        if ask_button:

            try:

                # Validate and encode image
                data_url = encode_image_data_url(
                    raw_bytes,
                    uploaded_image.name,
                )

                st.subheader("AI Answer")

                # Send image and question to OpenRouter
                with st.spinner("Analyzing image..."):

                    stream = client.chat.completions.create(
                        model=vision_model.strip(),
                        temperature=temperature,
                        max_tokens=1024,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": question.strip(),
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": data_url,
                                        },
                                    },
                                ],
                            }
                        ],
                        stream=True,
                    )

                    # Display streaming response
                    answer = st.write_stream(
                        stream_text(stream)
                    )

                if not answer:
                    st.warning(
                        "The model returned an empty response. "
                        "Try another question or model."
                    )

            except ValueError as error:

                st.error(f"Image validation error: {error}")

            except OpenAIError as error:

                st.error("OpenRouter API request failed.")

                error_message = str(error)

                if "429" in error_message:
                    st.warning(
                        "Rate limit exceeded. Your API usage "
                        "limit may have been reached. "
                        "Try again after the quota resets."
                    )

                elif "401" in error_message:
                    st.warning(
                        "Authentication failed. "
                        "Check your OpenRouter API key."
                    )

                elif "403" in error_message:
                    st.warning(
                        "Access denied. Check model availability "
                        "and your account permissions."
                    )

                elif "404" in error_message:
                    st.warning(
                        "Model not found. Check the model ID "
                        "on OpenRouter."
                    )

                elif "400" in error_message:
                    st.warning(
                        "Invalid request. Check the image format, "
                        "model support, and request parameters."
                    )

                with st.expander("Technical error details"):
                    st.code(error_message)

            except Exception as error:

                st.error(
                    "An unexpected error occurred while "
                    "processing the image."
                )

                with st.expander("Technical error details"):
                    st.exception(error)


# ============================================================
# 9. EMPTY STATE
# ============================================================

else:

    st.info(
        "Upload a PNG or JPG image above to start "
        "asking questions about it."
    )

    st.markdown(
        """
        ### Example questions

        - Describe everything visible in this image.
        - Identify the objects and their functions.
        - Analyze the interior design and furniture.
        - Explain the colors, lighting, and composition.
        """
    )
