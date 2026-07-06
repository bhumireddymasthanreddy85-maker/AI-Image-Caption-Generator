import streamlit as st
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("📌 About")

st.sidebar.write("""
**AI Image Caption Generator**

This application uses the BLIP (Bootstrapping Language-Image Pretraining) model
to generate captions for uploaded images.

👨‍💻 Developer: Bhumireddy Masthanreddy
""")

# -----------------------------
# Load BLIP Model
# -----------------------------
@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    return processor, model

processor, model = load_model()

# -----------------------------
# Main UI
# -----------------------------
st.title("🖼️ AI Image Caption Generator")

st.markdown("""
Welcome! 👋

This web application uses Artificial Intelligence to automatically generate
captions for uploaded images.

### Instructions:
1. Upload an image.
2. Click **Generate Caption**.
3. View the AI-generated caption.
""")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Model", "BLIP")
with col2:
    st.metric("Framework", "Streamlit")
with col3:
    st.metric("Status", "Ready")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Generate Caption"):
        try:
            with st.spinner("Generating caption..."):
                inputs = processor(
                    images=image,
                    return_tensors="pt"
                )

                output = model.generate(**inputs)

                caption = processor.decode(
                    output[0],
                    skip_special_tokens=True
                )

            st.success("✅ Caption Generated!")
            st.subheader("Generated Caption")
            st.write(caption)
            with open("captions/latest_caption.txt", "w", encoding="utf-8") as file:
                file.write(caption)

            st.download_button(
                label="📥 Download Caption",
                data=caption,
                file_name="caption.txt",
                mime="text/plain"
            )

        except Exception as e:
            st.error("❌ Something went wrong while generating the caption.")
            st.exception(e)

st.markdown("_ _ _")
st.markdown(
    "Made with Streamlit and BLIP Model | Developed by **Bhumireddy Masthanreddy**"
)
