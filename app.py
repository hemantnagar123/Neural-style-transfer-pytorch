import os
import io
import streamlit as st
from PIL import Image
from torchvision import transforms
from style_transfer import load_image, tensor_to_pil, apply_style

# set up the Streamlit page with a title and centered layout
st.set_page_config("Neural Style Transfer", layout="centered")
st.title(" Fast Neural Style Transfer")

# 1. file uploader: Let the user upload an image file (jpg, jpeg, or png)
uploaded = st.file_uploader("Upload Content Image", type=["jpg","jpeg","png"])

# 2. discover available style models by listing .pth files in saved_models/
model_dir = "saved_models"
styles = [f[:-4] for f in os.listdir(model_dir) if f.endswith(".pth")]
choice = st.selectbox("Choose a style", styles)

# only proceed if both an image is uploaded and a style is chosen
if uploaded and choice:
    # open the uploaded image and ensure it's in RGB format
    img = Image.open(uploaded).convert("RGB")
    # display the original image in the app
    st.image(img, caption="Original", use_column_width=True)

    # when the user clicks the "Add Style" button
    if st.button("Add Style"):
        # 3. preprocess: convert the image to a tensor and resize to 256x256
        ct = load_image(img, size=256)

        # 4. apply style: use the selected model to stylize the image
        model_path = os.path.join(model_dir, f"{choice}.pth")
        output_tensor = apply_style(ct, model_path)

        # 5. convert the output tensor back to a PIL image and display it
        out_img = tensor_to_pil(output_tensor)
        st.image(out_img, caption=f"Stylized: {choice}", use_column_width=True)

        # 6. prepare the stylized image for download
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        buf.seek(0)  # important: reset buffer position to the start

        #  download button so the user can save the stylized image
        st.download_button(
            " Download",
            data=buf,
            file_name=f"{choice}.png",
            mime="image/png"
        )
