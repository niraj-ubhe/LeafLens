import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.prediction import predict_image
from src.grad_cam import generate_gradcam


st.set_page_config(
    page_title="LeafLens | Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 1.5rem; }
    [data-testid="stMetric"] { background: #1B1F1D; border: 1px solid #303632;
        border-radius: 12px; padding: 1rem 1.15rem; }
    [data-testid="stFileUploader"] section { background: #1B1F1D;
        border: 1px dashed #46534A; border-radius: 12px; }
    [data-testid="stImage"] img { border-radius: 10px; }
    .leaflens-footer { color: #858C88; font-size: .82rem; text-align: center;
        padding-top: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌿 LeafLens")
st.divider()
st.header("Analyze a leaf")
st.write(
    "Upload a clear plant leaf image to see the model’s top disease predictions "
    "and the image regions that influenced its result."
)

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png", "jfif"],
    help="Supported formats: JPG, JPEG, PNG, and JFIF.",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        preview, action = st.columns([1.35, 1], vertical_alignment="center")
        with preview:
            st.image(image, caption="Uploaded leaf", use_container_width=True)
        with action:
            st.markdown("#### Image selected")
            st.caption("Review the image, then run the analysis.")
            analyze = st.button("Analyze Leaf", type="primary", use_container_width=True)

        if analyze:
            try:
                with st.spinner("Loading the local model and analyzing the image…"):
                    results = predict_image(image)
                    heatmap, overlay, gradcam_class = generate_gradcam(
                        image,
                        target_class_index=results[0]["class_index"],
                    )

                best_result = results[0]
                confidence = best_result["confidence"]

                st.divider()
                st.header("Results")
                result_col, explain_col = st.columns([1, 1.15], gap="large")
                with result_col:
                    with st.container(border=True):
                        st.caption("PREDICTED DISEASE")
                        st.subheader(best_result["class_name"])
                        st.metric("Model confidence", f"{confidence:.2f}%")
                        st.markdown("**Top 3 predictions**")
                        for result in results:
                            st.write(
                                f"{result['class_name']} · {result['confidence']:.2f}%"
                            )
                            st.progress(min(result["confidence"] / 100, 1.0))

                    if confidence < 60:
                        st.warning(
                            "The model is uncertain about this prediction. "
                            "Try uploading a clearer leaf image."
                        )

                with explain_col:
                    with st.container(border=True):
                        st.subheader("Why this prediction?")
                        st.caption(
                            "Grad-CAM highlights image regions associated with the "
                            "selected class score; it does not confirm where a disease "
                            "is biologically present."
                        )
                        if gradcam_class != best_result["class_name"]:
                            st.warning("The Grad-CAM target differs from the top prediction.")
                        heatmap_col, overlay_col = st.columns(2)
                        with heatmap_col:
                            st.image(
                                heatmap,
                                caption="Grad-CAM heatmap",
                                use_container_width=True,
                            )
                        with overlay_col:
                            st.image(
                                overlay,
                                caption="Heatmap over the resized model input",
                                use_container_width=True,
                            )
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(
            "Could not read this image. Try a valid JPG, PNG, or JFIF file. "
            f"Details: {exc}"
        )

st.divider()
st.markdown(
    "<div class='leaflens-footer'>LeafLens | Built with PyTorch and Streamlit</div>",
    unsafe_allow_html=True,
)
