import streamlit as st
from PIL import Image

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


header, _ = st.columns([4, 1])
with header:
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
    image = Image.open(uploaded_file).convert("RGB")

    preview, action = st.columns([1.35, 1], vertical_alignment="center")
    with preview:
        st.image(image, caption="Uploaded leaf", use_container_width=True)
    with action:
        st.markdown("#### Image selected")
        st.caption("Review the image, then run the analysis.")
        analyze = st.button("Analyze Leaf", type="primary", use_container_width=True)

    if analyze:
        with st.spinner("Analyzing leaf image…"):
            results = predict_image(image)
            heatmap, predicted_class = generate_gradcam(image)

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
                for result in results[:3]:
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
                    "The heatmap highlights image regions that influenced the "
                    "model’s prediction. It does not confirm the biological "
                    "location of the disease."
                )
                st.image(
                    heatmap,
                    caption="Grad-CAM heatmap overlay",
                    use_container_width=True,
                )

st.divider()
st.markdown(
    "<div class='leaflens-footer'>LeafLens | Built with PyTorch and Streamlit</div>",
    unsafe_allow_html=True,
)
