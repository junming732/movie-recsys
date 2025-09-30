import requests
import streamlit as st

st.title("🎬 Movie Recommender System")

st.write(
    "Enter a user ID from the MovieLens dataset (1–943) "
    "to get top movie recommendations."
)

# Add NMF to the model choices
model_choice = st.selectbox(
    "Choose a model",
    ["SVD (TruncatedSVD)", "ALS (implicit feedback)", "NMF (Non-negative MF)"],
)

user_id = st.number_input("User ID", min_value=1, max_value=943, step=1, value=1)
n_recs = st.slider("Number of recommendations", 1, 20, 5)

if st.button("Get Recommendations"):
    try:
        # Decide which endpoint to call based on selection
        if model_choice.startswith("SVD"):
            endpoint = "recommend_svd"
        elif model_choice.startswith("ALS"):
            endpoint = "recommend_als"
        else:  # NMF
            endpoint = "recommend_nmf"

        resp = requests.get(f"http://api:8000/{endpoint}?user_id={user_id}&n={n_recs}")
        if resp.status_code == 200:
            data = resp.json()
            if "error" in data:
                st.error(data["error"])
            else:
                st.subheader(f"Recommended Movies ({model_choice}):")
                for i, m in enumerate(data["recommendations"], start=1):
                    st.write(f"{i}. {m}")
        else:
            st.error(f"API error: {resp.status_code}")
    except Exception as e:
        st.error(f"Could not connect to API: {e}")
