# 🎬 Movie Recommendation System - Streamlit 

import streamlit as st
import numpy as np
import pandas as pd


# ============================================
# 📌 Page Config
# ============================================
st.set_page_config(page_title="Movie Recommender 🎬", layout="wide")

st.title("🎬 Movie Recommendation System using SVD")
st.markdown("Find similar movies using Machine Learning 🔥")


# ============================================
# 📌 Load Data (FIXED ENCODING)
# ============================================
@st.cache_data
def load_data():
    ratingData = pd.read_csv(
        'ratings.dat',
        names=['user_id', 'movie_id', 'rating', 'time'],
        engine='python',
        delimiter='::',
        encoding='latin-1'   # ✅ FIX
    )

    movieData = pd.read_csv(
        'movies.dat',
        names=['movie_id', 'title', 'genre'],
        engine='python',
        delimiter='::',
        encoding='latin-1'   # ✅ FIX
    )

    return ratingData, movieData


ratingData, movieData = load_data()


# ============================================
# 📌 Create Matrix (FIXED)
# ============================================
@st.cache_data
def create_matrix(ratingData):
    matrix = np.zeros(   # ✅ FIX
        (np.max(ratingData.movie_id.values),
         np.max(ratingData.user_id.values))
    )

    matrix[
        ratingData.movie_id.values - 1,
        ratingData.user_id.values - 1
    ] = ratingData.rating.values

    return matrix


ratingMatrix = create_matrix(ratingData)


# ============================================
# 📌 Apply SVD
# ============================================
@st.cache_data
def compute_svd(matrix):
    mean_ratings = np.mean(matrix, axis=1)
    normalized = matrix - mean_ratings.reshape(-1, 1)

    A = normalized.T / np.sqrt(matrix.shape[0] - 1)

    U, S, V = np.linalg.svd(A)

    return V


V = compute_svd(ratingMatrix)


# ============================================
# 📌 Similarity Function (SAFE VERSION)
# ============================================
def get_similar_movies(data, movie_id, top_n):
    index = movie_id - 1
    movie_vector = data[index, :]

    magnitude = np.sqrt(np.einsum('ij, ij -> i', data, data))

    # ✅ Avoid division by zero
    magnitude[magnitude == 0] = 1e-10

    similarity = np.dot(movie_vector, data.T) / (magnitude[index] * magnitude)

    sorted_indexes = np.argsort(-similarity)

    return sorted_indexes[:top_n]


# ============================================
# 📌 Sidebar UI
# ============================================
st.sidebar.header("⚙️ Settings")

selected_movie = st.sidebar.selectbox(
    "🎥 Select a Movie",
    movieData['title'].values
)

top_n = st.sidebar.slider("📊 Number of Recommendations", 1, 10, 5)


# ============================================
# 📌 Get Movie ID
# ============================================
movie_id = movieData[movieData['title'] == selected_movie]['movie_id'].values[0]


# ============================================
# 📌 Recommendation Button
# ============================================
k = 50
sliced = V.T[:, :k]

if st.button("🎯 Recommend Movies"):

    indexes = get_similar_movies(sliced, movie_id, top_n)

    st.subheader(f"🎬 Recommendations for: {selected_movie}")

    cols = st.columns(2)

    for i, idx in enumerate(indexes + 1):
        movie_name = movieData[movieData.movie_id == idx].title.values[0]

        with cols[i % 2]:
            st.success(f"⭐ {movie_name}")


# ============================================
# 📌 Footer
# ============================================
st.markdown("---")
st.caption("Built with ❤️ using Streamlit | SVD Movie Recommender")