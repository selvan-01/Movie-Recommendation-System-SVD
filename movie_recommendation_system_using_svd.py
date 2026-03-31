# 🎬 Movie Recommendation System Using SVD

# ============================================
# 📌 Import Required Libraries
# ============================================
import numpy as np
import pandas as pd


# ============================================
# 📌 Load Dataset (Ratings & Movies) [FIXED]
# ============================================

ratingData = pd.read_csv(
    'ratings.dat',
    names=['user_id', 'movie_id', 'rating', 'time'],
    engine='python',
    delimiter='::',
    encoding='latin-1'   # ✅ FIXED
)

movieData = pd.read_csv(
    'movies.dat',
    names=['movie_id', 'title', 'genre'],
    engine='python',
    delimiter='::',
    encoding='latin-1'   # ✅ FIXED
)

print("✅ Ratings Data Loaded")
print(ratingData.head())


# ============================================
# 📌 Create Ratings Matrix (Movies × Users) [FIXED]
# ============================================

ratingMatrix = np.zeros(   # ✅ FIXED (no garbage values)
    (np.max(ratingData.movie_id.values),
     np.max(ratingData.user_id.values))
)

ratingMatrix[
    ratingData.movie_id.values - 1,
    ratingData.user_id.values - 1
] = ratingData.rating.values

print("✅ Rating Matrix Shape:", ratingMatrix.shape)


# ============================================
# 📌 Normalize the Ratings (Mean Centering)
# ============================================

mean_ratings = np.mean(ratingMatrix, axis=1)
normalizedMatrix = ratingMatrix - mean_ratings.reshape(-1, 1)

print("✅ Normalization Done")


# ============================================
# 📌 Apply Singular Value Decomposition (SVD)
# ============================================

A = normalizedMatrix.T / np.sqrt(ratingMatrix.shape[0] - 1)

U, S, V = np.linalg.svd(A)

print("✅ SVD Computation Completed")


# ============================================
# 📌 Function to Compute Similar Movies
# ============================================

def similar(data, movie_id, top_n):
    index = movie_id - 1

    movie_vector = data[index, :]

    magnitude = np.sqrt(np.einsum('ij, ij -> i', data, data))

    similarity = np.dot(movie_vector, data.T) / (magnitude[index] * magnitude)

    sorted_indexes = np.argsort(-similarity)

    return sorted_indexes[:top_n]


# ============================================
# 📌 Generate Recommendations
# ============================================

k = 50
movie_id = 2   # You can change this
top_n = 5

sliced = V.T[:, :k]

indexes = similar(sliced, movie_id, top_n)


# ============================================
# 📌 Display Results
# ============================================

print("\n🎬 Recommendations for Movie:\n")

movie_name = movieData[movieData.movie_id == movie_id].title.values[0]
print(f"👉 {movie_name}\n")

for idx in indexes + 1:
    print("⭐", movieData[movieData.movie_id == idx].title.values[0])