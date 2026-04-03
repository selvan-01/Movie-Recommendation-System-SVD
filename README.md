<p align="center">
  <img src="thumbnail47.png" width="800">
</p>
---
# 🎬 Movie Recommendation System using SVD

A powerful **Machine Learning-based Movie Recommendation System** that suggests similar movies using **Singular Value Decomposition (SVD)** and **cosine similarity**. This project demonstrates how dimensionality reduction can improve recommendation accuracy and performance.

---

## 🚀 Project Overview

This system analyzes user-movie rating data and recommends movies similar to a selected movie. It uses **matrix factorization (SVD)** to uncover hidden patterns in user preferences.

---

## 🧠 Key Concepts Used

* Singular Value Decomposition (SVD)
* Collaborative Filtering
* Cosine Similarity
* Dimensionality Reduction
* Recommendation Systems

---

## ⚙️ Tech Stack

* Python 🐍
* NumPy
* Pandas
* Streamlit (for Web App)

---

## 📂 Dataset

The project uses two datasets:

* `ratings.dat` → Contains user ratings for movies
* `movies.dat` → Contains movie titles and genres

---

## 🔄 How It Works

1. Load user ratings and movie data
2. Create a **user-item rating matrix**
3. Normalize the matrix by subtracting mean ratings
4. Apply **SVD** to reduce dimensions
5. Compute **cosine similarity** between movies
6. Recommend top N similar movies

---

## 💻 Streamlit Web App

The project includes an interactive UI built with Streamlit where users can:

* Select a movie 🎥
* Choose number of recommendations 📊
* Get instant suggestions ⚡

---

## ▶️ Installation & Setup

```bash
git clone https://github.com/selvan-01/Movie-Recommendation-System-SVD.git
cd Movie-Recommendation-System-SVD
pip install -r requirements.txt
streamlit run app.py
```

---

## 📦 Requirements

```
streamlit
numpy
pandas
```

---

## 📸 Output

* Displays recommended movies based on similarity
* Fast and interactive UI using Streamlit

---

## 🌟 Features

* 🎯 Personalized movie recommendations
* ⚡ Fast computation using SVD
* 🧠 Efficient dimensionality reduction
* 💻 Clean and interactive UI
* 📊 Adjustable recommendation count

---

## 🚀 Future Enhancements

* 🎬 Movie posters integration (TMDB API)
* ⭐ Rating-based filtering
* 🔍 Search-based recommendations
* 🌐 Deployment on cloud (Streamlit / AWS)

---

## 🔗 Project Links

* 💼 LinkedIn: https://www.linkedin.com/in/senthamil45
* 🌍 Portfolio: https://senthamill.vercel.app/
* 💻 GitHub: https://github.com/selvan-01

---

## 👨‍💻 Author

**S. Senthamil Selvan**
AI | Data Science 

---

## 📢 Conclusion

This project showcases how **Machine Learning and Linear Algebra** can be combined to build intelligent recommendation systems used in real-world platforms like Netflix and Amazon.

---

⭐ If you like this project, don't forget to star the repository!
