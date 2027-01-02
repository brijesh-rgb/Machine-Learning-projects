# 🎬 Content-Based Movie Recommender System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://brijesh-movie-recommender.streamlit.app/)

A content-based movie recommendation web app built with **Python**, **scikit-learn**, and **Streamlit**. Pick any movie from the TMDB 5000 dataset to discover similar films based on plot overview, genres, keywords, cast, and director, complete with posters, ratings, release years, and plot summaries.

## 🚀 Live Demo
**[https://brijesh-movie-recommender.streamlit.app/](https://brijesh-movie-recommender.streamlit.app/)**

---

## 📸 Screenshots

### Home Screen
![Home screen with settings sidebar and selected movie](home.png)

### Selected Movie Details
![Details of the selected movie with recommendations below](selected-movie.png)

### Recommendations
![Recommended movies with posters, match percentage, rating and year](recommendations.png)

---

## ✨ Features
- **Instant Recommendations:** Search across **4,800 unique movies** and choose between **3 and 10** similar films.
- **Self-Contained Pipeline:** Downloads the TMDB 5000 dataset (via `kagglehub`, with a public GitHub raw CSV fallback) and preprocesses it on first launch, so no large `.pkl` files are needed.
- **NLP Preprocessing:** Combines overview, genres, keywords, top 3 cast members, and director, then applies lowercasing and **Porter stemming** before `CountVectorizer`.
- **Low-Memory Similarity Engine:** Uses a sparse matrix and computes cosine similarity on the fly, avoiding a ~185 MB dense matrix.
- **TMDB Posters and Metadata:** Fetches posters through the TMDB v3 API, with fallback cards when no API key is set.
- **Similarity Score Badges:** Shows each recommendation's cosine similarity as a "% match".

---

## ⚙️ How It Works
1. Merge the movie and credits data.
2. Build a `tags` field from overview, genres, keywords, cast, and director.
3. Lowercase and stem the tags, then vectorize them with `CountVectorizer`.
4. Compute cosine similarity between the selected movie and all others.
5. Display the closest matches with posters and details.

---

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy
- **NLP and ML:** NLTK (`PorterStemmer`), scikit-learn (`CountVectorizer`, `cosine_similarity`)
- **Dataset and APIs:** TMDB 5000 Movie Dataset (`kagglehub`), TMDB v3 API (`requests`)
- **Deployment:** Streamlit Community Cloud

---

## 📂 Project Structure
```text
Recommender-System/
└── Movie-Recommender-System/
    ├── Apps.py
    ├── requirements.txt
    ├── Movie_Recommender_System_Project___Content_Based_Recommender_System_with_Deployment.ipynb
    ├── home.png
    ├── selected-movie.png
    ├── recommendations.png
    └── README.md
```

---

## 💻 Run Locally
1. Clone the repository and open the project folder:
   ```bash
   git clone https://github.com/brijesh-rgb/Machine-Learning-projects.git
   cd Machine-Learning-projects/Recommender-System/Movie-Recommender-System
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* Add your TMDB v3 API key in `.streamlit/secrets.toml` to enable live posters (keep this file in `.gitignore`):
   ```toml
   TMDB_API_KEY = "your_tmdb_v3_api_key_here"
   ```
4. Launch the app:
   ```bash
   streamlit run Apps.py
   ```

---

## 👤 Author
**Brijesh** — [@brijesh-rgb](https://github.com/brijesh-rgb)
