# 🎬 Content-Based Movie Recommender System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://brijesh-movie-recommender.streamlit.app/)

A content-based movie recommendation web app built with **Python**, **scikit-learn**, and **Streamlit**. Pick any movie from the TMDB 5000 dataset to discover similar films based on plot overview, genres, keywords, cast, and director — complete with live posters, ratings, release years, and plot summaries.

## 🚀 Live Demo
**[https://brijesh-movie-recommender.streamlit.app/](https://brijesh-movie-recommender.streamlit.app/)**

---

## ✨ Features
- **Instant Recommendations:** Search across **4,800 unique movies** and adjust between **3 and 10** similar films.
- **Self-Contained Pipeline:** Automatically downloads the TMDB 5000 dataset (via `kagglehub` with a public GitHub raw CSV fallback) and runs preprocessing on first launch — no large `.pkl` files required in GitHub.
- **Fixed NLP Preprocessing:** Combines overview, genres, keywords, top 3 cast members, and director; applies lowercasing and **Porter stemming before `CountVectorizer`**.
- **Low-Memory Similarity Engine:** Uses a sparse `CountVectorizer` matrix and computes cosine similarity on the fly (avoids storing the ~185 MB dense matrix).
- **Live TMDB Posters & Metadata:** Fetches posters via the TMDB v3 API (stored safely in Streamlit Secrets) with graceful fallback cards, ratings, years, genres, and plot summaries even without an API key.
- **Match Percentage Badges:** Shows cosine similarity score as a clean percentage match on every recommendation card.

---

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy
- **NLP & ML:** NLTK (`PorterStemmer`), scikit-learn (`CountVectorizer`, `cosine_similarity`)
- **Dataset & APIs:** TMDB 5000 Movie Dataset (`kagglehub`), TMDB v3 API (`requests`)
- **Deployment:** Streamlit Community Cloud

---

## 📂 Project Structure
```text
Recommender-System/
└── Movie-Recommender-System/
    ├── Apps.py                                                                # Self-contained Streamlit app
    ├── requirements.txt                                                       # Python dependencies
    ├── Movie_Recommender_System_Project___Content_Based_Recommender_System_with_Deployment.ipynb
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
3. *(Optional)* Add your TMDB v3 API key in `.streamlit/secrets.toml` to enable live posters:
   ```toml
   TMDB_API_KEY = "your_tmdb_v3_api_key_here"
   ```
4. Launch the app:
   ```bash
   streamlit run Apps.py
   ```

---

## 🔐 Environment & Secrets
Never commit API keys to GitHub. On Streamlit Community Cloud, store your key under **App Settings → Secrets**:
```toml
TMDB_API_KEY = "your_tmdb_v3_api_key_here"
```

---

## 👤 Author
**Brijesh** — [@brijesh-rgb](https://github.com/brijesh-rgb)
