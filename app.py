from flask import Flask, request, render_template
import numpy as np
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize Flask app
app = Flask(__name__)

# Load the movies data
movies_data = pd.read_csv(r'D:\Movie-Recommendation-System-main\movies.csv')

# Selecting relevant features for the recommendation system
selected_features = ['genres', 'keywords', 'tagline', 'cast', 'director']

# Replacing the null values with an empty string
for feature in selected_features:
    movies_data[feature] = movies_data[feature].fillna('')

# Combining all the selected features into a single string
combined_features = movies_data['genres'] + ' ' + movies_data['keywords'] + ' ' + movies_data['tagline'] + ' ' + movies_data['cast'] + ' ' + movies_data['director']

# Converting the text data to feature vectors using TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(combined_features)

# Calculate the cosine similarity between the feature vectors
similarity = cosine_similarity(feature_vectors)

# Store recent searches (limited to last 5)
recent_searches = []

@app.route('/')
def home():
    genres = ['Action', 'Adventure', 'Comedy', 'Drama', 'Family', 'History', 'Horror', 'Romance', 'Thriller']
    return render_template('index.html', recent_searches=recent_searches[::-1], genres=genres)

@app.route('/recommend', methods=['POST'])
def recommend():
    movie_name = request.form.get('movie_name')
    return handle_recommendation(movie_name=movie_name)

@app.route('/genre/<genre_name>')
def genre_recommend(genre_name):
    return handle_recommendation(genre_name=genre_name)

def handle_recommendation(movie_name=None, genre_name=None):
    genres = ['Action', 'Adventure', 'Comedy', 'Drama', 'Family', 'History', 'Horror', 'Romance', 'Thriller']

    if genre_name:
        filtered_movies = movies_data[movies_data['genres'].str.contains(genre_name, case=False, na=False)]
        top_movies = filtered_movies.sort_values(by='popularity', ascending=False).head(20)

        recommended_movies = []
        for _, row in top_movies.iterrows():
            movie_info = {
                'title': row['title'],
                'popularity': row['popularity'],
                'runtime': row['runtime'],
                'revenue': row['revenue'],
                'cast': row['cast'],
                'director': row['director']
            }
            recommended_movies.append(movie_info)

        return render_template('index.html', movie_name=f"Top {genre_name} Movies", recommended_movies=recommended_movies, recent_searches=recent_searches[::-1], genres=genres)

    elif movie_name:
        list_of_all_titles = movies_data['title'].tolist()
        find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles)

        if find_close_match:
            close_match = find_close_match[0]
            if close_match not in recent_searches:
                recent_searches.append(close_match)
                if len(recent_searches) > 5:
                    recent_searches.pop(0)

            index_of_the_movie = movies_data[movies_data.title == close_match].index[0]
            similarity_score = list(enumerate(similarity[index_of_the_movie]))
            sorted_similar_movies = sorted(similarity_score, key=lambda x: x[1], reverse=True)

            recommended_movies = []
            for movie in sorted_similar_movies[1:21]:
                index = movie[0]
                movie_info = {
                    'title': movies_data.iloc[index]['title'],
                    'popularity': movies_data.iloc[index]['popularity'],
                    'runtime': movies_data.iloc[index]['runtime'],
                    'revenue': movies_data.iloc[index]['revenue'],
                    'cast': movies_data.iloc[index]['cast'],
                    'director': movies_data.iloc[index]['director']
                }
                recommended_movies.append(movie_info)

            target_movie = movies_data.iloc[index_of_the_movie]
            movie_details = f"Popularity: {target_movie['popularity']} | Runtime: {target_movie['runtime']} mins | Revenue: ${target_movie['revenue']} | Cast: {target_movie['cast']} | Director: {target_movie['director']}"

            return render_template('index.html', movie_name=close_match, movie_details=movie_details, recommended_movies=recommended_movies, recent_searches=recent_searches[::-1], genres=genres)

    return render_template('index.html', error="No input provided.", recent_searches=recent_searches[::-1], genres=genres)

if __name__ == '__main__':
    app.run(debug=True)
