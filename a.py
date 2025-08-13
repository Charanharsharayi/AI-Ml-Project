import os
from sklearn.metrics import mean_squared_error
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.decomposition import NMF

import numpy as np
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler(feature_range=(1, 5))

ratings = pd.read_csv(r'C:\Users\T460\Desktop\ai ml\ml-100k\ml-100k\u.data', sep='\t', names=['userid','movieid','rating', 'timestamp'])

num_users = ratings['userid'].nunique()

num_movies = ratings['movieid'].nunique()

num_ratings = len(ratings)

print(f"Number of users: {num_users}")

print(f"Number of movies: {num_movies}")

print(f"Number of ratings: {num_ratings}")

print(f"Sparsity: {1 - (num_ratings / (num_users * num_movies))}")

movies = pd.read_csv(r'C:\Users\T460\Desktop\ai ml\ml-100k\ml-100k\u.item', sep='|', encoding='latin-1', usecols=[0, 1], names=['movieid', 'title'])
movie_titles = dict(zip(movies['movieid'], movies['title']))
min_ratings = 5  
valid_users = ratings.groupby('userid').filter(lambda x: len(x) >= min_ratings)
user_item_matrix = valid_users.pivot(index='userid', columns='movieid', values='rating').fillna(0)
user_item_matrix_scaled = scaler.fit_transform(user_item_matrix)
user_means = user_item_matrix_scaled.mean(axis=1)


nmf = NMF(n_components=30, l1_ratio=0.5, init='nndsvd', random_state=42, max_iter=100000)

user_features = nmf.fit_transform(user_item_matrix_scaled)

item_features = nmf.components_

predicted_ratings = np.dot(user_features, item_features)

print(predicted_ratings)

def recommend_movies(user_id, user_features, item_features, movie_titles, top_n=15):

    user_ratings = np.clip(np.dot(user_features[user_id], item_features),1,5)

    top_movie_indices = np.argsort(user_ratings)[::-1][:top_n]

    print(f"Top {top_n} recommended movies for User {user_id}:")

    for i, idx in enumerate(top_movie_indices):

        print(f"{i+1}. {movie_titles[idx+1]} - Predicted Rating: {user_ratings[idx]:.2f}")



recommend_movies(user_id=10, user_features=user_features, item_features=item_features, movie_titles=movie_titles)

actual_ratings = ratings[['userid', 'movieid', 'rating']].copy() 


predicted_ratings_filtered = []
for _, row in actual_ratings.iterrows():
    user_id, movie_id = int(row['userid']) - 1, int(row['movieid']) - 1 
    predicted_ratings_filtered.append(predicted_ratings[user_id, movie_id])

actual_ratings_values = actual_ratings['rating'].values
predicted_ratings_filtered = np.array(predicted_ratings_filtered)

rmse = np.sqrt(mean_squared_error(actual_ratings_values, predicted_ratings_filtered))
print(f"RMSE: {rmse:.4f}")
np.save('user_features.npy', user_features)
np.save('item_features.npy', item_features)








