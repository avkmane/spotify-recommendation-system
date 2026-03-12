# Spotify Song Preference Prediction Using Machine Learning

This portfolio project uses Spotify audio features to predict whether a user will like a song. The project explores a Spotify Kaggle dataset, performs data analysis, builds multiple machine learning classification models, and selects the best-performing model for song preference prediction.

## Project Objective

The goal of this project is to predict whether a song will be liked or disliked based on its audio characteristics, such as danceability, energy, loudness, tempo, valence, and acousticness.

## Dataset Overview

The dataset contains Spotify audio features for songs along with a binary target variable:

- `1` = liked
- `0` = disliked

### Features used
- danceability
- energy
- key
- loudness
- mode
- speechiness
- acousticness
- instrumentalness
- liveness
- valence
- tempo
- duration_ms
- time_signature

## Project Workflow

- Set up the project environment using Python and VS Code
- Download the dataset using `kagglehub`
- Store the raw dataset inside `data/raw`
- Perform data understanding and exploratory data analysis
- Identify important audio features affecting song preference
- Train and evaluate multiple machine learning models
- Compare model performance using classification metrics
- Select the best-performing model for prediction

## Models Trained

The following classification models were trained and evaluated:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest

## Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|------|----------|-----------|--------|----------|
| Random Forest | 0.9487 | 0.9500 | 0.9500 | 0.9500 |
| Logistic Regression | 0.8974 | 0.9000 | 0.9000 | 0.9000 |
| KNN | 0.8462 | 0.8500 | 0.8500 | 0.8500 |
| Decision Tree | 0.8462 | 0.8889 | 0.8000 | 0.8421 |

## Best Model

The **Random Forest** model achieved the best performance with:

- **Accuracy:** 94.87%
- **F1 Score:** 0.95

This model was selected as the final model for song preference prediction.

## Key Insights

Correlation analysis showed that liked songs were more strongly associated with:

- higher speechiness
- higher danceability
- higher loudness
- higher tempo
- higher valence

Liked songs were negatively associated with:

- instrumentalness
- longer duration
- acousticness

## Project Structure

```text
spotify-recommendation-system/
│
├── app/
├── data/
│   ├── raw/
│   │   └── spotify.csv
│   └── processed/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_model_building.ipynb
│   └── download_dataset.py
├── outputs/
│   ├── figures/
│   └── models/
├── src/
│   └── predict.py
├── .gitignore
├── main.py
├── README.md
└── requirements.txt