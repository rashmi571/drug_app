from flask import Flask, render_template, request
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

app = Flask(__name__)

# Load dataset
df = pd.read_csv("obat.csv")

# Drop unwanted columns
df = df.drop(['uniqueID','date'], axis=1)

# Columns
categorical_col = ['drugName','condition']
text_col = 'review'
numerical_col = ['usefulCount']

# Pipelines
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean'))
])

text_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000))
])

# Preprocessor
preprocessor = ColumnTransformer([
    ('cat', cat_pipeline, categorical_col),
    ('num', num_pipeline, numerical_col),
    ('text', text_pipeline, text_col)
])

# Model
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=50, random_state=42))
])

# Train model
X = df.drop('rating', axis=1)
y = df['rating']
model.fit(X, y)

# Home route
@app.route("/", methods=["GET","POST"])
def home():
    prediction = ""

    if request.method == "POST":
        drug = request.form["drug"]
        condition = request.form["condition"]
        review = request.form["review"]
        useful = int(request.form["useful"])

        user_data = pd.DataFrame({
            'drugName':[drug],
            'condition':[condition],
            'review':[review],
            'usefulCount':[useful]
        })

        pred = model.predict(user_data)
        prediction = f"Predicted Rating: {round(pred[0],2)}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)