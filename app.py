import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

# LOAD DATA & MODELS
@st.cache_data
def load_data():
    return pd.read_csv("vocal_gender_features_new.csv")

df = load_data()

# Load saved classifier & scaler for prediction page
try:
    classifier = joblib.load('models/classifier.pkl')
    scaler = joblib.load('models/scaler.pkl')
except:
    classifier = None
    scaler = None

# SIDEBAR NAVIGATION
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Project Introduction", "Exploratory Data Analysis", "Clustering", "Classification", "Prediction"]
)

# PAGE 1: INTRODUCTION
if page == "Project Introduction":
    st.title("Human Voice Classification & Clustering")
    st.markdown("""
    This project analyzes human voice features for:
    - **Clustering** voices using K-Means & DBSCAN
    - **Classifying** gender using ML models
    - **Predicting** gender from new voice feature inputs
    """)

    st.subheader("Technologies Used")
    st.write("- Python, Pandas, NumPy, Matplotlib, Seaborn")
    st.write("- Machine Learning (Scikit-learn)")
    st.write("- Streamlit for Web App Deployment")

# PAGE 2: EDA
elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")
    st.write("### Dataset Preview")
    st.dataframe(df.head())

    # Summary
    st.write("### Dataset Summary")
    st.write(df.describe())

    # Histogram
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    feature_hist = st.selectbox("Select Feature for Histogram", numeric_cols)
    fig, ax = plt.subplots()
    ax.hist(df[feature_hist], bins=20, color='skyblue', edgecolor='black')
    ax.set_title(f"Histogram of {feature_hist}")
    st.pyplot(fig)

    # Correlation Heatmap
    st.write("### Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(15, 10))
    sns.heatmap(df.corr(), cmap='coolwarm', ax=ax)
    st.pyplot(fig)

     # Gender-wise Feature Distribution
    st.write("### Gender-wise Feature Distribution")
    feature_gender = st.selectbox("Select Feature for Gender-wise Distribution", numeric_cols)
    fig, ax = plt.subplots()
    sns.kdeplot(data=df, x=feature_gender, hue="label", fill=True, common_norm=False, palette="Set2", ax=ax)
    ax.set_title(f"Distribution of {feature_gender} by Gender")
    st.pyplot(fig)

# PAGE 3: CLUSTERING
elif page == "Clustering":
    st.title("Clustering Analysis")
    features = df.drop(columns=["label"])
    scaler_cluster = StandardScaler()
    X_scaled = scaler_cluster.fit_transform(features)

    algo = st.selectbox("Select Clustering Algorithm", ["K-Means", "DBSCAN"])

    if algo == "K-Means":
        k = st.slider("Number of Clusters (K)", 2, 10, 2)
        kmeans = KMeans(n_clusters=k, random_state=42)
        clusters = kmeans.fit_predict(X_scaled)
        df["Cluster"] = clusters
        st.write(df["Cluster"].value_counts())

        fig, ax = plt.subplots()
        sns.scatterplot(x=df.iloc[:, 0], y=df.iloc[:, 1], hue=clusters, palette="viridis", ax=ax)
        st.pyplot(fig)

    elif algo == "DBSCAN":
        eps = st.slider("Epsilon", 0.1, 5.0, 0.5)
        min_samples = st.slider("Min Samples", 2, 10, 5)
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        clusters = dbscan.fit_predict(X_scaled)
        df["Cluster"] = clusters
        st.write(df["Cluster"].value_counts())

        fig, ax = plt.subplots()
        sns.scatterplot(x=df.iloc[:, 0], y=df.iloc[:, 1], hue=clusters, palette="viridis", ax=ax)
        st.pyplot(fig)

# PAGE 4: CLASSIFICATION
elif page == "Classification":
    st.title("Voice Gender Classification (Evaluation)")

    if classifier is None or scaler is None:
        st.error("⚠ Model or scaler not found. Please train and save them in 'models/' folder.")
    else:
        # Prepare train-test split
        X = df.drop(columns=["label"])
        y = df["label"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale test data
        X_test_scaled = scaler.transform(X_test)

        # Predict
        y_pred = classifier.predict(X_test_scaled)

        # Accuracy
        acc = accuracy_score(y_test, y_pred)
        st.subheader("Model Accuracy")
        st.write(f"**Accuracy:** {acc:.2%}")

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        st.subheader("Confusion Matrix")
        st.write(pd.DataFrame(
            cm,
            index=["Actual Female", "Actual Male"],
            columns=["Pred Female", "Pred Male"]
        ))

elif page == "Prediction":
    st.title("Predict Gender from Voice Features")

    if classifier is None or scaler is None:
        st.error("⚠ Model or scaler not found. Please train and save them in 'models/' folder.")
    else:
        st.write("Enter voice features to classify the gender of the speaker:")

        # Ensure same order as training data
        features = list(df.drop(columns=["label"]).columns)

        user_input = []
        for feature in features:
            default_val = float(df[feature].mean())  # Suggest realistic default
            val = st.number_input(f"{feature}", value=default_val, format="%.4f")
            user_input.append(val)

        if st.button("Predict Gender"):
            user_scaled = scaler.transform([user_input])
            prediction = classifier.predict(user_scaled)[0]

            # Safer mapping
            gender = classifier.classes_[prediction]
            st.success(f"Predicted Gender: {gender}")