from sklearn.metrics import classification_report, confusion_matrix
import cv2
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.title("Social Media Usage")

file = st.file_uploader("Upload CSV File", type=["csv"])

if file:
    st.subheader("Computer Vision - Image Processing")

    image_file = st.file_uploader(
        "Upload an Image", type=["jpg", "png", "jpeg"]
    )

    if image_file:
        import numpy as np

        image = np.array(
            bytearray(image_file.read()), dtype=np.uint8
        )
        img = cv2.imdecode(image, cv2.IMREAD_COLOR)

        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            col1, col2 = st.columns(2)

            with col1:
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                         caption="Original Image")

            with col2:
                st.image(gray, caption="Grayscale Image")
    df = pd.read_csv(file)

    st.subheader("Dataset")
    st.dataframe(df)
    st.subheader("Platform Usage Analysis")
    chart = df.groupby("Platform")["Daily_Usage"].mean()
    st.bar_chart(chart)

    st.subheader("Usage Category Analysis")
    st.bar_chart(df["Usage_Category"].value_counts())

    if st.button("Check Model Accuracy"):

        X = df[["Age", "Study_Hours", "Sleep_Hours",
                "Platform", "Daily_Usage"]]

        y = df["Usage_Category"]

        X = pd.get_dummies(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        st.subheader("Machine Learning Result")
        st.write("Model Accuracy:", round(accuracy * 100, 2), "%")
        st.success("Model Training Completed!")


        st.subheader("Model Performance Report")

        st.text(classification_report(y_test, predictions))

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, predictions)

        st.dataframe(pd.DataFrame(cm))

