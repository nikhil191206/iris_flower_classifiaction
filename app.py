import streamlit as st
import numpy as np
import joblib

# Set the title of the Streamlit app
st.title("Iris Flower Species Prediction")

# Add a header to the sidebar for user input
st.sidebar.header("Flower Measurements (cm)")

# Create four sliders for the features
sepal_length = st.sidebar.slider(
    'Sepal Length',
    min_value=4.0,
    max_value=8.0,
    value=5.8,
    step=0.1
)

sepal_width = st.sidebar.slider(
    'Sepal Width',
    min_value=2.0,
    max_value=4.5,
    value=3.0,
    step=0.1
)

petal_length = st.sidebar.slider(
    'Petal Length',
    min_value=1.0,
    max_value=7.0,
    value=4.3,
    step=0.1
)

petal_width = st.sidebar.slider(
    'Petal Width',
    min_value=0.1,
    max_value=2.5,
    value=1.3,
    step=0.1
)

try:
    # Load the pre-trained model
    model = joblib.load('iris_dtree_model.joblib')

    # Create a NumPy array from the slider values
    # Reshape it to a 2D array with 1 sample and 4 features
    user_input = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # Make a prediction
    prediction = model.predict(user_input)

    # Map the numerical prediction to the species name
    species = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
    predicted_species = species[prediction[0]]

    # Display the result
    st.subheader("Prediction Result")
    st.success(f"Based on the measurements, the predicted species is: **{predicted_species}**")

    # Display the current slider values for reference
    st.subheader("Current Input Values")
    st.write(f"**Sepal Length:** {sepal_length} cm")
    st.write(f"**Sepal Width:** {sepal_width} cm")
    st.write(f"**Petal Length:** {petal_length} cm")
    st.write(f"**Petal Width:** {petal_width} cm")

except FileNotFoundError:
    st.error("Error: 'iris_model.joblib' not found. Please ensure the model file is in the same directory.")
except Exception as e:
    st.error(f"An error occurred: {e}")
