import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn import datasets

# Page Configuration
st.set_page_config(
    page_title="Iris SVM Classifier",
    page_icon="🌸",
    layout="wide"
)

# Custom CSS for better design
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
    """, unsafe_allow_html=True)

# --- DATA LOADING & MODEL TRAINING ---
@st.cache_resource
def train_model():
    # Loading dataset (using sklearn's built-in iris for reliability)
    iris = datasets.load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    
    # Using only first two features as per your notebook (Sepal Length/Width)
    X = df.iloc[:, 0:2]
    y = df['species']
    
    # Train SVC
    model = SVC(kernel='linear', C=1.0, probability=True)
    model.fit(X.values, y)
    
    return model, X, y, iris.target_names

model, X, y, target_names = train_model()

# --- SIDEBAR DESIGN ---
st.sidebar.header("🔧 Input Features")
st.sidebar.write("Adjust the sliders to predict the Iris species.")

def user_input_features():
    sepal_length = st.sidebar.slider('Sepal Length', 
                                    float(X.iloc[:, 0].min()), 
                                    float(X.iloc[:, 0].max()), 
                                    float(X.iloc[:, 0].mean()))
    sepal_width = st.sidebar.slider('Sepal Width', 
                                   float(X.iloc[:, 1].min()), 
                                   float(X.iloc[:, 1].max()), 
                                   float(X.iloc[:, 1].mean()))
    return np.array([[sepal_length, sepal_width]])

input_data = user_input_features()

# --- MAIN PAGE DESIGN ---
st.title("🌸 Iris Species Predictor")
st.markdown("This app uses a **Support Vector Machine (SVM)** to classify Iris flowers based on Sepal dimensions.")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("🔮 Prediction Results")
    
    # Prediction
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)
    
    predicted_species = target_names[prediction[0]]
    
    st.metric(label="Predicted Species", value=predicted_species)
    
    # Confidence breakdown
    st.write("**Confidence Level:**")
    conf_df = pd.DataFrame(prediction_proba, columns=target_names)
    st.dataframe(conf_df.T.style.highlight_max(axis=0, color='#d4edda'), use_container_width=True)

with col2:
    st.subheader("🗺️ Decision Boundary")
    
    # Visualization Logic
    h = 0.02
    x_min, x_max = X.iloc[:, 0].min() - 1, X.iloc[:, 0].max() + 1
    y_min, y_max = X.iloc[:, 1].min() - 1, X.iloc[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Plot boundaries
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    
    # Plot dataset points
    scatter = ax.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y, edgecolors='k', cmap='viridis', alpha=0.6)
    
    # Plot the USER'S INPUT point
    ax.scatter(input_data[0,0], input_data[0,1], c='red', marker='X', s=200, label="Your Input", edgecolors='white')
    
    ax.set_xlabel('Sepal Length')
    ax.set_ylabel('Sepal Width')
    ax.set_title('SVM Decision Boundary (Sepal Features)')
    ax.legend()
    
    st.pyplot(fig)

# --- RAW DATA SECTION ---
with st.expander("📊 View Dataset Details"):
    st.write("First 5 rows of the Iris dataset:")
    st.write(X.join(pd.Series(y, name='target')).head())
