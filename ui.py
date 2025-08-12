import streamlit as st
import pandas as pd
from ml.regression import RegressionModel
from ml.classification import ClassificationModel
import os
import json
import joblib

# Set page config
st.set_page_config(
    page_title="ML Model Trainer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        max-width: 1000px;
    }
    .stButton>button {
        width: 100%;
    }
    .stDownloadButton>button {
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'target' not in st.session_state:
    st.session_state.target = None
if 'model_type' not in st.session_state:
    st.session_state.model_type = None
if 'task_type' not in st.session_state:
    st.session_state.task_type = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None

def load_data(file):
    """Load data from uploaded file with automatic type conversion"""
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.name.endswith('.xlsx'):
            df = pd.read_excel(file)
        else:
            st.error("Unsupported file format")
            return None
        
        # Convert object columns to categorical
        for col in df.select_dtypes(['object']).columns:
            df[col] = df[col].astype('category')
            
        return df
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None

def train_model():
    """Train the selected model with proper data handling"""
    if st.session_state.data is None:
        st.error("Please upload data first")
        return
    
    if st.session_state.target is None:
        st.error("Please select a target variable")
        return
    
    try:
        X = st.session_state.data.drop(columns=[st.session_state.target])
        y = st.session_state.data[st.session_state.target]
        
        test_size = st.session_state.test_size
        random_state = st.session_state.random_state if st.session_state.random_state != "" else None
        scaler_type = st.session_state.scaler if st.session_state.scaler != "None" else None
        
        if st.session_state.task_type == "Regression":
            # Additional check for regression target
            if not pd.api.types.is_numeric_dtype(y):
                st.error("Regression requires numeric target variable")
                return
                
            model = RegressionModel()
            st.session_state.metrics = model.train(
                X, y, 
                model_type=st.session_state.model_type,
                test_size=test_size,
                random_state=random_state,
                scaler_type=scaler_type
            )
        else:
            model = ClassificationModel()
            st.session_state.metrics = model.train(
                X, y, 
                model_type=st.session_state.model_type,
                test_size=test_size,
                random_state=random_state,
                scaler_type=scaler_type
            )
        
        st.success("Model trained successfully!")
        
    except Exception as e:
        st.error(f"Model training failed: {str(e)}")

def display_metrics():
    """Display the evaluation metrics"""
    if st.session_state.metrics is None:
        return
    
    st.subheader("Model Evaluation Metrics")
    
    if st.session_state.task_type == "Regression":
        cols = st.columns(4)
        with cols[0]:
            st.metric("R² Score", f"{st.session_state.metrics['r2']:.4f}")
        with cols[1]:
            st.metric("Mean Squared Error", f"{st.session_state.metrics['mse']:.4f}")
        with cols[2]:
            st.metric("Mean Absolute Error", f"{st.session_state.metrics['mae']:.4f}")
        with cols[3]:
            st.metric("Explained Variance", f"{st.session_state.metrics['explained_variance']:.4f}")
    else:
        cols = st.columns(4)
        with cols[0]:
            st.metric("Accuracy", f"{st.session_state.metrics['accuracy']:.4f}")
        with cols[1]:
            st.metric("Precision", f"{st.session_state.metrics['precision']:.4f}")
        with cols[2]:
            st.metric("Recall", f"{st.session_state.metrics['recall']:.4f}")
        with cols[3]:
            st.metric("F1 Score", f"{st.session_state.metrics['f1']:.4f}")
    
    # Show download buttons for artifacts
    st.subheader("Model Artifacts")
    
    col1, col2, col3, col4 = st.columns(4)
    
    model_file = f"artifacts/{st.session_state.model_type}_model.pkl"
    config_file = f"artifacts/{st.session_state.model_type}_config.json"
    scaler_file = f"artifacts/{st.session_state.model_type}_scaler.pkl"
    encoder_file = f"artifacts/{st.session_state.model_type}_encoder.pkl"
    
    if os.path.exists(model_file):
        with open(model_file, "rb") as f:
            col1.download_button(
                label="Download Model",
                data=f,
                file_name=f"{st.session_state.model_type}_model.pkl",
                mime="application/octet-stream"
            )
    
    if os.path.exists(config_file):
        with open(config_file, "r") as f:
            col2.download_button(
                label="Download Config",
                data=json.dumps(json.load(f), indent=4),
                file_name=f"{st.session_state.model_type}_config.json",
                mime="application/json"
            )
    
    if st.session_state.scaler != "None" and os.path.exists(scaler_file):
        with open(scaler_file, "rb") as f:
            col3.download_button(
                label="Download Scaler",
                data=f,
                file_name=f"{st.session_state.model_type}_scaler.pkl",
                mime="application/octet-stream"
            )
    
    if os.path.exists(encoder_file):
        with open(encoder_file, "rb") as f:
            col4.download_button(
                label="Download Encoder",
                data=f,
                file_name=f"{st.session_state.model_type}_encoder.pkl",
                mime="application/octet-stream"
            )

# Main App
st.title("Machine Learning Model Trainer")

# Sidebar for data upload and settings
with st.sidebar:
    st.header("Data Configuration")
    
    uploaded_file = st.file_uploader(
        "Upload your dataset (CSV or Excel)",
        type=["csv", "xlsx"]
    )
    
    if uploaded_file is not None:
        st.session_state.data = load_data(uploaded_file)
        
        if st.session_state.data is not None:
            st.success("Data loaded successfully!")
            st.write(f"Shape: {st.session_state.data.shape}")
            
            # Target selection with type info
            st.session_state.target = st.selectbox(
                "Select target variable",
                st.session_state.data.columns,
                help="For regression, select a numeric column. For classification, can be categorical."
            )
            
            # Show target variable type
            target_dtype = st.session_state.data[st.session_state.target].dtype
            st.caption(f"Target type: {target_dtype}")
            
            # Task type selection
            st.session_state.task_type = st.selectbox(
                "Select task type",
                ["Regression", "Classification"],
                help="Regression for continuous targets, Classification for categorical targets"
            )
            
            # Model type selection
            if st.session_state.task_type == "Regression":
                models = ["linear", "lasso", "ridge", "random_forest", 
                         "gradient_boosting", "svr", "decision_tree"]
            else:
                models = ["logistic", "random_forest", "gradient_boosting", 
                         "svm", "decision_tree"]
            
            st.session_state.model_type = st.selectbox(
                "Select model type",
                models
            )
            
            # Training parameters
            st.header("Training Parameters")
            st.session_state.test_size = st.slider(
                "Test size ratio",
                min_value=0.1,
                max_value=0.5,
                value=0.2,
                step=0.05
            )
            
            st.session_state.random_state = st.text_input(
                "Random state (optional)",
                value="",
                help="Leave empty for random behavior"
            )
            
            st.session_state.scaler = st.selectbox(
                "Feature scaler",
                ["None", "standard", "minmax"],
                help="Standard: mean=0, variance=1. MinMax: scales to [0,1] range"
            )
            
            # Train button
            st.button("Train Model", on_click=train_model)

# Main content area
if st.session_state.data is not None:
    st.subheader("Data Preview")
    st.dataframe(st.session_state.data.head())

    st.subheader("Data Summary")
    st.write(f"Number of rows: {len(st.session_state.data)}")
    st.write(f"Number of columns: {len(st.session_state.data.columns)}")
    st.write("Column types:")
    st.write(st.session_state.data.dtypes)
    
    if st.session_state.metrics is not None:
        display_metrics()
else:
    st.info("Please upload a dataset to get started")


# Add some space at the bottom
for _ in range(5):
    st.write("")