# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Childbirth Type Predictor",
    page_icon="👶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        background-color: #f0f2f6;
    }
    .high-accuracy {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
    }
    .medium-accuracy {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

class ChildbirthPredictor:
    def __init__(self):
        self.model = None
        self.label_encoder = None
        self.preprocessor = None
        self.feature_names = None
        
    def load_model(self):
        """Load the trained model and preprocessing objects"""
        try:
            self.model = joblib.load('best_childbirth_classifier.pkl')
            self.label_encoder = joblib.load('label_encoder.pkl')
            self.preprocessor = joblib.load('preprocessor.pkl')
            return True
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
    
    def clean_and_prepare_data(self, df):
        """Clean the data and convert all columns to proper types"""
        df_copy = df.copy()
        
        # Define expected numeric columns with their defaults
        numeric_columns_defaults = {
            'AGE': 30,
            'HEIGHT': 1.65,
            'WEIGHT': 65,
            'BMI': 23.5,
            'GESTAGIONAL AGE': 39,
            'PARITY': 1,
            'NUMBER OF PREV CESAREAN': 0,
            'PREVIOUS TERM PREGNANCIES': 1,
            'PREVIOUS PRETERM PREGNANCIES': 0,
            'MISCARRIAGES': 0,
            'ALIVE NEW BORNS': 1,
            'HOURS ROM BEFORE INDUCTION': 0,
            'HOURS OF RUPTURED MEMBRANES AT DELIVERY': 0,
            'TEAR': 0,
            'KG INCREASED PREGNANCY': 12,
            'CIGARRETTES PER DAY': 0,
            'DAILY ALCOHOL INTAKE': 0
        }
        
        # Define categorical columns with their defaults
        categorical_columns_defaults = {
            'COUPLE SITUATION': 'with couple',
            'COUNTRY OF ORIGYN': 'SPAIN',
            'MATERNAL EDUCATION': 'secondary',
            'START ANTENATAL CARRE': '1st trimester',
            'SUBSTANCE ABUSE': 'f',
            'SMOKING': 'f',
            'ALCOHOL': 'f',
            'ART': 'f',
            'ART MODE': 'none',
            'AMNIOCENTESIS': 'f',
            'PREVIOUS CESAREAN': 'f',
            'COMORBIDITY': 'f',
            'OBSTETRIC RISK': 'low',
            'PREINDUCTION': 'f',
            'INDUCTION': 'f',
            'ANESTHESIA': 'f',
            'CARDIOTOCOGRAPHY': 'continuous',
            'EPISIOTOMY': 'f',
            'MEDICAL INDICATION': 'none',
            'EMERGENCY CESAREAN SECTION': 'no',
            'PROGRAMMED CESAREAN SECTION': 'no'
        }
        
        # Add missing columns with defaults
        for col, default_val in numeric_columns_defaults.items():
            if col not in df_copy.columns:
                df_copy[col] = default_val
        
        for col, default_val in categorical_columns_defaults.items():
            if col not in df_copy.columns:
                df_copy[col] = default_val
        
        # Convert numeric columns - handle empty strings and non-numeric values
        for col in numeric_columns_defaults.keys():
            if col in df_copy.columns:
                # Replace empty strings with NaN first
                df_copy[col] = df_copy[col].replace('', np.nan)
                df_copy[col] = df_copy[col].replace(' ', np.nan)
                
                # Convert to numeric, coercing errors to NaN
                df_copy[col] = pd.to_numeric(df_copy[col], errors='coerce')
                
                # Fill remaining NaN with default value
                df_copy[col] = df_copy[col].fillna(numeric_columns_defaults[col])
        
        # Clean categorical columns - handle empty strings
        for col in categorical_columns_defaults.keys():
            if col in df_copy.columns:
                # Replace empty strings with default
                df_copy[col] = df_copy[col].replace('', categorical_columns_defaults[col])
                df_copy[col] = df_copy[col].replace(' ', categorical_columns_defaults[col])
                df_copy[col] = df_copy[col].fillna(categorical_columns_defaults[col])
                # Ensure string type
                df_copy[col] = df_copy[col].astype(str)
        
        return df_copy
    
    def create_all_engineered_features(self, df):
        """Create ALL engineered features that the model expects"""
        # First clean and prepare the base data
        df_copy = self.clean_and_prepare_data(df)
        
        # 1. BMI and physical characteristics
        df_copy['BMI_WEIGHT_RATIO'] = df_copy['BMI'] / (df_copy['WEIGHT'] + 1e-5)
        df_copy['HEIGHT_WEIGHT_INTERACTION'] = df_copy['HEIGHT'] * df_copy['WEIGHT']
        df_copy['BMI_AGE_INTERACTION'] = df_copy['BMI'] * df_copy['AGE']
        
        # 2. Pregnancy history combinations
        pregnancy_cols = ['PREVIOUS TERM PREGNANCIES', 'PREVIOUS PRETERM PREGNANCIES', 'MISCARRIAGES']
        df_copy['TOTAL_PREGNANCIES'] = df_copy[pregnancy_cols].sum(axis=1)
        df_copy['SUCCESSFUL_PREGNANCY_RATIO'] = df_copy['ALIVE NEW BORNS'] / (df_copy['TOTAL_PREGNANCIES'] + 1)
        
        # 3. RISK_SCORE calculation - comprehensive risk assessment
        df_copy['RISK_SCORE'] = 0
        
        # Age risk (0-25 points)
        age_risk = np.where(df_copy['AGE'] > 40, 25,
                           np.where(df_copy['AGE'] > 35, 20,
                                   np.where(df_copy['AGE'] < 20, 15, 5)))
        df_copy['RISK_SCORE'] += age_risk
        
        # BMI risk (0-25 points)
        bmi_risk = np.where(df_copy['BMI'] > 35, 25,
                           np.where(df_copy['BMI'] > 30, 20,
                                   np.where(df_copy['BMI'] < 18.5, 15, 5)))
        df_copy['RISK_SCORE'] += bmi_risk
        
        # Previous cesarean risk (0-45 points)
        cesarean_risk = df_copy['NUMBER OF PREV CESAREAN'] * 15
        df_copy['RISK_SCORE'] += cesarean_risk
        
        # Obstetric risk (5-30 points)
        risk_mapping = {'high': 30, 'medium': 15, 'low': 5}
        if df_copy['OBSTETRIC RISK'].dtype == 'object':
            obstetric_risk = df_copy['OBSTETRIC RISK'].map(risk_mapping).fillna(5)
        else:
            obstetric_risk = np.where(df_copy['OBSTETRIC RISK'] > 2, 30,
                                     np.where(df_copy['OBSTETRIC RISK'] > 1, 15, 5))
        df_copy['RISK_SCORE'] += obstetric_risk
        
        # Comorbidity risk (0-20 points)
        if df_copy['COMORBIDITY'].dtype == 'object':
            comorbidity_risk = df_copy['COMORBIDITY'].map({'t': 20, 'f': 0}).fillna(0)
        else:
            comorbidity_risk = df_copy['COMORBIDITY'] * 20
        df_copy['RISK_SCORE'] += comorbidity_risk
        
        # Substance abuse risks (0-30 points total)
        substance_cols = ['SUBSTANCE ABUSE', 'SMOKING', 'ALCOHOL']
        for col in substance_cols:
            if col in df_copy.columns:
                if df_copy[col].dtype == 'object':
                    substance_risk = df_copy[col].map({'t': 10, 'f': 0}).fillna(0)
                else:
                    substance_risk = df_copy[col] * 10
                df_copy['RISK_SCORE'] += substance_risk
        
        # Gestational age risk (0-15 points)
        gestational_risk = np.where(df_copy['GESTAGIONAL AGE'] < 37, 15,
                                   np.where(df_copy['GESTAGIONAL AGE'] > 41, 10, 0))
        df_copy['RISK_SCORE'] += gestational_risk
        
        # Parity risk (0-10 points)
        parity_risk = np.where(df_copy['PARITY'] == 0, 10, 0)
        df_copy['RISK_SCORE'] += parity_risk
        
        # Ensure risk score is within reasonable bounds
        df_copy['RISK_SCORE'] = np.clip(df_copy['RISK_SCORE'], 0, 150)
        
        # 4. DELIVERY_PATTERN - categorical feature based on conditions
        df_copy['DELIVERY_PATTERN'] = 'normal_vaginal'  # default
        
        # Define conditions for different delivery patterns
        conditions = [
            # Planned surgical (high risk or multiple previous cesareans)
            ((df_copy['RISK_SCORE'] > 70) | 
             (df_copy['NUMBER OF PREV CESAREAN'] >= 2) |
             ((df_copy['AGE'] > 40) & (df_copy['COMORBIDITY'].isin(['t', 'True', 'true', '1'])))),
            
            # Emergency surgical (medium-high risk)
            ((df_copy['RISK_SCORE'] > 50) & (df_copy['RISK_SCORE'] <= 70)) |
            ((df_copy['OBSTETRIC RISK'].isin(['high', 'High', 'HIGH'])) & (df_copy['GESTAGIONAL AGE'] >= 37)),
            
            # Breech complications
            ((df_copy['GESTAGIONAL AGE'] < 38) & (df_copy['PARITY'] == 0)),
            
            # Instrumental delivery
            ((df_copy['GESTAGIONAL AGE'] >= 39) & (df_copy['PARITY'] == 0)) |
            ((df_copy['OBSTETRIC RISK'].isin(['medium', 'Medium', 'MEDIUM'])) & (df_copy['RISK_SCORE'] > 30))
        ]
        
        patterns = ['planned_surgical', 'emergency_surgical', 'breech_complication', 'instrumental_delivery']
        
        # Apply patterns based on conditions (in priority order)
        for condition, pattern in zip(conditions, patterns):
            mask = condition & (df_copy['DELIVERY_PATTERN'] == 'normal_vaginal')
            df_copy.loc[mask, 'DELIVERY_PATTERN'] = pattern
        
        # 5. Additional engineered features that might be expected
        df_copy['AGE_PARITY_INTERACTION'] = df_copy['AGE'] * df_copy['PARITY']
        df_copy['GESTATIONAL_BMI_INTERACTION'] = df_copy['GESTAGIONAL AGE'] * df_copy['BMI']
        
        # Previous pregnancy success rate
        df_copy['PREVIOUS_SUCCESS_RATE'] = df_copy['ALIVE NEW BORNS'] / (df_copy['PARITY'] + 1e-5)
        
        # Risk category
        df_copy['RISK_CATEGORY'] = np.where(df_copy['RISK_SCORE'] > 70, 'very_high',
                                           np.where(df_copy['RISK_SCORE'] > 50, 'high',
                                                   np.where(df_copy['RISK_SCORE'] > 30, 'medium', 'low')))
        
        # Remove any infinite values and fill NaN
        df_copy = df_copy.replace([np.inf, -np.inf], 0)
        
        # Final cleanup - ensure no NaN values remain
        for col in df_copy.columns:
            if df_copy[col].dtype in ['float64', 'int64']:
                df_copy[col] = df_copy[col].fillna(0)
            else:
                df_copy[col] = df_copy[col].fillna('unknown')
        
        return df_copy
    
    def predict(self, X):
        """Make predictions on new data with complete feature engineering"""
        if self.model is None:
            st.error("Model not loaded. Please train or load a model first.")
            return None, None
        
        try:
            # Create all engineered features first
            X_engineered = self.create_all_engineered_features(X)
            
            # Debug information
            st.sidebar.info(f"Data shape: {X_engineered.shape}")
            
            # Check for any remaining non-numeric values in numeric columns
            numeric_cols = X_engineered.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                non_numeric = X_engineered[col].apply(lambda x: not isinstance(x, (int, float, np.number)))
                if non_numeric.any():
                    st.warning(f"Non-numeric values found in {col}: {X_engineered[col][non_numeric].unique()}")
            
            # Make predictions
            predictions = self.model.predict(X_engineered)
            probabilities = self.model.predict_proba(X_engineered)
            return predictions, probabilities
            
        except Exception as e:
            st.error(f"Prediction error: {e}")
            # More detailed error information
            if 'X_engineered' in locals():
                st.write("### Data Types in Engineered Data:")
                st.write(X_engineered.dtypes)
                
                st.write("### Sample of Problematic Data:")
                st.write(X_engineered.head(3))
                
                # Check for specific problematic columns
                for col in X_engineered.columns:
                    if X_engineered[col].dtype == 'object':
                        unique_vals = X_engineered[col].unique()
                        if any(isinstance(val, str) and val.strip() == '' for val in unique_vals):
                            st.error(f"Column '{col}' contains empty strings")
            return None, None

def main():
    # Initialize predictor
    predictor = ChildbirthPredictor()
    
    # Sidebar
    st.sidebar.title("👶 Childbirth Prediction")
    st.sidebar.markdown("---")
    
    # Navigation
    page = st.sidebar.radio(
        "Navigate to:",
        ["🏠 Home", "📊 EDA & Analysis", "🔮 Prediction", "📈 Model Performance", "ℹ️ About"]
    )
    
    # Load model
    if predictor.load_model():
        st.sidebar.success("✅ Model loaded successfully!")
    else:
        st.sidebar.error("❌ Failed to load model")
    
    # Home Page
    if page == "🏠 Home":
        show_home_page()
    
    # EDA & Analysis Page
    elif page == "📊 EDA & Analysis":
        show_eda_page(predictor)
    
    # Prediction Page
    elif page == "🔮 Prediction":
        show_prediction_page(predictor)
    
    # Model Performance Page
    elif page == "📈 Model Performance":
        show_performance_page(predictor)
    
    # About Page
    elif page == "ℹ️ About":
        show_about_page()

def show_home_page():
    st.markdown('<h1 class="main-header">👶 Childbirth Type Prediction System</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.image("https://cdn-icons-png.flaticon.com/512/3079/3079165.png", width=200)
    
    st.markdown("""
    ## Welcome to the Advanced Childbirth Prediction System
    
    This application uses machine learning to predict the type of childbirth based on maternal 
    and pregnancy characteristics. The system can analyze historical data and make predictions 
    for new cases with high accuracy.
    
    ### 🔧 Advanced Feature Engineering
    The model uses comprehensive risk assessment including:
    - **RISK_SCORE**: Multi-factor risk calculation (0-150 points)
    - **DELIVERY_PATTERN**: Predicted delivery approach
    - **BMI interactions**: Advanced physical characteristic analysis
    - **Pregnancy history**: Composite metrics and success rates
    
    ### 🏥 Supported Childbirth Types:
    - **EUT**: Normal Vaginal Delivery
    - **CES_programmed**: Programmed Cesarean Section  
    - **emergency_c-section**: Emergency Cesarean Section
    - **FORC**: Forceps Delivery
    - **vacum**: Vacuum Delivery
    - **ESP**: Breech Presentation Delivery
    """)

def show_eda_page(predictor):
    st.title("📊 Exploratory Data Analysis")
    
    uploaded_file = st.file_uploader("Upload your CSV file", type=['csv'], key="eda_upload")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            # Create all engineered features for EDA
            df_engineered = predictor.create_all_engineered_features(df)
            
            st.success(f"✅ Dataset loaded successfully! Shape: {df_engineered.shape}")
            
            # Show data types info
            st.subheader("📋 Data Types Overview")
            st.write(df_engineered.dtypes)
            
            # Basic Information
            st.subheader("📊 Dataset Overview")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Records", df_engineered.shape[0])
            with col2:
                st.metric("Total Features", df_engineered.shape[1])
            with col3:
                st.metric("Missing Values", df_engineered.isnull().sum().sum())
            with col4:
                if 'TYPE OF BIRTH' in df_engineered.columns:
                    st.metric("Birth Types", df_engineered['TYPE OF BIRTH'].nunique())
            
            # Data Preview
            st.subheader("👀 Data Preview")
            st.dataframe(df_engineered.head(10))
            
        except Exception as e:
            st.error(f"Error loading file: {e}")

def show_prediction_page(predictor):
    st.title("🔮 Childbirth Type Prediction")
    
    if predictor.model is None:
        st.error("❌ Model not loaded. Please ensure model files are available.")
        return
    
    # Two prediction modes
    prediction_mode = st.radio("Prediction Mode:", 
                              ["Single Prediction", "Batch Prediction (Upload CSV)"])
    
    if prediction_mode == "Single Prediction":
        show_single_prediction(predictor)
    else:
        show_batch_prediction(predictor)

def show_single_prediction(predictor):
    st.subheader("👤 Single Case Prediction")
    
    # Create input form with tabs
    tab1, tab2, tab3 = st.tabs(["👤 Demographics", "🏥 Medical History", "🤰 Pregnancy Details"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.slider("Age", min_value=15, max_value=50, value=30)
            height = st.number_input("Height (m)", min_value=1.4, max_value=2.0, value=1.65, step=0.01)
            weight = st.number_input("Weight (kg)", min_value=40, max_value=120, value=65)
            # Calculate BMI automatically
            if height > 0:
                bmi = weight / (height ** 2)
                st.metric("BMI", f"{bmi:.2f}")
            else:
                bmi = 23.5
        
        with col2:
            couple_situation = st.selectbox("Couple Situation", ["with couple", "single"])
            country = st.selectbox("Country of Origin", ["CHILE", "SPAIN", "COLOMBIA", "BOLIVIA", "OTHER"])
            education = st.selectbox("Maternal Education", ["secondary", "university", "primary", "none"])
            antenatal_care = st.selectbox("Start Antenatal Care", ["1st trimester", "2nd trimester", "3rd trimester"])
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            prev_cesarean = st.selectbox("Previous Cesarean", ["f", "t"])
            num_prev_cesarean = st.slider("Number of Previous Cesareans", min_value=0, max_value=5, value=0)
            comorbidities = st.selectbox("Comorbidities", ["f", "t"])
            obstetric_risk = st.selectbox("Obstetric Risk", ["low", "medium", "high"])
        
        with col2:
            substance_abuse = st.selectbox("Substance Abuse", ["f", "t"])
            smoking = st.selectbox("Smoking", ["f", "t"])
            alcohol = st.selectbox("Alcohol", ["f", "t"])
            art = st.selectbox("ART (Assisted Reproduction)", ["f", "t"])
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            gestational_age = st.slider("Gestational Age (weeks)", min_value=20, max_value=44, value=39)
            parity = st.slider("Parity", min_value=0, max_value=10, value=1)
            prev_term_pregnancies = st.slider("Previous Term Pregnancies", min_value=0, max_value=10, value=1)
            miscarriages = st.slider("Miscarriages", min_value=0, max_value=10, value=0)
        
        with col2:
            alive_newborns = st.slider("Alive Newborns", min_value=0, max_value=10, value=1)
            induction = st.selectbox("Induction", ["f", "t"])
            anesthesia = st.selectbox("Anesthesia", ["f", "t"])
            cardiotocography = st.selectbox("Cardiotocography", ["continuous", "discontinuous"])
    
    # Create input dataframe with proper values (no empty strings)
    input_data = {
        'AGE': age,
        'COUPLE SITUATION': couple_situation,
        'HEIGHT': height,
        'WEIGHT': weight,
        'BMI': bmi,
        'COUNTRY OF ORIGYN': country,
        'MATERNAL EDUCATION': education,
        'START ANTENATAL CARRE': antenatal_care,
        'SUBSTANCE ABUSE': substance_abuse,
        'SMOKING': smoking,
        'CIGARRETTES PER DAY': 0,  # Use 0 instead of empty string
        'ALCOHOL': alcohol,
        'DAILY ALCOHOL INTAKE': 0,  # Use 0 instead of empty string
        'KG INCREASED PREGNANCY': 12,
        'ART': art,
        'ART MODE': 'none',  # Use 'none' instead of empty string
        'AMNIOCENTESIS': 'f',
        'PREVIOUS CESAREAN': prev_cesarean,
        'NUMBER OF PREV CESAREAN': num_prev_cesarean,
        'COMORBIDITY': comorbidities,
        'OBSTETRIC RISK': obstetric_risk,
        'PREVIOUS TERM PREGNANCIES': prev_term_pregnancies,
        'PREVIOUS PRETERM PREGNANCIES': 0,
        'MISCARRIAGES': miscarriages,
        'ALIVE NEW BORNS': alive_newborns,
        'PARITY': parity,
        'PREINDUCTION': 'f',
        'INDUCTION': induction,
        'HOURS ROM BEFORE INDUCTION': 0,
        'ANESTHESIA': anesthesia,
        'HOURS OF RUPTURED MEMBRANES AT DELIVERY': 0,
        'GESTAGIONAL AGE': gestational_age,
        'CARDIOTOCOGRAPHY': cardiotocography,
        'EPISIOTOMY': 'f',
        'TEAR': 0,
        'MEDICAL INDICATION': 'none',  # Use 'none' instead of empty string
        'EMERGENCY CESAREAN SECTION': 'no',  # Use 'no' instead of empty string
        'PROGRAMMED CESAREAN SECTION': 'no'  # Use 'no' instead of empty string
    }
    
    if st.button("🔮 Predict Childbirth Type", type="primary", use_container_width=True):
        input_df = pd.DataFrame([input_data])
        
        # Make prediction
        with st.spinner("Calculating prediction..."):
            predictions, probabilities = predictor.predict(input_df)
        
        if predictions is not None:
            prediction_label = predictor.label_encoder.inverse_transform(predictions)[0]
            probability = probabilities[0][predictions[0]]
            
            # Display results
            st.subheader("🎯 Prediction Results")
            
            # Prediction box with color coding
            accuracy_class = "high-accuracy" if probability > 0.8 else "medium-accuracy"
            st.markdown(f"""
            <div class="prediction-box {accuracy_class}">
                <h3>Predicted Childbirth Type: <strong>{prediction_label}</strong></h3>
                <p>Confidence: <strong>{probability:.2%}</strong></p>
                <p>Model Certainty: {'High' if probability > 0.8 else 'Medium'}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Probability distribution
            st.subheader("📊 Prediction Probabilities")
            
            prob_df = pd.DataFrame({
                'Childbirth Type': predictor.label_encoder.classes_,
                'Probability': probabilities[0]
            }).sort_values('Probability', ascending=False)
            
            fig = px.bar(prob_df, x='Childbirth Type', y='Probability',
                        title='Prediction Probabilities for Each Childbirth Type',
                        color='Probability', color_continuous_scale='Blues')
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

def show_batch_prediction(predictor):
    st.subheader("📁 Batch Prediction")
    
    uploaded_file = st.file_uploader("Upload CSV file for prediction", type=['csv'], key="batch_pred")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File loaded! {df.shape[0]} records found.")
            
            # Show preview
            st.write("**Data Preview:**")
            st.dataframe(df.head(5))
            
            if st.button("🔮 Predict All Cases", type="primary", use_container_width=True):
                with st.spinner("Making predictions..."):
                    predictions, probabilities = predictor.predict(df)
                    
                    if predictions is not None:
                        # Add predictions to dataframe
                        result_df = df.copy()
                        result_df['PREDICTED_TYPE'] = predictor.label_encoder.inverse_transform(predictions)
                        result_df['PREDICTION_CONFIDENCE'] = np.max(probabilities, axis=1)
                        
                        # Display results
                        st.subheader("📋 Prediction Results")
                        st.dataframe(result_df[['PREDICTED_TYPE', 'PREDICTION_CONFIDENCE']].head(20))
                        
                        # Download results
                        csv = result_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Predictions (CSV)",
                            data=csv,
                            file_name="childbirth_predictions.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
        
        except Exception as e:
            st.error(f"Error processing file: {e}")

def show_performance_page(predictor):
    st.title("📈 Model Performance Analysis")
    
    if predictor.model is None:
        st.error("❌ Model not loaded. Please ensure model files are available.")
        return
    
    st.info("Upload a test dataset with actual labels to evaluate model performance")
    
    uploaded_file = st.file_uploader("Upload test CSV file", type=['csv'], key="performance")
    
    if uploaded_file is not None:
        try:
            test_df = pd.read_csv(uploaded_file)
            
            if 'TYPE OF BIRTH' not in test_df.columns:
                st.error("❌ Test dataset must contain 'TYPE OF BIRTH' column")
                return
            
            # Create engineered features for test data
            test_df_engineered = predictor.create_all_engineered_features(test_df)
            
            # Prepare data
            X_test = test_df_engineered.drop('TYPE OF BIRTH', axis=1)
            y_test_true = test_df_engineered['TYPE OF BIRTH']
            
            # Check if all labels are in the encoder
            unknown_labels = set(y_test_true) - set(predictor.label_encoder.classes_)
            if unknown_labels:
                st.error(f"❌ Unknown labels in test data: {unknown_labels}")
                return
            
            y_test_encoded = predictor.label_encoder.transform(y_test_true)
            
            # Make predictions
            with st.spinner("Evaluating model performance..."):
                y_pred, probabilities = predictor.predict(X_test)
                
                if y_pred is not None:
                    accuracy = accuracy_score(y_test_encoded, y_pred)
                    
                    # Performance metrics
                    st.subheader("🎯 Overall Performance")
                    st.metric("Accuracy", f"{accuracy:.2%}")
        
        except Exception as e:
            st.error(f"Error evaluating model: {e}")

def show_about_page():
    st.title("ℹ️ About This Application")
    
    st.markdown("""
    ## Childbirth Type Prediction System
    
    ### 🎯 Purpose
    Advanced machine learning system for predicting childbirth types based on comprehensive risk assessment.
    
    ### 🔧 Data Cleaning & Preparation
    - **Automatic type conversion**: Handles empty strings and missing values
    - **Comprehensive defaults**: Ensures all required features are present
    - **Robust error handling**: Manages various data quality issues
    
    **Disclaimer**: For educational and decision support purposes only. Consult healthcare professionals for medical decisions.
    """)

if __name__ == "__main__":
    main()