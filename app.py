import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# Set page configuration
st.set_page_config(
    page_title="Solar Energy Predictor",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Minimal CSS for clean, sophisticated design
st.markdown("""
<style>
    /* Clean typography and spacing */
    .main-header {
        font-size: 2rem;
        text-align: center;
        margin: 2rem 0 1rem 0;
        font-weight: 600;
        color: #1a1a1a;
    }

    .section-header {
        font-size: 1.5rem;
        margin: 2rem 0 1rem 0;
        font-weight: 600;
        color: #2c3e50;
        border-bottom: 2px solid #3498db;
        padding-bottom: 0.5rem;
    }

    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #3498db;
        margin: 0.5rem 0;
        text-align: center;
    }

    .prediction-result {
        background: #e8f4fd;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #3498db;
        margin: 1rem 0;
        text-align: center;
    }

    .footer {
        text-align: center;
        margin-top: 3rem;
        padding: 1rem;
        border-top: 1px solid #dee2e6;
        color: #6c757d;
    }

    /* Button styling */
    .stButton>button {
        background: #3498db;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }

    .stButton>button:hover {
        background: #2980b9;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and preprocess the data"""
    try:
        generation_data = pd.read_csv('Plant_1_Generation_Data.csv')
        weather_data = pd.read_csv('Plant_1_Weather_Sensor_Data.csv')

        # Process datetime - convert to string first to avoid PyArrow issues
        generation_data['DATE_TIME'] = pd.to_datetime(generation_data['DATE_TIME'])
        weather_data['DATE_TIME'] = pd.to_datetime(weather_data['DATE_TIME'])

        # Merge data
        df_solar = pd.merge(
            generation_data.drop(columns=['PLANT_ID']),
            weather_data.drop(columns=['PLANT_ID', 'SOURCE_KEY']),
            on='DATE_TIME'
        )

        # Add time features
        df_solar["DATE"] = pd.to_datetime(df_solar["DATE_TIME"]).dt.date
        df_solar["TIME"] = pd.to_datetime(df_solar["DATE_TIME"]).dt.time
        df_solar['DAY'] = pd.to_datetime(df_solar['DATE_TIME']).dt.day
        df_solar['MONTH'] = pd.to_datetime(df_solar['DATE_TIME']).dt.month
        df_solar['WEEK'] = pd.to_datetime(df_solar['DATE_TIME']).dt.isocalendar().week
        df_solar['HOURS'] = pd.to_datetime(df_solar['TIME'], format='%H:%M:%S').dt.hour
        df_solar['MINUTES'] = pd.to_datetime(df_solar['TIME'], format='%H:%M:%S').dt.minute
        df_solar['TOTAL MINUTES PASS'] = df_solar['MINUTES'] + df_solar['HOURS'] * 60
        df_solar["DATE_STRING"] = df_solar["DATE"].astype(str)
        df_solar["HOURS"] = df_solar["HOURS"].astype(str)
        df_solar["TIME"] = df_solar["TIME"].astype(str)

        # Convert datetime columns to string for Streamlit compatibility
        df_solar['DATE_TIME'] = df_solar['DATE_TIME'].astype(str)
        generation_data['DATE_TIME'] = generation_data['DATE_TIME'].astype(str)
        weather_data['DATE_TIME'] = weather_data['DATE_TIME'].astype(str)

        # Encode categorical variables
        encoder = LabelEncoder()
        df_solar['SOURCE_KEY_NUMBER'] = encoder.fit_transform(df_solar['SOURCE_KEY'])

        return df_solar, generation_data, weather_data
    except FileNotFoundError as e:
        st.error(f"Data file not found: {e}")
        return None, None, None

@st.cache_resource
def train_models(df_solar):
    """Train ML models"""
    X = df_solar[['DAILY_YIELD', 'TOTAL_YIELD', 'AMBIENT_TEMPERATURE',
                  'MODULE_TEMPERATURE', 'IRRADIATION', 'DC_POWER']]
    y = df_solar['AC_POWER']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=21)

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)

    # Random Forest
    rfr = RandomForestRegressor(random_state=21)
    rfr.fit(X_train, y_train)

    # Decision Tree
    dtr = DecisionTreeRegressor(random_state=21)
    dtr.fit(X_train, y_train)

    return lr, rfr, dtr, X_train, X_test, y_train, y_test

def main():

    # Main header with organic design
    st.markdown('<h1 class="main-header">Solar Energy Predictor</h1>', unsafe_allow_html=True)
    st.markdown("#### AI-Powered Solar Power Forecasting System")

    st.markdown("### Understanding Solar Power Dynamics")
    st.markdown("Weather patterns, irradiance levels, and system efficiency all contribute to power generation predictions.")

    # Load data
    df_solar, generation_data, weather_data = load_data()

    if df_solar is None:
        return

    # Simple sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Choose a section:", [
        "Data Overview",
        "Data Analysis",
        "Model Training",
        "Predictions",
        "About"
    ])



    if page == "Data Overview":
        show_data_overview(df_solar, generation_data, weather_data)

    elif page == "Data Analysis":
        show_data_analysis(df_solar)

    elif page == "Model Training":
        show_model_training(df_solar)

    elif page == "Predictions":
        show_predictions(df_solar)

    elif page == "About":
        show_about()

    # Simple footer
    st.markdown("---")
    st.markdown("🌞 **Solar Energy Predictor** - Built with Streamlit & Python")
    st.markdown("*Project by Vrushti Patel*")

def show_data_overview(df_solar, generation_data, weather_data):
    st.markdown('<h2 class="section-header">Data Overview</h2>', unsafe_allow_html=True)

    # Simple weather indicator
    st.markdown("☁️ **Weather Impact**: Cloud cover and atmospheric conditions significantly affect solar power generation efficiency.")

    # Enhanced metrics with better spacing
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", f"{len(df_solar):,}")

    with col2:
        st.metric("Date Range", f"{df_solar['DATE'].min()} to {df_solar['DATE'].max()}")

    with col3:
        st.metric("Solar Panels", df_solar['SOURCE_KEY'].nunique())

    # Data preview
    st.markdown('<h3 style="color: #4a7c59; margin-top: 2rem;">Sample Data</h3>', unsafe_allow_html=True)
    st.dataframe(df_solar.head(), width='stretch')

    # Data statistics
    st.markdown('<h3 style="color: #4a7c59; margin-top: 2rem;">Key Statistics</h3>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Generation Data**")
        st.dataframe(generation_data.describe(), width='stretch')

    with col2:
        st.markdown("**Weather Data**")
        st.dataframe(weather_data.describe(), width='stretch')

def show_data_analysis(df_solar):
    st.markdown('<h2 class="section-header">Data Analysis</h2>', unsafe_allow_html=True)

    # Weather context
    st.markdown("🌧️ **Precipitation Effects**: Rain and moisture can reduce solar panel efficiency and create cleaning requirements.")

    # Power generation trends
    st.markdown('<h3 style="color: #4a7c59;">Daily Power Generation</h3>', unsafe_allow_html=True)
    daily_dc = df_solar.groupby('DATE')['DC_POWER'].sum()

    fig, ax = plt.subplots(figsize=(12, 6))
    daily_dc.plot.bar(ax=ax, color='#3498db')
    ax.set_title('Daily DC Power Generation', fontsize=14, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('DC Power (kW)', fontsize=12)
    plt.xticks(rotation=45)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    # Efficiency calculation
    st.markdown('<h3 style="color: #4a7c59;">System Efficiency</h3>', unsafe_allow_html=True)
    solar_dc_power = df_solar[df_solar['DC_POWER'] > 0]['DC_POWER'].values
    solar_ac_power = df_solar[df_solar['AC_POWER'] > 0]['AC_POWER'].values

    if len(solar_dc_power) > 0 and len(solar_ac_power) > 0:
        efficiency = (np.max(solar_ac_power) / np.max(solar_dc_power)) * 100
        st.metric("Power Conversion Efficiency (AC/DC)", f"{efficiency:.2f}%")

    # Correlation heatmap
    st.markdown('<h3 style="color: #4a7c59;">Feature Correlations</h3>', unsafe_allow_html=True)
    numeric_cols = ['DC_POWER', 'AC_POWER', 'DAILY_YIELD', 'AMBIENT_TEMPERATURE',
                   'MODULE_TEMPERATURE', 'IRRADIATION']

    corr_matrix = df_solar[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='Blues', ax=ax, fmt='.2f', linewidths=0.5)
    ax.set_title('Correlation Matrix', fontsize=14, fontweight='bold')
    st.pyplot(fig)

def show_model_training(df_solar):
    st.markdown('<h2 class="section-header">Model Training</h2>', unsafe_allow_html=True)

    # Wind context
    st.markdown("💨 **Wind Considerations**: High winds can affect panel orientation and require structural reinforcements.")

    if st.button("Train Models", type="primary"):
        with st.spinner("Training models... This may take a few moments."):
            try:
                lr, rfr, dtr, X_train, X_test, y_train, y_test = train_models(df_solar)
                st.success("Models trained successfully!")
            except Exception as e:
                st.error(f"Error training models: {str(e)}")
                return

        # Enhanced Model performance display
        st.markdown('<h3 style="color: #000000; text-align: center; margin: 2rem 0 1rem 0;">Model Performance Results</h3>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        lr_score = lr.score(X_test, y_test) * 100
        rfr_score = rfr.score(X_test, y_test) * 100
        dtr_score = dtr.score(X_test, y_test) * 100

        with col1:
            st.metric("Linear Regression", f"{lr_score:.1f}%")

        with col2:
            st.metric("Random Forest", f"{rfr_score:.1f}%")

        with col3:
            st.metric("Decision Tree", f"{dtr_score:.1f}%")

        # Store models in session state
        st.session_state['models'] = {'lr': lr, 'rfr': rfr, 'dtr': dtr}
        st.session_state['X_test'] = X_test
        st.session_state['y_test'] = y_test

    else:
        st.info("Click the button above to train the machine learning models")

def show_predictions(df_solar):
    st.markdown('<h2 class="section-header">Power Generation Predictions</h2>', unsafe_allow_html=True)


    if 'models' not in st.session_state:
        st.warning("Please train the models first in the 'Model Training' section")
        return

    st.markdown('<h3 style="color: #4a7c59;">Enter Parameters for Prediction</h3>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        daily_yield = st.number_input("Daily Yield", min_value=0.0, value=5000.0, step=100.0)
        total_yield = st.number_input("Total Yield", min_value=0.0, value=700000.0, step=1000.0)

    with col2:
        ambient_temp = st.slider("Ambient Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0)
        module_temp = st.slider("Module Temperature (°C)", min_value=-10.0, max_value=70.0, value=35.0)

    with col3:
        irradiation = st.slider("Irradiation", min_value=0.0, max_value=1200.0, value=600.0)
        dc_power = st.number_input("DC Power", min_value=0.0, value=1000.0, step=50.0)

    # Model selection
    model_choice = st.selectbox("Select Prediction Model",
                               ["Linear Regression", "Random Forest", "Decision Tree"])

    if st.button("Predict AC Power", type="primary"):
        try:
            # Prepare input data
            input_data = np.array([[daily_yield, total_yield, ambient_temp,
                                  module_temp, irradiation, dc_power]])

            # Get selected model
            models = st.session_state['models']
            if model_choice == "Linear Regression":
                model = models['lr']
            elif model_choice == "Random Forest":
                model = models['rfr']
            else:
                model = models['dtr']

            # Make prediction
            prediction = model.predict(input_data)[0]
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            return

        # Clean prediction result display
        st.success(f"⚡ Predicted AC Power: {prediction:.2f} kW")
        st.info(f"Model Used: {model_choice}")

        # Show feature importance (for Random Forest)
        if model_choice == "Random Forest":
            st.markdown('<h3 style="color: #4a7c59;">Feature Importance</h3>', unsafe_allow_html=True)
            feature_names = ['Daily Yield', 'Total Yield', 'Ambient Temp',
                           'Module Temp', 'Irradiation', 'DC Power']
            importance = model.feature_importances_

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(feature_names, importance, color='#3498db')
            ax.set_title('Feature Importance', fontsize=14, fontweight='bold')
            ax.set_xlabel('Importance', fontsize=12)
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

def show_about():
    st.markdown('<h2 class="section-header">About This Project</h2>', unsafe_allow_html=True)


    # Developer Information
    st.markdown("### 👨‍💻 Developer")
    st.markdown("**Vrushti Patel**")
    st.markdown("BTech CSE Core, VIT Bhopal University")
    st.markdown("📧 pvrushtipatel@gmail.com")

    st.markdown("""
    ### Solar Power Generation Forecast System

    This web application provides a comprehensive platform for analyzing and predicting solar power generation using machine learning techniques.

    #### Key Features:
    - **Data Analysis**: Comprehensive analysis of solar generation and weather data
    - **Interactive Visualizations**: Charts and graphs for better understanding
    - **Machine Learning Models**: Multiple algorithms for accurate predictions
    - **Real-time Predictions**: Input parameters to predict AC power output
    - **User-friendly Interface**: Easy navigation and intuitive design

    #### Technologies Used:
    - **Python** - Core programming language
    - **Streamlit** - Web application framework
    - **Pandas & NumPy** - Data processing
    - **Scikit-learn** - Machine learning
    - **Matplotlib & Seaborn** - Data visualization

    #### Machine Learning Models:
    - Linear Regression
    - Random Forest Regressor
    - Decision Tree Regressor

    #### Dataset:
    - Solar power generation data from multiple panels
    - Weather sensor data including temperature and irradiation
    - Time-series data spanning multiple days

    ---
    Built for sustainable energy forecasting
    """)

if __name__ == "__main__":
    main()