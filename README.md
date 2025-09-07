# Solar Energy Predictor

## 🌱 Project Overview

A comprehensive AI-powered web application for analyzing and predicting solar power generation patterns. This project combines advanced machine learning, data science, and modern web development to create an intuitive platform for understanding and forecasting solar energy production.

**Project by Vrushti Patel**

## 📋 Table of Contents

- [Features](#-features)
- [Technology Stack](#-technology-stack)
- [Machine Learning Models](#-machine-learning-models)
- [Data Description](#-data-description)
- [Installation & Setup](#-installation--setup)
- [How to Run](#-how-to-run)
- [Demo Link Setup](#-demo-link-setup)
- [Project Structure](#-project-structure)
- [API Reference](#-api-reference)
- [Interview Preparation](#-interview-preparation)
- [Future Enhancements](#-future-enhancements)

## ✨ Features

### Core Functionality
- **📊 Data Analysis**: Comprehensive analysis of solar generation and weather data
- **🤖 ML Model Training**: Multiple algorithms for accurate predictions
- **🔮 Real-time Predictions**: Interactive prediction interface
- **📈 Data Visualization**: Interactive charts and graphs
- **🌐 Web Interface**: Modern, responsive web application

### Technical Features
- **Data Processing**: Automated data cleaning and feature engineering
- **Model Comparison**: Side-by-side performance metrics
- **Interactive UI**: Streamlit-based user interface
- **Caching**: Optimized performance with Streamlit caching
- **Error Handling**: Robust error handling and user feedback

## 🛠 Technology Stack

### Backend & Data Processing
```python
# Core Python Libraries
- Python 3.8+              # Programming language
- Pandas 2.3.2             # Data manipulation and analysis
- NumPy 2.2.6              # Numerical computing
- Scikit-learn 1.7.1       # Machine learning framework
```

### Web Framework & Visualization
```python
# Web Development
- Streamlit 1.49.1         # Web application framework
- Matplotlib 3.10.6        # Static plotting
- Seaborn 0.13.2           # Statistical visualization
```

### Development Tools
```python
# Environment & Version Control
- pip                      # Package installer
- virtualenv               # Python environment management
- Git                      # Version control
- VS Code                  # IDE
```

### External Services
```python
# Image Hosting
- Unsplash API             # High-quality images
```

## 🤖 Machine Learning Models

### 1. Linear Regression
```python
from sklearn.linear_model import LinearRegression

# Characteristics:
# - Simple and interpretable
# - Fast training and prediction
# - Assumes linear relationship between features and target
# - Good baseline model

# Use Case: When relationship between variables is linear
# Pros: Fast, interpretable, no hyperparameters
# Cons: Can't capture non-linear patterns
```

### 2. Random Forest Regressor
```python
from sklearn.ensemble import RandomForestRegressor

# Characteristics:
# - Ensemble of decision trees
# - Handles non-linear relationships
# - Feature importance analysis
# - Robust to outliers

# Parameters used:
# - n_estimators: 100 (default)
# - random_state: 21 (for reproducibility)
# - criterion: 'squared_error'

# Use Case: Complex, non-linear relationships
# Pros: High accuracy, feature importance, handles missing values
# Cons: Can overfit, slower than linear models
```

### 3. Decision Tree Regressor
```python
from sklearn.tree import DecisionTreeRegressor

# Characteristics:
# - Single decision tree
# - Easy to interpret and visualize
# - Can capture non-linear patterns
# - Prone to overfitting

# Use Case: When interpretability is important
# Pros: Easy to understand, handles categorical features
# Cons: Unstable, tends to overfit
```

### Model Training Process
```python
# Data Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=21)

# Features Used:
# - DAILY_YIELD: Daily energy production
# - TOTAL_YIELD: Cumulative energy production
# - AMBIENT_TEMPERATURE: Surrounding air temperature
# - MODULE_TEMPERATURE: Solar panel temperature
# - IRRADIATION: Solar radiation intensity
# - DC_POWER: Direct current power output

# Target Variable:
# - AC_POWER: Alternating current power output (prediction target)
```

## 📊 Data Description

### Dataset Structure
```
Plant_1_Generation_Data.csv
├── DATE_TIME: Timestamp of data collection
├── PLANT_ID: Unique plant identifier
├── SOURCE_KEY: Solar panel identifier
├── DC_POWER: Direct current power generated
├── AC_POWER: Alternating current power output
├── DAILY_YIELD: Energy produced that day
└── TOTAL_YIELD: Cumulative energy production

Plant_2_Generation_Data.csv
└── Same structure as Plant_1

Plant_1_Weather_Sensor_Data.csv
├── DATE_TIME: Timestamp
├── PLANT_ID: Plant identifier
├── SOURCE_KEY: Sensor identifier
├── AMBIENT_TEMPERATURE: Air temperature (°C)
├── MODULE_TEMPERATURE: Panel temperature (°C)
└── IRRADIATION: Solar irradiance (W/m²)
```

### Data Preprocessing
```python
# Feature Engineering
df_solar['DATE'] = pd.to_datetime(df_solar['DATE_TIME']).dt.date
df_solar['TIME'] = pd.to_datetime(df_solar['DATE_TIME']).dt.time
df_solar['DAY'] = pd.to_datetime(df_solar['DATE_TIME']).dt.day
df_solar['MONTH'] = pd.to_datetime(df_solar['DATE_TIME']).dt.month
df_solar['WEEK'] = pd.to_datetime(df_solar['DATE_TIME']).dt.isocalendar().week
df_solar['HOURS'] = pd.to_datetime(df_solar['TIME'], format='%H:%M:%S').dt.hour

# Categorical Encoding
encoder = LabelEncoder()
df_solar['SOURCE_KEY_NUMBER'] = encoder.fit_transform(df_solar['SOURCE_KEY'])
```

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git (optional)

### Step-by-Step Installation

1. **Clone the Repository**
```bash
git clone https://github.com/your-username/solar-power-forecast.git
cd solar-power-forecast
```

2. **Create Virtual Environment**
```bash
# Windows
python -m venv solar_env

# Linux/Mac
python3 -m venv solar_env
```

3. **Activate Virtual Environment**
```bash
# Windows
solar_env\Scripts\activate

# Linux/Mac
source solar_env/bin/activate
```

4. **Install Dependencies**
```bash
pip install -r requirements.txt
```

5. **Alternative: Install Manually**
```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn
```

## ▶️ How to Run

### Local Development
```bash
# Activate virtual environment
solar_env\Scripts\activate

# Run the Streamlit app
streamlit run app.py

# Or run with specific options
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

### Access the Application
- **Local URL**: http://localhost:8501
- **Network URL**: http://your-ip:8501

### Application Navigation
1. **Data Overview**: View dataset statistics and sample data
2. **Data Analysis**: Explore visualizations and correlations
3. **Model Training**: Train ML models and view performance
4. **Predictions**: Make real-time predictions
5. **About**: Project information and documentation

## 📤 GitHub Upload & Demo Link Creation

### Step-by-Step GitHub Upload Guide

#### Step 1: Create GitHub Account
```bash
# 1. Go to https://github.com
# 2. Click "Sign up" and create your account
# 3. Verify your email address
```

#### Step 2: Create New Repository
```bash
# 1. Click the "+" icon in top right → "New repository"
# 2. Repository name: "solar-energy-predictor"
# 3. Description: "AI-powered solar power forecasting system"
# 4. Choose "Public" (for demo link)
# 5. DON'T initialize with README (we have our own)
# 6. Click "Create repository"
```

#### Step 3: Upload Project Files
```bash
# Method 1: Git Commands (Recommended for developers)

# 1. Initialize git in your project folder
git init

# 2. Add all project files
git add .

# 3. Commit the files
git commit -m "Initial commit: Solar Energy Predictor project"

# 4. Connect to your GitHub repository
git remote add origin https://github.com/YOUR_USERNAME/solar-energy-predictor.git

# 5. Push to GitHub
git push -u origin main
```

```bash
# Method 2: GitHub Web Upload (Easier for beginners)

# 1. Go to your repository on GitHub
# 2. Click "Add file" → "Upload files"
# 3. Drag and drop these files:
#    - app.py
#    - README.md
#    - requirements.txt
#    - dwdm.py
#    - Plant_1_Generation_Data.csv
#    - Plant_1_Weather_Sensor_Data.csv
#    - Plant_2_Generation_Data.csv
#    - Plant_2_Weather_Sensor_Data.csv
# 4. Add commit message: "Upload Solar Energy Predictor project"
# 5. Click "Commit changes"
```

#### Step 4: Verify Upload
```bash
# Check if all files are uploaded:
# 1. Go to your repository
# 2. You should see all project files listed
# 3. Click on app.py to verify the code is there
```

### 🌐 Create Demo Link Using GitHub

#### Method 1: Streamlit Sharing (Easiest - FREE)
```bash
# Step-by-step process:

# 1. Go to https://share.streamlit.io
# 2. Click "Sign in with GitHub"
# 3. Authorize Streamlit to access your GitHub
# 4. Click "New app" button
# 5. Select your repository: "YOUR_USERNAME/solar-energy-predictor"
# 6. Main file path: "app.py"
# 7. Click "Deploy!"
# 8. Wait for deployment (usually 2-5 minutes)
# 9. Get your demo link: https://solar-energy-predictor-YOUR_USERNAME.streamlit.app
```

#### Method 2: GitHub Pages (Alternative)
```bash
# Note: This requires converting Streamlit to static HTML
# For now, Streamlit Sharing is recommended
```

### 🔗 Demo Link Testing

#### Test Your Demo Link
```bash
# 1. Open the demo link in a new browser
# 2. Test all sections:
#    - Data Overview
#    - Data Analysis
#    - Model Training
#    - Predictions
#    - About
# 3. Try making predictions with different inputs
# 4. Share the link for your interview/portfolio
```

### 📱 Mobile Responsiveness
```bash
# Your demo will work on:
# ✅ Desktop computers
# ✅ Laptops
# ✅ Tablets
# ✅ Mobile phones (responsive design)
```

### 🔄 Updating Your Demo
```bash
# When you make changes:

# 1. Commit and push changes to GitHub
git add .
git commit -m "Updated feature X"
git push origin main

# 2. Streamlit Sharing will auto-update
# 3. Or manually redeploy from share.streamlit.io
```

## 🌐 Alternative Demo Link Setup

### Method 2: Local Tunnel (ngrok)
```bash
# Install ngrok
# Download from: https://ngrok.com/download

# Run ngrok tunnel
ngrok http 8501

# Get public URL like: https://abc123.ngrok.io
```

### Method 3: Cloud Deployment

#### Heroku Deployment
```bash
# 1. Create Heroku account
# 2. Install Heroku CLI
# 3. Create requirements.txt and setup.sh
# 4. Deploy
heroku create solar-energy-predictor
git push heroku main
```

#### AWS/GCP Deployment
```bash
# Use EC2 or App Engine
# Configure security groups for port 8501
# Use PM2 for process management
```

### Method 4: Docker Deployment
```dockerfile
# Dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
```

## 📁 Project Structure

```
solar-energy-predictor/
│
├── app.py                      # Main Streamlit application
├── dwdm.py                     # Original analysis script
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
│
├── solar_env/                  # Virtual environment (local only)
│   ├── Scripts/
│   ├── Lib/
│   └── pyvenv.cfg
│
├── Plant_1_Generation_Data.csv     # Solar generation data
├── Plant_1_Weather_Sensor_Data.csv # Weather sensor data
├── Plant_2_Generation_Data.csv     # Additional plant data
└── Plant_2_Weather_Sensor_Data.csv # Additional weather data
│
└── .git/                       # Git repository (after upload)
```

## 🔌 API Reference

### Streamlit Components Used

```python
# Data Display
st.dataframe()          # Interactive data tables
st.metric()            # KPI display cards
st.table()             # Static tables

# User Input
st.slider()            # Range input
st.number_input()      # Numeric input
st.selectbox()         # Dropdown selection
st.button()            # Action buttons

# Layout
st.columns()           # Multi-column layout
st.sidebar            # Side navigation
st.tabs()             # Tabbed interface

# Media
st.image()            # Image display
st.pyplot()           # Matplotlib integration
```

### Custom CSS Classes
```css
.main-header        /* Page title styling */
.section-header     /* Section headings */
.metric-card        /* KPI card styling */
.prediction-result  /* Prediction output styling */
.sidebar-content    /* Sidebar styling */
.footer            /* Footer credits */
```

## 🎯 Interview Preparation

### Key Concepts to Understand

#### 1. Machine Learning Pipeline
```python
# Data → Preprocessing → Training → Validation → Prediction
# - Data Collection & Cleaning
# - Feature Engineering
# - Model Selection & Training
# - Performance Evaluation
# - Deployment & Monitoring
```

#### 2. Regression vs Classification
```python
# This is a REGRESSION problem:
# - Predicting continuous values (AC Power)
# - Evaluation metrics: MSE, RMSE, MAE, R²
# - Models: Linear Regression, Random Forest, etc.

# Classification would predict categories (e.g., "High"/"Low" production)
```

#### 3. Model Evaluation Metrics
```python
# R² Score (Coefficient of Determination)
# - Measures proportion of variance explained
# - Range: 0 to 1 (higher is better)
# - 1.0 = perfect predictions

# Mean Squared Error (MSE)
# - Average squared difference between predicted and actual
# - Lower values indicate better performance
```

#### 4. Feature Engineering
```python
# Temporal Features:
# - Hour of day, day of week, month
# - Time since sunrise/sunset
# - Seasonal patterns

# Weather Features:
# - Temperature differences
# - Irradiation patterns
# - Weather condition categories
```

### Common Interview Questions

#### Technical Questions
1. **"Why did you choose these specific ML models?"**
   - Linear Regression: Baseline, interpretable
   - Random Forest: Handles non-linearity, feature importance
   - Decision Tree: Easy to interpret

2. **"How do you handle time-series data?"**
   - Feature extraction (hour, day, month)
   - Temporal patterns analysis
   - Seasonal decomposition

3. **"What preprocessing steps did you perform?"**
   - Datetime parsing and feature extraction
   - Missing value handling
   - Categorical encoding
   - Feature scaling (if needed)

#### Project Architecture Questions
1. **"Why Streamlit over other frameworks?"**
   - Rapid prototyping
   - Python-native
   - Built-in data visualization
   - Easy deployment

2. **"How does caching work in your app?"**
   - `@st.cache_data` for data loading
   - `@st.cache_resource` for ML models
   - Prevents recomputation on each run

#### ML Theory Questions
1. **"What is the difference between bagging and boosting?"**
   - Random Forest uses bagging (parallel)
   - Boosting builds sequentially

2. **"How do you prevent overfitting?"**
   - Cross-validation
   - Regularization
   - Ensemble methods
   - Early stopping

### Project Highlights for Resume
```
• Built end-to-end ML pipeline for solar power prediction
• Implemented 3 different ML algorithms with comparative analysis
• Created interactive web dashboard using Streamlit
• Handled time-series data with feature engineering
• Achieved high accuracy with ensemble methods
• Deployed production-ready web application
```

## 🚀 Future Enhancements

### Short-term (1-3 months)
- [ ] Add more ML models (XGBoost, Neural Networks)
- [ ] Implement cross-validation for robust evaluation
- [ ] Add model explainability (SHAP, LIME)
- [ ] Create REST API for model serving

### Medium-term (3-6 months)
- [ ] Real-time data integration
- [ ] Weather API integration for live predictions
- [ ] Multi-plant analysis dashboard
- [ ] Automated model retraining pipeline

### Long-term (6+ months)
- [ ] IoT sensor integration
- [ ] Mobile application development
- [ ] Advanced forecasting (7-day, monthly)
- [ ] Energy trading optimization
- [ ] Carbon footprint analysis

## 📞 Support

**Project by Vrushti Patel**

For questions or contributions:
- Open an issue on GitHub
- Contact: [Your contact information]

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Built with ❤️ for sustainable energy forecasting**
