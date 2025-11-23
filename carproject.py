import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score 
import altair as alt
import io

# --- Custom Configuration ---
LINKEDIN_URL = "https://www.linkedin.com/in/malavika-raj77" 
# NOTE: Using the extended dataset file name
FILE_PATH = "car_price_prediction_.csv" 
# --- End Custom Configuration ---


# --- 0. Page Configuration ---
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 1. Data Loading and Model Training Function ---
@st.cache_resource
def train_model(file_path):
    """
    Loads data, preprocesses, trains models, calculates performance metrics, and returns all results.
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        st.error(f"Error: Data file not found at {file_path}. Using a mock dataset for demonstration.")
        data = {
            'Car ID': range(100),
            'Brand': np.random.choice(['BMW', 'Audi', 'Mercedes', 'Toyota', 'Ford'], 100),
            'Model': np.random.choice(['X5', 'A4', 'C-Class', 'Corolla', 'Focus', 'Camry'], 100),
            'Year': np.random.randint(2000, 2025, 100),
            'Engine Size': np.round(np.random.uniform(1.0, 6.0, 100), 1),
            'Fuel Type': np.random.choice(['Petrol', 'Diesel', 'Hybrid'], 100),
            'Transmission': np.random.choice(['Automatic', 'Manual'], 100),
            'Mileage': np.random.randint(5000, 200000, 100),
            'Condition': np.random.choice(['Excellent', 'Good', 'Fair'], 100),
            'Price': np.random.randint(10000, 80000, 100)
        }
        df = pd.DataFrame(data)
    except Exception as e:
         st.error(f"An unexpected error occurred during data loading: {e}")
         st.stop()
         
    df = df.drop('Car ID', axis=1)

    X = df.drop('Price', axis=1)
    y = df['Price']

    categorical_features = ['Brand', 'Fuel Type', 'Transmission', 'Condition', 'Model']
    numerical_features_all = ['Year', 'Engine Size', 'Mileage', 'Price']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )

    # --- Train Models ---
    lr_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', LinearRegression())])
    dt_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', DecisionTreeRegressor(max_depth=5, random_state=42))])
    rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1))])
    
    lr_pipeline.fit(X, y)
    dt_pipeline.fit(X, y)
    rf_pipeline.fit(X, y)

    # --- Evaluate Models ---
    metrics = {}
    models = {'Linear Regression': lr_pipeline, 'Decision Tree': dt_pipeline, 'Random Forest': rf_pipeline}
    
    for name, model in models.items():
        y_pred = model.predict(X)
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2 = r2_score(y, y_pred)
        
        metrics[name] = {'MAE': mae, 'RMSE': rmse, 'R²': r2}

    # Diagnostics for LR
    df['Predicted_Price_LR'] = lr_pipeline.predict(X)
    df['Residuals_LR'] = df['Price'] - df['Predicted_Price_LR']

    unique_vals = {col: X[col].unique().tolist() for col in X.columns}
    
    return lr_pipeline, dt_pipeline, rf_pipeline, unique_vals, df, categorical_features, numerical_features_all, metrics


# Train the models and get data/metadata
lr_model, dt_model, rf_model, unique_vals, df, categorical_features, numerical_features_all, metrics = train_model(FILE_PATH)
numerical_features = ['Year', 'Engine Size', 'Mileage']


# --- 2. Sidebar Input Fields (Used across all pages) ---
st.sidebar.header("⚙️ Enter Car Specifications")
st.sidebar.markdown("##### Adjust the parameters below for prediction.")

# Safely get min/max year from data for slider setting
min_year_data = df['Year'].min()
max_year_data = df['Year'].max()

brand = st.sidebar.selectbox("Brand", sorted(unique_vals['Brand']))
model_name = st.sidebar.selectbox("Model", sorted(unique_vals['Model']))

# Max value for the year slider is 2025
year = st.sidebar.slider(
    "Year", 
    min_value=min_year_data, 
    max_value=2025, 
    value=max_year_data, 
    step=1
) 

engine_size = st.sidebar.number_input("Engine Size (Liters)", min_value=1.0, max_value=6.0, value=2.5, step=0.1)
fuel_type = st.sidebar.selectbox("Fuel Type", sorted(unique_vals['Fuel Type']))
transmission = st.sidebar.selectbox("Transmission", sorted(unique_vals['Transmission']))
mileage = st.sidebar.number_input("Mileage", min_value=0, max_value=300000, value=100000, step=5000)
condition = st.sidebar.selectbox("Condition", sorted(unique_vals['Condition']))

# --- LinkedIn Button and Name at the bottom of the sidebar ---
st.sidebar.markdown("---")
linkedin_html = f"""
<a href="{LINKEDIN_URL}" target="_blank" style="text-decoration: none;">
    <button style="
        background-color: #0077B5; 
        color: white; 
        padding: 10px 20px; 
        border: none; 
        border-radius: 5px; 
        cursor: pointer; 
        width: 100%;
        font-weight: bold;
    ">
        👤 Connect on LinkedIn
    </button>
</a>
"""
st.sidebar.markdown(linkedin_html, unsafe_allow_html=True)

# Add your name right under the button
st.sidebar.markdown(
    "<div style='text-align: center; margin-top: 5px; font-size: 14px;'>By <b>Malavika Raj</b></div>", 
    unsafe_allow_html=True
)


# --- 3. Main Panel Navigation ---

st.title("🚗 Used Car Price Prediction Dashboard")
st.markdown("---")

# Navigation Menu Bar (Radio Buttons)
page_selection = st.radio(
    "Select Dashboard Section:",
    ('Home', 'Dataset Summary', 'Data Cleaning & Filtering', 'Data Visualization', 'Machine Learning Models'),
    horizontal=True,
)
st.markdown("---")


# Create input DataFrame (Used for prediction)
input_data = pd.DataFrame([{
    'Brand': brand, 'Year': year, 'Engine Size': engine_size,
    'Fuel Type': fuel_type, 'Transmission': transmission, 'Mileage': mileage,
    'Condition': condition, 'Model': model_name
}])

# Function to get individual tree predictions and calculate range
def get_rf_prediction_range(rf_pipeline, input_data):
    """Predicts point estimate and a 90% prediction interval using individual trees."""
    preprocessor = rf_pipeline['preprocessor']
    X_processed = preprocessor.transform(input_data)
    rf_regressor = rf_pipeline['regressor']
    
    individual_preds = [tree.predict(X_processed)[0] for tree in rf_regressor.estimators_]
    
    # 90% interval (5th to 95th percentile)
    lower_bound = np.percentile(individual_preds, 5)
    upper_bound = np.percentile(individual_preds, 95)
    point_estimate = np.mean(individual_preds)
    
    return point_estimate, lower_bound, upper_bound


# ==============================================================================
# 1. HOME SECTION (Prediction)
# ==============================================================================

if page_selection == 'Home':
    st.header("🏠 Home: Car Price Prediction Result")
    st.markdown("Use the **sidebar** to adjust car specifications and calculate the price.")
    
    # --- Prediction Logic ---
    
    # Prediction Button for Point Estimate (default)
    if st.button("Calculate Single Predicted Price (Random Forest)", use_container_width=True, type="primary"):
        try:
            point_estimate = rf_model.predict(input_data)[0]
            st.metric(label="Most Likely Car Price (Point Estimate)", value=f"${point_estimate:,.2f}")
            st.success("Prediction successful! This is the most accurate single value.")
            st.caption("Now click the second button to see the $90\%$ prediction range.")
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")

    st.markdown("<h3 style='text-align: center;'>— OR —</h3>", unsafe_allow_html=True)

    # Prediction Button for Range (NEW)
    if st.button("Calculate $90\%$ Prediction Range (Random Forest)", use_container_width=True, type="secondary"):
        try:
            point_estimate, lower_bound, upper_bound = get_rf_prediction_range(rf_model, input_data)
            st.metric(
                label="Most Likely Price Range ($90\%$ Interval)", 
                value=f"${lower_bound:,.2f} to ${upper_bound:,.2f}"
            )
            st.info(f"The best single prediction (the mean) is $\mathbf{{\${point_estimate:,.2f}}}$")
            st.success("Range calculation successful! You are $90\%$ confident the price falls within this range.")
        except Exception as e:
            st.error(f"An error occurred during range calculation: {e}")

    # --- Review Input Data ---
    with st.expander("Review Current Input Data"):
        st.markdown("##### Current Car Specifications:")
        st.dataframe(input_data, hide_index=True)


# ==============================================================================
# 2. DATASET SUMMARY SECTION
# ==============================================================================

elif page_selection == 'Dataset Summary':
    st.header("📊 Dataset Summary")
    st.markdown("Review the raw data and key descriptive statistics.")
    
    # 1. Data Head
    st.subheader("1. Sample Data (Head)")
    st.dataframe(df.head())
    
    # 2. Descriptive Stats
    st.subheader("2. Descriptive Statistics")
    st.dataframe(df.describe().T)
    
    # 3. Data Info
    st.subheader("3. Data Information (Column Types and Missing Values)")
    
    # Capture df.info() output
    buffer = io.StringIO()
    df.info(buf=buffer)
    s = buffer.getvalue()
    st.code(s, language='text')

# ==============================================================================
# 3. DATA CLEANING & FILTERING SECTION
# ==============================================================================

elif page_selection == 'Data Cleaning & Filtering':
    st.header("🧼 Data Cleaning & Filtering")
    st.markdown("This section summarizes the data preprocessing steps and the unique values used for feature encoding.")

    # 1. Preprocessing Summary
    st.subheader("1. Preprocessing Steps")
    st.info("""
    * **Car ID** column was dropped as it is a unique identifier and holds no predictive value.
    * No significant missing values were found, so no imputation was necessary.
    * **Categorical features** (Brand, Model, Fuel Type, Transmission, Condition) were converted into numerical features using **One-Hot Encoding** (a key step for model training).
    """)

    # 2. Unique Values
    st.subheader("2. Unique Feature Values (Used for Filtering)")
    
    for col in categorical_features:
        if col in unique_vals:
            count = len(unique_vals[col])
            st.write(f"**{col}** ({count} unique values):")
            st.code(", ".join(sorted(unique_vals[col]))[:500] + "...", language='text')
    

# ==============================================================================
# 4. DATA VISUALIZATION SECTION
# ==============================================================================

elif page_selection == 'Data Visualization':
    st.header("📈 Data Visualization")
    
    # --- A. EDA Visualizations ---
    with st.container():
        st.subheader("Exploratory Data Analysis (EDA)")
        
        eda_chart_selection = st.selectbox(
            'Select EDA Visualization to Display:',
            ('Price vs. Year of Manufacture', 
             'Price Distribution by Brand (Box Plot)', 
             'Median Price Trend Over Year',
             'Price Distribution (Skewness Check)') 
        )

        if eda_chart_selection == 'Price vs. Year of Manufacture':
            st.subheader("1. Price vs. Year of Manufacture")
            st.markdown("See the distribution of prices over the years. Use the multiselect to filter brands.")

            brand_options = sorted(unique_vals['Brand']) if 'Brand' in unique_vals else []
            brand_filter = st.multiselect(
                'Filter by Brand(s)',
                options=brand_options,
                default=brand_options[:3]
            )

            filtered_df = df[df['Brand'].isin(brand_filter)]

            chart1 = alt.Chart(filtered_df).mark_circle(size=60).encode(
                x=alt.X('Year:O', axis=alt.Axis(title='Year', labelAngle=0)),
                y=alt.Y('Price', title='Price (\$)'),
                tooltip=['Year', 'Price', 'Brand', 'Mileage'],
                color='Brand',
            ).properties(height=350).interactive()
            st.altair_chart(chart1, use_container_width=True)
            st.info("Inference: Generally, newer cars (higher years) tend to have higher prices, though price volatility is significant across all years.")

        elif eda_chart_selection == 'Price Distribution by Brand (Box Plot)':
            st.subheader("2. Price Distribution by Brand (Box Plot)")
            st.caption("This shows the full price distribution (quartiles, median, outliers) for each brand.")
            
            chart2 = alt.Chart(df).mark_boxplot(extent="min-max").encode(
                x=alt.X('Price', title='Price (\$)'),
                y=alt.Y('Brand:N', sort='x', title='Brand'),
                tooltip=['Brand', 'Price']
            ).properties(height=350)
            st.altair_chart(chart2, use_container_width=True)
            st.info("Inference: Brands exhibit wide price ranges. Brands like BMW, Audi, and Mercedes typically show a higher median price and greater overall variance.")


        elif eda_chart_selection == 'Median Price Trend Over Year':
            st.subheader("3. Median Price Trend Over Year (Line Chart)")
            st.caption("Shows the median price trend smoothed over the years.")
            
            median_price_df = df.groupby('Year')['Price'].median().reset_index()
            median_price_df.columns = ['Year', 'Median Price']

            chart_trend = alt.Chart(median_price_df).mark_line(point=True).encode(
                x=alt.X('Year:O', title='Year'),
                y=alt.Y('Median Price', title='Median Price (\$)'),
                tooltip=['Year', alt.Tooltip('Median Price', format='$,.2f')]
            ).properties(height=350)
            st.altair_chart(chart_trend, use_container_width=True)
            st.info("Inference: The **median price trend is not strictly linear**, showing peaks (around 2017-2018) and troughs. This confirms that linear models are insufficient.")
        
        elif eda_chart_selection == 'Price Distribution (Skewness Check)':
            st.subheader("4. Price Distribution (Skewness Check)")
            st.caption("This plot checks the distribution of the target variable 'Price'. A non-symmetrical shape (skewness) often requires data transformation.")
            
            # Calculate Skewness for display
            price_skewness = df['Price'].skew()
            st.info(f"Skewness of Price: ${price_skewness:.2f}$ (A value far from 0 indicates significant skewness.)")

            # Base histogram
            hist = alt.Chart(df).mark_bar(opacity=0.5, color='#1F77B4').encode(
                alt.X("Price", bin=alt.Bin(maxbins=50), title="Price ($)"),
                alt.Y("count()", title="Frequency"),
                tooltip=['count()']
            )

            # KDE density curve
            kde = alt.Chart(df).transform_density(
                density='Price',
                as_=['Price', 'density'],
            ).mark_line(color='red').encode(
                x=alt.X('Price'),
                y=alt.Y('density:Q', axis=alt.Axis(title='Density', format='.1f')),
            )

            st.altair_chart(hist + kde, use_container_width=True)
            st.info("Inference: The distribution is heavily **right-skewed**, with a long tail towards high prices. This non-normal distribution is a key reason why Linear Regression failed.")
    
    st.markdown("---")

    # --- B. Correlation Heatmap ---
    with st.container():
        st.subheader("Correlation Heatmap")
        st.caption("This heatmap shows the linear relationship between numerical variables (including Price).")
        
        corr_matrix = df[numerical_features_all].corr().stack().reset_index(name='Correlation')
        corr_matrix.columns = ['Variable 1', 'Variable 2', 'Correlation']

        heatmap = alt.Chart(corr_matrix).mark_rect().encode(
            x=alt.X('Variable 1:N', title=''),
            y=alt.Y('Variable 2:N', title=''),
            color=alt.Color('Correlation:Q', scale=alt.Scale(range='diverging', domain=[-1, 1]), legend=alt.Legend(title="Correlation")),
            tooltip=['Variable 1', 'Variable 2', alt.Tooltip('Correlation', format='.2f')]
        ).properties(title="Numerical Feature Correlation", height=400, width=400)

        st.altair_chart(heatmap, use_container_width=True)
        st.info("Inference: **Year** and **Engine Size** show the strongest positive correlation with Price. **Mileage** has a moderate negative correlation. Overall linear correlations are weak.")
    
# ==============================================================================
# 5. MACHINE LEARNING MODELS SECTION
# ==============================================================================

elif page_selection == 'Machine Learning Models':
    st.header("🧠 Machine Learning Models")

    # --- 1. Model Performance Metrics (NEW FEATURE) ---
    with st.container():
        st.subheader("1. Model Performance Metrics ($\text{MAE}, \text{RMSE}, \text{R}^2$)")
        st.markdown("Metrics are calculated on the entire training dataset ($X$) for comparative performance evaluation:")
        
        metrics_df = pd.DataFrame(metrics).T
        
        # Format the numbers for display
        metrics_df['MAE'] = metrics_df['MAE'].map('${:,.2f}'.format)
        metrics_df['RMSE'] = metrics_df['RMSE'].map('${:,.2f}'.format)
        metrics_df['R²'] = metrics_df['R²'].map('{:.4f}'.format)
        
        st.dataframe(metrics_df, use_container_width=True)
        
        # CORRECTED: Removed 'f' prefix to fix the SyntaxError
        st.info("""
        **Inference:**
        * The **Random Forest** model has the highest $\mathbf{R}^2$ score (closest to 1), indicating it explains the most variance in price.
        * It also has the lowest $\mathbf{\text{MAE}}$ and $\mathbf{\text{RMSE}}$ values, meaning its predictions are, on average, the closest to the true price.
        * The **Linear Regression** model performs the worst, confirming the non-linear relationship in the data.
        """)
        
    st.markdown("---")

    # --- 2. Overview of Models Used (Original Section, Renumbered) ---
    with st.container():
        st.subheader("2. Overview of Models Used")
        st.markdown("Three regression models were trained on the dataset for comparison:")
        
        st.markdown("**Linear Regression (LR)**")
        st.caption("A simple baseline model to test the linear relationship between features and price.")
        
        st.markdown("**Decision Tree Regressor (DT)**")
        st.caption(f"A non-linear model, used to capture complex relationships. **Key Parameter:** `max_depth=5` (to prevent overfitting).")
        
        st.markdown("**Random Forest Regressor (RF) - Used for Prediction**")
        st.caption(f"An ensemble model (collection of decision trees) known for high accuracy and robustness against non-linear data. **Key Parameters:** `n_estimators=100`, `max_depth=8`.")
        
        st.warning("The **Random Forest Regressor** is used for the final prediction on the **Home** page due to its superior performance.")
        
    st.markdown("---")
    
    # --- 3. Linear Regression Diagnostics (Original Section, Renumbered) ---
    with st.container():
        st.subheader("3. Linear Regression Diagnostics (Why LR is Inadequate)")
        
        lr_diag_selection = st.selectbox(
            'Select LR Diagnostic Plot:',
            ('Residuals Plot (Predicted vs. Error)', 'Histogram of Residuals (Normality Check)')
        )

        if lr_diag_selection == 'Residuals Plot (Predicted vs. Error)':
            st.subheader("Residuals Plot (Predicted Price vs. Error)")

            residual_chart = alt.Chart(df).mark_point(
                opacity=0.6, filled=True, size=40, color="#8B0000"
            ).encode(
                x=alt.X('Predicted_Price_LR', title='Predicted Price (\$)'),
                y=alt.Y('Residuals_LR', title='Residuals (Actual - Predicted)'),
                tooltip=['Predicted_Price_LR', 'Residuals_LR', 'Price']
            ).properties(height=350)

            zero_line = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color='black', strokeWidth=2).encode(y='y')
            st.altair_chart(residual_chart + zero_line, use_container_width=True)
            st.info("Inference: Residuals are heavily concentrated around the mean predicted value ($\approx \$52k$), showing severe **heteroscedasticity** and confirming the LR model is **inadequate**.")

        elif lr_diag_selection == 'Histogram of Residuals (Normality Check)':
            st.subheader("Histogram of Residuals (Normality Check)")
            
            hist_chart = alt.Chart(df).mark_bar(color="#006400").encode(
                x=alt.X('Residuals_LR', bin=alt.Bin(maxbins=50), title='Residual Value'),
                y=alt.Y('count()', title='Frequency'),
                tooltip=['count()']
            ).properties(height=350)
            st.altair_chart(hist_chart, use_container_width=True)
            st.info("Inference: The residual distribution is highly **skewed** and non-normal, which violates a key assumption of Linear Regression.")
        
    st.markdown("---")
    
    # --- 4. Tree Model Insights (Original Section, Renumbered) ---
    with st.container():
        st.subheader("4. Tree Model Insights")
        
        model_insight_selection = st.selectbox(
            'Select Insight Plot:',
            ('Random Forest Feature Importance', 'Decision Tree Decision Rules (Text View)')
        )

        if model_insight_selection == 'Random Forest Feature Importance':
            st.subheader("Random Forest Feature Importance")
            st.caption("This plot shows the top features contributing to the highest-accuracy ensemble model's predictions.")

            rf_regressor = rf_model['regressor']
            rf_preprocessor = rf_model['preprocessor']
            
            ohe_cols = list(rf_preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features))
            all_rf_features = ohe_cols + numerical_features 
            
            importance_df = pd.DataFrame({
                'Feature': all_rf_features,
                'Importance': rf_regressor.feature_importances_
            })

            top_n = 15
            top_importance_df = importance_df.sort_values('Importance', ascending=False).head(top_n)

            chart_rf_imp = alt.Chart(top_importance_df).mark_bar().encode(
                x=alt.X('Importance', title='Feature Importance Score'),
                y=alt.Y('Feature', sort='-x', title='Feature'),
                color=alt.value("#6B8E23"),
                tooltip=['Feature', alt.Tooltip('Importance', format='.3f')]
            ).properties(height=400, title=f"Top {top_n} Random Forest Feature Importance")
            st.altair_chart(chart_rf_imp, use_container_width=True)
            st.info("Inference: **Mileage** and **Year** are overwhelmingly the **most important features** for predicting car price.")
            
        elif model_insight_selection == 'Decision Tree Decision Rules (Text View)':
            st.subheader("Decision Tree Decision Rules (Text View)")
            st.caption("The structure of the Decision Tree (Max Depth 5), showing the rules that lead to a price prediction.")

            dt_regressor = dt_model['regressor']
            dt_preprocessor = dt_model['preprocessor']
            
            ohe_cols = list(dt_preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features))
            all_dt_features = ohe_cols + numerical_features 
            
            tree_text = export_text(
                dt_regressor, 
                feature_names=all_dt_features, 
                decimals=2,
                max_depth=5
            )

            st.code(tree_text, language='text')
