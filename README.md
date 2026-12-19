# 🛒 Retail Sales Prediction Using Machine Learning

## 📌 Project Overview

Retail Sales Prediction is a Data Science and Machine Learning project developed to predict the sales amount of retail transactions based on customer demographics, geographical information, product details, quantity, unit price, discount percentage, and payment method.

The project uses historical retail sales data to identify patterns and relationships between different variables and predict the expected sales amount using machine learning regression algorithms.

An interactive web application is developed using **Streamlit**, allowing users to enter customer and product information and receive predicted sales amounts.

## 🎯 Project Objectives

- To analyze historical retail sales data and identify meaningful patterns.
- To perform data cleaning and preprocessing.
- To handle missing values and duplicate records.
- To perform Exploratory Data Analysis (EDA).
- To apply feature engineering and categorical encoding.
- To train and evaluate machine learning regression models.
- To predict retail sales amounts using XGBoost.
- To develop an interactive web application using Streamlit.

## 🛠️ Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Data preprocessing and machine learning |
| XGBoost | Sales prediction model |
| Joblib | Model serialization and loading |
| Streamlit | Interactive web application |
| Jupyter Notebook | Model development and experimentation |
| VS Code | Development environment |
| Git & GitHub | Version control and project hosting |

## 📊 Dataset Description

The project uses a Retail Sales Dataset containing customer, product, transaction, and sales-related information.

**Dataset features include:**

- `order_id` – Unique order identification.
- `order_date` – Date of the transaction.
- `customer_id` – Customer identification.
- `customer_name` – Customer name.
- `age` – Customer age.
- `gender` – Customer gender.
- `region` – Geographical sales region.
- `city` – Customer city.
- `product_category` – Product category.
- `product_name` – Product name.
- `quantity` – Number of products purchased.
- `unit_price` – Price per product.
- `discount_pct` – Discount percentage.
- `sales_amount` – Total sales amount.
- `profit` – Profit earned.
- `shipping_cost` – Shipping expenses.
- `payment_method` – Payment method.
- `customer_satisfaction` – Customer satisfaction score.
- `return_flag` – Product return indicator.
- `order_status` – Order delivery status.
- `days_to_ship` – Number of days required for shipping.

**Target Variable:** `sales_amount`

**Problem Type:** Supervised Machine Learning – Regression

## 🔍 Project Workflow

### 1. Data Understanding
- Loaded the dataset using Pandas.
- Examined dataset dimensions and structure.
- Identified numerical and categorical variables.
- Inspected data types and statistical summaries.

### 2. Data Cleaning and Preprocessing
- Identified and handled missing values.
- Detected duplicate records.
- Cleaned inconsistent categorical values.
- Prepared numerical and categorical features.
- Applied One-Hot Encoding to categorical variables.

### 3. Exploratory Data Analysis (EDA)
- Analyzed sales and profit distributions.
- Examined customer purchasing patterns.
- Explored product categories and regional sales.
- Visualized relationships between numerical variables.
- Used Matplotlib and Seaborn for data visualization.

### 4. Feature Engineering
- Selected relevant independent variables.
- Prepared features for machine learning.
- Identified the dependent variable (`sales_amount`).

### 5. Model Training
Applied machine learning regression algorithms:

- Random Forest Regressor
- XGBoost Regressor

The dataset was divided into training and testing sets using an 80:20 ratio.

### 6. Model Evaluation
Evaluated model performance using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### 7. Model Deployment
- Saved the trained XGBoost model using Joblib.
- Developed an interactive interface using Streamlit.
- Enabled users to enter customer and product information.
- Generated predicted sales amounts through the web application.

## 🤖 Machine Learning Model

**XGBoost Regressor**

XGBoost (Extreme Gradient Boosting) is an ensemble learning algorithm that builds multiple decision trees sequentially to improve prediction performance.

It is used in this project to learn patterns from historical retail transactions and estimate sales amounts based on the selected input features.

## 🌐 Streamlit Web Application

The project includes a Streamlit-based user interface where users can:

- Enter customer age and gender.
- Select region and city.
- Choose product category and product name.
- Enter quantity and unit price.
- Specify discount percentage.
- Select payment method.
- Generate predicted sales amounts.

## 📁 Project Structure

```text
Retail-Sales-Prediction/
│
├── retail_sales_dataset.csv
│
├── Retail_Sales_Prediction.ipynb
│
├── app.py
│
├── retail_sales_model.pkl
│
├── requirements.txt
│
└── README.md
The application will open in your default web browser.

## 📈 Model Evaluation Metrics

The following evaluation metrics are used to measure prediction performance:

Description 
| MAE | Measures average absolute prediction error
| MSE | Measures average squared prediction error
| RMSE | Measures prediction error in the target's original unit
| R² Score | Measures how well the model explains variation in the target variable

Actual evaluation results can be added after model training.

## 🚀 Future Improvements

- Implement additional regression algorithms for comparison.
- Perform hyperparameter tuning to improve model performance.
- Develop interactive sales analytics dashboards.
- Add sales forecasting based on daily, monthly, and yearly trends.
- Improve feature selection and model interpretability.
- Deploy the application to a cloud hosting platform.

## 👨‍💻 Author

Aayog Giri
