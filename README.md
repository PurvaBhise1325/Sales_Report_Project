
# Retail Sales Prediction Dashboard

## Project Overview
Retail Sales Prediction is a data analysis and machine learning project that helps analyze retail sales performance and forecast future sales. The project provides an interactive dashboard built using Streamlit to visualize sales trends and business insights.

## Features
- Analyze total revenue, quantity sold, and transactions.
- Visualize monthly sales trends.
- Analyze sales by product and category.
- Compare actual sales with predicted sales.
- Forecast next-month sales using a machine learning model.
- Interactive dashboard for exploring sales data.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib

## Project Structure
```text
Retail_Sales_Project/
│
├── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── outputs/
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/PurvaBhise1325/Sales_Report_Project.git
```

### 2. Navigate to the project folder
```bash
cd Sales_Report_Project
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application
```bash
python -m streamlit run app.py
```

The dashboard will open in your browser at:
http://localhost:8501

## Machine Learning
The project uses historical monthly sales data to predict next-month sales.

The model uses features such as:
- Year
- Month
- Previous month's sales
- Sales from two months ago

## Dashboard
The dashboard displays:
- Sales overview
- Monthly sales trend
- Product-wise sales
- Category-wise sales
- Actual vs. predicted sales
- Next-month sales prediction

## Author
Purva Chandrakant Bhise

GitHub: https://github.com/PurvaBhise1325
