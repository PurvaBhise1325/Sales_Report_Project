
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Retail Sales Prediction",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"

monthly_file = PROCESSED_DIR / "monthly_sales.csv"
raw_file = RAW_DIR / "retail_sales_large.csv"
model_path = MODEL_DIR / "sales_prediction_model.pkl"
features_path = MODEL_DIR / "model_features.pkl"
results_file = PROCESSED_DIR / "actual_vs_predicted.csv"

# =====================================================
# DASHBOARD TITLE
# =====================================================

st.title("📊 Retail Sales Prediction Dashboard")

st.write(
    "Analyze retail sales and forecast future revenue."
)

st.divider()

# =====================================================
# CHECK REQUIRED FILES
# =====================================================

st.subheader("Checking Project Files")

required_files = [
    monthly_file,
    raw_file,
    model_path,
    features_path
]

missing_files = []

for file in required_files:

    if file.exists():
        st.success(f"Found: {file.name}")

    else:
        st.error(f"Missing file: {file}")
        missing_files.append(file)

if missing_files:
    st.warning(
        "Please check the missing files and their paths."
    )
    st.stop()

# =====================================================
# LOAD DATA AND MODEL
# =====================================================

try:

    with st.spinner("Loading project data..."):

        # Load monthly sales
        monthly_sales = pd.read_csv(monthly_file)

        # Load raw transaction data
        sales_data = pd.read_csv(raw_file)

        # Load trained model
        model = joblib.load(model_path)

        # Load model features
        features = joblib.load(features_path)

except Exception as e:

    st.error("Error while loading project files.")
    st.exception(e)
    st.stop()

# =====================================================
# VALIDATE DATA
# =====================================================

required_monthly_columns = [
    "Month",
    "Sales"
]

required_sales_columns = [
    "Sales",
    "Quantity",
    "Product",
    "Category"
]

for column in required_monthly_columns:

    if column not in monthly_sales.columns:

        st.error(
            f"Missing column '{column}' "
            "in monthly_sales.csv"
        )
        st.stop()

for column in required_sales_columns:

    if column not in sales_data.columns:

        st.error(
            f"Missing column '{column}' "
            "in retail_sales_large.csv"
        )
        st.stop()

if monthly_sales.empty:

    st.error("Monthly sales data is empty.")
    st.stop()

if sales_data.empty:

    st.error("Transaction data is empty.")
    st.stop()

# Convert Month column to datetime
monthly_sales["Month"] = pd.to_datetime(
    monthly_sales["Month"],
    errors="coerce"
)

monthly_sales = monthly_sales.dropna(
    subset=["Month", "Sales"]
)

monthly_sales = monthly_sales.sort_values(
    "Month"
)

if monthly_sales.empty:

    st.error(
        "No valid monthly sales records found."
    )
    st.stop()

st.success("All project files loaded successfully!")

# =====================================================
# DASHBOARD METRICS
# =====================================================

st.subheader("Sales Overview")

total_sales = sales_data["Sales"].sum()

total_quantity = sales_data["Quantity"].sum()

total_transactions = len(sales_data)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Revenue",
    f"₹{total_sales:,.0f}"
)

col2.metric(
    "Total Quantity Sold",
    f"{total_quantity:,.0f}"
)

col3.metric(
    "Total Transactions",
    f"{total_transactions:,}"
)

st.divider()

# =====================================================
# MONTHLY SALES TREND
# =====================================================

st.subheader("Monthly Sales Trend")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    monthly_sales["Month"],
    monthly_sales["Sales"],
    marker="o"
)

ax.set_xlabel("Month")
ax.set_ylabel("Sales")

ax.set_title("Monthly Sales Trend")

ax.grid(True)

plt.xticks(rotation=45)

plt.tight_layout()

st.pyplot(fig)

plt.close(fig)

# =====================================================
# SALES BY PRODUCT
# =====================================================

st.subheader("Sales by Product")

product_sales = (
    sales_data.groupby("Product")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

st.bar_chart(product_sales)

# =====================================================
# SALES BY CATEGORY
# =====================================================

st.subheader("Sales by Category")

category_sales = (
    sales_data.groupby("Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

st.bar_chart(category_sales)

st.divider()

# =====================================================
# ACTUAL VS PREDICTED SALES
# =====================================================

st.subheader("Actual vs Predicted Sales")

if results_file.exists():

    try:

        results = pd.read_csv(results_file)

        required_result_columns = [
            "Actual_Sales",
            "Predicted_Sales"
        ]

        if all(
            column in results.columns
            for column in required_result_columns
        ):

            chart_data = results[
                required_result_columns
            ]

            st.line_chart(chart_data)

        else:

            st.warning(
                "Actual vs predicted file is missing "
                "required columns."
            )

    except Exception as e:

        st.error(
            "Could not load actual vs predicted data."
        )

        st.exception(e)

else:

    st.info(
        "Actual vs predicted sales file "
        "is not available yet."
    )

# =====================================================
# NEXT MONTH SALES PREDICTION
# =====================================================

st.subheader("Next Month Sales Prediction")

if len(monthly_sales) < 2:

    st.warning(
        "At least 2 months of monthly sales data "
        "are required for next-month prediction."
    )

else:

    try:

        # Sort monthly sales
        monthly_sales = monthly_sales.sort_values(
            "Month"
        )

        # Get latest sales values
        last_month = monthly_sales[
            "Month"
        ].iloc[-1]

        last_sales = monthly_sales[
            "Sales"
        ].iloc[-1]

        previous_sales = monthly_sales[
            "Sales"
        ].iloc[-2]

        # Calculate next month
        next_month = (
            last_month
            + pd.DateOffset(months=1)
        )

        # Create prediction input
        next_month_data = pd.DataFrame({

            "Year": [
                next_month.year
            ],

            "Month_Number": [
                next_month.month
            ],

            "Previous_Month_Sales": [
                last_sales
            ],

            "Two_Months_Ago_Sales": [
                previous_sales
            ]

        })

        # Select model features
        next_month_data = next_month_data[
            features
        ]

        # Predict sales
        prediction = model.predict(
            next_month_data
        )[0]

        # Display prediction
        st.metric(
            label=(
                f"Predicted Sales for "
                f"{next_month.strftime('%B %Y')}"
            ),
            value=f"₹{prediction:,.2f}"
        )

    except Exception as e:

        st.error(
            "Unable to generate next-month prediction."
        )

        st.exception(e)

st.divider()

# =====================================================
# MONTHLY SALES DATA
# =====================================================

st.subheader("Monthly Sales Data")

st.dataframe(
    monthly_sales,
    use_container_width=True
)

# =====================================================
# RAW DATA PREVIEW
# =====================================================

st.subheader("Retail Transaction Data")

st.dataframe(
    sales_data.head(10),
    use_container_width=True
)

st.caption(
    "Retail Sales Prediction Project"
)
