
# Import joblib to load saved machine learning objects
import joblib

# Import libraries for charts
import matplotlib.pyplot as plt
import seaborn as sns

# Import required libraries
import streamlit as st
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# 2. SESSION STATE
# --------------------------------------------------

# Store customer input and CSV report between reruns
if "customer_input" not in st.session_state:
    st.session_state.customer_input = None

if "csv_report" not in st.session_state:
    st.session_state.csv_report = None


# --------------------------------------------------
# 3. PROJECT PATHS
# --------------------------------------------------

# Get the main project folder path
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Model paths
MODEL_PATH = BASE_DIR / "models" / "final_model.pkl"
ENCODER_PATH = BASE_DIR / "models" / "encoder.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"


# --------------------------------------------------
# 4. LOAD DATASET
# --------------------------------------------------

# Check whether the dataset exists
if not DATA_PATH.exists():
    st.error("Dataset not found. Please check the data folder.")
    st.stop()

# Read the dataset
data = pd.read_csv(DATA_PATH)

# Convert TotalCharges into numeric format
data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"],
    errors="coerce"
)

# Remove missing values
data = data.dropna().reset_index(drop=True)


# --------------------------------------------------
# 5. LOAD TRAINED MODEL AND PREPROCESSING OBJECTS
# --------------------------------------------------

# Check whether all model files exist
required_files = [MODEL_PATH, ENCODER_PATH, SCALER_PATH]

for file_path in required_files:
    if not file_path.exists():
        st.error(f"Required model file not found: {file_path.name}")
        st.stop()

# Load saved objects
final_model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)
scaler = joblib.load(SCALER_PATH)


# --------------------------------------------------
# 6. SIDEBAR NAVIGATION
# --------------------------------------------------


# --------------------------------------------------
# SIDEBAR STYLING
# --------------------------------------------------

# Apply custom styling to the sidebar
st.markdown("""
    <style>

    /* Sidebar background */
    section[data-testid="stSidebar"] {
        background-color: #F1F5F9;
    }

    /* Sidebar heading */
    section[data-testid="stSidebar"] h1 {
        color: #1E3A5F;
        font-weight: 800;
    }

    /* Navigation option styling */
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background-color: #FFFFFF;
        border: 1px solid #DCE3EC;
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 8px;
    }

    /* Navigation text */
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        color: #334155;
        font-weight: 600;
    }

    </style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

# Display sidebar heading
st.sidebar.title("📊 Churn Analytics")

# Display navigation options
page = st.sidebar.radio(
    "Navigate to",
    ["Dashboard", "Churn Prediction", "About Project"]
)

# ==================================================
# 7. DASHBOARD PAGE
# ==================================================

if page == "Dashboard":

    st.title("Customer Analytics Dashboard")

    st.write(
        "Understand customer behavior and churn patterns."
    )

    # Calculate customer statistics
    total_customers = len(data)

    churned_customers = (
        data["Churn"] == "Yes"
    ).sum()

    stayed_customers = (
        data["Churn"] == "No"
    ).sum()

    churn_rate = (
        churned_customers / total_customers
    ) * 100

    # Display dashboard metrics
    
    # --------------------------------------------------
    # PROFESSIONAL DASHBOARD KPI CARDS
    # --------------------------------------------------

    # Add custom CSS to style the metric cards
    
    st.markdown("""
        <style>

        /* KPI card background */
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            padding: 20px;
            border-radius: 14px;
            box-shadow: 0px 2px 8px rgba(0, 0, 0, 0.05);
        }

        /* KPI labels - strong visible colour */
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] label p,
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] p {
            color: #1D4ED8 !important;
            -webkit-text-fill-color: #1D4ED8 !important;
            font-size: 16px !important;
            font-weight: 800 !important;
            opacity: 1 !important;
        }

        /* KPI numbers */
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] div {
            color: #0F172A !important;
            -webkit-text-fill-color: #0F172A !important;
            font-size: 30px !important;
            font-weight: 800 !important;
            opacity: 1 !important;
        }


        </style>
    """, unsafe_allow_html=True)


    # Display four KPI cards in one row
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", total_customers)
    col2.metric("Churned Customers", churned_customers)
    col3.metric("Stayed Customers", stayed_customers)
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")


    
    # --------------------------------------------------
    # PROFESSIONAL CHART STYLING
    # --------------------------------------------------

    # Set a consistent style for all dashboard charts
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        palette="Set2"
    )

    # Set default chart font sizes
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"



    # --------------------------------------------------
    # DASHBOARD FILTERS
    # --------------------------------------------------

    st.subheader("Filter Dashboard")

    # Create a separate copy for dashboard analysis
    dashboard_data = data.copy()

    # Create two filter columns
    filter_col1, filter_col2 = st.columns(2)

    # Contract type filter
    with filter_col1:

        contract_options = sorted(data["Contract"].unique())

        selected_contracts = st.multiselect(
            "Select Contract Type",
            options=contract_options,
            default=contract_options
        )

    # Internet service filter
    with filter_col2:

        internet_options = sorted(data["InternetService"].unique())

        selected_internet = st.multiselect(
            "Select Internet Service",
            options=internet_options,
            default=internet_options
        )

    # Apply selected filters
    # If all options are cleared, show all categories again
    if not selected_contracts:
        selected_contracts = contract_options

    if not selected_internet:
        selected_internet = internet_options

    dashboard_data = dashboard_data[
        (dashboard_data["Contract"].isin(selected_contracts)) &
        (dashboard_data["InternetService"].isin(selected_internet))
    ].copy()

    # Display filtered customer count
    st.caption(
        f"Showing {len(dashboard_data):,} customers based on selected filters."
    )


    # --------------------------------------------------
    # FIRST ROW OF CHARTS
    # --------------------------------------------------

    chart_col1, chart_col2 = st.columns(2)


    # Chart 1: Customer churn distribution
    with chart_col1:

        st.subheader("Customer Churn Distribution")

        # Calculate customer counts
        churn_counts = dashboard_data["Churn"].value_counts().reindex(
            ["No", "Yes"],
            fill_value=0
        )

        # Create chart
        fig1, ax1 = plt.subplots(figsize=(6, 4))

        # Create bars
        bars = ax1.bar(
            churn_counts.index,
            churn_counts.values,
            color=["#365F91", "#D96C5F"],
            width=0.55
        )

        # Display counts above bars
        ax1.bar_label(
            bars,
            fmt="%d",
            padding=5,
            fontsize=10,
            fontweight="bold"
        )

        # Add title and labels
        ax1.set_title("Churn: Yes vs No", pad=15)
        ax1.set_xlabel("Customer Churn")
        ax1.set_ylabel("Number of Customers")

        # Format chart
        ax1.grid(axis="y", linestyle="--", alpha=0.3)
        ax1.set_axisbelow(True)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.set_ylim(0, max(churn_counts.max(), 1) * 1.15)

        # Display chart
        st.pyplot(fig1)
        plt.close(fig1)


    # Chart 2: Churn by contract type
    with chart_col2:

        st.subheader("Churn by Contract Type")

        # Calculate churn percentages
        contract_churn = pd.crosstab(
            dashboard_data["Contract"],
            dashboard_data["Churn"],
            normalize="index"
        ) * 100

        # Keep both churn categories
        contract_churn = contract_churn.reindex(
            columns=["No", "Yes"],
            fill_value=0
        )

        # Create chart
        fig2, ax2 = plt.subplots(figsize=(7, 4))

        contract_churn.plot(
            kind="bar",
            stacked=True,
            ax=ax2,
            color=["#287C78", "#C45A52"],
            width=0.6
        )

        # Add percentage labels
        for container in ax2.containers:

            labels = [
                f"{bar.get_height():.1f}%" if bar.get_height() >= 5 else ""
                for bar in container
            ]

            ax2.bar_label(
                container,
                labels=labels,
                label_type="center",
                fontsize=9,
                color="white",
                fontweight="bold"
            )

        # Add title and labels
        ax2.set_title("Churn Percentage by Contract", pad=15)
        ax2.set_xlabel("Contract Type")
        ax2.set_ylabel("Percentage of Customers")

        # Format chart
        ax2.set_ylim(0, 100)
        ax2.legend(title="Customer Status")
        ax2.grid(axis="y", linestyle="--", alpha=0.3)
        ax2.set_axisbelow(True)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        plt.xticks(rotation=0)

        # Display chart
        st.pyplot(fig2)
        plt.close(fig2)


    # --------------------------------------------------
    # SECOND ROW OF CHARTS
    # --------------------------------------------------

    chart_col3, chart_col4 = st.columns(2)


    # Chart 3: Churn by payment method
    with chart_col3:

        st.subheader("Churn by Payment Method")

        # Calculate churn percentages
        payment_churn = pd.crosstab(
            dashboard_data["PaymentMethod"],
            dashboard_data["Churn"],
            normalize="index"
        ) * 100

        # Keep both churn categories
        payment_churn = payment_churn.reindex(
            columns=["No", "Yes"],
            fill_value=0
        )

        # Create chart
        fig3, ax3 = plt.subplots(figsize=(7, 4))

        payment_churn.plot(
            kind="bar",
            stacked=True,
            ax=ax3,
            color=["#344E73", "#8064A2"],
            width=0.6
        )

        # Add percentage labels
        for container in ax3.containers:

            labels = [
                f"{bar.get_height():.1f}%" if bar.get_height() >= 5 else ""
                for bar in container
            ]

            ax3.bar_label(
                container,
                labels=labels,
                label_type="center",
                fontsize=8,
                color="white",
                fontweight="bold"
            )

        # Add title and labels
        ax3.set_title("Churn Percentage by Payment Method", pad=15)
        ax3.set_xlabel("Payment Method")
        ax3.set_ylabel("Percentage of Customers")

        # Format chart
        ax3.set_ylim(0, 100)
        ax3.legend(title="Customer Status")
        ax3.grid(axis="y", linestyle="--", alpha=0.3)
        ax3.set_axisbelow(True)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)

        plt.xticks(rotation=25, ha="right")

        # Display chart
        st.pyplot(fig3)
        plt.close(fig3)


    # Chart 4: Churn by internet service
    with chart_col4:

        st.subheader("Churn by Internet Service")

        # Calculate churn percentages
        internet_churn = pd.crosstab(
            dashboard_data["InternetService"],
            dashboard_data["Churn"],
            normalize="index"
        ) * 100

        # Keep both churn categories
        internet_churn = internet_churn.reindex(
            columns=["No", "Yes"],
            fill_value=0
        )

        # Create chart
        fig4, ax4 = plt.subplots(figsize=(7, 4))

        internet_churn.plot(
            kind="bar",
            stacked=True,
            ax=ax4,
            color=["#3F7D58", "#C76D3A"],
            width=0.6
        )

        # Add percentage labels
        for container in ax4.containers:

            labels = [
                f"{bar.get_height():.1f}%" if bar.get_height() >= 5 else ""
                for bar in container
            ]

            ax4.bar_label(
                container,
                labels=labels,
                label_type="center",
                fontsize=9,
                color="white",
                fontweight="bold"
            )

        # Add title and labels
        ax4.set_title("Churn Percentage by Internet Service", pad=15)
        ax4.set_xlabel("Internet Service")
        ax4.set_ylabel("Percentage of Customers")

        # Format chart
        ax4.set_ylim(0, 100)
        ax4.legend(title="Customer Status")
        ax4.grid(axis="y", linestyle="--", alpha=0.3)
        ax4.set_axisbelow(True)
        ax4.spines["top"].set_visible(False)
        ax4.spines["right"].set_visible(False)

        plt.xticks(rotation=0)

        # Display chart
        st.pyplot(fig4)
        plt.close(fig4)


    # --------------------------------------------------
    # THIRD ROW OF CHARTS
    # --------------------------------------------------

    chart_col5, chart_col6 = st.columns(2)


    # Chart 5: Churn by tenure
    with chart_col5:

        st.subheader("Customer Churn by Tenure")

        # Divide filtered customers into tenure groups
        dashboard_data["TenureGroup"] = pd.cut(
            dashboard_data["tenure"],
            bins=[0, 12, 36, 72],
            labels=["New", "Medium", "Long-term"],
            include_lowest=True
        )

        # Calculate churn percentages
        tenure_churn = pd.crosstab(
            dashboard_data["TenureGroup"],
            dashboard_data["Churn"],
            normalize="index"
        ) * 100

        # Keep correct group order and both churn categories
        tenure_churn = tenure_churn.reindex(
            index=["New", "Medium", "Long-term"],
            columns=["No", "Yes"],
            fill_value=0
        )

        # Create chart
        fig5, ax5 = plt.subplots(figsize=(7, 4))

        tenure_churn.plot(
            kind="bar",
            stacked=True,
            ax=ax5,
            color=["#365F91", "#925B78"],
            width=0.6
        )

        # Add percentage labels
        for container in ax5.containers:

            labels = [
                f"{bar.get_height():.1f}%" if bar.get_height() >= 5 else ""
                for bar in container
            ]

            ax5.bar_label(
                container,
                labels=labels,
                label_type="center",
                fontsize=9,
                color="white",
                fontweight="bold"
            )

        # Add title and labels
        ax5.set_title("Churn Percentage by Tenure Group", pad=15)
        ax5.set_xlabel("Customer Tenure")
        ax5.set_ylabel("Percentage of Customers")

        # Format chart
        ax5.set_ylim(0, 100)
        ax5.legend(title="Customer Status")
        ax5.grid(axis="y", linestyle="--", alpha=0.3)
        ax5.set_axisbelow(True)
        ax5.spines["top"].set_visible(False)
        ax5.spines["right"].set_visible(False)

        plt.xticks(rotation=0)

        # Display chart
        st.pyplot(fig5)
        plt.close(fig5)


    # Chart 6: Monthly charges vs churn
    with chart_col6:

        st.subheader("Monthly Charges vs Churn")

        # Create chart
        fig6, ax6 = plt.subplots(figsize=(7, 4))

        # Compare monthly charges for filtered customers
        sns.boxplot(
            data=dashboard_data,
            x="Churn",
            y="MonthlyCharges",
            order=["No", "Yes"],
            palette={
                "No": "#4C78A8",
                "Yes": "#D9825B"
            },
            ax=ax6
        )

        # Add title and labels
        ax6.set_title("Monthly Charges Distribution by Churn", pad=15)
        ax6.set_xlabel("Customer Churn")
        ax6.set_ylabel("Monthly Charges")

        # Format chart
        ax6.grid(axis="y", linestyle="--", alpha=0.3)
        ax6.set_axisbelow(True)
        ax6.spines["top"].set_visible(False)
        ax6.spines["right"].set_visible(False)

        # Display chart
        st.pyplot(fig6)
        plt.close(fig6)


# ==================================================
# 8. CHURN PREDICTION PAGE
# ==================================================

elif page == "Churn Prediction":


    # --------------------------------------------------
    # 1. PAGE TITLE AND PROFESSIONAL STYLING
    # --------------------------------------------------

    st.markdown("""
        <style>

        /* Main application background */
        .stApp {
            background-color: #F1F5F9 !important;
        }

        /* Page heading */
        .prediction-title {
            color: #17365D !important;
            font-size: 32px;
            font-weight: 800;
            margin-bottom: 5px;
        }

        /* Page description */
        .prediction-subtitle {
            color: #475569 !important;
            font-size: 15px;
            margin-bottom: 25px;
        }

        /* Customer form */
        div[data-testid="stForm"] {
            background-color: #FFFFFF !important;
            padding: 25px;
            border: 1px solid #D9E2EC;
            border-radius: 14px;
        }

        /* Section headings */
        div[data-testid="stForm"] h2,
        div[data-testid="stForm"] h3 {
            color: #17365D !important;
            font-weight: 800 !important;
        }

        /* Input labels */
        div[data-testid="stForm"] label,
        div[data-testid="stForm"] label p {
            color: #334155 !important;
            font-weight: 700 !important;
        }

        /* Dropdown box */
        div[data-testid="stForm"] [data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
        }

        /* Selected dropdown value */
        div[data-testid="stForm"] [data-baseweb="select"] span {
            color: #1E293B !important;
            -webkit-text-fill-color: #1E293B !important;
        }

        /* Dropdown input text */
        div[data-testid="stForm"] input {
            color: #1E293B !important;
            -webkit-text-fill-color: #1E293B !important;
        }

        /* Dropdown menu */
        div[role="listbox"] {
            background-color: #FFFFFF !important;
        }

        /* Dropdown options */
        div[role="option"] {
            color: #1E293B !important;
            background-color: #FFFFFF !important;
        }

        /* Number input */
        div[data-testid="stForm"] [data-testid="stNumberInput"] input {
            background-color: #FFFFFF !important;
            color: #1E293B !important;
            -webkit-text-fill-color: #1E293B !important;
        }

        /* Submit button */
        div[data-testid="stForm"] button {
            background-color: #17365D !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            border-radius: 8px !important;
            border: none !important;
        }

        div[data-testid="stForm"] button:hover {
            background-color: #287C78 !important;
            color: #FFFFFF !important;
        }

        </style>

        <div class="prediction-title">
            Customer Churn Prediction
        </div>

        <div class="prediction-subtitle">
            Analyze customer information and identify potential churn risk.
        </div>

    """, unsafe_allow_html=True)



    # --------------------------------------------------
    # 2. SESSION STATE
    # --------------------------------------------------

    # Initialize session state if it does not already exist
    if "customer_input" not in st.session_state:
        st.session_state.customer_input = None

    if "csv_report" not in st.session_state:
        st.session_state.csv_report = None


    # --------------------------------------------------
    # 2. SESSION STATE
    # --------------------------------------------------

    # Initialize session state if it does not already exist
    if "customer_input" not in st.session_state:
        st.session_state.customer_input = None

    if "csv_report" not in st.session_state:
        st.session_state.csv_report = None
    # --------------------------------------------------
    # 2. CUSTOMER DETAILS FORM
    # --------------------------------------------------

    with st.form("customer_details_form"):

        # Divide the form into two columns
        col1, col2 = st.columns(2)

        # Personal information
        with col1:

            st.subheader("Personal Information")

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"]
            )

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=1,
                max_value=72,
                value=12
            )

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        # Service information
        with col2:

            st.subheader("Service Information")

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        # Billing information
        st.divider()

        st.subheader("Billing Information")

        bill_col1, bill_col2 = st.columns(2)

        with bill_col1:

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

        with bill_col2:

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        # Submit button
        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    # --------------------------------------------------
    # 3. VALIDATE AND SAVE CUSTOMER DETAILS
    # --------------------------------------------------

    if submitted:

        # Clear previous prediction and report
        st.session_state.customer_input = None
        st.session_state.csv_report = None

        # Check whether internet-related services are valid
        if internet_service == "No" and (
            online_security != "No internet service"
            or online_backup != "No internet service"
            or device_protection != "No internet service"
            or tech_support != "No internet service"
            or streaming_tv != "No internet service"
            or streaming_movies != "No internet service"
        ):

            st.error(
                "Invalid details! If Internet Service is No, "
                "select 'No internet service' for all related services."
            )

        else:

            # Create a DataFrame with customer information
            input_data = pd.DataFrame({

                "gender": [gender],
                "SeniorCitizen": [senior_citizen],
                "Partner": [partner],
                "Dependents": [dependents],
                "tenure": [tenure],
                "PhoneService": [phone_service],
                "MultipleLines": [multiple_lines],
                "InternetService": [internet_service],
                "OnlineSecurity": [online_security],
                "OnlineBackup": [online_backup],
                "DeviceProtection": [device_protection],
                "TechSupport": [tech_support],
                "StreamingTV": [streaming_tv],
                "StreamingMovies": [streaming_movies],
                "Contract": [contract],
                "PaperlessBilling": [paperless_billing],
                "PaymentMethod": [payment_method],
                "MonthlyCharges": [monthly_charges],
                "TotalCharges": [total_charges]

            })

            # Save valid customer information
            st.session_state.customer_input = input_data

            st.success("Customer details submitted successfully!")

    # --------------------------------------------------
    # 4. PROCESS CUSTOMER PREDICTION
    # --------------------------------------------------

    if st.session_state.customer_input is not None:

        input_data = st.session_state.customer_input

        # Identify numerical columns
        numerical_columns = [
            "SeniorCitizen",
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]

        # Identify categorical columns
        categorical_columns = [
            "gender",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod"
        ]

        # Scale numerical features
        scaled_values = scaler.transform(
            input_data[numerical_columns]
        )

        scaled_df = pd.DataFrame(
            scaled_values,
            columns=numerical_columns
        )

        # Encode categorical features
        encoded_values = encoder.transform(
            input_data[categorical_columns]
        )

        encoded_df = pd.DataFrame(
            encoded_values,
            columns=encoder.get_feature_names_out(
                categorical_columns
            )
        )

        # Combine numerical and categorical features
        final_input = pd.concat(
            [scaled_df, encoded_df],
            axis=1
        )

        # Predict customer churn
        prediction = final_model.predict(final_input)

        # Calculate prediction probabilities
        probabilities = final_model.predict_proba(final_input)

        # Find the probability column for churn = Yes
        churn_index = list(final_model.classes_).index("Yes")

        churn_probability = probabilities[0][churn_index] * 100

        # Calculate stay probability
        stay_probability = 100 - churn_probability

        # --------------------------------------------------
        # 5. CUSTOMER DETAILS SUMMARY
        # --------------------------------------------------

        contract_value = input_data["Contract"].iloc[0]
        tenure_value = input_data["tenure"].iloc[0]
        internet_value = input_data["InternetService"].iloc[0]
        payment_value = input_data["PaymentMethod"].iloc[0]
        monthly_value = input_data["MonthlyCharges"].iloc[0]
        total_value = input_data["TotalCharges"].iloc[0]
        security_value = input_data["OnlineSecurity"].iloc[0]

        st.divider()

        st.subheader("Customer Details Summary")

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        with summary_col1:

            st.write("**Contract:**", contract_value)
            st.write("**Tenure:**", f"{tenure_value} months")

        with summary_col2:

            st.write("**Internet Service:**", internet_value)
            st.write("**Payment Method:**", payment_value)

        with summary_col3:

            st.write(
                "**Monthly Charges:**",
                f"₹{monthly_value:.2f}"
            )

            st.write(
                "**Total Charges:**",
                f"₹{total_value:.2f}"
            )

        # --------------------------------------------------
        # 6. DISPLAY PREDICTION RESULTS
        # --------------------------------------------------

        st.divider()

        st.subheader("Prediction Result")

        # Classify customer risk using project probability bands
        if churn_probability < 30:

            risk_level = "Low Risk"

            st.success(
                "Low Risk: Customer is less likely to churn."
            )

        elif churn_probability < 60:

            risk_level = "Medium Risk"

            st.warning(
                "Medium Risk: Customer may churn."
            )

        else:

            risk_level = "High Risk"

            st.error(
                "High Risk: Customer is more likely to churn."
            )

        # Display churn and stay probabilities
        prob_col1, prob_col2 = st.columns(2)

        with prob_col1:

            st.metric(
                "Churn Probability",
                f"{churn_probability:.2f}%"
            )

        with prob_col2:

            st.metric(
                "Stay Probability",
                f"{stay_probability:.2f}%"
            )

        # Display the model's predicted class
        st.write(
            "**Model Prediction:**",
            prediction[0]
        )

        # --------------------------------------------------
        # 7. RETENTION RECOMMENDATIONS
        # --------------------------------------------------

        st.divider()

        st.subheader("Suggested Retention Actions")

        recommendations = []

        # Check contract type
        if contract_value == "Month-to-month":

            recommendations.append(
                "Offer a one-year or two-year contract."
            )

        # Check payment method
        if payment_value == "Electronic check":

            recommendations.append(
                "Encourage the customer to use automatic payments."
            )

        # Check customer tenure
        if tenure_value <= 12:

            recommendations.append(
                "Provide onboarding support to the new customer."
            )

        # Check online security service
        if security_value == "No":

            recommendations.append(
                "Explain the benefits of the online security service."
            )

        # Display recommendations
        if recommendations:

            for recommendation in recommendations:

                st.write("•", recommendation)

        else:

            st.write(
                "Continue providing good customer service "
                "to maintain customer satisfaction."
            )

        # --------------------------------------------------
        # 8. CREATE AND DOWNLOAD CSV REPORT
        # --------------------------------------------------

        report_data = input_data.copy()

        report_data["Churn Probability"] = round(
            churn_probability, 2
        )

        report_data["Stay Probability"] = round(
            stay_probability, 2
        )

        report_data["Risk Level"] = risk_level

        report_data["Model Prediction"] = prediction[0]

        # Convert report into CSV format
        st.session_state.csv_report = report_data.to_csv(
            index=False
        )

        st.divider()

        st.subheader("Download Prediction Report")

        st.download_button(
            label="Download Prediction Report",
            data=st.session_state.csv_report,
            file_name="customer_churn_report.csv",
            mime="text/csv",
            use_container_width=True
        )

        # Important project note
        st.caption(
            "Note: Predictions are estimates from the trained "
            "machine learning model, not guarantees. "
            "Risk levels use illustrative project thresholds."
        )


# ==================================================
# 13. ABOUT PROJECT PAGE
# ==================================================

elif page == "About Project":

    # Project title
    st.title("About Customer Churn Prediction")

    st.write(
        "This project analyzes customer behavior using "
        "data analysis and machine learning to predict "
        "whether a customer is likely to leave a company."
    )

    # Project overview
    st.subheader("Project Overview")

    st.write(
        "The application provides an analytics dashboard, "
        "customer churn prediction, and retention recommendations."
    )

    # Dataset information
    st.subheader("Dataset Information")

    st.write("Dataset: IBM Telco Customer Churn")
    st.write("Total Records: 7,032 customers")
    st.write("Total Features: 19 input features")
    st.write("Target Variable: Churn")

    # Technologies used
    st.subheader("Technologies Used")

    st.write(
        "- Python\n"
        "- Pandas and NumPy\n"
        "- Matplotlib and Seaborn\n"
        "- Scikit-learn\n"
        "- Streamlit\n"
        "- Joblib"
    )

    # Machine learning model
    st.subheader("Machine Learning Model")

    st.write(
        "Selected Model: Scaled Logistic Regression"
    )

    st.write(
        "The model uses One-Hot Encoding for categorical "
        "features and Standard Scaling for numerical features."
    )

    # Model performance
    st.subheader("Model Performance")

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

    metric_col1.metric("Accuracy", "80.38%")
    metric_col2.metric("Precision", "64.85%")
    metric_col3.metric("Recall", "57.22%")
    metric_col4.metric("F1 Score", "60.80%")

    st.caption(
        "Metrics are from the held-out test dataset. "
        "Actual performance may vary on new customer data."
    )
