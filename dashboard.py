import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
)

# -------------------------
# Custom CSS Styling
# -------------------------
st.markdown("""
    <style>
    html, body {
        font-family: 'Poppins', sans-serif;
        background: linear-gradient(to right, #e0f7fa, #fce4ec);
    }
    h1, h2, h3 {
        color: #2c3e50;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #f8bbd0;
        border-radius: 12px;
        padding: 12px;
        margin-right: 8px;
        font-weight: 600;
        color: #4a148c;
        transition: all 0.3s ease;
    }
    .stTabs [aria-selected="true"] {
        background-color: #4a148c;
        color: white;
        transform: scale(1.05);
    }
    div[data-testid="metric-container"] {
        background: linear-gradient(to right, #fff3e0, #ffe0b2);
        border: 1px solid #ffcc80;
        padding: 12px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }
    section[data-testid="stContainer"] {
        border: 1px solid #ce93d8;
        border-radius: 16px;
        padding: 24px;
        background-color: #ffffff;
        box-shadow: 0 6px 18px rgba(0,0,0,0.05);
        margin-top: 24px;
    }
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# -------------------------
# Sidebar - Filters & Info
# -------------------------
st.sidebar.title("🔧 Controls")

@st.cache_data
def load_data():
    with st.spinner('Loading data...'):
        df = pd.read_csv("weatherAUS.csv")
        df = df.dropna(subset=["RainTomorrow"])
    return df

df = load_data()

locations = df["Location"].dropna().unique()
selected_location = st.sidebar.selectbox("Select Location", options=sorted(locations))
df = df[df["Location"] == selected_location]

with st.sidebar.expander("ℹ️ About"):
    st.write("""
        This dashboard lets you explore weather patterns and predict rainfall using machine learning.
        Built with ❤️ using Streamlit, Plotly, and scikit-learn.
    """)

# -------------------------
# App Layout
# -------------------------
st.set_page_config(page_title="Weather Dashboard", layout="wide")
st.title("🌦️ **Rainfall Prediction**")
st.markdown("A vibrant dashboard for exploring the Australian weather dataset and predicting **Rain Tomorrow**.")

tabs = st.tabs(["📊 Overview", "📈 Visualizations", "📏 Evaluation Metrics", "🤖 Prediction Model"])

# -------------------------
# Tab 1 - Overview
# -------------------------
with tabs[0]:
    st.header("Dataset Overview")
    st.write(df.head(20))
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Rows", df.shape[0])
    with col2:
        st.metric("Total Columns", df.shape[1])

    st.subheader("Missing Values")
    st.write(df.isnull().sum().sort_values(ascending=False).head(10))

# -------------------------
# Tab 2 - Visualizations
# -------------------------
with tabs[1]:
    st.header("Explore the Data")

    col1, col2 = st.columns(2)
    with col1:
        feature = st.selectbox("Select a Feature", ["Rainfall", "Humidity3pm", "MaxTemp", "MinTemp"])
        fig = px.histogram(df, x=feature, nbins=30, title=f"Distribution of {feature}",
                           color_discrete_sequence=["#ff6f61"])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.scatter(df, x="MaxTemp", y="Humidity3pm", color="RainTomorrow",
                          title="MaxTemp vs Humidity3pm", opacity=0.6,
                          color_discrete_map={"Yes": "#1f77b4", "No": "#ffb347"})
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Correlation Heatmap")
    corr = df[["Rainfall", "Humidity3pm", "MaxTemp", "MinTemp"]].corr()
    fig3 = px.imshow(corr, text_auto=True, color_continuous_scale="YlGnBu", title="Feature Correlations")
    st.plotly_chart(fig3, use_container_width=True)

# -------------------------
# Tab 3 - Evaluation Metrics
# -------------------------
with tabs[2]:
    st.header("Model Evaluation Metrics 📏")

    df_ml = df[["Rainfall", "Humidity3pm", "MaxTemp", "MinTemp", "RainTomorrow"]].dropna()
    X = df_ml.drop("RainTomorrow", axis=1)
    y = df_ml["RainTomorrow"].map({"Yes": 1, "No": 0})

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # ---- Metrics ----
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Accuracy", f"{accuracy_score(y_test, y_pred)*100:.2f}%")
    with col2: st.metric("Precision", f"{precision_score(y_test, y_pred)*100:.2f}%")
    with col3: st.metric("Recall", f"{recall_score(y_test, y_pred)*100:.2f}%")
    with col4: st.metric("F1 Score", f"{f1_score(y_test, y_pred)*100:.2f}%")

    # ---- Confusion Matrix ----
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig4 = px.imshow(cm, text_auto=True, title="Confusion Matrix",
                     labels=dict(x="Predicted", y="Actual"),
                     color_continuous_scale="Oranges")
    st.plotly_chart(fig4, use_container_width=True)

    # ---- Classification Report ----
    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, target_names=["No Rain", "Rain"], output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose())

    # ---- ROC Curve ----
    st.subheader("ROC Curve")
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic")
    ax.legend(loc="lower right")
    st.pyplot(fig)

# -------------------------
# Tab 4 - Prediction Model
# -------------------------
with tabs[3]:
    st.header("Try Your Own Prediction 🌤️")

    df_ml = df[["Rainfall", "Humidity3pm", "MaxTemp", "MinTemp", "RainTomorrow"]].dropna()
    X = df_ml.drop("RainTomorrow", axis=1)
    y = df_ml["RainTomorrow"].map({"Yes": 1, "No": 0})

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            rainfall = st.slider("Rainfall (mm)", 0.0, 100.0, 5.0)
            humidity = st.slider("Humidity at 3pm (%)", 0, 100, 50)
        with col2:
            temp_max = st.slider("Max Temp (°C)", 0.0, 50.0, 25.0)
            temp_min = st.slider("Min Temp (°C)", 0.0, 30.0, 15.0)
        submitted = st.form_submit_button("Predict 🌤️")

    if submitted:
        user_input = pd.DataFrame([[rainfall, humidity, temp_max, temp_min]],
                                  columns=["Rainfall", "Humidity3pm", "MaxTemp", "MinTemp"])
        prediction = model.predict(user_input)[0]
        if prediction == 1:
            st.success("🌧️ **Rain is likely tomorrow!**\nPack your umbrella ☔")
            st.balloons()
        else:
            st.info("☀️ **No rain expected tomorrow.**\nEnjoy the sunshine 🌞")
