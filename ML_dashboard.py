import streamlit as st
import pandas as pd
import altair as alt

# Importing ML libraries tools and tools section
from sklearn.model_selection import train_test_split
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, LogisticRegression
)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    r2_score, accuracy_score,
    classification_report, confusion_matrix
)
import seaborn as sns
import matplotlib.pyplot as plt


# File uploading funtion to do operation

def uploading_file():
    uploaded_file = st.file_uploader(
        "Upload your data file (CSV or Excel)",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:
        file_name = uploaded_file.name.lower()

        try:
            if file_name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)

            st.success(f"Successfully loaded {uploaded_file.name}")

            st.write("### Data Preview")
            st.dataframe(df, use_container_width=True)

            return df

        except Exception as e:
            st.error(f"Error loading file: {e}")
            return None
    return None


# Visualization Section to chooze which type pf visualization you want 


def visualization_section(df):
    st.subheader("📊 Data Visualization")

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=['number']).columns.tolist()

    x_axis = st.selectbox("Choose X-axis", df.columns)
    y_axis = st.selectbox("Choose Y-axis", numeric_cols)

    color = st.selectbox(
        "Choose legend/color column (optional)",
        ["None"] + categorical_cols
    )

    chart_type = st.radio("Choose Chart Type", ["Line", "Bar", "Scatter"])

    if st.button("Generate Chart"):


        # 📌 Create a filtered DataFrame ONLY with selected columns


        if color == "None":
            chart_df = df[[x_axis, y_axis]]
        else:
            chart_df = df[[x_axis, y_axis, color]]


        # 📌 Select chart type

        if chart_type == "Line":
            chart = alt.Chart(chart_df).mark_line(point=True)
        elif chart_type == "Bar":
            chart = alt.Chart(chart_df).mark_bar()
        else:
            chart = alt.Chart(chart_df).mark_circle(size=60)


        # 📌 To Encoding only selected features

        enc = chart.encode(
            x=x_axis,
            y=y_axis
        )

        if color != "None":
            enc = enc.encode(color=color)

        # 📌 to Display chart
        st.altair_chart(
            enc.properties(width=700, height=400),
            use_container_width=True
        )




# Regression section for regression model training
def regression_section(df):
    st.subheader("🤖 Regression Model Training")

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

    X_cols = st.multiselect("Select Feature Columns (X)", numeric_cols)
    y_col = st.selectbox("Select Target Column (y)", numeric_cols)

    model_choice = st.selectbox(
        "Choose Regression Algorithm",
        [
            "Linear Regression",
            "Decision Tree Regressor",
            "Random Forest Regressor",
            "Ridge Regression",
            "Lasso Regression",
            "KNN Regressor"
        ]
    )

    if st.button("Train Regression Model"):
        if len(X_cols) == 0:
            st.error("Please select at least one feature column.")
            return

        X = df[X_cols]
        y = df[y_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Model Selection
        if model_choice == "Linear Regression":
            model = LinearRegression()
        elif model_choice == "Decision Tree Regressor":
            model = DecisionTreeRegressor()
        elif model_choice == "Random Forest Regressor":
            model = RandomForestRegressor()
        elif model_choice == "Ridge Regression":
            model = Ridge()
        elif model_choice == "Lasso Regression":
            model = Lasso()
        else:
            model = KNeighborsRegressor()

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        st.success("Model trained successfully!")
        st.write(f"### 📈 R² Score: **{r2_score(y_test, y_pred):.4f}**")


# Classification section for classification model training
def classification_section(df):
    st.subheader("🧠 Classification Model Training")

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=['number']).columns.tolist()

    X_cols = st.multiselect("Select Feature Columns (X)", numeric_cols)
    y_col = st.selectbox("Select Target Column (y)", categorical_cols)

    model_choice = st.selectbox(
        "Choose Classification Algorithm",
        [
            "Logistic Regression",
            "Decision Tree Classifier",
            "Random Forest Classifier",
            "KNN Classifier",
            "Naive Bayes"
        ]
    )

    if st.button("Train Classification Model"):
        if len(X_cols) == 0:
            st.error("Please select at least one feature column.")
            return

        X = df[X_cols]
        y = df[y_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        if model_choice == "Logistic Regression":
            model = LogisticRegression()
        elif model_choice == "Decision Tree Classifier":
            model = DecisionTreeClassifier()
        elif model_choice == "Random Forest Classifier":
            model = RandomForestClassifier()
        elif model_choice == "KNN Classifier":
            model = KNeighborsClassifier()
        else:
            model = GaussianNB()

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        st.success("Classification model trained!")

        st.write(f"### 🎯 Accuracy: **{accuracy_score(y_test, y_pred):.4f}**")

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        st.write("### Confusion Matrix")

        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        st.pyplot(fig)

        st.write("### Classification Report")
        st.text(classification_report(y_test, y_pred))


# Main Dashboard UI using stremlit
st.set_page_config(page_title="ML Dashboard", layout="wide")
st.title("📊 Machine Learning Dashboard")

df = uploading_file()

if df is not None:
    st.markdown("### Choose Mode")
    mode = st.radio(
        "",
        ["Visualization", "Regression Training", "Classification Training"],
        horizontal=True
    )

    if mode == "Visualization":
        visualization_section(df)

    elif mode == "Regression Training":
        regression_section(df)

    else:
        classification_section(df)
