
from pathlib import Path
from io import BytesIO

import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score


# Page settings
st.set_page_config(
    page_title="HumanError AI",
    page_icon="🔐",
    layout="centered"
)

# Simple page styling
st.markdown("""
<style>
    .main {
        max-width: 900px;
        padding-top: 2rem;
    }
    .stButton > button {
        width: 100%;
        border-radius: 10px;
        min-height: 45px;
        font-weight: bold;
    }
    .result-card {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #777;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)


# Main title
st.title("🔐 HumanError AI")
st.subheader("Cybersecurity Policy Assistant")

st.write(
    "Enter a workplace situation and let AI predict "
    "which company security policy topic it relates to."
)

st.info(
    "Classroom prototype using synthetic practice data. "
    "It does not replace company security policies."
)


# Locate the CSV in the same folder as this file
DATA_FILE = Path(__file__).resolve().parent / "data.csv"

REQUIRED_COLUMNS = [
    "record_id",
    "employee_question",
    "policy_topic"
]

EXPECTED_TOPICS = [
    "Account Access",
    "Data Handling",
    "Device Security",
    "Physical Security",
    "Incident Reporting"
]


# Validate the dataset
def validate_dataset(data):

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    if data.empty:
        raise ValueError("The CSV file has no records.")

    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError(
            "The dataset contains missing values."
        )

    # Check that text columns contain text
    for column in ["employee_question", "policy_topic"]:
        if not data[column].map(
            lambda value: isinstance(value, str)
        ).all():
            raise ValueError(
                column + " must contain text values."
            )

        data[column] = data[column].str.strip()

        if (data[column] == "").any():
            raise ValueError(
                column + " contains blank values."
            )

    # Check record IDs
    ids = pd.to_numeric(
        data["record_id"],
        errors="coerce"
    )

    if ids.isna().any():
        raise ValueError(
            "Record IDs must be numbers."
        )

    if (ids % 1 != 0).any():
        raise ValueError(
            "Record IDs must be whole numbers."
        )

    if ids.duplicated().any():
        raise ValueError(
            "Record IDs must be unique."
        )

    # Check for duplicate questions
    questions = data["employee_question"].str.lower()

    if questions.duplicated().any():
        raise ValueError(
            "The dataset contains duplicate questions."
        )

    # Check the available categories
    topics = set(data["policy_topic"].unique())

    if topics != set(EXPECTED_TOPICS):
        raise ValueError(
            "The dataset must contain the five expected "
            "policy topics."
        )

    counts = data["policy_topic"].value_counts()

    if (counts < 2).any():
        raise ValueError(
            "Each policy topic needs at least two records."
        )

    if len(data) < 10:
        raise ValueError(
            "The dataset needs at least 10 records."
        )

    return data


# Read and check the CSV
if not DATA_FILE.exists():
    st.error(
        "Could not find data.csv. Put data.csv "
        "in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = DATA_FILE.read_bytes()

    data = pd.read_csv(
        BytesIO(csv_contents)
    )

    data = validate_dataset(data)

except (ValueError, pd.errors.ParserError,
        UnicodeDecodeError) as error:
    st.error("Dataset problem: " + str(error))
    st.stop()

except OSError:
    st.error("The CSV file could not be opened.")
    st.stop()


# Train and cache the AI model.
# CSV contents are an input to the cache.
@st.cache_resource(show_spinner="Training HumanError AI...")
def train_model(csv_contents):

    dataset = pd.read_csv(
        BytesIO(csv_contents)
    )

    dataset = validate_dataset(dataset)

    # Input text and target labels
    X = dataset["employee_question"]
    y = dataset["policy_topic"]

    # Split before fitting the text processor or model
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # Text processing and AI model
    model = Pipeline([
        (
            "text",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    # Learn only from training examples
    model.fit(X_train, y_train)

    # Evaluate using examples kept out of training
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    results = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "total_rows": len(dataset)
    }

    return model, results


# Train the model
try:
    model, results = train_model(csv_contents)

except ValueError as error:
    st.error("Training problem: " + str(error))
    st.stop()

except Exception as error:
    st.error(
        "The model could not be trained. "
        "Check your dataset and installed libraries."
    )
    st.stop()


# Show dataset information
st.divider()
st.subheader("📊 AI Training Results")

st.caption(
    "Actual held-out results from the loaded synthetic dataset."
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Test Accuracy",
        f"{results['accuracy']:.1%}"
    )

with col2:
    st.metric(
        "Macro F1 Score",
        f"{results['macro_f1']:.1%}"
    )

st.write(
    f"Training records: **{results['training_rows']}**"
)

st.write(
    f"Testing records: **{results['testing_rows']}**"
)

st.caption(
    "These scores measure performance on the held-out "
    "test examples, not guaranteed real-world accuracy."
)


# Main prediction section
st.divider()
st.subheader("🔎 Check a Workplace Situation")

st.write(
    "Describe a cybersecurity question or situation "
    "that an employee might experience."
)

with st.expander("See example questions"):
    st.write(
        "- An employee wants to share their password "
        "with a coworker."
    )
    st.write(
        "- A worker wants to upload customer records "
        "to personal storage."
    )
    st.write(
        "- Someone finds an unfamiliar visitor "
        "inside a restricted office area."
    )
    st.write(
        "- An employee receives an unexpected "
        "login notification."
    )

# User input
employee_input = st.text_area(
    "Enter an employee question:",
    placeholder=(
        "Example: An employee wants to use "
        "a personal USB drive at work."
    ),
    max_chars=2000,
    height=120
)

# Prediction button
if st.button("Predict Policy Topic", type="primary"):

    if not employee_input.strip():
        st.warning(
            "Please enter a workplace situation first."
        )

    elif len(employee_input.strip()) < 5:
        st.warning(
            "Please enter a little more information."
        )

    else:
        try:
            prediction = model.predict(
                [employee_input.strip()]
            )[0]

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            st.success("Prediction complete!")

            st.subheader("Predicted Policy Topic")

            st.title(prediction)

            st.write(
                "HumanError AI matched your situation "
                "to this cybersecurity policy topic."
            )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )

            st.caption(
                "This is an AI prediction, not a final "
                "security decision. Check the actual "
                "company policy before taking action."
            )

        except Exception:
            st.error(
                "The prediction could not be completed. "
                "Please try another description."
            )


# How it works
st.divider()
st.subheader("⚙️ How It Works")

st.write("""
1. An employee enters a workplace situation.
2. TF-IDF changes the words into numbers.
3. Logistic Regression looks for patterns learned
   from the training examples.
4. The model predicts one of five policy topics.
""")

st.subheader("⚠️ Limitations")

st.write("""
- The dataset contains only 50 synthetic examples.
- Real employee questions may be different.
- The model can make incorrect predictions.
- It does not check actual company policies.
- It does not determine whether an action is safe.
- Real business use would require more data and testing.
""")

st.info(
    "Privacy: This prototype does not send employee "
    "questions to external AI services or save them "
    "to a separate database."
)

st.caption(
    "HumanError AI | Beginner Cybersecurity AI Project"
)
