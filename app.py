
import streamlit as st
import pandas as pd
import joblib
import pytesseract
from PIL import Image

# ==========================================
# DIAPREDICT AI 2.0
# ==========================================

st.set_page_config(
    page_title="DiaPredict AI",
    page_icon="🩺",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    bundle = joblib.load("diapredict_model_v2.joblib")

    model = bundle["model"]
    features = bundle["features"]
    numeric_features = bundle["numeric_features"]
    categorical_features = bundle["categorical_features"]

    encoder = (
        model.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["encoder"]
    )

    categories = dict(zip(categorical_features, encoder.categories_))

    return model, features, numeric_features, categorical_features, categories


try:
    model, features, numeric_features, categorical_features, categories = load_model()
except Exception as e:
    st.error("Unable to load the model.")
    st.code(str(e))
    st.stop()


# ==========================================
# GLOBAL DESIGN
# ==========================================

st.markdown("""
<style>
.block-container {
    max-width: 1500px;
    padding: 2rem 3rem 3rem 3rem;
}
html, body, [class*="css"] {
    font-size: 18px;
}
p, label, .stMarkdown, .stText, .stCaption {
    font-size: 18px !important;
}
h1 { font-size: 2.5rem !important; }
h2 { font-size: 2rem !important; }
h3 { font-size: 1.5rem !important; }

div[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.45);
    border-radius: 12px;
    padding: 18px;
    background: rgba(128,128,128,0.06);
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False


# ==========================================
# LOGIN PAGE
# ==========================================

if not st.session_state.logged_in:

    st.title("🩺 DiaPredict AI")
    st.subheader("Welcome to Smarter Health Awareness")
    st.header("Login to Continue")

    st.write("Enter your details to explore the educational dashboard.")

    with st.form("login_form"):

        username = st.text_input(
            "Email or Username",
            placeholder="Enter your email or username"
        )

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password"
        )

        login_button = st.form_submit_button("Login")

    st.caption(
        "Project access only. This is not a secure authentication system. "
        "Do not enter real passwords or sensitive information."
    )

    if login_button:
        if username.strip() and password.strip():
            st.session_state.logged_in = True
            st.session_state.username = username
            st.rerun()
        else:
            st.warning("Please enter both username and password.")

    st.stop()


# ==========================================
# MAIN DASHBOARD
# ==========================================

st.sidebar.title("🩺 DiaPredict AI")
st.sidebar.write("Educational Health Awareness Platform")
st.sidebar.success("Welcome, " + st.session_state.username)

page = st.sidebar.radio(
    "Navigate",
    [
        "Home Dashboard",
        "Health Assessment",
        "Diabetes Awareness",
        "Diabetes Across Age Groups",
        "Lab Report OCR",
        "Lifestyle & Wellness",
        "About the Project"
    ]
)

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()


# ==========================================
# HOME DASHBOARD
# ==========================================

if page == "Home Dashboard":

    st.title("Welcome to DiaPredict AI 2.0")
    st.subheader("An AI-Based Educational Diabetes Awareness Prototype")

    st.write(
        "DiaPredict AI is a student-developed project that demonstrates "
        "how machine learning can process health-related information "
        "and generate an educational classification output."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        with st.container(border=True):
            st.metric("Dataset Records", "786")

    with c2:
        with st.container(border=True):
            st.metric("Input Variables", "12")

    with c3:
        with st.container(border=True):
            st.metric("Model", "Logistic Regression")

    st.divider()
    st.subheader("Explore the Platform")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("Health Assessment")
            st.write("Enter sample measurements and observations.")

        with st.container(border=True):
            st.subheader("Diabetes Awareness")
            st.write("Understand diabetes and its different types.")

    with col2:
        with st.container(border=True):
            st.subheader("Age Group Information")
            st.write("Explore diabetes-related health considerations across ages.")

        with st.container(border=True):
            st.subheader("About the Project")
            st.write("Learn about the technology and methodology.")


# ==========================================
# HEALTH ASSESSMENT
# ==========================================

elif page == "Health Assessment":

    st.title("Health Assessment")

    st.write(
        "Enter sample information for an educational model assessment."
    )

    st.info(
        "You can use fictional sample values. Do not enter another person's "
        "private health information."
    )

    with st.form("health_form"):

        st.subheader("1. Personal and Physical Measurements")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age (years)",
                min_value=1,
                max_value=120,
                value=25
            )

            weight = st.number_input(
                "Weight (kg)",
                min_value=10.0,
                max_value=300.0,
                value=60.0,
                step=0.5
            )

        with col2:
            height = st.number_input(
                "Height (cm)",
                min_value=80.0,
                max_value=230.0,
                value=160.0,
                step=0.5
            )

            bmi = weight / ((height / 100) ** 2)
            st.write(f"**Calculated BMI:** {bmi:.2f} kg/m²")

        st.caption(
            "BMI is calculated automatically from weight and height."
        )

        st.divider()
        st.subheader("2. Pregnancy Status")

        pregnancy = st.radio(
            "Select pregnancy status",
            categories["Pregnancy_Status"].tolist(),
            horizontal=True
        )

        st.caption(
            "Pregnancy is recorded as a model input. "
            "It does not establish gestational diabetes."
        )

        st.divider()
        st.subheader("3. Symptoms and Observations")

        symptom_fields = [
            ("Dizziness", "Dizziness"),
            ("Numbness_Tingling_Pain", "Numbness / Tingling / Pain"),
            ("Slow_Healing_Wounds_Sores", "Slow-Healing Wounds and Sores"),
            ("Skin_Tags_Acrochordons", "Skin Tags (Acrochordons)"),
            ("Acanthosis_Nigricans", "Skin Pigmentation"),
            ("Hand_Mobility_Changes", "Hand Mobility Changes"),
            ("Vision_Shifts", "Vision Shifts")
        ]

        responses = {}

        for feature, label in symptom_fields:
            options = categories[feature].tolist()

            responses[feature] = st.radio(
                label,
                options=options,
                key=feature,
                horizontal=True
            )

        submitted = st.form_submit_button(
            "Generate Educational Result",
            use_container_width=True
        )

    # ======================================
    # MODEL PREDICTION AND NUMERICAL RESULT
    # ======================================

    if submitted:

        input_values = {
            "Age": age,
            "Weight_kg": weight,
            "Height_cm": height,
            "BMI": bmi,
            "Pregnancy_Status": pregnancy
        }

        input_values.update(responses)

        try:

            missing_features = [
                feature for feature in features
                if feature not in input_values
            ]

            if missing_features:
                raise ValueError(
                    "Missing model inputs: " + ", ".join(missing_features)
                )

            row = pd.DataFrame(
                [[input_values[feature] for feature in features]],
                columns=features
            )

            prediction = model.predict(row)[0]

            st.divider()
            st.subheader("Your Assessment Result")

            st.success(
                "Your sample information has been processed successfully."
            )

            st.markdown("### What the model returned")

            st.write(
                f"The model placed this sample in **Class {prediction}** "
                "based on the outcome classes represented in its training data."
            )

            # FIXED NUMERICAL PERCENTAGE DISPLAY

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(row)[0]
                model_classes = list(model.classes_)

                positive_index = None

                for index, class_value in enumerate(model_classes):
                    value = str(class_value).strip().lower()

                    if value in [
                        "1", "1.0", "yes", "true",
                        "positive", "diabetes"
                    ]:
                        positive_index = index
                        break

                if positive_index is None and len(model_classes) == 2:
                    positive_index = 1

                if positive_index is not None:

                    probability = float(
                        probabilities[positive_index]
                    ) * 100

                    probability = min(
                        max(probability, 0.0),
                        100.0
                    )

                    st.markdown("### Model-estimated probability")

                    # Actual numerical percentage
                    st.metric(
                        label="Model output",
                        value=f"{probability:.2f}%"
                    )

                    # Visual indicator
                    st.progress(probability / 100)

                    if probability >= 50:
                        st.error("Higher model score")
                    else:
                        st.success("Lower model score")

                    st.write(
                        "It is a probability as per our dataset from the "
                        "Pima Indians Diabetes Database. This is a model "
                        "estimate, not a confirmed medical diagnosis."
                    )

                else:
                    st.warning(
                        "The model output classes could not be identified "
                        "for displaying a numerical percentage."
                    )
                    st.write("Model classes:", model_classes)

            else:
                st.warning(
                    "The saved model does not support predict_proba, "
                    "so a numerical probability cannot be displayed."
                )

            st.markdown("### Diabetes type")

            st.write(
                "The current model cannot identify Type 1, Type 2, or "
                "gestational diabetes. It predicts only the outcome "
                "classes represented in its training data."
            )

            with st.expander("View submitted sample details"):

                for column in row.columns:

                    display_column = (
                        "Skin Pigmentation"
                        if column == "Acanthosis_Nigricans"
                        else column
                    )

                    st.write(
                        f"**{display_column}:** {row.iloc[0][column]}"
                    )

        except Exception as e:

            st.error("Prediction could not be generated.")
            st.code(str(e))


# ==========================================
# DIABETES AWARENESS
# ==========================================

elif page == "Diabetes Awareness":

    st.title("Understanding Diabetes")

    st.write(
        "Diabetes is a chronic health condition in which the body "
        "cannot properly regulate blood glucose (blood sugar). "
        "Insulin is a hormone produced by the pancreas that helps "
        "glucose enter cells for energy."
    )

    st.subheader("Types of Diabetes")

    with st.expander("Type 1 Diabetes"):
        st.write(
            "Type 1 diabetes is an autoimmune condition in which "
            "the immune system attacks insulin-producing cells "
            "in the pancreas. People with this condition need "
            "insulin treatment."
        )

    with st.expander("Type 2 Diabetes"):
        st.write(
            "Type 2 diabetes occurs when the body does not use "
            "insulin effectively or does not produce enough "
            "insulin. It involves several genetic, biological "
            "and environmental factors."
        )

    with st.expander("Gestational Diabetes"):
        st.write(
            "Gestational diabetes develops during pregnancy. "
            "It requires appropriate medical monitoring and "
            "can affect the health of both the pregnant person "
            "and the baby."
        )

    st.subheader("Common Signs and Symptoms")

    symptoms = [
        "Increased thirst",
        "Frequent urination",
        "Increased hunger",
        "Unexplained fatigue",
        "Blurred vision",
        "Slow-healing wounds",
        "Numbness or tingling in hands and feet"
    ]

    for symptom in symptoms:
        st.write("• " + symptom)

    st.info(
        "Some people with Type 2 diabetes may have no noticeable "
        "symptoms. A blood glucose test and professional medical "
        "evaluation are needed for diagnosis."
    )


# ==========================================
# DIABETES ACROSS AGE GROUPS
# ==========================================

elif page == "Diabetes Across Age Groups":

    st.title("Diabetes Across Different Age Groups")

    st.write(
        "Diabetes can affect people at different stages of life. "
        "Its presentation, associated concerns and healthcare "
        "needs can vary with age."
    )

    with st.expander("Children and Adolescents"):
        st.write(
            "Type 1 diabetes is commonly diagnosed during childhood "
            "or adolescence, although it can occur at any age. "
            "Type 2 diabetes can also develop in young people. "
            "Symptoms may include thirst, frequent urination and fatigue."
        )

    with st.expander("Young Adults"):
        st.write(
            "Diabetes may occur in young adulthood. Type 1 and "
            "Type 2 diabetes have different causes. Family history, "
            "health conditions and other factors can influence "
            "individual health."
        )

    with st.expander("Middle-Aged Adults"):
        st.write(
            "Type 2 diabetes is frequently diagnosed during adulthood. "
            "Routine health checks can help identify elevated blood "
            "glucose levels and support early medical management."
        )

    with st.expander("Older Adults"):
        st.write(
            "Older adults may experience additional health concerns "
            "alongside diabetes, including cardiovascular conditions, "
            "vision problems and changes in kidney function. "
            "Healthcare plans should be individualised."
        )

    st.warning(
        "Age alone cannot determine whether a person has diabetes."
    )


# ==========================================
# LAB REPORT OCR
# ==========================================

elif page == "Lab Report OCR":

    st.title("🔬 Lab Report OCR Scanner")

    st.write(
        "Upload a sample laboratory report image to extract selected text."
    )

    st.info(
        "Use fictional sample reports, not private medical documents."
    )

    uploaded_file = st.file_uploader(
        "Upload a sample report",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.write("**Uploaded sample report:**")

        st.image(image, use_container_width=True)

        if st.button("Extract Report Text"):

            try:

                extracted_text = pytesseract.image_to_string(image)

                st.subheader("Extracted Text")

                st.text_area(
                    "OCR Output",
                    extracted_text,
                    height=200
                )

                st.subheader("Recognised Educational Values")

                hba1c_found = False
                glucose_found = False

                for line in extracted_text.splitlines():

                    lower_line = line.lower()

                    if "hba1c" in lower_line or "a1c" in lower_line:
                        st.write("**HbA1c:**", line)
                        hba1c_found = True

                    if (
                        "fasting glucose" in lower_line
                        or "fasting blood glucose" in lower_line
                    ):
                        st.write("**Fasting Glucose:**", line)
                        glucose_found = True

                if not hba1c_found:
                    st.write("HbA1c: Not detected")

                if not glucose_found:
                    st.write("Fasting glucose: Not detected")

                st.warning(
                    "OCR can misread laboratory values. Extracted text "
                    "must be checked against the original report. "
                    "This project does not interpret medical results."
                )

            except Exception as e:
                st.error("OCR extraction failed.")
                st.code(str(e))


# ==========================================
# LIFESTYLE & WELLNESS
# ==========================================

elif page == "Lifestyle & Wellness":

    st.title("🌿 Lifestyle & Wellness")

    st.write(
        "Explore general wellness habits that support a healthy lifestyle."
    )

    st.info(
        "These suggestions are educational only. They are not personalised "
        "medical advice or a treatment plan."
    )

    st.divider()
    st.subheader("🥗 1. Balanced Diet")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Healthy food choices**")
        st.write("- Include vegetables and seasonal fruits.")
        st.write("- Choose whole grains where possible.")
        st.write("- Include protein sources such as dal, beans and paneer.")
        st.write("- Enjoy a variety of foods in balanced portions.")

    with col2:
        st.write("**Healthy eating habits**")
        st.write("- Eat regular, balanced meals.")
        st.write("- Drink water throughout the day.")
        st.write("- Limit frequent sugary drinks.")
        st.write("- Avoid skipping meals.")

    st.divider()
    st.subheader("🚶 2. Physical Activity")

    st.write(
        "Regular, enjoyable movement can support general health and wellbeing."
    )

    st.write("- Walking, cycling or dancing.")
    st.write("- Playing an outdoor sport.")
    st.write("- Taking comfortable movement breaks.")
    st.write("- Choose activities suitable for your abilities.")

    st.divider()
    st.subheader("💧 3. Hydration")

    st.write(
        "Drink water regularly throughout the day. Your hydration needs "
        "can vary with weather, activity and individual circumstances."
    )

    st.divider()
    st.subheader("😴 4. Sleep and Rest")

    st.write("- Maintain a reasonably consistent sleep schedule.")
    st.write("- Create a comfortable sleeping environment.")
    st.write("- Take breaks during long study sessions.")
    st.write("- Allow time for relaxation and rest.")

    st.divider()
    st.subheader("💚 5. Healthy Lifestyle Habits")

    st.write("- Maintain a balanced daily routine.")
    st.write("- Include enjoyable physical activities.")
    st.write("- Avoid tobacco and nicotine products.")
    st.write("- Seek professional medical advice for health concerns.")


# ==========================================
# ABOUT THE PROJECT
# ==========================================

elif page == "About the Project":

    st.title("About DiaPredict AI")

    st.subheader("Project Objective")

    st.write(
        "The objective of DiaPredict AI is to demonstrate the "
        "application of Artificial Intelligence and Machine Learning "
        "in processing health-related information through a simple "
        "interactive educational platform."
    )

    st.subheader("Technology Used")

    technologies = [
        "Python Programming Language",
        "Google Colab",
        "Pandas and NumPy",
        "Scikit-learn",
        "Logistic Regression",
        "Joblib",
        "Streamlit"
    ]

    for tech in technologies:
        st.write("• " + tech)

    st.subheader("Dataset Information")

    st.write(
        "The model uses secondary data sourced from the Pima Indians "
        "Diabetes Database, accessed through Kaggle. The dataset used "
        "for this project contains 786 records."
    )

    st.subheader("Project Limitation")

    st.write(
        "The project is based on secondary data from the Pima Indians "
        "Diabetes Database. The model's results reflect patterns in "
        "this dataset and should not be interpreted as a medical diagnosis."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="
    border-top:1px solid rgba(128,128,128,0.45);
    padding-top:16px;
    margin-top:24px;
    text-align:center;
">
    <strong>DiaPredict AI 2.0</strong>
    <br><br>
    © 2026 DiaPredict AI | Student Educational Project
</div>
""", unsafe_allow_html=True)
