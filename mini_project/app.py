
import streamlit as st
import pandas as pd
import numpy as np
import json
from groq import Groq

# ---------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------
st.set_page_config(
    page_title="Crop Yield Advisory Assistant",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------
# CREATIVE UI DESIGN
# ---------------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #f3f8ee;
    color: #183b24;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #123c28, #276749
    );
}

[data-testid="stSidebar"] * {
    color: white;
}

.hero {
    background: linear-gradient(
        120deg, #134e2a, #388e3c, #79ad39
    );
    padding: 35px;
    border-radius: 22px;
    color: white;
    box-shadow: 0 6px 18px #00000020;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin: 0;
}

.hero p {
    color: #e8f5e9;
    font-size: 17px;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #c8e6c9;
    border-left: 6px solid #388e3c;
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0 3px 10px #00000010;
}

.stButton > button {
    background: linear-gradient(
        90deg, #1b5e20, #43a047
    );
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #2e7d32;
    color: white;
}

.section-title {
    color: #1b5e20;
    font-size: 25px;
    font-weight: bold;
    margin-top: 20px;
}

.advisory {
    background: #e8f5e9;
    border-left: 5px solid #2e7d32;
    border-radius: 12px;
    padding: 20px;
    color: #173b20;
}

.footer {
    text-align: center;
    padding: 20px;
    color: #45634a;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------
# MAIN HEADER
# ---------------------------------------
st.markdown("""
<div class="hero">
<h1>🌾 Crop Yield Advisory Assistant</h1>
<p>AI-powered agricultural insights for smarter farming</p>
<p>📊 Farm Analysis | 🤖 AI Advisory | 🌱 Regional Language</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------
# SIDEBAR
# ---------------------------------------
with st.sidebar:
    st.title("🌱 Farm Dashboard")
    st.markdown("---")

    st.subheader("📂 Upload Dataset")

    uploaded_file = st.file_uploader(
        "Upload your crop yield CSV",
        type=["csv"]
    )

    st.markdown("---")

    language = st.selectbox(
        "🌐 Select Regional Language",
        ["Tamil", "Hindi"]
    )

    st.markdown("---")

    st.info(
        "Upload a valid CSV file to analyse farm "
        "performance and generate AI advisory."
    )

    st.markdown("### 📋 Required Columns")

    st.code(
        "farm_id\n"
        "district\n"
        "crop\n"
        "season\n"
        "rainfall_mm\n"
        "fertilizer_kg\n"
        "yield_qtl"
    )

# ---------------------------------------
# REQUIRED DATASET COLUMNS
# ---------------------------------------
required_columns = [
    "farm_id",
    "district",
    "crop",
    "season",
    "rainfall_mm",
    "fertilizer_kg",
    "yield_qtl"
]

numeric_columns = [
    "rainfall_mm",
    "fertilizer_kg",
    "yield_qtl"
]

# ---------------------------------------
# DATA VALIDATION FUNCTION
# ---------------------------------------
def validate_data(df):

    if df.empty:
        return None, "The uploaded CSV file is empty."

    df.columns = df.columns.str.strip()

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        return None, (
            "Missing required columns: "
            + ", ".join(missing)
        )

    df = df[required_columns].copy()

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    for col in ["farm_id", "district", "crop", "season"]:
        df[col] = df[col].astype("string").str.strip()

    if df[["farm_id", "district", "crop", "season"]].isna().any().any():
        return None, "Farm ID, district, crop or season is missing."

    if df[["farm_id", "district", "crop", "season"]].eq("").any().any():
        return None, "Farm ID, district, crop or season is empty."

    if df["farm_id"].duplicated().any():
        return None, "Each farm_id must be unique."

    if df["yield_qtl"].isna().any():
        return None, "Yield must contain valid numeric values."

    if np.isinf(df[numeric_columns].to_numpy(dtype=float)).any():
        return None, "Numeric values cannot be infinite."

    if (df[numeric_columns] < 0).any().any():
        return None, "Numeric values cannot be negative."

    return df, None

# ---------------------------------------
# PANDAS DATA ANALYSIS
# ---------------------------------------
def analyse_data(df):

    df = df.copy()

    # Average yield by district
    df["district_avg"] = (
        df.groupby("district")["yield_qtl"]
        .transform("mean")
    )

    # Average yield by crop
    df["crop_avg"] = (
        df.groupby("crop")["yield_qtl"]
        .transform("mean")
    )

    # 80 percent threshold
    df["threshold"] = df["district_avg"] * 0.80

    # Flag low-yield farms
    df["status"] = np.where(
        df["yield_qtl"] < df["threshold"],
        "Low Yield",
        "Normal"
    )

    return df

# ---------------------------------------
# GROQ AI FUNCTION
# ---------------------------------------
def generate_advisory(farm, selected_language):

    try:
        api_key = st.secrets["GROQ_API_KEY"]

        client = Groq(api_key=api_key)

        rainfall = farm["rainfall_mm"]

        if pd.isna(rainfall):
            rainfall = "Not available"

        fertilizer = farm["fertilizer_kg"]

        if pd.isna(fertilizer):
            fertilizer = "Not available"

        farm_data = {
            "district": farm["district"],
            "crop": farm["crop"],
            "season": farm["season"],
            "rainfall_mm": rainfall,
            "fertilizer_kg_per_acre": fertilizer,
            "yield_qtl_per_acre": round(
                float(farm["yield_qtl"]), 2
            ),
            "district_average": round(
                float(farm["district_avg"]), 2
            ),
            "crop_average": round(
                float(farm["crop_avg"]), 2
            )
        }

        prompt = f"""
You are an agricultural data advisory assistant.

Analyse only the supplied farm data.

Farm data:
{json.dumps(farm_data)}

Requirements:
1. Write a short plain-language advisory in English.
2. Translate it into {selected_language}.
3. Provide three questions to ask the farmer.
4. Use cautious wording such as 'data suggests'.
5. Do not state definite causes.
6. Do not recommend specific pesticides or doses.
7. Do not invent missing data.
8. Mention that local agricultural experts must
   confirm any action.

Return a valid JSON object with these keys:

{{
    "english": "English advisory",
    "regional": "Translated advisory",
    "questions": [
        "Question 1",
        "Question 2",
        "Question 3"
    ]
}}
"""

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You provide cautious agricultural "
                        "advisory based only on supplied data. "
                        "Return valid JSON."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            response_format={"type": "json_object"}
        )

        result = json.loads(
            response.choices[0].message.content
        )

        if not isinstance(result, dict):
            raise ValueError("Invalid AI response.")

        if not isinstance(result.get("english"), str):
            raise ValueError("Missing English advisory.")

        if not isinstance(result.get("regional"), str):
            raise ValueError("Missing regional advisory.")

        if not isinstance(result.get("questions"), list):
            raise ValueError("Invalid farmer questions.")

        return result

    except KeyError:
        st.error(
            "Groq API key is missing. "
            "Check .streamlit/secrets.toml."
        )

    except Exception as e:
        st.error(
            "Unable to generate advisory. "
            "Check your API key, internet connection, "
            "Groq model availability and API limits."
        )
        st.caption(f"Error type: {type(e).__name__}")

    return None

# ---------------------------------------
# MAIN APPLICATION
# ---------------------------------------
if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

    except Exception:
        st.error("Unable to read the CSV file.")
        st.stop()

    df, error = validate_data(df)

    if error:
        st.error(error)
        st.stop()

    st.success("Dataset uploaded successfully!")

    analysed_df = analyse_data(df)

    # -----------------------------------
    # DASHBOARD METRICS
    # -----------------------------------
    st.markdown(
        '<div class="section-title">'
        '📊 Farm Overview</div>',
        unsafe_allow_html=True
    )

    total_farms = len(analysed_df)

    avg_yield = analysed_df["yield_qtl"].mean()

    low_yield = analysed_df[
        analysed_df["status"] == "Low Yield"
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Farms", total_farms)

    c2.metric(
        "Average Yield",
        f"{avg_yield:.2f} qtl/acre"
    )

    c3.metric("Low-Yield Farms", len(low_yield))

    c4.metric(
        "Total Districts",
        analysed_df["district"].nunique()
    )

    st.divider()

    # -----------------------------------
    # DATASET PREVIEW
    # -----------------------------------
    st.subheader("📄 Uploaded Farm Dataset")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------
    # DISTRICT COMPARISON
    # -----------------------------------
    st.subheader("📈 District Yield Comparison")

    district_summary = (
        analysed_df.groupby("district")["yield_qtl"]
        .mean()
        .reset_index()
        .rename(columns={"yield_qtl": "Average Yield"})
    )

    st.bar_chart(
        district_summary,
        x="district",
        y="Average Yield"
    )

    st.caption("Yield measured in quintals per acre.")

    # -----------------------------------
    # CROP COMPARISON
    # -----------------------------------
    st.subheader("🌾 Crop Yield Comparison")

    crop_summary = (
        analysed_df.groupby("crop")["yield_qtl"]
        .mean()
        .reset_index()
        .rename(columns={"yield_qtl": "Average Yield"})
    )

    st.bar_chart(
        crop_summary,
        x="crop",
        y="Average Yield"
    )

    st.divider()

    # -----------------------------------
    # LOW-YIELD FARM TABLE
    # -----------------------------------
    st.subheader("⚠️ Low-Yield Farm Detection")

    st.info(
        "Farms producing below 80% of their "
        "district average are flagged as low yield."
    )

    if low_yield.empty:
        st.success("No low-yield farms detected.")

    else:

        st.dataframe(
            low_yield[
                [
                    "farm_id",
                    "district",
                    "crop",
                    "season",
                    "yield_qtl",
                    "district_avg",
                    "threshold",
                    "status"
                ]
            ].round(2),
            use_container_width=True,
            hide_index=True
        )

        # -------------------------------
        # SELECT FARM
        # -------------------------------
        st.divider()

        st.subheader("🤖 AI Advisory Generator")

        selected_farm = st.selectbox(
            "Select a low-yield farm",
            low_yield["farm_id"].tolist()
        )

        farm = low_yield[
            low_yield["farm_id"] == selected_farm
        ].iloc[0]

        st.markdown("### 🌱 Selected Farm Details")

        a, b, c = st.columns(3)

        a.metric("Crop", farm["crop"])

        b.metric(
            "Farm Yield",
            f'{farm["yield_qtl"]:.2f}'
        )

        c.metric(
            "District Average",
            f'{farm["district_avg"]:.2f}'
        )

        st.write("**District:**", farm["district"])

        st.write("**Season:**", farm["season"])

        # -------------------------------
        # GENERATE AI ADVISORY
        # -------------------------------
        if st.button(
            "✨ Generate AI Advisory",
            use_container_width=True
        ):

            with st.spinner(
                "Generating agricultural advisory..."
            ):

                result = generate_advisory(
                    farm, language
                )

            if result:

                st.success(
                    "AI advisory generated successfully!"
                )

                st.markdown("### 📝 Advisory Report")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("#### 🇬🇧 English")
                    st.info(result["english"])

                with col2:
                    st.markdown(
                        f"#### 🌐 {language}"
                    )
                    st.success(result["regional"])

                st.markdown(
                    "### ❓ Questions to Ask the Farmer"
                )

                for i, question in enumerate(
                    result["questions"], start=1
                ):
                    st.write(f"{i}. {question}")

                st.warning(
                    "Responsible AI: This advisory is "
                    "based only on the supplied data. "
                    "Local agricultural experts must "
                    "confirm any action."
                )

else:

    st.info(
        "👈 Upload your crop_yield.csv file "
        "using the sidebar to start analysis."
    )

    st.markdown("### 🌱 How to Use")

    st.markdown("""
    1. Upload the crop yield CSV file.
    2. Select Tamil or Hindi.
    3. View farm statistics and charts.
    4. Identify low-yield farms.
    5. Select a farm.
    6. Generate AI advisory.
    """)

# ---------------------------------------
# FOOTER
# ---------------------------------------
st.divider()

st.markdown("""
<div class="footer">
🌾 Crop Yield Advisory Assistant<br>
Powered by Streamlit, Pandas & Groq AI
</div>
""", unsafe_allow_html=True)
