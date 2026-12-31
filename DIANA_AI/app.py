
import streamlit as st
import sqlite3
import os
import io
import time
from datetime import datetime
from gtts import gTTS

from google import genai
from google.genai import types

import pandas as pd
import plotly.express as px


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="DIANA | Diabetes Intelligence Assistant",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. DATABASE
# =========================================================

DB_NAME = "diana_database.db"


def get_connection():
    return sqlite3.connect(DB_NAME, check_same_thread=False)


def initialize_database():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            answer TEXT,
            created_at TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            reminder_time TEXT,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_chat(question, answer):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO chats (question, answer, created_at) VALUES (?, ?, ?)",
        (
            question,
            answer,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        )
    )

    conn.commit()
    conn.close()


def get_chat_history():
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM chats ORDER BY id DESC",
        conn
    )
    conn.close()
    return df


def save_reminder(title, reminder_time):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO reminders (title, reminder_time, created_at) VALUES (?, ?, ?)",
        (
            title,
            reminder_time,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        )
    )

    conn.commit()
    conn.close()


def get_reminders():
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM reminders ORDER BY id DESC",
        conn
    )
    conn.close()
    return df


initialize_database()


# =========================================================
# 3. GEMINI API CONFIGURATION
# =========================================================

def get_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")


def get_model_name():
    try:
        return st.secrets.get(
            "GEMINI_MODEL",
            "gemini-3.8-flash"
        )
    except Exception:
        return os.getenv(
            "GEMINI_MODEL",
            "gemini-3.8-flash"
        )


API_KEY = get_api_key()
MODEL_NAME = get_model_name()

client = None

if API_KEY:
    try:
        client = genai.Client(api_key=API_KEY)
    except Exception as e:
        st.error("Gemini connection could not be initialized.")
        st.caption(str(e))


# =========================================================
# 4. DIANA AI INSTRUCTIONS
# =========================================================

SYSTEM_PROMPT = """
You are DIANA, which stands for:

Diabetes Intelligence Assistant for Nutrition and Awareness.

You are an educational AI assistant designed to provide
general awareness about diabetes, nutrition, healthy habits,
and diabetes-related scientific concepts.

IMPORTANT RULES:

1. Answer the user's CURRENT question directly.
2. Do not answer a different question.
3. Use previous conversation only when it is relevant.
4. If a question is unclear, ask the user to clarify.
5. Give simple, clear and understandable explanations.
6. Use headings and bullet points when useful.
7. Avoid unnecessary long introductions.
8. Do not invent facts or scientific information.
9. Do not diagnose any person.
10. Do not prescribe medicines or insulin.
11. Do not calculate insulin doses or medication doses.
12. Do not make personal medical treatment decisions.
13. Do not create personalized medical diets.
14. Encourage users to discuss personal medical concerns
    with a qualified healthcare professional.
15. If a user describes an emergency, advise them to seek
    immediate help from local emergency services or a doctor.
16. Do not pretend to be a doctor.

Your purpose is education, awareness and general information.

Keep answers relevant, accurate and easy to understand.
"""


# =========================================================
# 5. GEMINI TEXT RESPONSE FUNCTION
# =========================================================

def ask_diana(question, conversation_history=None):

    if not client:
        return (
            "Gemini API is not connected. "
            "Please check your API key in secrets.toml."
        )

    try:
        contents = []

        if conversation_history:
            for item in conversation_history[-8:]:

                role = item.get("role")
                message = item.get("content", "")

                if role == "user":
                    contents.append(
                        types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=message)]
                        )
                    )

                elif role == "assistant":
                    contents.append(
                        types.Content(
                            role="model",
                            parts=[types.Part.from_text(text=message)]
                        )
                    )

        final_prompt = (
            SYSTEM_PROMPT
            + "\n\nCURRENT USER QUESTION:\n"
            + question
            + "\n\nAnswer this current question only."
        )

        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=final_prompt)]
            )
        )

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.35,
                max_output_tokens=900
            )
        )

        answer = response.text

        if not answer:
            return "I could not generate a response. Please try again."

        return answer.strip()

    except Exception as e:
        return (
            "I encountered a problem while contacting Gemini.\n\n"
            "Please check your internet connection, API key, "
            "model name and API availability.\n\n"
            f"Technical information: {str(e)}"
        )


# =========================================================
# 6. VOICE OUTPUT FUNCTION
# =========================================================

def generate_voice(text, language="en"):

    try:
        clean_text = str(text).strip()

        if not clean_text:
            return None

        language_codes = {
            "English": "en",
            "Hindi": "hi",
            "Spanish": "es",
            "French": "fr"
        }

        lang_code = language_codes.get(language, "en")

        audio_buffer = io.BytesIO()

        speech = gTTS(
            text=clean_text,
            lang=lang_code,
            slow=False
        )

        speech.write_to_fp(audio_buffer)
        audio_buffer.seek(0)

        audio_bytes = audio_buffer.getvalue()

        if not audio_bytes:
            return None

        return audio_bytes

    except Exception as e:
        st.error("Voice generation failed.")
        st.caption(str(e))
        return None


# =========================================================
# 7. VOICE INPUT FUNCTION
# =========================================================

def process_voice(audio_file, language):

    if not client:
        return "Gemini API is not connected."

    try:
        audio_bytes = audio_file.getvalue()

        if not audio_bytes or len(audio_bytes) < 1500:
            return (
                "The recording seems empty or too short. "
                "Please record your question again."
            )

        mime_type = audio_file.type or "audio/wav"

        prompt = f"""
        {SYSTEM_PROMPT}

        Listen carefully to the attached audio.

        Understand the actual question spoken by the user.

        Answer the spoken question directly in {language}.

        Do not guess if the audio is silent or unclear.
        If you cannot understand the recording, clearly say so.

        Do not answer an unrelated question.
        """

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=prompt),
                        types.Part.from_bytes(
                            data=audio_bytes,
                            mime_type=mime_type
                        )
                    ]
                )
            ],
            config=types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=900
            )
        )

        if not response.text:
            return "I could not understand the recording. Please try again."

        return response.text.strip()

    except Exception as e:
        return (
            "I could not process your voice command.\n\n"
            f"Technical information: {str(e)}"
        )


# =========================================================
# 8. FUTURISTIC INTERFACE CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background:
    radial-gradient(circle at 20% 20%, #102a43 0%, transparent 35%),
    radial-gradient(circle at 80% 80%, #102d36 0%, transparent 35%),
    #050b16;
    color: #e6faff;
}

[data-testid="stSidebar"] {
    background: #081525;
    border-right: 1px solid #164e63;
}

h1, h2, h3 {
    color: #67e8f9 !important;
}

p, label, span {
    color: #d8f3ff;
}

.diana-title {
    text-align: center;
    font-size: 48px;
    font-weight: 800;
    letter-spacing: 8px;
    color: #67e8f9;
    text-shadow: 0 0 20px #0891b2;
}

.diana-subtitle {
    text-align: center;
    font-size: 15px;
    letter-spacing: 3px;
    color: #a5f3fc;
}

.panel {
    background: rgba(10, 30, 50, 0.75);
    border: 1px solid #155e75;
    border-radius: 15px;
    padding: 22px;
    margin: 12px 0;
    box-shadow: 0 0 18px rgba(6, 182, 212, 0.10);
}

.orb {
    width: 155px;
    height: 155px;
    margin: 25px auto;
    border-radius: 50%;
    background:
        radial-gradient(circle, #cffafe 0%, #22d3ee 18%,
        #0891b2 45%, #082f49 75%);
    box-shadow:
        0 0 20px #22d3ee,
        0 0 50px #0891b2,
        inset 0 0 20px #ffffff;
    animation: pulse 2s infinite ease-in-out;
}

@keyframes pulse {
    0% {
        transform: scale(0.95);
        box-shadow: 0 0 20px #22d3ee;
    }
    50% {
        transform: scale(1.05);
        box-shadow: 0 0 55px #06b6d4;
    }
    100% {
        transform: scale(0.95);
        box-shadow: 0 0 20px #22d3ee;
    }
}

.stButton > button {
    background: linear-gradient(90deg, #0891b2, #155e75);
    color: white;
    border: 1px solid #67e8f9;
    border-radius: 9px;
    padding: 9px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #0e7490;
    border-color: white;
    color: white;
}

[data-testid="stMetric"] {
    background: rgba(8, 47, 73, 0.55);
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #155e75;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 9. SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "voice_answer" not in st.session_state:
    st.session_state.voice_answer = ""

if "voice_audio" not in st.session_state:
    st.session_state.voice_audio = None

if "voice_question" not in st.session_state:
    st.session_state.voice_question = ""


# =========================================================
# 10. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown(
    "<h1 style='text-align:center;color:#67e8f9;'>DIANA</h1>",
    unsafe_allow_html=True
)

st.sidebar.markdown(
    "<p style='text-align:center;'>INTELLIGENCE SYSTEM</p>",
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Command Centre",
        "AI Assistant",
        "Voice Interface",
        "Nutrition Intelligence",
        "Glucose Analytics",
        "Reminders",
        "Conversation History",
        "About DIANA"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### SYSTEM STATUS")

if client:
    st.sidebar.success("Gemini API Connected")
else:
    st.sidebar.error("Gemini API Not Connected")

st.sidebar.caption(f"AI Model: {MODEL_NAME}")
st.sidebar.caption("DIANA Educational Demo")


# =========================================================
# 11. COMMAND CENTRE
# =========================================================

if page == "Command Centre":

    st.markdown(
        "<div class='diana-title'>DIANA</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='diana-subtitle'>"
        "DIABETES INTELLIGENCE ASSISTANT FOR "
        "NUTRITION AND AWARENESS"
        "</div>",
        unsafe_allow_html=True
    )

    st.markdown("<div class='orb'></div>", unsafe_allow_html=True)

    st.markdown(
        "<h3 style='text-align:center;'>"
        "YOUR INTELLIGENT HEALTH AWARENESS COMPANION"
        "</h3>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>"
        "Ask questions • Learn • Explore • Stay informed"
        "</p>",
        unsafe_allow_html=True
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    history = get_chat_history()
    reminders = get_reminders()

    with col1:
        st.metric("Total Conversations", len(history))

    with col2:
        st.metric("Saved Reminders", len(reminders))

    with col3:
        st.metric(
            "AI Connection",
            "ONLINE" if client else "OFFLINE"
        )

    st.markdown("### SYSTEM CAPABILITIES")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class='panel'>
        <h3>AI Intelligence</h3>
        Ask questions about diabetes awareness,
        nutrition and scientific concepts.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='panel'>
        <h3>Voice Interaction</h3>
        Speak your questions and listen to
        DIANA's generated responses.
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class='panel'>
        <h3>Glucose Analytics</h3>
        Explore illustrative glucose data
        through interactive charts.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='panel'>
        <h3>Nutrition Awareness</h3>
        Learn general information about
        food groups and balanced nutrition.
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 12. AI ASSISTANT
# =========================================================

elif page == "AI Assistant":

    st.title("🤖 DIANA AI ASSISTANT")

    st.write(
        "Ask DIANA about diabetes awareness, nutrition "
        "or general health science."
    )

    speak_answers = st.checkbox(
        "Speak DIANA's answers aloud",
        value=False
    )

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask DIANA something...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("DIANA is thinking..."):

                answer = ask_diana(
                    question,
                    st.session_state.messages[:-1]
                )

            st.markdown(answer)

            if speak_answers:

                with st.spinner("Generating voice..."):

                    audio = generate_voice(answer)

                if audio:
                    st.audio(audio, format="audio/mp3")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        save_chat(question, answer)

    if st.button("Clear Current Chat"):
        st.session_state.messages = []
        st.rerun()


# =========================================================
# 13. VOICE INTERFACE
# =========================================================

elif page == "Voice Interface":

    st.title("🎙️ DIANA VOICE INTERFACE")

    st.write(
        "Record your question, process it with Gemini, "
        "and listen to DIANA's response."
    )

    st.markdown(
        "<div class='orb'></div>",
        unsafe_allow_html=True
    )

    language = st.selectbox(
        "Response Language",
        ["English", "Hindi", "Spanish", "French"]
    )

    st.markdown("### STEP 1 — RECORD YOUR QUESTION")

    audio_file = st.audio_input(
        "Click the microphone and speak your question",
        key="diana_audio_input"
    )

    if audio_file:

        st.success("Recording received.")

        st.audio(audio_file)

        st.caption(
            "Play the recording above to check whether "
            "your microphone captured your voice."
        )

        st.markdown("### STEP 2 — PROCESS YOUR COMMAND")

        if st.button("PROCESS VOICE COMMAND"):

            with st.spinner("DIANA is listening and processing..."):

                answer = process_voice(
                    audio_file,
                    language
                )

                st.session_state.voice_answer = answer
                st.session_state.voice_question = (
                    "Voice command recorded"
                )

                save_chat(
                    "Voice command",
                    answer
                )

                st.session_state.voice_audio = None

                st.rerun()

    if st.session_state.voice_answer:

        st.divider()

        st.markdown("### STEP 3 — DIANA'S RESPONSE")

        st.markdown(
            f"<div class='panel'>{st.session_state.voice_answer}</div>",
            unsafe_allow_html=True
        )

        if st.button("GENERATE VOICE RESPONSE"):

            with st.spinner("Generating speech..."):

                audio = generate_voice(
                    st.session_state.voice_answer,
                    language
                )

                st.session_state.voice_audio = audio

        if st.session_state.voice_audio:

            st.success("Voice response generated.")

            st.audio(
                st.session_state.voice_audio,
                format="audio/mp3"
            )

        if st.button("CLEAR VOICE RESPONSE"):

            st.session_state.voice_answer = ""
            st.session_state.voice_audio = None
            st.rerun()


# =========================================================
# 14. NUTRITION INTELLIGENCE
# =========================================================

elif page == "Nutrition Intelligence":

    st.title("🥗 NUTRITION INTELLIGENCE")

    st.write(
        "Explore general nutrition awareness and "
        "learn about different food groups."
    )

    food_groups = {
        "Whole grains": [
            "Oats",
            "Brown rice",
            "Whole wheat"
        ],
        "Vegetables": [
            "Spinach",
            "Broccoli",
            "Carrots"
        ],
        "Fruits": [
            "Apple",
            "Orange",
            "Guava"
        ],
        "Protein sources": [
            "Beans",
            "Lentils",
            "Eggs"
        ],
        "Healthy fat sources": [
            "Nuts",
            "Seeds",
            "Avocado"
        ]
    }

    for group, foods in food_groups.items():

        with st.expander(group):

            for food in foods:
                st.write("•", food)

    st.info(
        "Nutrition needs vary between individuals. "
        "This section is for general education and does "
        "not provide a personalized medical diet."
    )

    st.markdown("### ASK DIANA ABOUT NUTRITION")

    nutrition_question = st.text_input(
        "Enter your nutrition question"
    )

    if st.button("ASK DIANA", key="nutrition_ask"):

        if nutrition_question.strip():

            with st.spinner("DIANA is preparing an answer..."):

                answer = ask_diana(nutrition_question)

            st.markdown("### DIANA'S ANSWER")
            st.write(answer)

            save_chat(nutrition_question, answer)

        else:
            st.warning("Please enter a question first.")


# =========================================================
# 15. GLUCOSE ANALYTICS
# =========================================================

elif page == "Glucose Analytics":

    st.title("📊 GLUCOSE ANALYTICS")

    st.warning(
        "DEMO ONLY: The following values are fictional "
        "sample data for demonstrating charts. They are "
        "not real patient readings and must not be used "
        "for medical decisions."
    )

    demo_data = pd.DataFrame({
        "Day": [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ],
        "Illustrative Value": [
            105,
            112,
            108,
            118,
            110,
            115,
            107
        ]
    })

    st.markdown("### SAMPLE DATA VISUALIZATION")

    fig = px.line(
        demo_data,
        x="Day",
        y="Illustrative Value",
        markers=True,
        title="Illustrative Weekly Data"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#67e8f9"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### SAMPLE DATA TABLE")

    st.dataframe(
        demo_data,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "This is a software demonstration, not a glucose "
        "monitoring or interpretation service."
    )


# =========================================================
# 16. REMINDERS
# =========================================================

elif page == "Reminders":

    st.title("⏰ DIANA REMINDERS")

    st.write(
        "Create simple educational or daily routine reminders."
    )

    with st.form("reminder_form"):

        title = st.text_input(
            "Reminder title",
            placeholder="Example: Read about diabetes awareness"
        )

        reminder_time = st.text_input(
            "Reminder date and time",
            placeholder="Example: 01-01-2027 09:00 AM"
        )

        submitted = st.form_submit_button("SAVE REMINDER")

        if submitted:

            if title.strip() and reminder_time.strip():

                save_reminder(title, reminder_time)

                st.success("Reminder saved successfully.")

            else:
                st.warning("Please fill in both fields.")

    st.divider()

    st.markdown("### SAVED REMINDERS")

    reminders = get_reminders()

    if not reminders.empty:

        st.dataframe(
            reminders,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No reminders have been saved yet.")


# =========================================================
# 17. CONVERSATION HISTORY
# =========================================================

elif page == "Conversation History":

    st.title("📚 CONVERSATION HISTORY")

    history = get_chat_history()

    if not history.empty:

        st.write(f"Total conversations: {len(history)}")

        for _, row in history.iterrows():

            with st.expander(
                f"Conversation — {row['created_at']}"
            ):

                st.markdown("**Question:**")
                st.write(row["question"])

                st.markdown("**DIANA's Answer:**")
                st.write(row["answer"])

    else:
        st.info("No conversation history available.")

    if st.button("REFRESH HISTORY"):
        st.rerun()


# =========================================================
# 18. ABOUT DIANA
# =========================================================

elif page == "About DIANA":

    st.title("🧬 ABOUT DIANA")

    st.markdown("""
    ## DIANA

    **Diabetes Intelligence Assistant for Nutrition and Awareness**

    DIANA is an AI-powered educational awareness project
    designed to make information about diabetes, nutrition
    and related scientific concepts easier to explore.

    ### Main Technologies

    - Python — Main programming language
    - Streamlit — Web application interface
    - Google Gemini API — AI-generated responses
    - SQLite — Conversation and reminder storage
    - gTTS — Text-to-speech functionality
    - Pandas — Data handling
    - Plotly — Interactive data visualization

    ### Main Features

    1. AI-powered question answering
    2. Voice command input
    3. AI-generated voice responses
    4. Nutrition awareness
    5. Illustrative data analytics
    6. Reminder management
    7. Conversation history

    ### Important Disclaimer

    DIANA is an educational demonstration project.
    It is not a medical device and does not diagnose
    diabetes, prescribe treatment, or replace a
    qualified healthcare professional.
    """)


# =========================================================
# 19. FOOTER
# =========================================================

st.sidebar.divider()

st.sidebar.markdown(
    "<p style='text-align:center;color:#67e8f9;'>"
    "DIANA AI SYSTEM"
    "</p>",
    unsafe_allow_html=True
)

st.sidebar.caption(
    "Educational project | Not a medical device"
)
