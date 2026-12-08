import io
import time
import random
import sqlite3
import hashlib
import hmac
from datetime import datetime
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from gtts import gTTS
from streamlit_mic_recorder import mic_recorder
from brain import (
    talk_to_teacher,
    generate_reply_hints,
    generate_study_report,
    generate_daily_vocab,
    evaluate_user_sentence,
    generate_shadowing_sentence,
    evaluate_shadowing_audio,
    generate_graded_reading,
    evaluate_writing_essay,
)

# 1. 設定網頁標題與圖示
st.set_page_config(page_title="AuraSpeak AI | 全方位情感英語學習平台", page_icon="✨", layout="wide")

OTP_EXPIRE_SECONDS = 300  # 驗證碼有效時間：5 分鐘

# =========================================================================
# 2. 資料庫初始化、權限控管與系統日誌函數
# =========================================================================
def hash_password(password: str) -> str:
    return hashlib.sha256(str.encode(password)).hexdigest()

def init_db():
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    
    # 1. 會員資料表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT,
            name TEXT,
            level TEXT,
            role TEXT DEFAULT 'student'
        )
    """)
    cursor.execute("PRAGMA table_info(users)")
    user_cols = [col[1] for col in cursor.fetchall()]
    if "role" not in user_cols:
        cursor.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'student'")

    cursor.execute("SELECT username FROM users WHERE username = 'admin'")
    if not cursor.fetchone():
        cursor.execute(
            "INSERT INTO users (username, password, name, level, role) VALUES (?, ?, ?, ?, ?)",
            ("admin", hash_password("admin123"), "系統管理員", "高級 (Advanced)", "admin")
        )

    # 2. 對話紀錄表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            role TEXT,
            content TEXT
        )
    """)
    cursor.execute("PRAGMA table_info(chat_history)")
    existing_cols = [col[1] for col in cursor.fetchall()]
    new_columns = {
        "raw_text": "TEXT DEFAULT ''",
        "emotion": "TEXT DEFAULT ''",
        "grammar_tip": "TEXT DEFAULT ''",
        "timestamp": "TEXT DEFAULT ''"
    }
    for col_name, col_def in new_columns.items():
        if col_name not in existing_cols:
            cursor.execute(f"ALTER TABLE chat_history ADD COLUMN {col_name} {col_def}")

    # 3. 單字與片語練習表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS vocab_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            word TEXT,
            meaning TEXT,
            user_sentence TEXT,
            ai_feedback TEXT,
            better_version TEXT,
            score INTEGER,
            practice_date TEXT
        )
    """)

    # 4. 個人單字本收藏表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS saved_vocab (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            word TEXT,
            part_of_speech TEXT,
            meaning TEXT,
            example_sentence TEXT,
            example_translation TEXT,
            saved_date TEXT
        )
    """)

    # 5. 後台系統操作與稽核日誌表 (Audit Logs)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS system_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            username TEXT,
            user_role TEXT,
            action_type TEXT,
            detail TEXT
        )
    """)
            
    conn.commit()
    conn.close()

def log_system_event(username: str, user_role: str, action_type: str, detail: str):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO system_logs (timestamp, username, user_role, action_type, detail) VALUES (?, ?, ?, ?, ?)",
        (now_str, username, user_role, action_type, detail)
    )
    conn.commit()
    conn.close()

def update_user_password(username: str, new_password: str):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("UPDATE users SET password = ? WHERE username = ?", (hash_password(new_password), username))
    conn.commit()
    conn.close()

def load_chat_history(username: str) -> list:
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT role, content, raw_text, emotion, grammar_tip, timestamp FROM chat_history WHERE username = ? ORDER BY id ASC",
        (username,)
    )
    rows = cursor.fetchall()
    conn.close()
    
    history = []
    for r in rows:
        fallback_raw = r[1] if (r[0] == "user" and not r[2]) else (r[2] or "")
        history.append({
            "role": r[0],
            "content": r[1],
            "raw_text": fallback_raw,
            "emotion": r[3] or "",
            "grammar_tip": r[4] or "",
            "timestamp": r[5] or ""
        })
    return history

def save_chat_message(username: str, role: str, content: str, raw_text: str = "", emotion: str = "", grammar_tip: str = ""):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        """INSERT INTO chat_history (username, role, content, raw_text, emotion, grammar_tip, timestamp)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (username, role, content, raw_text, emotion, grammar_tip, now_str)
    )
    conn.commit()
    conn.close()

def clear_chat_history(username: str):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_history WHERE username = ?", (username,))
    conn.commit()
    conn.close()

def save_vocab_practice(username: str, word: str, meaning: str, user_sentence: str, ai_feedback: str, better_version: str, score: int):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    today_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    cursor.execute(
        """INSERT INTO vocab_history (username, word, meaning, user_sentence, ai_feedback, better_version, score, practice_date)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (username, word, meaning, user_sentence, ai_feedback, better_version, score, today_str)
    )
    conn.commit()
    conn.close()

def load_vocab_history(username: str) -> list:
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT word, meaning, user_sentence, ai_feedback, better_version, score, practice_date FROM vocab_history WHERE username = ? ORDER BY id DESC",
        (username,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "單字 / 片語": r[0],
            "中文釋義": r[1],
            "我的造句": r[2],
            "AI 講評": r[3],
            "道地改寫": r[4],
            "評分": f"{'⭐' * r[5]} ({r[5]}/5)",
            "練習時間": r[6]
        }
        for r in rows
    ]

def add_saved_vocab(username: str, word: str, pos: str, meaning: str, ex_en: str, ex_zh: str) -> tuple[bool, str]:
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id FROM saved_vocab WHERE username = ? AND LOWER(word) = LOWER(?)",
        (username, word.strip())
    )
    if cursor.fetchone():
        conn.close()
        return False, f"「{word}」已經在你的單字本裡囉！"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    cursor.execute(
        """INSERT INTO saved_vocab (username, word, part_of_speech, meaning, example_sentence, example_translation, saved_date)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (username, word.strip(), pos.strip(), meaning.strip(), ex_en.strip(), ex_zh.strip(), now_str)
    )
    conn.commit()
    conn.close()
    return True, f"已將「{word}」加入複習單字本！"

def load_saved_vocab(username: str) -> list:
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, word, part_of_speech, meaning, example_sentence, example_translation, saved_date FROM saved_vocab WHERE username = ? ORDER BY id DESC",
        (username,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "id": r[0],
            "word": r[1],
            "part_of_speech": r[2],
            "meaning": r[3],
            "example_sentence": r[4],
            "example_translation": r[5],
            "saved_date": r[6]
        }
        for r in rows
    ]

def delete_saved_vocab(vocab_id: int, username: str):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM saved_vocab WHERE id = ? AND username = ?", (vocab_id, username))
    conn.commit()
    conn.close()

def get_user_practice_count(username: str) -> int:
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM system_logs WHERE username = ?", (username,))
    cnt = cursor.fetchone()[0]
    conn.close()
    return cnt

# 展示模式：一鍵寫入 6 輪漸進式情緒曲線與示範單字
def seed_demo_learning_data(username: str, user_role: str):
    clear_chat_history(username)
    demo_turns = [
        (
            "Um... hello, I am little nervous for this interview today.",
            "緊張 (Nervous)",
            "句首出現猶豫詞 Um 與停頓，且直接表達緊張情緒。",
            "Welcome! Take a deep breath—you're doing great already. Let's start with something easy: could you briefly introduce yourself?",
            "「I am little nervous」建議加上冠詞 a，改為「I am a little nervous about this interview.」會更自然道地。"
        ),
        (
            "My name is Alex. I study computer science and I make some Python projects.",
            "挫折 (Frustrated)",
            "語句偏短且時態混用，感覺得出還在尋找合適的單字。",
            "That's a solid background! Which Python project are you most proud of, and what problem did it solve?",
            "描述過去完成的專案建議使用過去式：「I built several Python projects」比「I make」更專業。"
        ),
        (
            "I built a web app that helps students practice English speaking with AI.",
            "平靜 (Calm)",
            "語句結構完整、定語從句使用正確，語氣明顯趨於穩定。",
            "Impressive! Building an AI language platform shows great initiative. How did you handle speech recognition in your app?",
            "這句文法非常正確！「web app」與「helps students practice」的搭配相當自然。"
        ),
        (
            "I integrated Whisper and Gemini API to analyze both pronunciation and emotion.",
            "平靜 (Calm)",
            "精準使用技術動詞 integrated 與 both...and 句型，表達流暢。",
            "Combining acoustic emotion analysis with language coaching is really innovative. What was your biggest technical challenge?",
            "很棒的表達！若想在面試中更有氣勢，也可以補充結果，例如「...which improved user engagement.」。"
        ),
        (
            "At first, the response speed was slow, so I optimized the database queries and caching.",
            "自信 (Confident)",
            "能有條理地說明問題與解決方案（At first... so I...），展現高度自信。",
            "That's the exact problem-solving mindset we look for! You explained your trade-offs very clearly.",
            "「optimized the database queries and caching」是非常道地的工程師面試用語，完全無需修改！"
        ),
        (
            "Thank you! I am really excited about the opportunity to contribute to your engineering team.",
            "自信 (Confident)",
            "結尾正向積極且用字精準，整體口說自信度大幅提升。",
            "Thank you for your time today! We'll be in touch very soon. Keep up the fantastic work!",
            "完美的收尾句型！「excited about the opportunity to contribute」非常適合外商面試結尾。"
        ),
    ]

    for u_txt, emo, reason, t_resp, tip in demo_turns:
        save_chat_message(username, "user", u_txt, raw_text=u_txt)
        emotion_html = f"""
        <div style='background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%); padding: 16px; border-radius: 14px; border-left: 5px solid #f59e0b; margin: 12px 0;'>
            <div style='display: flex; justify-content: space-between; align-items: center;'>
                <h4 style='margin:0; color: #92400e; font-size: 1rem;'>📊 即時情感運算與語氣感知</h4>
                <span style='background-color: #fde68a; color: #78350f; padding: 3px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;'>🎧 聲學語氣 + 語意雙重分析</span>
            </div>
            <p style='margin: 8px 0 0 0; font-weight: 700; color: #78350f;'>當前情緒狀態：【{emo}】</p>
            <p style='margin: 4px 0 0 0; font-size: 0.9rem; color: #92400e;'>💡 分析依據：{reason}</p>
        </div>
        """
        full_html = f"""
        {emotion_html}
        <div style='font-size: 1.1rem; line-height: 1.65; color: #0f172a; padding: 4px 0;'>{t_resp}</div>
        <div style='margin-top: 14px; padding: 14px; background-color: #f8fafc; border-radius: 12px; border: 1px solid #e2e8f0;'>
            <b style='color: #4f46e5;'>📝 虛擬導師文法與道地表達建議：</b><br>
            <span style='font-size: 0.95rem; color: #334155; line-height: 1.5;'>{tip}</span>
        </div>
        """
        save_chat_message(username, "assistant", full_html, raw_text=t_resp, emotion=emo, grammar_tip=tip)

    demo_vocabs = [
        ("take the initiative", "phr.", "主動採取行動", "She took the initiative to optimize our workflow.", "她主動採取行動優化了我們的工作流程。"),
        ("trade-off", "n.", "權衡、取捨", "Every architectural decision involves a trade-off between speed and cost.", "每個架構決策都涉及速度與成本之間的權衡。"),
        ("articulate", "adj. / v.", "表達清晰的；清楚說明", "He was able to articulate his project ideas with confidence.", "他能夠自信且清晰地闡述他的專案構想。"),
    ]
    for w, pos, m, ex_en, ex_zh in demo_vocabs:
        add_saved_vocab(username, w, pos, m, ex_en, ex_zh)

    log_system_event(username, user_role, "載入示範資料", "一鍵生成 6 輪漸進式情緒學習紀錄與精選單字")

# 使用 @st.cache_data 快取語音 MP3 bytes，避免重複請求 Google TTS 造成延遲
@st.cache_data(show_spinner=False, max_entries=200)
def text_to_speech_bytes(text: str) -> bytes:
    audio_fp = io.BytesIO()
    tts = gTTS(text=text, lang='en')
    tts.write_to_fp(audio_fp)
    return audio_fp.getvalue()

def emotion_to_score(emotion_str: str) -> int:
    if "自信" in emotion_str or "Confident" in emotion_str:
        return 5
    elif "平靜" in emotion_str or "Calm" in emotion_str:
        return 4
    elif "緊張" in emotion_str or "Nervous" in emotion_str:
        return 3
    elif "挫折" in emotion_str or "Frustrated" in emotion_str:
        return 2
    elif "低落" in emotion_str or "Sad" in emotion_str:
        return 1
    return 3

# 圖形驗證碼（CAPTCHA）生成器
def generate_captcha_text(length: int = 4) -> str:
    chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "".join(random.choices(chars, k=length))

def render_captcha_image(text: str) -> io.BytesIO:
    width, height = 160, 52
    image = Image.new("RGB", (width, height), (245, 247, 252))
    draw = ImageDraw.Draw(image)

    for _ in range(6):
        x1, y1 = random.randint(0, width), random.randint(0, height)
        x2, y2 = random.randint(0, width), random.randint(0, height)
        color = (random.randint(140, 200), random.randint(140, 200), random.randint(160, 220))
        draw.line([(x1, y1), (x2, y2)], fill=color, width=2)

    for _ in range(120):
        x, y = random.randint(0, width - 1), random.randint(0, height - 1)
        draw.point((x, y), fill=(random.randint(120, 190), random.randint(120, 190), random.randint(120, 190)))

    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except IOError:
        font = ImageFont.load_default()

    for idx, char in enumerate(text):
        x = 20 + idx * 32 + random.randint(-3, 3)
        y = random.randint(8, 16)
        char_color = (random.randint(20, 80), random.randint(40, 110), random.randint(110, 180))
        draw.text((x, y), char, font=font, fill=char_color)

    image = image.filter(ImageFilter.SMOOTH)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    return buf

# 展示模式 6 位數驗證碼產生與校驗
def generate_demo_otp(purpose: str, target_account: str) -> str:
    code = f"{random.randint(0, 999999):06d}"
    st.session_state[f"otp_{purpose}"] = {
        "account": target_account.strip(),
        "code": code,
        "expires_at": time.time() + OTP_EXPIRE_SECONDS
    }
    return code

def verify_demo_otp(purpose: str, target_account: str, input_code: str) -> tuple[bool, str]:
    record = st.session_state.get(f"otp_{purpose}")
    if not record:
        return False, "請先點擊「📩 取得 6 位數驗證碼」。"
    if record["account"] != target_account.strip():
        return False, "輸入的帳號與接收驗證碼的帳號不一致，請重新取得驗證碼。"
    if time.time() > record["expires_at"]:
        del st.session_state[f"otp_{purpose}"]
        return False, "驗證碼已過期（超過 5 分鐘），請重新取得。"
    if hmac.compare_digest(record["code"], input_code.strip()):
        del st.session_state[f"otp_{purpose}"]
        return True, "驗證成功"
    return False, "6 位數驗證碼錯誤，請檢查上方綠色提示框中的數字。"

init_db()
# =========================================================================

# 3. 注入現代 EdTech 高質感 CSS 樣式（支援 primary/secondary 雙態膠囊導覽按鈕）
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700;900&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Noto Sans TC', sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at top right, #eef2ff 0%, #f8fafc 45%, #f1f5f9 100%);
    }

    .stDeployButton {display: none !important;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
        border-right: 1px solid #e2e8f0;
    }

    .hero-badge {
        display: inline-block;
        background: linear-gradient(135deg, #e0e7ff 0%, #ede9fe 100%);
        color: #4f46e5;
        font-size: 0.85rem;
        font-weight: 700;
        padding: 6px 16px;
        border-radius: 999px;
        margin-bottom: 10px;
        border: 1px solid #c7d2fe;
        letter-spacing: 0.5px;
    }
    .main-title {
        font-size: 2.4rem !important;
        font-weight: 900;
        background: linear-gradient(135deg, #1e1b4b 0%, #4338ca 50%, #7c3aed 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin: 0 0 6px 0;
        letter-spacing: -0.5px;
    }
    .sub-title {
        text-align: center;
        color: #64748b;
        font-size: 1.02rem;
        margin-bottom: 20px;
        font-weight: 400;
    }

    /* 數據儀表板 Metric 卡片美化 */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #ffffff 0%, #f8faff 100%);
        border: 1px solid #e0e7ff;
        border-radius: 14px;
        padding: 14px 18px;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.05);
        transition: transform 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.1);
    }
    [data-testid="stMetricLabel"] {
        font-weight: 700 !important;
        color: #475569 !important;
        font-size: 0.9rem !important;
    }
    [data-testid="stMetricValue"] {
        font-weight: 800 !important;
        color: #1e1b4b !important;
        font-size: 1.65rem !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(255, 255, 255, 0.92);
        border-radius: 18px !important;
        border: 1px solid #e2e8f0 !important;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.04), 0 4px 10px -2px rgba(15, 23, 42, 0.02);
        padding: 8px;
    }

    /* 選中與一般操作按鈕 (primary / default) */
    .stButton > button[kind="primary"],
    .stButton > button:not([kind="secondary"]) {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        color: #ffffff !important;
        border-radius: 12px !important;
        border: none !important;
        padding: 0.58rem 1rem !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.28) !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stButton > button:not([kind="secondary"]):hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.38) !important;
    }

    /* 未選中導覽分頁按鈕 (secondary) */
    .stButton > button[kind="secondary"] {
        background: #f1f5f9 !important;
        color: #475569 !important;
        border-radius: 12px !important;
        border: 1px solid #e2e8f0 !important;
        padding: 0.58rem 1rem !important;
        font-weight: 700 !important;
        box-shadow: none !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button[kind="secondary"]:hover {
        background: #eef2ff !important;
        color: #4f46e5 !important;
        border-color: #c7d2fe !important;
    }

    .stDownloadButton>button {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%) !important;
        color: white !important;
        border-radius: 12px !important;
        border: none !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25) !important;
    }

    /* 內層小分頁 (st.tabs) 美化 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px !important;
        background-color: #e2e8f0 !important;
        padding: 6px !important;
        border-radius: 14px !important;
    }
    .stTabs button[role="tab"] {
        border-radius: 10px !important;
        padding: 8px 14px !important;
        font-weight: 700 !important;
        color: #475569 !important;
        background-color: transparent !important;
        border: none !important;
    }
    .stTabs button[role="tab"][aria-selected="true"] {
        background-color: #ffffff !important;
        color: #4f46e5 !important;
        box-shadow: 0 2px 8px rgba(79, 70, 229, 0.12) !important;
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- Session State 初始化 ---
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user_info = {}
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "🎙️ AI 情感口語對話"
if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None
if "last_shadow_audio_id" not in st.session_state:
    st.session_state.last_shadow_audio_id = None
if "show_report" not in st.session_state:
    st.session_state.show_report = False
if "report_content" not in st.session_state:
    st.session_state.report_content = ""
if "hint_content" not in st.session_state:
    st.session_state.hint_content = ""
if "daily_words" not in st.session_state:
    st.session_state.daily_words = []
if "quiz_item" not in st.session_state:
    st.session_state.quiz_item = None
if "quiz_score" not in st.session_state:
    st.session_state.quiz_score = {"correct": 0, "total": 0}
if "shadow_data" not in st.session_state:
    st.session_state.shadow_data = None
if "shadow_eval" not in st.session_state:
    st.session_state.shadow_eval = None
if "reading_data" not in st.session_state:
    st.session_state.reading_data = None
if "writing_eval" not in st.session_state:
    st.session_state.writing_eval = None

for cap_key in ["captcha_login", "captcha_register", "captcha_reset"]:
    if cap_key not in st.session_state:
        st.session_state[cap_key] = generate_captcha_text()

# =========================================================================
# 4. 未登入狀態：中央置中卡片 + 三大獨立分頁（登入 / 註冊 / 忘記密碼）
# =========================================================================
if not st.session_state.logged_in:
    st.markdown("""
        <style>
            [data-testid="stSidebar"] {display: none;}
            [data-testid="collapsedControl"] {display: none;}
        </style>
    """, unsafe_allow_html=True)

    st.markdown("<div style='text-align: center; padding-top: 1rem;'><span class='hero-badge'>✨ AI 情感運算 × 聽說讀寫全方位雙語教練</span></div>", unsafe_allow_html=True)
    st.markdown("<h1 class='main-title'>🎓 AuraSpeak AI 英語家教</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>結合「情感口語對話」、「跟讀發音評測」、「單字片語特訓」、「分級短文閱讀」與「寫作潤飾診所」</p>", unsafe_allow_html=True)

    col_left, col_center, col_right = st.columns([1, 1.55, 1])
    with col_center:
        with st.container(border=True):
            tab_login, tab_register, tab_reset = st.tabs(["🔑 學員登入", "📝 註冊新學員", "🔄 忘記密碼"])

            # ---------- 分頁 1：學員登入 ----------
            with tab_login:
                st.subheader("歡迎回來")
                login_user = st.text_input("帳號 / 電子郵件", placeholder="請輸入帳號或 Email", key="login_user")
                login_pass = st.text_input("密碼", type="password", placeholder="請輸入密碼", key="login_pass")

                c1, c2, c3 = st.columns([2, 1.4, 0.7])
                with c1:
                    login_cap_in = st.text_input("圖形驗證碼", placeholder="輸入右側 4 碼", key="login_cap_in")
                with c2:
                    st.write("")
                    st.image(render_captcha_image(st.session_state.captcha_login), use_container_width=True)
                with c3:
                    st.write("")
                    if st.button("🔄", key="ref_login_cap", help="重新產生圖形驗證碼"):
                        st.session_state.captcha_login = generate_captcha_text()
                        st.rerun()

                if st.button("🚀 進入學習平台", use_container_width=True, key="btn_login"):
                    if not login_user.strip() or not login_pass:
                        st.warning("⚠️ 請完整填寫帳號與密碼。")
                    elif login_cap_in.strip().upper() != st.session_state.captcha_login:
                        st.error("❌ 圖形驗證碼不正確，請重新輸入。")
                        st.session_state.captcha_login = generate_captcha_text()
                    else:
                        conn = sqlite3.connect("users.db")
                        cursor = conn.cursor()
                        cursor.execute(
                            "SELECT username, password, name, level, role FROM users WHERE username = ? AND password = ?",
                            (login_user.strip(), hash_password(login_pass))
                        )
                        user = cursor.fetchone()
                        conn.close()

                        if user:
                            user_role = user[4] if user[4] else "student"
                            st.session_state.logged_in = True
                            st.session_state.active_tab = "🎙️ AI 情感口語對話"
                            st.session_state.user_info = {
                                "username": user[0],
                                "name": user[2],
                                "level": user[3],
                                "role": user_role
                            }
                            st.session_state.messages = load_chat_history(user[0])
                            st.session_state.show_report = False
                            st.session_state.daily_words = []
                            st.session_state.quiz_item = None
                            st.session_state.captcha_login = generate_captcha_text()
                            log_system_event(user[0], user_role, "使用者登入", f"使用者「{user[2]}」成功登入系統")
                            st.success("登入成功！正在進入學習教室...")
                            time.sleep(0.4)
                            st.rerun()
                        else:
                            log_system_event(login_user or "未知", "guest", "登入失敗", "帳號或密碼驗證失敗")
                            st.error("❌ 帳號或密碼錯誤，請再試一次。")
                            st.session_state.captcha_login = generate_captcha_text()

            # ---------- 分頁 2：註冊新學員（註冊完成自動登入進入） ----------
            with tab_register:
                st.subheader("建立學習帳號")
                reg_name = st.text_input("您的姓名或英文暱稱", placeholder="例如：Ruby", key="reg_name")
                reg_user = st.text_input("設定帳號 / 電子郵件", placeholder="例如：ruby@example.com", key="reg_user")
                reg_level = st.select_slider(
                    "選擇目前英文程度",
                    options=["初級 (Beginner)", "中級 (Intermediate)", "高級 (Advanced)"],
                    value="中級 (Intermediate)",
                    key="reg_level"
                )

                c1, c2, c3 = st.columns([2, 1.4, 0.7])
                with c1:
                    reg_cap_in = st.text_input("圖形驗證碼", placeholder="先輸入右側 4 碼再取驗證碼", key="reg_cap_in")
                with c2:
                    st.write("")
                    st.image(render_captcha_image(st.session_state.captcha_register), use_container_width=True)
                with c3:
                    st.write("")
                    if st.button("🔄", key="ref_reg_cap", help="重新產生圖形驗證碼"):
                        st.session_state.captcha_register = generate_captcha_text()
                        st.rerun()

                if st.button("📩 取得 6 位數驗證碼", use_container_width=True, key="btn_reg_otp"):
                    if not reg_user.strip():
                        st.warning("⚠️ 請先輸入欲註冊的帳號或電子郵件！")
                    elif reg_cap_in.strip().upper() != st.session_state.captcha_register:
                        st.error("❌ 圖形驗證碼錯誤，請重新輸入後再取得驗證碼。")
                        st.session_state.captcha_register = generate_captcha_text()
                    else:
                        conn = sqlite3.connect("users.db")
                        cursor = conn.cursor()
                        cursor.execute("SELECT username FROM users WHERE username = ?", (reg_user.strip(),))
                        exists = cursor.fetchone()
                        conn.close()
                        if exists:
                            st.error("❌ 該帳號已被註冊，請直接切換至「🔑 學員登入」。")
                        else:
                            code = generate_demo_otp("register", reg_user.strip())
                            st.session_state["reg_otp_banner"] = f"【展示模式】已為 {reg_user.strip()} 產生註冊驗證碼：{code}（5 分鐘內有效）"
                            st.session_state.captcha_register = generate_captcha_text()

                if "reg_otp_banner" in st.session_state:
                    st.success(st.session_state["reg_otp_banner"])

                st.divider()
                reg_otp_in = st.text_input("6 位數驗證碼", max_chars=6, placeholder="請輸入上方顯示的 6 位數驗證碼", key="reg_otp_in")
                reg_pass = st.text_input("設定密碼 (Password)", type="password", placeholder="請設定您的登入密碼", key="reg_pass")

                if st.button("✨ 驗證並建立帳號（直接進入教室）", use_container_width=True, key="btn_reg_submit"):
                    if reg_user.strip() and reg_pass and reg_name.strip():
                        otp_ok, otp_msg = verify_demo_otp("register", reg_user.strip(), reg_otp_in)
                        if not otp_ok:
                            st.error(f"❌ {otp_msg}")
                        else:
                            clean_user = reg_user.strip()
                            clean_name = reg_name.strip()
                            conn = sqlite3.connect("users.db")
                            cursor = conn.cursor()
                            try:
                                cursor.execute(
                                    "INSERT INTO users (username, password, name, level, role) VALUES (?, ?, ?, ?, ?)",
                                    (clean_user, hash_password(reg_pass), clean_name, reg_level, "student")
                                )
                                conn.commit()
                                log_system_event(clean_user, "student", "帳號註冊", f"新學員「{clean_name}」完成註冊並自動登入（程度：{reg_level}）")

                                st.session_state.pop("reg_otp_banner", None)
                                st.session_state.logged_in = True
                                st.session_state.active_tab = "🎙️ AI 情感口語對話"
                                st.session_state.user_info = {
                                    "username": clean_user,
                                    "name": clean_name,
                                    "level": reg_level,
                                    "role": "student"
                                }
                                st.session_state.messages = load_chat_history(clean_user)
                                st.session_state.show_report = False
                                st.session_state.daily_words = []
                                st.session_state.quiz_item = None
                                st.success("🎉 註冊成功！正在自動登入並進入學習平台...")
                                time.sleep(0.5)
                                st.rerun()
                            except sqlite3.IntegrityError:
                                st.error("❌ 該帳號已被使用，請更換其他名稱。")
                            finally:
                                conn.close()
                    else:
                        st.warning("⚠️ 請完整填寫所有欄位！")

            # ---------- 分頁 3：忘記密碼 ----------
            with tab_reset:
                st.subheader("重設帳號密碼")
                rst_user = st.text_input("註冊時的帳號 / 電子郵件", placeholder="請輸入您的帳號", key="rst_user")

                c1, c2, c3 = st.columns([2, 1.4, 0.7])
                with c1:
                    rst_cap_in = st.text_input("圖形驗證碼", placeholder="先輸入右側 4 碼", key="rst_cap_in")
                with c2:
                    st.write("")
                    st.image(render_captcha_image(st.session_state.captcha_reset), use_container_width=True)
                with c3:
                    st.write("")
                    if st.button("🔄", key="ref_rst_cap", help="重新產生圖形驗證碼"):
                        st.session_state.captcha_reset = generate_captcha_text()
                        st.rerun()

                if st.button("📩 取得重設驗證碼", use_container_width=True, key="btn_rst_otp"):
                    if not rst_user.strip():
                        st.warning("⚠️ 請先輸入您的帳號！")
                    elif rst_cap_in.strip().upper() != st.session_state.captcha_reset:
                        st.error("❌ 圖形驗證碼錯誤，請重新輸入。")
                        st.session_state.captcha_reset = generate_captcha_text()
                    else:
                        conn = sqlite3.connect("users.db")
                        cursor = conn.cursor()
                        cursor.execute("SELECT username FROM users WHERE username = ?", (rst_user.strip(),))
                        exists = cursor.fetchone()
                        conn.close()
                        if not exists:
                            st.error("❌ 查無此帳號紀錄。")
                        else:
                            code = generate_demo_otp("reset", rst_user.strip())
                            st.session_state["rst_otp_banner"] = f"【展示模式】已為 {rst_user.strip()} 產生重設密碼驗證碼：{code}（5 分鐘內有效）"
                            st.session_state.captcha_reset = generate_captcha_text()

                if "rst_otp_banner" in st.session_state:
                    st.success(st.session_state["rst_otp_banner"])

                st.divider()
                rst_otp_in = st.text_input("6 位數重設驗證碼", max_chars=6, placeholder="請輸入上方顯示的 6 位數驗證碼", key="rst_otp_in")
                rst_new_pw = st.text_input("設定新密碼", type="password", placeholder="請輸入新密碼", key="rst_new_pw")

                if st.button("🔒 確認重設密碼", use_container_width=True, key="btn_rst_submit"):
                    if rst_user.strip() and rst_new_pw:
                        otp_ok, otp_msg = verify_demo_otp("reset", rst_user.strip(), rst_otp_in)
                        if not otp_ok:
                            st.error(f"❌ {otp_msg}")
                        else:
                            update_user_password(rst_user.strip(), rst_new_pw)
                            st.session_state.pop("rst_otp_banner", None)
                            log_system_event(rst_user.strip(), "student", "重設密碼", "使用者透過驗證碼重設密碼")
                            st.success("✅ 密碼已成功重設！請切換至「🔑 學員登入」登入。")
                    else:
                        st.warning("⚠️ 請完整填寫帳號與新密碼！")

# =========================================================================
# 5. 已登入狀態：完整 AuraSpeak 主介面
# =========================================================================
else:
    current_username = st.session_state.user_info["username"]
    student_name = st.session_state.user_info["name"]
    english_level = st.session_state.user_info["level"]
    current_role = st.session_state.user_info.get("role", "student")
    is_admin = (current_role == "admin")

    # --- 側邊欄 (Sidebar) 學員與管理員中心 ---
    with st.sidebar:
        st.markdown("<h2 style='color: #1e1b4b; font-weight: 800; font-size: 1.4rem; margin-bottom: 4px;'>🎓 學員學習中心</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color: #64748b; font-size: 0.85rem; margin-top: 0;'>個人化雲端學習檔案與權限管理</p>", unsafe_allow_html=True)

        role_badge_html = (
            "<span style='background-color:#fef3c7; color:#b45309; padding:2px 8px; border-radius:999px; font-size:0.75rem; font-weight:800;'>🛡️ 系統管理員</span>"
            if is_admin else
            "<span style='background-color:#e0e7ff; color:#4338ca; padding:2px 8px; border-radius:999px; font-size:0.75rem; font-weight:700;'>🎓 一般學員</span>"
        )
        
        st.markdown(f"""
            <div style='background: linear-gradient(135deg, #eef2ff 0%, #f5f3ff 100%); padding: 16px; border-radius: 14px; border: 1px solid #c7d2fe; margin: 12px 0 20px 0;'>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <div style='display: flex; align-items: center; gap: 6px;'>
                        <span style='height: 9px; width: 9px; background-color: #10b981; border-radius: 50%; display: inline-block;'></span>
                        <span style='color: #1e1b4b; font-weight: 800; font-size: 1.02rem;'>{student_name}</span>
                    </div>
                    {role_badge_html}
                </div>
                <div style='margin-top: 8px; font-size: 0.85rem; color: #4f46e5; font-weight: 600;'>
                    🎯 目標程度：{english_level}
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<p style='color: #334155; font-weight: 700; font-size: 0.95rem; margin-bottom: 10px;'>📊 學習分析與課堂管理</p>", unsafe_allow_html=True)
        
        if st.button("📊 結算今日課程報告", use_container_width=True):
            st.session_state.active_tab = "🎙️ AI 情感口語對話"
            st.session_state.show_report = True
            with st.spinner("AI 教學顧問正在分析您的情緒波動與文法弱點..."):
                st.session_state.report_content = generate_study_report(
                    student_name=student_name,
                    english_level=english_level,
                    records=st.session_state.messages
                )
            log_system_event(current_username, current_role, "生成課程報告", "產生個人化情緒曲線與學習診斷報告")
            st.balloons()
        
        if st.button("🗑️ 清空歷史對話紀錄", use_container_width=True):
            clear_chat_history(current_username)
            st.session_state.messages = []
            st.session_state.show_report = False
            st.session_state.report_content = ""
            st.session_state.hint_content = ""
            log_system_event(current_username, current_role, "清空對話紀錄", "使用者清空個人口說歷史對話")
            st.success("對話紀錄已清空！")
            st.rerun()

        if st.button("🌱 載入展示用學習曲線", use_container_width=True, help="一鍵生成 6 輪從緊張到自信的示範對話與單字，方便展示折線圖與報告"):
            seed_demo_learning_data(current_username, current_role)
            st.session_state.messages = load_chat_history(current_username)
            st.session_state.active_tab = "🎙️ AI 情感口語對話"
            st.success("已載入 6 輪示範學習紀錄！點擊上方「📊 結算今日課程報告」即可查看情緒曲線。")
            time.sleep(0.5)
            st.rerun()

        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
        with st.expander("🔑 修改登入密碼"):
            new_pw = st.text_input("輸入新密碼：", type="password", key="new_pw_input")
            if st.button("確認更新密碼", use_container_width=True):
                if new_pw:
                    update_user_password(current_username, new_pw)
                    log_system_event(current_username, current_role, "修改密碼", "使用者自行變更登入密碼")
                    st.success("✅ 密碼已成功更新！")
                else:
                    st.warning("請輸入新密碼")
            
        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
        if st.button("🚪 安全登出帳號", use_container_width=True):
            log_system_event(current_username, current_role, "使用者登出", f"使用者「{student_name}」登出系統")
            st.session_state.logged_in = False
            st.session_state.user_info = {}
            st.session_state.messages = []
            st.session_state.show_report = False
            st.session_state.daily_words = []
            st.session_state.quiz_item = None
            st.rerun()

    # --- 主畫面頂部 Hero 區塊 ---
    st.markdown("<div style='text-align: center;'><span class='hero-badge'>✨ AI 情感運算 × 聽說讀寫全方位雙語教練</span></div>", unsafe_allow_html=True)
    st.markdown("<h1 class='main-title'>AI 情緒識別與虛擬語言輔導平台</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>結合「情感口語對話」、「跟讀發音評測」、「單字片語特訓」、「分級短文閱讀」與「寫作潤飾診所」</p>", unsafe_allow_html=True)

    # --- 頂部 4 格學習數據儀表板卡片 ---
    saved_vocab_list = load_saved_vocab(current_username)
    user_turns = [m for m in st.session_state.messages if m["role"] == "user"]
    emo_msgs = [m for m in st.session_state.messages if m["role"] == "assistant" and m.get("emotion")]
    avg_conf = round(sum(emotion_to_score(m["emotion"]) for m in emo_msgs) / len(emo_msgs), 1) if emo_msgs else 4.0
    total_actions = get_user_practice_count(current_username)

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric("💬 累計口說對話", f"{len(user_turns)} 句", delta="持續開口進步中")
    with m_col2:
        st.metric("⭐ 收藏單字與片語", f"{len(saved_vocab_list)} 個", delta="雲端永久保存")
    with m_col3:
        st.metric("💖 平均口說自信指數", f"{avg_conf} / 5.0", delta="情感運算即時追蹤")
    with m_col4:
        st.metric("🏆 累計完成學習任務", f"{total_actions} 次", delta="聽說讀寫全紀錄")

    st.markdown("<div style='margin-top: 12px;'></div>", unsafe_allow_html=True)

    # --- 100% 等寬填滿整排、無右側留白、無紅線的膠囊導覽列 ---
    nav_items = [
        "🎙️ AI 情感口語對話",
        "🎧 跟讀與發音特訓",
        "📚 單字與片語特訓",
        "📰 分級短文閱讀",
        "✍️ 英文寫作診所",
    ]
    if is_admin:
        nav_items.append("🛡️ 系統管理後台")

    if st.session_state.active_tab not in nav_items:
        st.session_state.active_tab = nav_items[0]

    with st.container(border=True):
        nav_cols = st.columns(len(nav_items), gap="small")
        for col, label in zip(nav_cols, nav_items):
            with col:
                is_active = (st.session_state.active_tab == label)
                if st.button(
                    label,
                    key=f"nav_btn_{label}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary"
                ):
                    st.session_state.active_tab = label
                    st.rerun()

    st.markdown("<div style='margin-top: 8px;'></div>", unsafe_allow_html=True)

    # =====================================================================
    # 分頁一：AI 情感口語對話實戰
    # =====================================================================
    if st.session_state.active_tab == "🎙️ AI 情感口語對話":
        if st.session_state.show_report:
            with st.container(border=True):
                col_title, col_close = st.columns([5, 1])
                with col_title:
                    st.markdown(f"### 📈 {student_name} 同學的專屬學習與情緒診斷報告")
                with col_close:
                    if st.button("✖️ 關閉報告", use_container_width=True):
                        st.session_state.show_report = False
                        st.rerun()

                emotion_records = [
                    m for m in st.session_state.messages
                    if m["role"] == "assistant" and m.get("emotion")
                ]
                if emotion_records:
                    st.markdown("#### 💖 課堂情緒與自信波動曲線（1=低落, 2=挫折, 3=緊張, 4=平靜, 5=自信）")
                    chart_data = pd.DataFrame({
                        "對話輪次": [f"第 {i+1} 輪" for i in range(len(emotion_records))],
                        "自信與情緒穩定指數": [emotion_to_score(m["emotion"]) for m in emotion_records],
                        "偵測情緒標籤": [m["emotion"] for m in emotion_records]
                    }).set_index("對話輪次")
                    
                    st.line_chart(chart_data["自信與情緒穩定指數"], height=220)
                    with st.expander("查看各輪次詳細情緒標籤紀錄"):
                        st.dataframe(chart_data, use_container_width=True)

                st.markdown("---")
                st.markdown(st.session_state.report_content)

                st.download_button(
                    label="📥 下載專屬學習筆記 (.md)",
                    data=st.session_state.report_content,
                    file_name=f"{student_name}_AI英文學習報告_{datetime.now().strftime('%Y%m%d')}.md",
                    mime="text/markdown"
                )

        # 情境選擇與盲聽模式
        with st.container(border=True):
            st.markdown("<h3 style='color: #1e1b4b; margin-top:0; font-size:1.2rem;'>🎯 切換英文練習情境與訓練模式</h3>", unsafe_allow_html=True)
            scenarios = {
                "日常閒聊 (General Chat)": "你現在是一位溫柔的英文老師，正在跟學生進行輕鬆的日常閒聊。",
                "外商工作面試 (Job Interview)": "你現在是一位專業的科技公司面試官。你正在面試學生的軟體工程師職位，請用嚴謹但鼓勵的口吻用英文問他的專長或專案經驗。",
                "機場海關過關 (Airport Customs)": "你現在是一位嚴肅但公正的機場海關官員。你正在審查學生的入境資格，請用標準的英文詢問他來訪目的、預計停留時間與住宿地點。"
            }
            col_scen, col_mode = st.columns([3, 1])
            with col_scen:
                selected_scenario = st.selectbox("選擇一個情境開始角色扮演：", list(scenarios.keys()), label_visibility="collapsed")
            with col_mode:
                blind_listening = st.toggle("🎧 盲聽訓練模式", value=False, help="開啟後會隱藏老師的英文回覆文字，強迫訓練聽力！")

        st.markdown(f"<h5 style='color: #334155; margin-top: 12px;'>🎙️ 與虛擬導師即時對話（當前學員：{student_name}）</h5>", unsafe_allow_html=True)

        col1, col2, col3 = st.columns([1.2, 1.6, 3.2])
        with col1:
            audio_output = mic_recorder(
                start_prompt="🎤 語音輸入",
                stop_prompt="⏹️ 停止並送出",
                key='recorder'
            )
        with col2:
            if st.button("💡 不知道怎麼回？給我靈感"):
                with st.spinner("正在為您準備參考例句..."):
                    st.session_state.hint_content = generate_reply_hints(
                        english_level=english_level,
                        scenario_name=selected_scenario,
                        chat_history=st.session_state.messages
                    )

        if st.session_state.hint_content:
            st.info("💡 **AI 助教參考回答靈感**")
            st.markdown(st.session_state.hint_content)
            if st.button("收起靈感提示"):
                st.session_state.hint_content = ""
                st.rerun()

        user_text = ""
        audio_bytes = None

        if audio_output and audio_output.get('bytes'):
            current_audio_id = audio_output.get('id')
            if current_audio_id != st.session_state.last_audio_id:
                st.session_state.last_audio_id = current_audio_id
                audio_bytes = audio_output['bytes']

        if text_input := st.chat_input("或者在這裡輸入英文訊息，按 Enter 送出..."):
            user_text = text_input

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"], unsafe_allow_html=True)

        if user_text or audio_bytes:
            st.session_state.hint_content = ""
            spinner_msg = "🎧 AI 導師正在聆聽您的語氣、停頓並分析情緒..." if audio_bytes else "🤔 AI 導師正在思考並分析您的情緒..."
            
            with st.spinner(spinner_msg):
                try:
                    result = talk_to_teacher(
                        student_name=student_name,
                        english_level=english_level,
                        scenario_prompt=scenarios[selected_scenario],
                        chat_history=st.session_state.messages,
                        user_text=user_text,
                        audio_bytes=audio_bytes
                    )
                    
                    final_user_text = result.transcribed_text if audio_bytes else user_text
                    user_display_md = f"🎙️ *(語音辨識)*：{final_user_text}" if audio_bytes else final_user_text
                    
                    with st.chat_message("user"):
                        st.markdown(user_display_md)
                    save_chat_message(
                        username=current_username,
                        role="user",
                        content=user_display_md,
                        raw_text=final_user_text
                    )
                    st.session_state.messages.append({
                        "role": "user",
                        "content": user_display_md,
                        "raw_text": final_user_text
                    })
                    
                    mode_badge = "🎧 聲學語氣 + 語意雙重分析" if audio_bytes else "📝 語意情感分析"
                    emotion_html = f"""
                    <div style='background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%); padding: 16px; border-radius: 14px; border-left: 5px solid #f59e0b; margin: 12px 0; box-shadow: 0 2px 8px rgba(245, 158, 11, 0.08);'>
                        <div style='display: flex; justify-content: space-between; align-items: center;'>
                            <h4 style='margin:0; color: #92400e; font-size: 1rem;'>📊 即時情感運算與語氣感知</h4>
                            <span style='background-color: #fde68a; color: #78350f; padding: 3px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;'>{mode_badge}</span>
                        </div>
                        <p style='margin: 8px 0 0 0; font-weight: 700; color: #78350f;'>當前情緒狀態：【{result.detected_emotion}】</p>
                        <p style='margin: 4px 0 0 0; font-size: 0.9rem; color: #92400e;'>💡 分析依據：{result.emotion_reason}</p>
                    </div>
                    """
                    
                    if blind_listening:
                        teacher_text_block = "<div style='padding: 14px; background-color: #f1f5f9; border-radius: 12px; color: #475569; font-style: italic; border: 1px solid #cbd5e1;'>🎧 【盲聽訓練模式已開啟】請先點擊下方播放器聆聽導師的語音回應，訓練英文聽力！</div>"
                    else:
                        teacher_text_block = f"<div style='font-size: 1.1rem; line-height: 1.65; color: #0f172a; padding: 4px 0;'>{result.teacher_response}</div>"

                    full_response_html = f"""
                    {emotion_html}
                    {teacher_text_block}
                    <div style='margin-top: 14px; padding: 14px; background-color: #f8fafc; border-radius: 12px; border: 1px solid #e2e8f0;'>
                        <b style='color: #4f46e5;'>📝 虛擬導師文法與道地表達建議：</b><br>
                        <span style='font-size: 0.95rem; color: #334155; line-height: 1.5;'>{result.grammar_tip}</span>
                    </div>
                    """
                    
                    audio_stream = text_to_speech_bytes(result.teacher_response)
                    with st.chat_message("assistant"):
                        st.markdown(full_response_html, unsafe_allow_html=True)
                        st.audio(audio_stream, format="audio/mp3")
                    
                    save_chat_message(
                        username=current_username,
                        role="assistant",
                        content=full_response_html,
                        raw_text=result.teacher_response,
                        emotion=result.detected_emotion,
                        grammar_tip=result.grammar_tip
                    )
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_response_html,
                        "raw_text": result.teacher_response,
                        "emotion": result.detected_emotion,
                        "grammar_tip": result.grammar_tip
                    })

                    input_mode = "語音輸入" if audio_bytes else "文字輸入"
                    log_system_event(
                        current_username,
                        current_role,
                        "口說對話練習",
                        f"情境：{selected_scenario} | 模式：{input_mode} | 情緒：{result.detected_emotion}"
                    )
                    
                except Exception as e:
                    st.error(f"系統處理時發生異常：{e}")

    # =====================================================================
    # 分頁二：跟讀與發音準確度特訓 (Shadowing)
    # =====================================================================
    elif st.session_state.active_tab == "🎧 跟讀與發音特訓":
        with st.container(border=True):
            st.markdown("<h3 style='color: #1e1b4b; margin-top:0; font-size:1.25rem;'>🎧 跟讀與發音準確度特訓 (Shadowing Trainer)</h3>", unsafe_allow_html=True)
            st.caption(f"先聆聽標準母語示範發音，再按下麥克風跟著念一遍，AI 語音教練會比對你的發音清晰度與連音語調（目前程度：**{english_level}**）。")

            sh_c1, sh_c2 = st.columns([3, 1.2])
            with sh_c1:
                shadow_topic = st.selectbox(
                    "選擇跟讀練習主題：",
                    ["日常社交與寒暄 (Daily Small Talk)", "商務簡報與職場溝通 (Workplace & Meetings)", "海外旅遊與餐廳點餐 (Travel & Dining)", "自我介紹與面試表達 (Self-Introduction)"],
                    key="shadow_topic_sel"
                )
            with sh_c2:
                st.write("")
                st.write("")
                if st.button("🎯 抽取一句跟讀示範", use_container_width=True, key="btn_gen_shadow"):
                    with st.spinner("正在為您準備道地發音示範句..."):
                        try:
                            st.session_state.shadow_data = generate_shadowing_sentence(english_level, shadow_topic)
                            st.session_state.shadow_eval = None
                        except Exception as e:
                            st.error(f"生成失敗：{e}")

        if st.session_state.shadow_data:
            sd = st.session_state.shadow_data
            with st.container(border=True):
                st.markdown("#### 1️⃣ 聆聽示範句子並觀察發音提示")
                st.markdown(f"<div style='font-size: 1.35rem; font-weight: 800; color: #1e1b4b; padding: 12px; background: #eef2ff; border-radius: 12px;'>“{sd.sentence}”</div>", unsafe_allow_html=True)
                st.markdown(f"**中文翻譯：** {sd.translation}")
                st.info(f"🗣️ **發音與連音技巧提示：** {sd.pronunciation_focus}")
                st.audio(text_to_speech_bytes(sd.sentence), format="audio/mp3")

                st.divider()
                st.markdown("#### 2️⃣ 輪到你了！按下麥克風跟著念一遍")
                shadow_audio = mic_recorder(
                    start_prompt="🎤 開始跟讀錄音",
                    stop_prompt="⏹️ 停止並送出評分",
                    key="shadow_recorder"
                )

                if shadow_audio and shadow_audio.get("bytes"):
                    sh_id = shadow_audio.get("id")
                    if sh_id != st.session_state.last_shadow_audio_id:
                        st.session_state.last_shadow_audio_id = sh_id
                        with st.spinner("🎧 AI 發音教練正在逐字比對您的發音與語調..."):
                            try:
                                ev = evaluate_shadowing_audio(sd.sentence, shadow_audio["bytes"])
                                st.session_state.shadow_eval = ev
                                log_system_event(current_username, current_role, "跟讀發音特訓", f"準確度得分：{ev.accuracy_score}/100")
                            except Exception as e:
                                st.error(f"發音評測發生異常：{e}")

                if st.session_state.shadow_eval:
                    ev = st.session_state.shadow_eval
                    st.markdown("---")
                    sc1, sc2 = st.columns([1, 2.5])
                    with sc1:
                        st.metric("🎯 發音與完整度得分", f"{ev.accuracy_score} / 100 分")
                    with sc2:
                        st.markdown(f"**🎙️ 系統聽到的內容：** `{ev.spoken_text}`")
                        st.markdown(f"**🔍 需加強或漏念單字：** {ev.missed_or_unclear_words}")
                    st.success(f"💡 **發音教練指導建議：** {ev.coaching_tip}")

    # =====================================================================
    # 分頁三：每日單字與片語特訓（選主題學習 -> 隨堂測驗 -> 複習與造句）
    # =====================================================================
    elif st.session_state.active_tab == "📚 單字與片語特訓":
        with st.container(border=True):
            st.markdown("<h3 style='color: #1e1b4b; margin-top:0; font-size:1.25rem;'>1️⃣ 選擇主題學習：生成相關單字與片語</h3>", unsafe_allow_html=True)
            st.caption(f"選擇預設情境或輸入自訂主題，AI 將依據您的程度（**{english_level}**）生成專屬單字與片語卡片。")

            v_col1, v_col2, v_col3 = st.columns([2, 1.8, 1.2])
            with v_col1:
                preset_topic = st.selectbox(
                    "選擇主題情境：",
                    [
                        "日常高頻口說 (Daily Conversation)",
                        "職場與面試必備 (Business & Interview)",
                        "旅遊與機場實用 (Travel & Airport)",
                        "情感與表達觀點 (Feelings & Opinions)",
                        "✍️ 自訂主題關鍵字..."
                    ]
                )
            with v_col2:
                vocab_mode = st.selectbox(
                    "訓練類型：",
                    ["單字＋片語混合特訓 (Mixed)", "道地片語 (Phrases & Idioms)", "純單字 (Vocabulary)"]
                )
            with v_col3:
                vocab_count = st.radio("生成題數：", [3, 5], horizontal=True)

            custom_topic_text = ""
            if preset_topic == "✍️ 自訂主題關鍵字...":
                custom_topic_text = st.text_input(
                    "請輸入想學習的主題（例如：咖啡廳點餐、醫院看診、科技趨勢、校園生活）：",
                    placeholder="輸入自訂主題..."
                )

            if st.button("✨ 生成主題單字與片語", use_container_width=True):
                final_topic = custom_topic_text.strip() if (preset_topic == "✍️ 自訂主題關鍵字..." and custom_topic_text.strip()) else preset_topic
                past_records = load_vocab_history(current_username)
                learned_list = [r["單字 / 片語"] for r in past_records]
                with st.spinner(f"AI 教練正在為您整理「{final_topic}」的 {vocab_count} 個{vocab_mode}..."):
                    try:
                        st.session_state.daily_words = generate_daily_vocab(
                            english_level=english_level,
                            topic=final_topic,
                            mode=vocab_mode,
                            count=vocab_count,
                            learned_words=learned_list
                        )
                        st.session_state.quiz_item = None
                        log_system_event(
                            current_username,
                            current_role,
                            "生成單字題卡",
                            f"主題：{final_topic} | 類型：{vocab_mode} | 數量：{vocab_count}題"
                        )
                    except Exception as e:
                        st.error(f"生成失敗，請稍後再試：{e}")

        normalized_daily_words = []
        if st.session_state.daily_words:
            st.markdown("#### 📖 本次主題單字與片語卡片（聽發音、看例句、可收藏複習）")
            cols_cards = st.columns(2)
            for idx, item in enumerate(st.session_state.daily_words):
                word_str = getattr(item, "word", None) or (item.get("word", "") if isinstance(item, dict) else "")
                pos_str = getattr(item, "part_of_speech", None) or (item.get("part_of_speech", "") if isinstance(item, dict) else "")
                meaning_str = getattr(item, "meaning", None) or (item.get("meaning", "") if isinstance(item, dict) else "")
                example_str = getattr(item, "example_sentence", None) or (item.get("example_sentence", "") if isinstance(item, dict) else "")
                ex_zh_str = getattr(item, "example_translation", None) or (item.get("example_translation", "") if isinstance(item, dict) else "")

                normalized_daily_words.append({
                    "word": word_str,
                    "part_of_speech": pos_str,
                    "meaning": meaning_str,
                    "example_sentence": example_str,
                    "example_translation": ex_zh_str
                })

                with cols_cards[idx % 2]:
                    with st.container(border=True):
                        st.markdown(f"### {idx + 1}. {word_str}  `{pos_str}`")
                        st.markdown(f"**中文釋義：** {meaning_str}")
                        if example_str:
                            st.info(f"💬 **道地例句：** {example_str}\n\n🇹🇼 {ex_zh_str}")

                        btn_c1, btn_c2 = st.columns(2)
                        with btn_c1:
                            if st.button("🔊 聽發音", key=f"tts_word_{idx}", use_container_width=True):
                                st.audio(text_to_speech_bytes(word_str), format="audio/mp3")
                        with btn_c2:
                            if st.button("⭐ 收藏複習", key=f"save_card_{idx}", use_container_width=True):
                                ok, msg = add_saved_vocab(current_username, word_str, pos_str, meaning_str, example_str, ex_zh_str)
                                if ok:
                                    st.toast(msg, icon="✅")
                                else:
                                    st.toast(msg, icon="ℹ️")

                        with st.expander("✍️ 進階練習：用這個詞造句給 AI 批改"):
                            user_sent = st.text_input(
                                f"輸入包含「{word_str}」的英文句子：",
                                placeholder=f"例如：造一個使用 {word_str} 的句子...",
                                key=f"sent_input_{idx}"
                            )
                            if st.button("✅ 送出造句批改", key=f"eval_btn_{idx}", use_container_width=True):
                                if not user_sent.strip():
                                    st.warning("請先輸入您的英文造句！")
                                else:
                                    with st.spinner("AI 教練正在批改您的造句..."):
                                        try:
                                            eval_res = evaluate_user_sentence(
                                                word=word_str,
                                                meaning=meaning_str,
                                                user_sentence=user_sent.strip(),
                                                english_level=english_level
                                            )
                                            fb = getattr(eval_res, "feedback", None) or eval_res.get("feedback", "")
                                            bv = getattr(eval_res, "better_version", None) or eval_res.get("better_version", "")
                                            sc = getattr(eval_res, "score", None) or eval_res.get("score", 4)

                                            save_vocab_practice(
                                                username=current_username,
                                                word=word_str,
                                                meaning=meaning_str,
                                                user_sentence=user_sent.strip(),
                                                ai_feedback=fb,
                                                better_version=bv,
                                                score=int(sc)
                                            )
                                            st.success(f"🌟 評分：{'⭐' * int(sc)} ({sc}/5)\n\n**講評：** {fb}\n\n**道地改寫：** {bv}")
                                        except Exception as e:
                                            st.error(f"批改時發生錯誤：{e}")

        st.markdown("---")
        quiz_pool = normalized_daily_words if normalized_daily_words else saved_vocab_list

        with st.container(border=True):
            q_head1, q_head2 = st.columns([3.5, 1.5])
            with q_head1:
                st.markdown("<h3 style='color: #1e1b4b; margin-top:0; font-size:1.25rem;'>2️⃣ 隨堂小測驗（驗收剛剛學到的單字與片語）</h3>", unsafe_allow_html=True)
                source_label = "剛剛生成的單字與片語" if normalized_daily_words else "已收藏的單字本"
                st.caption(f"目前題庫來源：**{source_label}**（共 {len(quiz_pool)} 題可測驗）")
            with q_head2:
                st.metric("隨堂答對紀錄", f"{st.session_state.quiz_score['correct']} / {st.session_state.quiz_score['total']} 題")

            if not quiz_pool:
                st.info("💡 請先在上方「1️⃣ 選擇主題學習」生成單字與片語，學習完即可立刻進行隨堂測驗！")
            else:
                if st.button("🎲 開始測驗 / 下一題", use_container_width=True, key="btn_start_quiz"):
                    st.session_state.quiz_item = random.choice(quiz_pool)
                    st.session_state.pop("quiz_last_result", None)

                if st.session_state.quiz_item:
                    q = st.session_state.quiz_item
                    q_word = q["word"]
                    q_meaning = q["meaning"]
                    q_pos = q.get("part_of_speech", "")
                    q_ex = q.get("example_sentence", "")

                    st.markdown(f"#### ❓ 題目：請問中文意思為 **「{q_meaning}」** 的英文單字或片語是哪一個？")
                    if q_pos:
                        st.markdown(f"- **詞性提示：** `{q_pos}`")
                    if q_ex:
                        masked_ex = q_ex.replace(q_word, "________").replace(q_word.capitalize(), "________")
                        st.markdown(f"- **例句挖空提示：** *{masked_ex}*")

                    ans_col1, ans_col2 = st.columns([3, 1])
                    with ans_col1:
                        user_quiz_ans = st.text_input("請輸入英文單字或片語：", placeholder="請拼出正確的英文...", key="quiz_ans_input")
                    with ans_col2:
                        st.write("")
                        st.write("")
                        if st.button("✅ 送出答案", use_container_width=True, key="btn_check_quiz"):
                            if not user_quiz_ans.strip():
                                st.warning("請先輸入答案再送出！")
                            else:
                                st.session_state.quiz_score["total"] += 1
                                if user_quiz_ans.strip().lower() == q_word.strip().lower():
                                    st.session_state.quiz_score["correct"] += 1
                                    st.session_state["quiz_last_result"] = ("ok", f"🎉 答對了！正確答案就是 **{q_word}**（{q_meaning}）！")
                                    log_system_event(current_username, current_role, "單字隨堂測驗", f"答對題目：{q_word}")
                                else:
                                    st.session_state["quiz_last_result"] = ("err", f"❌ 答錯囉！你輸入的是 `{user_quiz_ans}`，正確答案是：**{q_word}**（{q_meaning}）")
                                    log_system_event(current_username, current_role, "單字隨堂測驗", f"答錯題目：{q_word}（作答：{user_quiz_ans}）")

                    if "quiz_last_result" in st.session_state:
                        res_type, res_msg = st.session_state["quiz_last_result"]
                        if res_type == "ok":
                            st.success(res_msg)
                        else:
                            st.error(res_msg)

        st.markdown("---")
        with st.container(border=True):
            st.markdown("<h3 style='color: #1e1b4b; margin-top:0; font-size:1.25rem;'>3️⃣ 複習專區：剛剛學習重點總覽與個人單字本</h3>", unsafe_allow_html=True)

            rev_tab1, rev_tab2, rev_tab3 = st.tabs([
                f"🔄 剛剛學習的單字片語 ({len(normalized_daily_words)})",
                f"⭐ 我的收藏複習單字本 ({len(saved_vocab_list)})",
                "📝 造句練習批改紀錄"
            ])

            with rev_tab1:
                if not normalized_daily_words:
                    st.caption("尚未生成本次主題單字，請先至上方步驟 1 生成單字與片語。")
                else:
                    review_df = pd.DataFrame([
                        {
                            "單字 / 片語": w["word"],
                            "詞性": w["part_of_speech"],
                            "中文釋義": w["meaning"],
                            "精選例句": w["example_sentence"],
                            "例句翻譯": w["example_translation"]
                        }
                        for w in normalized_daily_words
                    ])
                    st.dataframe(review_df, use_container_width=True)
                    if st.button("📥 全部加入我的收藏複習單字本", key="btn_save_all_daily"):
                        added_cnt = 0
                        for w in normalized_daily_words:
                            ok, _ = add_saved_vocab(
                                current_username,
                                w["word"],
                                w["part_of_speech"],
                                w["meaning"],
                                w["example_sentence"],
                                w["example_translation"]
                            )
                            if ok:
                                added_cnt += 1
                        st.success(f"✅ 已將 {added_cnt} 個新單字片語加入你的收藏單字本！")
                        time.sleep(0.4)
                        st.rerun()

            with rev_tab2:
                if not saved_vocab_list:
                    st.caption("目前單字本還是空的，點擊單字卡片上的「⭐ 收藏複習」即可永久保存！")
                else:
                    for sv in saved_vocab_list:
                        sv_c1, sv_c2, sv_c3 = st.columns([4, 0.8, 0.6])
                        with sv_c1:
                            st.markdown(f"**{sv['word']}** `{sv['part_of_speech']}` — {sv['meaning']}")
                            if sv["example_sentence"]:
                                st.caption(f"例句：{sv['example_sentence']} ({sv['example_translation']})")
                        with sv_c2:
                            if st.button("🔊", key=f"sv_tts_{sv['id']}", help="聽發音"):
                                st.audio(text_to_speech_bytes(sv["word"]), format="audio/mp3")
                        with sv_c3:
                            if st.button("🗑️", key=f"sv_del_{sv['id']}", help="從單字本移除"):
                                delete_saved_vocab(sv["id"], current_username)
                                st.rerun()

            with rev_tab3:
                vocab_records = load_vocab_history(current_username)
                if vocab_records:
                    st.dataframe(pd.DataFrame(vocab_records), use_container_width=True)
                else:
                    st.caption("目前尚無造句練習紀錄，可展開單字卡片中的「✍️ 進階練習：用這個詞造句給 AI 批改」進行練習！")

    # =====================================================================
    # 分頁四：AI 分級短文閱讀與聽力理解
    # =====================================================================
    elif st.session_state.active_tab == "📰 分級短文閱讀":
        with st.container(border=True):
            st.markdown("<h3 style='color: #1e1b4b; margin-top:0; font-size:1.25rem;'>📰 AI 分級短文閱讀與聽力理解</h3>", unsafe_allow_html=True)
            st.caption(f"依您的程度（**{english_level}**）與收藏單字庫，即時生成英文短文、語音朗讀與 3 題閱讀測驗。")

            rd_c1, rd_c2 = st.columns([3, 1.2])
            with rd_c1:
                reading_topic = st.selectbox(
                    "選擇閱讀文章主題：",
                    ["科技與 AI 生活 (Technology & Future)", "職場成長與時間管理 (Career & Productivity)", "世界文化與旅遊見聞 (Culture & Travel)", "心理健康與正向習慣 (Mindfulness & Habits)"],
                    key="reading_topic_sel"
                )
            with rd_c2:
                st.write("")
                st.write("")
                if st.button("📖 生成短文與測驗", use_container_width=True, key="btn_gen_reading"):
                    saved_words_only = [s["word"] for s in saved_vocab_list]
                    with st.spinner("AI 編輯正在為您撰寫分級短文與理解題目..."):
                        try:
                            st.session_state.reading_data = generate_graded_reading(english_level, reading_topic, saved_words_only)
                            log_system_event(current_username, current_role, "分級短文閱讀", f"生成短文：{st.session_state.reading_data.title}")
                        except Exception as e:
                            st.error(f"短文生成失敗：{e}")

        if st.session_state.reading_data:
            rd = st.session_state.reading_data
            with st.container(border=True):
                st.markdown(f"### 📑 {rd.title}")
                st.caption("🎧 點擊下方播放器可一邊聽母語發音、一邊進行聽讀訓練：")
                st.audio(text_to_speech_bytes(rd.article_en), format="audio/mp3")

                st.markdown(f"<div style='font-size: 1.08rem; line-height: 1.8; color: #1e293b; background: #f8fafc; padding: 18px; border-radius: 12px; border: 1px solid #e2e8f0; margin: 10px 0;'>{rd.article_en}</div>", unsafe_allow_html=True)

                with st.expander("🔍 查看中文全文翻譯與重點單字整理"):
                    st.markdown(f"**中文翻譯：**\n\n{rd.article_zh}")
                    st.markdown("**重點詞彙：**")
                    for kv in rd.key_vocabulary:
                        st.markdown(f"- {kv}")

                st.divider()
                st.markdown("#### 🧠 閱讀理解隨堂測驗（共 3 題）")
                user_choices = []
                for q_idx, q_obj in enumerate(rd.questions):
                    st.markdown(f"**Q{q_idx + 1}. {q_obj.question}**")
                    choice = st.radio(
                        f"請選擇 Q{q_idx + 1} 答案：",
                        q_obj.options,
                        key=f"rd_q_{q_idx}",
                        label_visibility="collapsed"
                    )
                    user_choices.append(choice)

                if st.button("✅ 送出閱讀測驗並查看解析", key="btn_submit_reading_quiz"):
                    correct_total = 0
                    for q_idx, q_obj in enumerate(rd.questions):
                        correct_opt = q_obj.options[q_obj.correct_index]
                        if user_choices[q_idx] == correct_opt:
                            correct_total += 1
                            st.success(f"Q{q_idx + 1} 答對！({correct_opt}) — {q_obj.explanation}")
                        else:
                            st.error(f"Q{q_idx + 1} 答錯！正確答案是：{correct_opt} — {q_obj.explanation}")
                    st.info(f"📊 本次閱讀測驗總得分：**{correct_total} / {len(rd.questions)} 題**")

    # =====================================================================
    # 分頁五：英文短文寫作與地道潤飾診所
    # =====================================================================
    elif st.session_state.active_tab == "✍️ 英文寫作診所":
        with st.container(border=True):
            st.markdown("<h3 style='color: #1e1b4b; margin-top:0; font-size:1.25rem;'>✍️ 英文短文寫作與地道潤飾診所</h3>", unsafe_allow_html=True)
            st.caption("練習將腦中的想法寫成完整的英文段落，AI 老師會從「文法、詞彙、自然度」三維度批改並提供母語人士潤飾範文。")

            writing_prompt = st.selectbox(
                "選擇今日寫作題目：",
                [
                    "Describe a challenge you overcame recently and what you learned from it. (描述最近克服的一個挑戰)",
                    "Write a polite email to your manager asking for a day off next Friday. (寫一封禮貌的英文請假信)",
                    "What is your favorite way to relax after a busy day, and why? (忙碌一天後你最喜歡的放鬆方式)",
                    "Do you think AI will change the way people learn languages in the future? (AI 如何改變未來的語言學習)"
                ],
                key="writing_prompt_sel"
            )

            user_essay = st.text_area(
                "請在下方輸入您的英文短文（建議 3～6 句話以上）：",
                height=160,
                placeholder="Write your English paragraph here...",
                key="user_essay_input"
            )

            if st.button("🪄 送出短文給 AI 老師批改潤飾", use_container_width=True, key="btn_eval_writing"):
                if len(user_essay.strip()) < 15:
                    st.warning("⚠️ 請至少輸入 15 個字元以上的完整英文句子喔！")
                else:
                    with st.spinner("✍️ AI 寫作老師正在逐句批改並潤飾成道地英文..."):
                        try:
                            st.session_state.writing_eval = evaluate_writing_essay(english_level, writing_prompt, user_essay.strip())
                            log_system_event(current_username, current_role, "英文寫作潤飾", f"題目：{writing_prompt[:25]}...")
                        except Exception as e:
                            st.error(f"批改失敗：{e}")

        if st.session_state.writing_eval:
            we = st.session_state.writing_eval
            with st.container(border=True):
                st.markdown("#### 📊 三維度寫作診斷評分")
                wc1, wc2, wc3 = st.columns(3)
                with wc1:
                    st.metric("📐 文法正確度", f"{we.grammar_score} / 100")
                with wc2:
                    st.metric("📚 詞彙豐富度", f"{we.vocabulary_score} / 100")
                with wc3:
                    st.metric("🌟 語氣自然度", f"{we.naturalness_score} / 100")

                st.info(f"💬 **AI 老師總評建議：**\n\n{we.overall_comment}")

                st.markdown("#### 🔍 逐句修正與地道替換對照")
                for comp in we.sentence_comparisons:
                    st.markdown(f"- {comp}")

                st.markdown("#### ✨ 母語人士潤飾範文（附語音朗讀）")
                st.success(we.polished_essay)
                st.audio(text_to_speech_bytes(we.polished_essay), format="audio/mp3")

    # =====================================================================
    # 分頁六：系統管理與後台紀錄（僅管理員可見）
    # =====================================================================
    elif is_admin and st.session_state.active_tab == "🛡️ 系統管理後台":
        with st.container(border=True):
            st.markdown("### 🛡️ 系統管理員後台與稽核日誌")
            conn = sqlite3.connect("users.db")
            users_df = pd.read_sql_query("SELECT username, name, level, role FROM users", conn)
            logs_df = pd.read_sql_query(
                "SELECT id, timestamp, username, user_role, action_type, detail FROM system_logs ORDER BY id DESC LIMIT 100",
                conn
            )
            conn.close()

            st.markdown("#### 👥 註冊學員與權限總覽")
            st.dataframe(users_df, use_container_width=True)

            st.markdown("#### 📜 系統操作與稽核日誌 (最新 100 筆)")
            st.dataframe(logs_df, use_container_width=True)