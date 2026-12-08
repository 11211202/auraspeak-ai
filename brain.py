import os
import time
from typing import List
import streamlit as st
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# =========================================================================
# 1. API Key 安全讀取與高可用自動重試機制
# =========================================================================
def _get_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"].strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


API_KEY = _get_api_key()
client = genai.Client(api_key=API_KEY) if API_KEY else None
MODEL_ID = "gemini-3.5-flash-lite"
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3-flash-preview"]


def _ensure_client() -> genai.Client:
    if client is None:
        raise RuntimeError(
            "尚未設定 GEMINI_API_KEY！若為雲端部署，請至 Streamlit Cloud 的 "
            "Settings -> Secrets 填入 GEMINI_API_KEY = \"您的金鑰\"。"
        )
    return client


def _call_gemini_with_retry(contents, config=None):
    ai_client = _ensure_client()
    last_err = None
    for model_name in FALLBACK_MODELS:
        for attempt in range(2):
            try:
                return ai_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_err = e
                err_str = str(e)
                if any(k in err_str for k in ["503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND"]):
                    time.sleep(1.2)
                    continue
                raise e
    raise RuntimeError(f"AI 伺服器目前尖峰忙碌中（503），已自動重試多次仍未回應，請稍候 10 秒再試一次。（詳細原因：{last_err}）")


# =========================================================================
# 2. Pydantic 結構化輸出模型
# =========================================================================
class TeacherReply(BaseModel):
    transcribed_text: str = Field(description="若為語音輸入，轉錄學生的英文內容；文字輸入則回傳原句")
    detected_emotion: str = Field(description="偵測到的情緒狀態，如：自信 (Confident)、平靜 (Calm)、緊張 (Nervous)、挫折 (Frustrated)、低落 (Sad)")
    emotion_reason: str = Field(description="用繁體中文簡述判斷該情緒的語氣或用字依據")
    teacher_response: str = Field(description="符合情境且符合學生程度的自然英文回覆")
    grammar_tip: str = Field(description="用繁體中文給予的文法修正或更道地的英文表達建議")


class VocabCard(BaseModel):
    word: str
    part_of_speech: str
    meaning: str
    example_sentence: str
    example_translation: str


class VocabListResponse(BaseModel):
    items: List[VocabCard]


class SentenceEval(BaseModel):
    feedback: str
    better_version: str
    score: int = Field(ge=1, le=5)


class ShadowingPrompt(BaseModel):
    sentence: str
    translation: str
    pronunciation_focus: str


class ShadowingEval(BaseModel):
    accuracy_score: int = Field(ge=0, le=100)
    spoken_text: str
    missed_or_unclear_words: str
    coaching_tip: str


class ReadingQuestion(BaseModel):
    question: str
    options: List[str]
    correct_index: int
    explanation: str


class GradedReading(BaseModel):
    title: str
    article_en: str
    article_zh: str
    key_vocabulary: List[str]
    questions: List[ReadingQuestion]


class WritingEval(BaseModel):
    grammar_score: int = Field(ge=0, le=100)
    vocabulary_score: int = Field(ge=0, le=100)
    naturalness_score: int = Field(ge=0, le=100)
    overall_comment: str
    sentence_comparisons: List[str]
    polished_essay: str


# =========================================================================
# 3. 核心 AI 教學功能函式
# =========================================================================
def talk_to_teacher(
    student_name: str,
    english_level: str,
    scenario_prompt: str,
    chat_history: list,
    user_text: str = "",
    audio_bytes: bytes = None
) -> TeacherReply:
    history_lines = []
    for msg in chat_history[-8:]:
        role_label = "Student" if msg["role"] == "user" else "Teacher"
        history_lines.append(f"{role_label}: {msg.get('raw_text', msg['content'])}")
    history_str = "\n".join(history_lines) if history_lines else "（無先前對話）"

    system_instruction = (
        f"{scenario_prompt}\n"
        f"學生姓名：{student_name}，英文程度：{english_level}。\n"
        "請分析學生的情緒狀態與語氣，用符合程度且具同理心的英文回應對話，並用繁體中文提供實用的文法或道地表達建議。"
    )

    contents = [f"近期對話紀錄：\n{history_str}\n"]
    if audio_bytes:
        contents.append("請聆聽以下學生的英文語音，先精準轉錄成英文文字，再分析聲學語氣與語意情緒並回覆：")
        contents.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/webm"))
    else:
        contents.append(f"學生輸入的英文訊息：{user_text}")

    response = _call_gemini_with_retry(
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=TeacherReply,
        ),
    )
    return response.parsed


def generate_reply_hints(english_level: str, scenario_name: str, chat_history: list) -> str:
    last_teacher = ""
    for msg in reversed(chat_history):
        if msg["role"] == "assistant":
            last_teacher = msg.get("raw_text", "")
            break

    prompt = (
        f"情境：{scenario_name}，學生程度：{english_level}。\n"
        f"老師上一句說：{last_teacher or '（剛開場，尚未發言）'}\n"
        "請用繁體中文列出 3 個適合學生接著回答的英文參考例句（附中文翻譯與簡短用法提示），使用 Markdown 條列式排版。"
    )
    response = _call_gemini_with_retry(contents=prompt)
    return response.text


def generate_study_report(student_name: str, english_level: str, records: list) -> str:
    if not records:
        return f"### 📊 {student_name} 的學習報告\n目前尚無對話紀錄，請先在「AI 情感口語對話」練習幾輪後再產生報告喔！"

    summary_lines = []
    for r in records[-20:]:
        who = "學生" if r["role"] == "user" else "AI導師"
        emo = f" [偵測情緒：{r['emotion']}]" if r.get("emotion") else ""
        tip = f" (建議：{r['grammar_tip']})" if r.get("grammar_tip") else ""
        summary_lines.append(f"- {who}{emo}：{r.get('raw_text', '')}{tip}")

    prompt = (
        f"請為學員「{student_name}」（程度：{english_level}）撰寫一份專業且溫暖的繁體中文課堂診斷報告，包含：\n"
        "1. 情緒與口說自信狀態總結\n2. 常見文法與用字盲點歸納\n3. 課後複習重點與下一步練習建議\n\n"
        "課堂對話紀錄：\n" + "\n".join(summary_lines)
    )
    try:
        response = _call_gemini_with_retry(contents=prompt)
        return response.text
    except Exception as e:
        return f"⚠️ **報告生成暫時忙碌**：{e}"


def generate_daily_vocab(english_level: str, topic: str, mode: str, count: int, learned_words: list) -> list:
    avoid_str = ", ".join(learned_words[:30]) if learned_words else "無"
    prompt = (
        f"請為英文程度「{english_level}」的台灣學習者，針對主題「{topic}」與訓練類型「{mode}」，"
        f"生成 {count} 個實用英文單字或片語（避開已學過的：{avoid_str}）。\n"
        "每個項目需包含英文單字/片語、詞性、繁體中文釋義、自然英文例句與繁體中文翻譯。"
    )
    response = _call_gemini_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=VocabListResponse,
        ),
    )
    return response.parsed.items


def evaluate_user_sentence(word: str, meaning: str, user_sentence: str, english_level: str) -> SentenceEval:
    prompt = (
        f"學生程度：{english_level}。目標單字/片語：「{word}」（{meaning}）。\n"
        f"學生的造句：「{user_sentence}」\n"
        "請用繁體中文批改文法與語意是否自然，給予 1~5 分（score），並提供一句更道地的英文改寫（better_version）。"
    )
    response = _call_gemini_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SentenceEval,
        ),
    )
    return response.parsed


def generate_shadowing_sentence(english_level: str, shadow_topic: str) -> ShadowingPrompt:
    prompt = (
        f"請為程度「{english_level}」的學生，針對主題「{shadow_topic}」設計一句適合跟讀練習的自然母語英文句子（10~18字），"
        "並附上繁體中文翻譯，以及繁體中文的連音、重音或弱讀發音技巧提示。"
    )
    response = _call_gemini_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ShadowingPrompt,
        ),
    )
    return response.parsed


def evaluate_shadowing_audio(target_sentence: str, audio_bytes: bytes) -> ShadowingEval:
    prompt = (
        f"示範標準英文句子為：「{target_sentence}」\n"
        "請聆聽學生的跟讀錄音，轉錄實際聽到的內容（spoken_text），"
        "給出 0~100 分的發音與完整度分數（accuracy_score），指出漏念或發音不清的單字（missed_or_unclear_words），"
        "並用繁體中文提供具體的發音調整建議（coaching_tip）。"
    )
    response = _call_gemini_with_retry(
        contents=[prompt, types.Part.from_bytes(data=audio_bytes, mime_type="audio/webm")],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ShadowingEval,
        ),
    )
    return response.parsed


def generate_graded_reading(english_level: str, reading_topic: str, saved_words: list) -> GradedReading:
    vocab_hint = f"若自然可融入以下單字：{', '.join(saved_words[:10])}" if saved_words else ""
    prompt = (
        f"請為程度「{english_level}」的學生撰寫一篇主題為「{reading_topic}」的英文短文（約 120~180 字）。{vocab_hint}\n"
        "需包含：英文標題（title）、英文短文（article_en）、繁體中文翻譯（article_zh）、"
        "5 個重點單字整理（key_vocabulary，格式如 `word (詞性) - 中文解釋`），"
        "以及 3 題四選一閱讀理解測驗（questions，每題 4 個選項、正確索引 0~3 與繁體中文解析）。"
    )
    response = _call_gemini_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GradedReading,
        ),
    )
    return response.parsed


def evaluate_writing_essay(english_level: str, writing_prompt: str, user_essay: str) -> WritingEval:
    prompt = (
        f"學生程度：{english_level}\n寫作題目：{writing_prompt}\n學生文章：\n{user_essay}\n\n"
        "請批改此篇英文短文，給予文法（grammar_score）、詞彙（vocabulary_score）、自然度（naturalness_score）0~100 分，"
        "用繁體中文寫出總評建議（overall_comment），列出逐句修正對照（sentence_comparisons），"
        "並提供一篇母語人士水準的英文潤飾範文（polished_essay）。"
    )
    response = _call_gemini_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=WritingEval,
        ),
    )
    return response.parsed