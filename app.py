# app.py – K-Medical Assistance System (Light theme + top-right language selector)

import os, io, requests
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from math import radians, sin, cos, asin, sqrt
from datetime import datetime as dt

try:
    # google-genai >= 0.3 uses this import path
    from google import genai
except Exception:
    genai = None  # graceful if package not installed

# ---------------- Page config ----------------
st.set_page_config(page_title="K-Medical Assistance System", layout="wide")

# ---------------- ENV load ----------------
  # enables os.getenv from .env (local dev)

# ---------------- THEME (LIGHT) + BASE STYLING ----------------
st.markdown(
    """
    <style>
      :root{
        --bg:#F8F8F8;            /* page background: very light gray */
        --panel:#FFFFFF;         /* cards / panels: white */
        --panel-soft:#F2F2F2;    /* soft card */
        --text:#333333;          /* base text: dark gray */
        --muted:#888888;         /* secondary text */
        --title:#00CED1;         /* titles (teal) */
        --border:#DDDDDD;        /* subtle borders */
        --accent:#00CED1;        /* accent / active tab line */
        --link:#007BFF;          /* links */
        --point-color:#FFD700;   /* highlight (gold) */
      }

      /* App chrome */
      [data-testid="stHeader"], [data-testid="stToolbar"] {display:none !important;}
      html, body {margin:0 !important; padding:0 !important; background:var(--bg) !important; color:var(--text) !important;}
      [data-testid="stAppViewContainer"] {padding:0 !important; background:var(--bg) !important; color:var(--text) !important;}
      .stApp { background:var(--bg) !important; color:var(--text) !important; }

      /* Make normal text use --text by default */
      .stApp, .stApp * { color:var(--text); }

      /* Headings & section titles -> title color */
      h1,h2,h3,h4,h5,h6,
      .k-welcome-title, .k-section-title, .k-subtitle { color:var(--title) !important; }
      .k-muted { color:var(--muted) !important; }
      .k-wrap { max-width:1100px; margin:0 auto; }

      /* Cards */
      .k-card { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:18px 20px; }
      .k-soft { background:var(--panel-soft) !important; border-color:var(--border) !important; }
      .k-emergency { background:var(--panel) !important; border:1px solid var(--point-color) !important; }
      .k-tight { margin-top:.25rem !important; }

      /* Sidebar */
      [data-testid="stSidebar"] { background:var(--panel) !important; border-right:1px solid var(--border) !important; }
      [data-testid="stSidebar"] > div:first-child { padding-top: 1rem; padding-bottom: 1rem; }

      /* Tabs: bigger & clearer */
      .stTabs, .stTabs [data-baseweb="tab-list"], .stTabs [data-baseweb="tab"] { background:var(--bg) !important; }
      .stTabs [data-baseweb="tab-list"] { gap:.75rem !important; }
      .stTabs [data-baseweb="tab"] {
        font-size:1.45rem !important;     /* bigger tab text */
        font-weight:800 !important;
        padding:.9rem 1.1rem !important;  /* larger clickable area */
      }
      .stTabs [aria-selected="true"] { border-bottom:4px solid var(--accent) !important; }

      /* Section sizes */
      .k-welcome-title { font-size:2.4rem; line-height:1.15; font-weight:800; }
      .k-tagline { font-size:1.15rem; font-weight:600; }
      .k-section-title { margin-top:1.45rem; margin-bottom:.4rem; font-size:1.4rem; font-weight:800; }

      /* Inputs on light */
      .stTextInput>div>div>input,
      .stTextArea textarea,
      .stSelectbox div[data-baseweb="select"] div,
      .stFileUploader,
      .stSlider, .stRadio { color:var(--text) !important; }
      .stTextInput>div>div,
      .stTextArea>div>div textarea,
      .stSelectbox div[data-baseweb="select"],
      .stFileUploader {
        background:var(--panel) !important; border:1px solid var(--border) !important;
      }

      /* Placeholder brightness */
      input::placeholder, textarea::placeholder { color:#666666 !important; opacity:1 !important; }
      [class*="Placeholder"] { color:#666666 !important; opacity:1 !important; }

      /* Links */
      a { color:var(--link) !important; }
      a:hover { text-decoration: underline; }

      /* Horizontal rules */
      hr { border: 0; border-top: 1px solid var(--border); }

      /* ---- TOP-RIGHT LANGUAGE SELECTOR ---- */
      .language-selector-box {
          position: fixed;
          top: 12px;
          right: 18px;
          z-index: 9999;
          background: var(--panel);
          border: 1px solid var(--border);
          padding: 6px 10px;
          border-radius: 10px;
          box-shadow: 0 2px 6px rgba(0,0,0,0.08);
      }
      .language-selector-box select {
          border: none !important;
          background: transparent !important;
          color: var(--text) !important;
          font-weight: 600;
          font-size: 0.9rem;
          outline: none !important;
      }
      .language-selector-box option {
          color: #333 !important;   /* dropdown popup entries */
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- TOP RIGHT LANGUAGE SELECTOR (global) ----------------
language_options = {
    "en": "English",
    "ko": "Korean",
    "fil": "Filipino",
    "ja": "Japanese",
    "zh": "Chinese",
    "vi": "Vietnamese",
    "ru": "Russian",
    "uz": "Uzbek",
    "ne": "Nepali",
    "es": "Spanish",
}

if "global_lang" not in st.session_state:
    st.session_state["global_lang"] = "en"

# Capture URL ?lang= param (compat for Streamlit versions)
lang_param = None
try:
    # Newer Streamlit
    qp = st.query_params
    if isinstance(qp, dict) and "lang" in qp:
        lang_param = qp.get("lang")
except Exception:
    # Older experimental API
    try:
        qp = st.experimental_get_query_params()
        if "lang" in qp:
            lang_param = qp.get("lang", [None])[0]
    except Exception:
        lang_param = None

if lang_param in language_options:
    st.session_state["global_lang"] = lang_param

selector_html = f"""
<div class="language-selector-box">
  <select onchange="window.location.href='?lang=' + this.value;">
    {''.join([
        f'<option value="{code}" {"selected" if st.session_state["global_lang"] == code else ""}>{label}</option>'
        for code, label in language_options.items()
    ])}
  </select>
</div>
"""
st.markdown(selector_html, unsafe_allow_html=True)

# Sync the global selection with per-tab UI language defaults
if "home_ui_lang" not in st.session_state:
    st.session_state["home_ui_lang"] = st.session_state["global_lang"]
if "home_ui_lang_welcome" not in st.session_state:
    st.session_state["home_ui_lang_welcome"] = st.session_state["global_lang"]

# ---------------- Secrets (Kakao) ----------------
KAKAO_REST = st.secrets.get("KAKAO_REST_API_KEY", os.getenv("KAKAO_REST_API_KEY", "YOUR_KAKAO_REST_API_KEY"))
KAKAO_JS = st.secrets.get("KAKAO_MAPS_JS_KEY", os.getenv("KAKAO_MAPS_JS_KEY", "YOUR_KAKAO_JS_KEY"))

# ---------------- Secrets (Gemini/Translation) ----------------
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY"))

if GEMINI_API_KEY and "gemini_client" not in st.session_state:
    try:
        if genai is not None:
            st.session_state["gemini_client"] = genai.Client(api_key=GEMINI_API_KEY)
        else:
            st.session_state["gemini_client"] = None
            st.warning("google-genai package not installed. Translation features disabled.")
    except Exception as e:
        st.error(f"Failed to initialize Gemini Client. Check API Key: {e}")
        st.session_state["gemini_client"] = None
elif "gemini_client" not in st.session_state:
    st.session_state["gemini_client"] = None

# ---------------- I18N (UI translations) ----------------
I18N = {
    "en": {
        "title":"K-Medical Assistance System",
        "finder_inputs":"Your Info & Filters",
        "ui_lang":"Interface Language",
        "staff_lang":"Preferred Language for Hospital Staff",
        "symptom":"Symptom (choose closest)",
        "symptom_placeholder":"Choose your Symptom",
        "department":"Department",
        "time":"Time Filter",
        "time_all":"All",
        "time_day":"Daytime",
        "time_night":"Night-Open",
        "min_rating":"Minimum rating",
        "home_search_label":"Search preferred hospital (name / Korean name / district)",
        "top_reco":"Top Recommendations",
        "match":"Match",
        "distance":"Distance",
        "rating":"Rating",
        "reviews":"reviews",
        "languages":"Languages",
        "hours_today":"Operating Hours (Today)",
        "phone":"Phone",
        "open_now":"Open Now",
        "closed":"Closed",
        "night":"Night-Open",
        "day":"Daytime",
        "open_map":"Open in Kakao Map",
        "no_results":"No hospitals match your filters.",
        "ui_lang_names":{
            "en":"English","ko":"Korean","fil":"Filipino","ja":"Japanese","zh":"Chinese",
            "vi":"Vietnamese","ru":"Russian","es":"Spanish","uz":"Uzbek","ne":"Nepali"
        },
        "tools_tab":"Language Tools",
        "translate_symptom":"Translate Symptoms",
        "explain_term":"Explain Medical Terms",
        "translate_prompt":"Enter a symptom in any language:",
        "translate_target":"Target Language (for translation):",
        "explain_prompt":"Enter a medical term to explain simply:",
        "korean":"Korean", "english":"English",
        "explanation_header":"Simple Explanation", "translation_header":"Translation Results",
        "voice_input": "Voice/Audio Input (MP3, WAV)",
        "uploading_audio": "Analyzing audio with Gemini...",
        "audio_prompt": "Or upload an audio file for transcription:",
        "transcribed_text_header": "Transcribed Text:",
    },
    "ko": {
        "title":"K-의료 지원 시스템",
        "finder_inputs":"내 정보 및 필터",
        "ui_lang":"인터페이스 언어",
        "staff_lang":"병원 지원 언어",
        "symptom":"증상 (가장 가까운 항목)",
        "symptom_placeholder":"증상을 선택하세요",
        "department":"진료과",
        "time":"시간 필터",
        "time_all":"전체",
        "time_day":"주간",
        "time_night":"야간 진료",
        "min_rating":"최소 평점",
        "home_search_label":"선호 병원 검색 (영문명 / 한글명 / 구·군)",
        "top_reco":"추천 병원",
        "match":"적합도",
        "distance":"거리",
        "rating":"평점",
        "reviews":"리뷰",
        "languages":"지원 언어",
        "hours_today":"오늘 영업 시간",
        "phone":"전화번호",
        "open_now":"지금 영업 중",
        "closed":"닫힘",
        "night":"야간",
        "day":"주간",
        "open_map":"카카오맵에서 열기",
        "no_results":"현재 필터에 맞는 병원이 없습니다.",
        "ui_lang_names":{
            "en":"English","ko":"한국어","fil":"필리핀어","ja":"日本語","zh":"中文",
            "vi":"Tiếng Việt","ru":"Русский","es":"Español","uz":"Oʻzbek","ne":"नेपाली"
        },
        "tools_tab":"언어 도구",
        "translate_symptom":"증상 번역",
        "explain_term":"의료 용어 설명",
        "translate_prompt":"어떤 언어로든 증상을 입력하세요:",
        "translate_target":"대상 언어 (번역):",
        "explain_prompt":"간단하게 설명할 의료 용어를 입력하세요:",
        "korean":"한국어", "english":"영어",
        "explanation_header":"간단 설명", "translation_header":"번역 결과",
        "voice_input": "음성/오디오 입력 (MP3, WAV)",
        "uploading_audio": "Gemini로 오디오 분석 중...",
        "audio_prompt": "또는 전사할 오디오 파일을 업로드하세요:",
        "transcribed_text_header": "전사된 텍스트:",
    },
}
def t(key, ui): 
    # Fallback to English if missing
    return I18N.get(ui, I18N["en"]).get(key, I18N["en"].get(key, key))

WELCOME_ABOUT_HTML = """
<div class='k-card'>
  <p class='k-muted'>
  The K-Medical Assistance System is designed to bridge the gap between international residents/visitors and the excellent healthcare network of South Korea.
  We simplify the search process by connecting you with hospitals and clinics based on your specific needs, ensuring clear communication and suitable care.
  </p>
  <h4 class='k-subtitle'>Why Use K-MAS?</h4>
  <ul>
    <li><b>Symptom Matching</b>: Find facilities specializing in your specific condition.</li>
    <li><b>Language Support</b>: Filter results to show hospitals with staff fluent in your preferred language.</li>
    <li><b>Verified Data</b>: Recommendations are based on official Korean medical data, current operating hours, and verified user ratings.</li>
  </ul>
</div>
"""

# ---------------- Data / Model ----------------
HOSPITAL_CSV_CONTENT = """hospital_id,hospital_name,korean_name,district,address,lat,lon,rating,reviews_count,is_night_open,spec_internal_medicine,spec_dermatology,spec_orthopedics,spec_emergency,spec_ent,spec_obgyn,spec_pediatrics,lang_ko,lang_en,lang_fil,lang_vi,lang_zh,lang_ru,lang_ne,lang_ja,lang_uz,mon_open,mon_close,tue_open,tue_close,wed_open,wed_close,thu_open,thu_close,fri_open,fri_close,sat_open,sat_close,sun_open,sun_close,last_review,insurance_accepted,phone
1,Sun Medical Center,선병원,Seo-gu,대전 서구 둔산중로 59,36.3453,127.387,4.2,820,1,1,0,1,1,1,0,0,1,1,1,1,0,1,0,0,0,0,09:00,18:00,09:00,18:00,09:00,18:00,09:00,18:00,09:00,17:00,09:00,13:00,,,,"Good doctors but the wait is long.",NHIS|Private,042-580-0001
2,Chungnam National University Hospital,충남대학교병원,Jung-gu,대전 중구 문화로 282,36.3216,127.4196,4.4,1350,1,1,1,1,1,1,1,1,1,1,1,0,1,1,0,0,0,08:30,17:30,08:30,17:30,08:30,17:30,08:30,17:30,08:30,17:30,,,,"Excellent care, very reliable for complex cases.",NHIS,042-280-8255
3,Daejeon St. Mary's Hospital,대전성모병원,Jung-gu,대전 중구 대흥로 64,36.3254,127.4236,4.1,620,0,1,0,1,1,1,1,1,1,1,1,0,0,0,0,0,0,09:00,17:00,09:00,17:00,09:00,17:00,09:00,17:00,09:00,17:00,09:00,12:00,,,,"Friendly staff, good English support in international clinic.",NHIS|Private,042-220-9000
4,Eulji University Hospital,을지대학교병원,Seo-gu,대전 서구 둔덕로 95,36.353,127.3867,4.0,540,1,1,1,1,1,1,1,0,1,1,1,0,0,0,0,0,0,09:00,18:00,09:00,18:00,09:00,18:00,09:00,18:00,09:00,18:00,09:00,13:00,,,,"Great for urgent care at night.",NHIS|Private,042-611-3000
5,Konyang University Hospital,건양대학교병원,Seo-gu,대전 서구 관저동로 158,36.3052,127.3408,4.3,910,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,08:30,17:30,08:30,17:30,08:30,17:30,08:30,17:30,08:30,17:30,08:30,12:30,,,,"Very modern facilities, easy access from the south.",NHIS,042-600-9114
"""

@st.cache_data
def load_hospitals():
    df = pd.read_csv(io.StringIO(HOSPITAL_CSV_CONTENT), index_col=False, engine="python")
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0).astype(float)
    df['reviews_count'] = pd.to_numeric(df['reviews_count'], errors='coerce').fillna(0).astype(int)
    binary_cols = [c for c in df.columns if c.startswith(("lang_", "spec_", "is_night_open"))]
    for col in binary_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    return df

class DummyModel:
    """A placeholder model that always returns a neutral score (0.5)."""
    def predict_proba(self, X):
        return np.array([[0.5, 0.5]] * len(X))

@st.cache_resource
def load_model():
    try:
        model = joblib.load("model.joblib")
        feature_cols = joblib.load("feature_cols.joblib")
        return model, feature_cols, False
    except Exception:
        model = DummyModel()
        feature_cols = [
            'distance_km', 'rating', 'reviews_count', 'is_night_open',
            'spec_internal_medicine', 'spec_dermatology',
            'spec_orthopedics', 'spec_emergency',
            'spec_ent', 'spec_obgyn', 'spec_pediatrics', 'lang_ko', 'lang_en', 'lang_fil',
            'lang_vi', 'lang_zh', 'lang_ru', 'lang_ne', 'lang_ja', 'lang_uz',
            'symptom_category_dermatology', 'symptom_category_emergency',
            'symptom_category_ent', 'symptom_category_internal_medicine',
            'symptom_category_obgyn', 'symptom_category_orthopedics',
            'symptom_category_pediatrics', 'user_language_en', 'user_language_fil',
            'user_language_ja', 'user_language_ko', 'user_language_ne',
            'user_language_ru', 'user_language_uz', 'user_language_vi',
            'user_language_zh'
        ]
        return model, feature_cols, True

hosp_df = load_hospitals()
model, feature_cols, using_dummy = load_model()

# ---------------- Mappings ----------------
SYMPTOM_TO_CATEGORY = {
    "fever": "internal_medicine", "cough": "internal_medicine",
    "rash": "dermatology", "acne": "dermatology",
    "sprain": "orthopedics", "fracture": "orthopedics",
    "bleeding": "emergency", "accident": "emergency",
    "ear pain": "ent", "sore throat": "ent",
    "pregnancy": "obgyn", "prenatal": "obgyn",
    "child fever": "pediatrics", "vaccination": "pediatrics",
}
LANG_LABELS = {
    "ko":"Korean","en":"English","fil":"Filipino","vi":"Vietnamese","zh":"Chinese",
    "ru":"Russian","ne":"Nepali","ja":"Japanese","uz":"Uzbek","es":"Spanish"
}
DEPARTMENTS = [
    "Select department…", "Internal Medicine", "Pediatrics", "Dermatology", "Orthopedics",
    "ENT (Otolaryngology)", "Obstetrics & Gynecology", "Emergency",
    "Dentistry", "Ophthalmology", "Psychiatry", "Neurology",
    "General Surgery", "Urology", "Rehabilitation", "Family Medicine"
]
DEPT_CODE = {
    "Internal Medicine": "internal_medicine", "Pediatrics": "pediatrics",
    "Dermatology": "dermatology", "Orthopedics": "orthopedics",
    "ENT (Otolaryngology)": "ent", "Obstetrics & Gynecology": "obgyn",
    "Emergency": "emergency", "Dentistry": "dentistry",
    "Ophthalmology": "ophthalmology", "Psychiatry": "psychiatry",
    "Neurology": "neurology", "General Surgery": "general_surgery",
    "Urology": "urology", "Rehabilitation": "rehabilitation",
    "Family Medicine": "family_medicine"
}

# ---------------- Helpers ----------------
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p = radians(lat2 - lat1)
    q = radians(lon2 - lon1)
    a = sin(p/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(q/2)**2
    return 2 * R * asin(np.sqrt(a))

def build_features_for(hrow, symptom_code, user_lang_code, u_lat, u_lon):
    distance_km = haversine_km(u_lat, u_lon, float(hrow["lat"]), float(hrow["lon"]))
    feat = {
        "distance_km": distance_km,
        "rating": hrow["rating"],
        "reviews_count": hrow["reviews_count"],
        "is_night_open": hrow["is_night_open"],
        "symptom_category": SYMPTOM_TO_CATEGORY.get(symptom_code, "internal_medicine"),
        "user_language": user_lang_code
    }
    for c in hrow.index:
        sc = str(c)
        if sc.startswith(("spec_", "lang_")):
            feat[sc] = int(hrow[c])
    feat_df = pd.DataFrame([feat])
    feat_df = pd.get_dummies(feat_df, columns=["symptom_category","user_language"], drop_first=False)
    for col in feature_cols:
        if col not in feat_df.columns:
            feat_df[col] = 0
    f_cols_to_use = [col for col in feature_cols if col in feat_df.columns]
    return feat_df[f_cols_to_use], distance_km

def get_opening_hours(r, current_time=dt.now()):
    ui_lang = st.session_state.get('home_ui_lang', 'en')
    day_map = {0:'mon', 1:'tue', 2:'wed', 3:'thu', 4:'fri', 5:'sat', 6:'sun'}
    day_prefix = day_map.get(current_time.weekday())

    is_night_open = int(r["is_night_open"]) == 1
    open_str = r.get(f'{day_prefix}_open')
    close_str = r.get(f'{day_prefix}_close')

    if pd.isna(open_str) or pd.isna(close_str) or open_str == '' or close_str == '':
        hours_str = t("closed", ui_lang)
        is_open_now = t("closed", ui_lang)
    else:
        try:
            open_dt = dt.strptime(open_str, '%H:%M').time()
            close_dt = dt.strptime(close_str, '%H:%M').time()
            current_t = current_time.time()
            hours_str = f"{open_str} - {close_str}"
            if open_dt <= current_t <= close_dt:
                is_open_now = t("open_now", ui_lang)
            else:
                is_open_now = t("closed", ui_lang)
        except ValueError:
            hours_str = f"{open_str} - {close_str}"
            is_open_now = "N/A"

    if is_night_open:
        is_open_now = t("night", ui_lang)

    return hours_str, is_open_now

def kakao_link(name, lat, lon):
    return f"https://map.kakao.com/link/map/{requests.utils.quote(str(name))},{lat},{lon}"

# ---------- Heuristic scoring (fallback when no model.joblib) ----------
def heuristic_score(row, distance_km, symptom_code, user_lang_code, time_filter, dept_choice):
    d = max(0.0, 1.0 - min(distance_km, 10.0) / 10.0)
    r = np.clip((float(row["rating"]) - 3.0) / 2.0, 0.0, 1.0)
    night_bonus = 0.15 if (time_filter.endswith("Night-Open") or time_filter.endswith("야간 진료")) and int(row["is_night_open"])==1 else 0.0
    lang_col = f"lang_{user_lang_code}"
    lang_bonus = 0.10 if (lang_col in row.index and int(row[lang_col])==1) else 0.0
    dept_bonus = 0.10
    if dept_choice and dept_choice != "Select department…":
        code = DEPT_CODE.get(dept_choice, "").lower()
        dept_bonus = 0.15 if (f"spec_{code}" in row.index and int(row[f"spec_{code}"])==1) else 0.0
    sym_code = SYMPTOM_TO_CATEGORY.get(symptom_code, "internal_medicine")
    spec_col = f"spec_{sym_code}"
    sym_bonus = 0.15 if (spec_col in row.index and int(row[spec_col])==1) else 0.0

    score = (0.40 * d) + (0.35 * r) + night_bonus + lang_bonus + dept_bonus + sym_bonus
    return float(np.clip(score, 0.0, 1.0))

# ---------------- Language Tools ----------------
def translate_symptom_tool(symptom: str, target_lang: str) -> str:
    if not symptom or not target_lang:
        return "**Error:** Please enter both a symptom and a target language."
    ui_lang = st.session_state.get('home_ui_lang', 'en')
    gemini_client = st.session_state.get("gemini_client")
    if not gemini_client:
        return ("**Error:** The Gemini API key (`GEMINI_API_KEY`) is not configured "
                "or `google-genai` is not installed.")
    TARGET_LANG_MAP = {"Korean": "ko", "English": "en",
                       "Filipino": "fil", "Japanese": "ja",
                       "Chinese": "zh", "Vietnamese": "vi",
                       "Russian": "ru", "Nepali": "ne",
                       "Uzbek": "uz", "Spanish": "es"}
    target_code = TARGET_LANG_MAP.get(target_lang, "ko")
    translated_text = "Translation failed."
    romanization = "N/A"
    try:
        if target_code == 'ko':
            prompt = (
                f"Translate the following symptom into Korean and provide the Revised Romanization in parentheses: "
                f"'{symptom}'. Format ONLY as: [Korean translation] ([Romanization])."
            )
        else:
            prompt = f"Translate the following symptom into {target_lang}: '{symptom}'. Provide only the translated text."
        response = gemini_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )
        full_result = (response.text or "").strip()
        if target_code == 'ko':
            if '(' in full_result and full_result.endswith(')'):
                translated_text = full_result.split('(', 1)[0].strip()
                romanization = full_result.rsplit(')', 1)[0].rsplit('(', 1)[-1].strip()
            else:
                translated_text = full_result
                romanization = "Romanization format error."
        else:
            translated_text = full_result
            romanization = "N/A"
    except Exception as e:
        return f"**Translation Error:** {e}"

    return f"""
    <h3>{t('translation_header', ui_lang)}</h3>
    <p><b>Input Symptom:</b> <code>{symptom}</code></p>
    <p><b>Target Language:</b> <code>{target_lang}</code></p>
    <hr/>
    <p><b>Translation:</b> <b>{translated_text}</b></p>
    <p style='font-size: 0.9em;'>({romanization})</p>
    <p class='k-muted k-tight' style='font-size: 0.9em; margin-top: 1rem;'>
    <i>Source: Generative AI (Gemini).</i></p>
    """

def transcribe_audio_tool(audio_file, target_lang: str) -> str:
    client = st.session_state.get("gemini_client")
    if not client:
        return "**Error:** The Gemini API key is not configured or google-genai not installed."
    if audio_file is None:
        return "**Error:** No audio file provided for transcription."
    ui_lang = st.session_state.get('home_ui_lang', 'en')
    st.info(t('uploading_audio', ui_lang))
    uploaded_file = None
    try:
        file_ext = audio_file.name.split('.')[-1].lower()
        mime_type_map = {'mp3': 'audio/mpeg','wav': 'audio/wav','m4a': 'audio/mp4','flac': 'audio/flac','ogg': 'audio/ogg'}
        mime_type = mime_type_map.get(file_ext, 'audio/mpeg')
        uploaded_file = client.files.upload(file=audio_file.getvalue(), mime_type=mime_type)
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=["Transcribe the audio. Provide ONLY the transcribed text, nothing else.", uploaded_file]
        )
        transcribed_text = (response.text or "").strip()
        if not transcribed_text:
            return "**Error:** Transcription failed. The audio file may be too quiet or unsupported."
        translation_result = translate_symptom_tool(transcribed_text, target_lang)
        return f"""
        <h3>{t('transcribed_text_header', ui_lang)}</h3>
        <p style='font-weight: bold;'>{transcribed_text}</p>
        <hr>
        {translation_result}
        """
    except Exception as e:
        return f"**Audio Processing Error:** Failed to process media with Gemini. Error: {e}"
    finally:
        if uploaded_file:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass

def explain_medical_term_tool(term: str) -> str:
    if not term:
        return "**Error:** Please enter a medical term to explain."
    if not st.session_state.get("gemini_client"):
        return ("**Error:** The Gemini API key is not configured or google-genai not installed.")
    client = st.session_state["gemini_client"]
    ui_lang = st.session_state.get('home_ui_lang', 'en')
    prompt = (
        f"Explain the medical term '{term}' simply to a non-expert user who speaks {t('english', ui_lang)}. "
        "Under 80 words. Provide one helpful analogy. Friendly tone."
    )
    try:
        response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
        simple_explanation = response.text or ""
        return f"""
        <h3>{t('explanation_header', ui_lang)}</h3>
        <p><b>Term Requested:</b> <code>{term}</code></p>
        <hr/>
        <p>{simple_explanation}</p>
        <p class='k-muted k-tight' style='font-size: 0.9em; margin-top: 1rem;'>
        <i>Source: Generative AI (Gemini).</i>
        Disclaimer: This information is for educational purposes only.
        Consult a medical professional for diagnosis or treatment.
        </p>
        """
    except Exception as e:
        return f"**Error:** Could not complete explanation due to an API error: {e}"

# ---------------- UI: Tabs ----------------
tab_welcome, tab_home, tab_tools = st.tabs(["Welcome", "Home", "Language Tools"])

# =======================
# WELCOME TAB
# =======================
with tab_welcome:
    with st.sidebar:
        ui_lang = st.selectbox(
            "Language",
            options=list(I18N["en"]["ui_lang_names"].keys()),
            format_func=lambda code: I18N["en"]["ui_lang_names"][code],
            index=list(I18N["en"]["ui_lang_names"].keys()).index(st.session_state["home_ui_lang_welcome"]),
            key="home_ui_lang_welcome"
        )
    st.markdown("<div class='k-wrap'>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='k-card k-soft'>
          <div class='k-welcome-title'>Welcome to the K-Medical Assistance System</div>
          <div class='k-tagline'>Your dedicated resource for finding reliable, accessible medical care in South Korea.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div class='k-section-title'>About This System</div>", unsafe_allow_html=True)
    st.markdown(WELCOME_ABOUT_HTML, unsafe_allow_html=True)
    st.markdown("<div class='k-section-title'>Important: Emergency & Safety</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='k-card k-emergency'>
          <p><b>This system is NOT for emergencies.</b></p>
          <p>For life-threatening emergencies, severe trauma, or immediate critical care, please dial <b>119</b>.</p>
          <p>For non-critical medical questions or general information, call the <b>1339 Emergency Medical Information Center</b>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

# =======================
# HOME TAB
# =======================
with tab_home:
    with st.sidebar:
        ui_lang = st.selectbox(
            "Language",
            options=list(I18N["en"]["ui_lang_names"].keys()),
            format_func=lambda code: I18N["en"]["ui_lang_names"][code],
            index=list(I18N["en"]["ui_lang_names"].keys()).index(st.session_state["home_ui_lang"]),
            key="home_ui_lang"
        )

    st.markdown(
        f"<div class='k-wrap'><h1 style='font-size:3rem; font-weight:900; color:var(--title); letter-spacing:.2px; margin:.2rem 0 1rem 0;'>{t('title', ui_lang)}</h1>",
        unsafe_allow_html=True
    )

    # ---------------- Your Info & Filters ----------------
    st.markdown(f"<div class='k-section-title'>{t('finder_inputs', ui_lang)}</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        staff_lang_codes = list(LANG_LABELS.keys())
        staff_lang_labels = [f"{LANG_LABELS[c]} ({c})" for c in staff_lang_codes]
        staff_lang_label = st.selectbox(t("staff_lang", ui_lang), staff_lang_labels, index=0, key="home_staff_lang")
        user_lang = staff_lang_label.rsplit("(", 1)[-1].replace(")", "")

    with col2:
        symptom_options = [t("symptom_placeholder", ui_lang)] + list(SYMPTOM_TO_CATEGORY.keys())
        symptom_choice = st.selectbox(t("symptom", ui_lang), symptom_options, index=0, key="home_symptom")

    with col3:
        dept_choice = st.selectbox(t("department", ui_lang), DEPARTMENTS, index=0, key="home_dept")

    col4, col5 = st.columns(2)
    with col4:
        time_filter = st.radio(t("time", ui_lang),
                               [t("time_all", ui_lang), t("time_day", ui_lang), t("time_night", ui_lang)],
                               horizontal=True, key="home_time")
    with col5:
        min_rating = st.slider(t("min_rating", ui_lang), 3.0, 5.0, 3.5, 0.1, key="home_rating")

    # Optional tip: symptom-category vs department mismatch
    effective_symptom = "fever" if symptom_choice == t("symptom_placeholder", ui_lang) else symptom_choice
    mapped = SYMPTOM_TO_CATEGORY.get(effective_symptom, "internal_medicine")
    mapped_label = [k for k, v in DEPT_CODE.items() if v == mapped]
    if dept_choice != "Select department…" and mapped_label and dept_choice != mapped_label[0]:
        st.caption(f"Tip: Symptom “{effective_symptom}” maps to {mapped_label[0]}; you selected {dept_choice} so results may be narrower.")

    if using_dummy:
        st.info("Using heuristic scoring (no trained model found). Add model.joblib + feature_cols.joblib to enable ML ranking.")

    # ---------------- Search and Results ----------------
    st.markdown("<hr style='margin-top: 1rem; margin-bottom: 1.5rem; border-top: 1px solid var(--border);'>", unsafe_allow_html=True)
    st.markdown(f"<h3>{t('home_search_label', ui_lang)}</h3>", unsafe_allow_html=True)
    q = st.text_input(
        t("home_search_label", ui_lang),
        value="",
        placeholder="Type hospital name, Korean name, or district…",
        key="home_search",
        label_visibility="collapsed",
    )
    st.markdown("<div class='k-tight'></div>", unsafe_allow_html=True)

    user_lat, user_lon = 36.35, 127.38  # Daejeon default
    cand = hosp_df.copy()

    # Filtering
    if dept_choice and dept_choice != "Select department…":
        code = DEPT_CODE.get(dept_choice, "").lower()
        one_hot_col = f"spec_{code}"
        if one_hot_col in cand.columns:
            cand = cand[cand[one_hot_col] == 1]
        else:
            st.warning(f"Department column '{one_hot_col}' not found. Showing all hospitals.")

    if time_filter == t("time_night", ui_lang):
        cand = cand[cand["is_night_open"] == 1]
    elif time_filter == t("time_day", ui_lang):
        cand = cand[cand["is_night_open"] == 0]

    cand = cand[cand["rating"] >= min_rating]

    results = cand.copy()
    if q.strip():
        ql = q.strip().lower()
        results = results[
            results["hospital_name"].str.lower().str.contains(ql, na=False)
            | results["korean_name"].str.lower().str.contains(ql, na=False)
            | results["district"].str.lower().str.contains(ql, na=False)
        ]

    st.write(f"**Debug:** {len(results)} hospitals match your filters (from {len(hosp_df)} total)")

    # Scoring
    rows = []
    if not results.empty:
        for _, row in results.iterrows():
            fdf, dist = build_features_for(row, effective_symptom, user_lang, user_lat, user_lon)

            if using_dummy:
                prob = heuristic_score(row, dist, effective_symptom, user_lang, time_filter, dept_choice)
            else:
                missing_cols = set(feature_cols) - set(fdf.columns)
                for col in missing_cols:
                    fdf[col] = 0
                fdf = fdf[feature_cols]
                prob = model.predict_proba(fdf)[:, 1][0] if not fdf.empty else 0.0

            rows.append((row["hospital_id"], prob, dist))

    if not rows:
        st.warning(t("no_results", ui_lang))
        st.markdown("</div>", unsafe_allow_html=True)
        st.stop()

    score_df = pd.DataFrame(rows, columns=["hospital_id", "match_prob", "distance_km"])
    merged = score_df.merge(hosp_df, on="hospital_id").sort_values("match_prob", ascending=False)

    # Display
    st.subheader(t("top_reco", ui_lang))
    for _, r in merged.head(5).iterrows():
        langs = [LANG_LABELS[code] for code in LANG_LABELS if f"lang_{code}" in r.index and int(r[f"lang_{code}"]) == 1]
        lang_str = ", ".join(langs) if langs else "N/A"
        hours_str, open_status = get_opening_hours(r)
        link = kakao_link(r["hospital_name"], r["lat"], r["lon"])
        st.markdown(
            f"""
            <div class='k-card' style='margin-bottom: 12px;'>
                <h3 style='margin-top:0; margin-bottom: 5px;'>
                  <a href="{link}" target="_blank" style='text-decoration: none; color: var(--title);'>
                    {r['hospital_name']} ({r['korean_name']})
                  </a>
                </h3>
                <p class='k-tight k-muted'>{r['address']}</p>
                <p class='k-tight' style='margin-top: 10px; margin-bottom: 5px; font-size: 1.05em;'>
                    <b>{t('match', ui_lang)}</b>: <span>{r['match_prob']:.2f}</span> |
                    <b>{t('distance', ui_lang)}</b>: {r['distance_km']:.1f} km
                </p>
                <p class='k-tight k-muted'>
                    <b>{t('rating', ui_lang)}</b>: {r['rating']:.1f} ({int(r['reviews_count'])} {t('reviews', ui_lang)}) |
                    <b>{t('languages', ui_lang)}</b>: {lang_str}
                </p>
                <p class='k-tight'>
                    <b>{t('hours_today', ui_lang)}</b>: {hours_str} |
                    <span style="font-weight: bold;">
                        {open_status}
                    </span>
                    <a href="{link}" target="_blank" style='margin-left: 15px; text-decoration: none; color: var(--link);'>
                        ({t('open_map', ui_lang)})
                    </a>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div class='k-section-title'>Interactive Map</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='k-card k-soft'>
        Map integration is optional here. Use a Kakao Map component, pass filtered hospital data
        and the KAKAO_JS_KEY to render results visually.
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown("</div>", unsafe_allow_html=True)

# =======================
# LANGUAGE TOOLS TAB
# =======================
with tab_tools:
    current_ui_lang = st.session_state.get('home_ui_lang', 'en')
    st.markdown(f"<div class='k-wrap'><h1 style='font-size:2rem; font-weight:800; color:var(--title);'>{t('tools_tab', current_ui_lang)}</h1>", unsafe_allow_html=True)

    col_trans, col_explain = st.columns(2)

    # Translate Symptoms (Text & Audio)
    with col_trans:
        st.subheader(t("translate_symptom", current_ui_lang))
        target_lang_options = list(LANG_LABELS.values())
        default_idx = target_lang_options.index("Korean") if "Korean" in target_lang_options else 0
        target_lang_choice = st.selectbox(
            t("translate_target", current_ui_lang),
            target_lang_options,
            index=default_idx,
            key="tool_target_lang",
        )
        st.markdown("<h5 style='margin-top:1.5rem; margin-bottom:.5rem;'>Text Input</h5>", unsafe_allow_html=True)
        symptom_in = st.text_area(
            t("translate_prompt", current_ui_lang),
            value="",
            placeholder="E.g., I have a terrible headache and nausea.",
            key="tool_symptom_in",
            height=80,
        )
        if st.button("Translate Text", key="btn_translate_text"):
            if symptom_in:
                result = translate_symptom_tool(symptom_in, target_lang_choice)
                st.markdown(result, unsafe_allow_html=True)
            else:
                st.warning("Please enter a symptom to translate.")
        st.markdown("<hr style='border-top: 1px dashed var(--border);'>", unsafe_allow_html=True)
        st.markdown("<h5 style='margin-top:1.5rem; margin-bottom:.5rem;'>Voice/Audio Input</h5>", unsafe_allow_html=True)
        audio_file = st.file_uploader(
            t("audio_prompt", current_ui_lang),
            type=['mp3', 'wav', 'm4a', 'flac', 'ogg'],
            key="tool_audio_in"
        )
        if audio_file is not None and st.button("Transcribe & Translate Audio", key="btn_translate_audio"):
            result = transcribe_audio_tool(audio_file, target_lang_choice)
            st.markdown(result, unsafe_allow_html=True)

    # Explain Medical Term
    with col_explain:
        st.subheader(t("explain_term", current_ui_lang))
        term_in = st.text_input(
            t("explain_prompt", current_ui_lang),
            value="Hypertension",
            key="tool_term_in"
        )
        if st.button("Explain", key="btn_explain"):
            result = explain_medical_term_tool(term_in)
            st.markdown(result, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
