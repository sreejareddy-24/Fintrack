import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date, timedelta
import json, os, io, re
from ml_engine import ExpenseClassifier, SavingsAdvisor, SpendingForecaster

# ─── Set API key so chatbot can reach Anthropic ───────────────────────────────
os.environ["ANTHROPIC_API_KEY"] = "your_api_key_here"

# ─── Category keyword map (shared by parser + ML hint) ────────────────────────
CATEGORY_KEYWORDS = {
    "Food & Dining": [
        "food","lunch","dinner","breakfast","meal","eat","restaurant","cafe",
        "coffee","tea","snack","canteen","biryani","pizza","burger","hotel",
        "swiggy","zomato","chai","tiffin","mess","dine","juice","bakery",
        "grocery","groceries","vegetables","fruits","milk","bread","rice",
        "dal","sabzi","chicken","mutton","fish","egg","dosa","idli","paratha",
        # Indian dairy / FMCG brands
        "nandini","amul","heritage","vijaya","aavin","mother dairy","kwality",
        "aashirvaad","fortune","saffola","maggi","bisleri","haldiram",
        "britannia","parle","sunfeast","mtr","chitale","iD fresh",
    ],
    "Transport": [
        "transport","uber","ola","auto","rickshaw","bus","train","metro",
        "cab","taxi","petrol","diesel","fuel","bike","scooter","car",
        "irctc","flight","airfare","ticket","toll","parking","rapido",
        "commute","travel","fare","vehicle","ride",
    ],
    "Entertainment": [
        "movie","cinema","pvr","inox","netflix","prime","hotstar","disney",
        "spotify","youtube","game","gaming","play","concert","show","event",
        "party","club","pub","bar","alcohol","beer","wine","fun","outing",
    ],
    "Shopping": [
        "shop","shopping","amazon","flipkart","myntra","meesho","clothes",
        "shirt","dress","shoes","bag","watch","gift","market","mall",
        "purchase","bought","buy","order","delivery","online","kirana",
        "stationery","book","pen","notebook","supply",
    ],
    "Health & Medical": [
        "medical","doctor","hospital","clinic","medicine","pharmacy","tablet",
        "injection","test","lab","health","dental","dentist","surgery",
        "apollo","chemist","drug","prescription","wellness","gym","fitness",
        "yoga","protein","supplement","sanitizer","mask",
    ],
    "Education": [
        "education","school","college","university","fees","tuition","course",
        "class","coaching","study","books","exam","certification","udemy",
        "coursera","training","workshop","seminar","library","hostel",
    ],
    "Utilities": [
        "electricity","water","gas","internet","wifi","broadband","mobile",
        "recharge","bill","utility","dth","cable","airtel","jio","bsnl",
        "vi","vodafone","postpaid","prepaid","topup","power","current",
    ],
    "Rent": [
        "rent","house","flat","apartment","pg","hostel rent","accommodation",
        "landlord","lease","deposit","room",
    ],
    "Personal Care": [
        "haircut","salon","spa","parlour","beauty","cosmetic","shampoo",
        "soap","toothpaste","lotion","cream","perfume","grooming","barber",
        "nykaa","mamaearth","personal care","hygiene","laundry","detergent",
    ],
    "Subscriptions": [
        "subscription","netflix","prime","hotstar","spotify","apple",
        "google","microsoft","adobe","linkedin","membership","annual",
        "monthly plan","renewal","saas","app","software","cloud",
    ],
    "Travel": [
        "trip","tour","holiday","vacation","hotel stay","resort","airbnb",
        "oyo","booking","makemytrip","goibibo","flight","airport","luggage",
        "sightseeing","tourism","travel insurance","visa","passport",
    ],
    "Bills": [
        "credit card","emi","loan","insurance","premium","tax","challan",
        "fine","penalty","payment","dues","outstanding","installment",
    ],
    "Savings Goal": [
        "saving","savings","invest","investment","fd","rd","sip","ppf",
        "mutual fund","gold","deposit","piggy","emergency fund",
    ],
}

CATEGORIES = ["Food & Dining","Transport","Entertainment","Shopping",
              "Health & Medical","Education","Utilities","Rent",
              "Personal Care","Subscriptions","Travel","Savings Goal","Bills","Other"]

# ─── Multi-expense Voice Parser ───────────────────────────────────────────────

def split_voice_expenses(text: str) -> list:
    """
    Split a multi-expense voice string into individual expense chunks.
    Handles: 'and/then/also/plus', commas, numbered lists.
    """
    t = text.strip()

    # 1. Numbered list: "1) rent 5000 2) electricity 800"
    numbered = re.split(r'(?<!\d)[1-9]\d*[.)]\s+', t)
    numbered = [s.strip() for s in numbered if s.strip()]
    if len(numbered) > 1:
        return numbered

    # 2. Conjunction split: "and / then / also / plus / & / +"
    conj_split = re.split(
        r'\s+(?:and|then|also|plus|\+|&)\s+',
        t, flags=re.IGNORECASE
    )
    _has_amount  = lambda s: bool(re.search(r'\d', s))
    _has_keyword = lambda s: any(
        kw in s.lower()
        for kws in CATEGORY_KEYWORDS.values() for kw in kws
    )
    valid_conj = [c.strip() for c in conj_split
                  if c.strip() and (_has_amount(c) or _has_keyword(c))]
    if len(valid_conj) > 1:
        return valid_conj

    # 3. Comma-separated
    comma_split = [c.strip() for c in t.split(',') if c.strip()]
    if len(comma_split) > 1 and all(_has_amount(c) or _has_keyword(c) for c in comma_split):
        return comma_split

    return [t]


def _parse_single(text: str) -> dict:
    """Parse one expense segment → dict."""
    t  = text.strip()
    tl = t.lower()

    # Extract amount
    amount = 0.0
    amt_patterns = [
        r'(?:rs\.?\s*|₹\s*|inr\s*)(\d[\d,]*(?:\.\d+)?)',
        r'(\d[\d,]*(?:\.\d+)?)\s*(?:rs\.?|₹|rupees?|bucks?)',
        r'\b(\d[\d,]*(?:\.\d+)?)\b',
    ]
    for pat in amt_patterns:
        m = re.search(pat, tl)
        if m:
            try:
                amount = float(m.group(1).replace(",", ""))
                break
            except ValueError:
                pass

    # Auto-categorise via keyword scoring
    category   = "Other"
    best_score = 0
    for cat, keywords in CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in tl)
        if score > best_score:
            best_score = score
            category   = cat

    # Build clean description
    desc = t
    filler = re.compile(
        r'^(i\s+)?(spent|paid|bought|purchased|got|had|used|gave|transferred|'
        r'paying|spending|ordered|booked|recharged|topped up|debited)\s+',
        re.IGNORECASE)
    desc = filler.sub("", desc).strip()
    desc = re.sub(r'^(rs\.?\s*|₹\s*|inr\s*)', '', desc, flags=re.IGNORECASE).strip()
    desc = re.sub(
        r'^[\d,]+(\.\d+)?\s*(rs\.?|₹|rupees?|bucks?)?\s*(on|for|to|at|in|of)?\s*',
        '', desc, flags=re.IGNORECASE).strip()
    desc = re.sub(
        r'\s*(for|of|worth|costing|rs\.?|₹|rupees?|inr)?\s*[\d,]+(\.\d+)?\s*(rs\.?|₹|rupees?|bucks?)?$',
        '', desc, flags=re.IGNORECASE).strip()
    desc = desc[:1].upper() + desc[1:] if desc else t[:1].upper() + t[1:]
    if not desc or len(desc) < 2:
        desc = t[:80]

    return {
        "description": desc,
        "amount":      amount,
        "category":    category,
        "date":        str(date.today()),
        "note":        "",
    }


def parse_voice_expense(text: str):
    """
    Parse a voice expense string.
    Returns:
        (dict, None)        — single expense
        (list[dict], None)  — multiple expenses detected
        (None, str)         — failure
    """
    if not text or not text.strip():
        return None, "Empty input."

    chunks = split_voice_expenses(text.strip())

    if len(chunks) == 1:
        return _parse_single(chunks[0]), None

    results = [_parse_single(c) for c in chunks]
    return results, None


# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="FinTrack – AI Expense Advisor",
                   page_icon="💰", layout="wide",
                   initial_sidebar_state="expanded")

# ─── JSON File Backend ─────────────────────────────────────────────────────────
import hashlib, json as _json

_BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
_USERS_FILE  = os.path.join(_BASE_DIR, "fintrack_users.json")
_ADMIN_FILE  = os.path.join(_BASE_DIR, "fintrack_admin.json")

def hash_password(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def _safe_username(username):
    return "".join(c for c in username.lower() if c.isalnum() or c == "_")

def _data_file(username):
    return os.path.join(_BASE_DIR, f"fintrack_data_{_safe_username(username)}.json")

def load_users():
    if not os.path.exists(_USERS_FILE):
        return {}
    with open(_USERS_FILE, "r", encoding="utf-8") as f:
        return _json.load(f)

def save_user(username, rec):
    users = load_users()
    users[username] = rec
    save_users(users)

def save_users(u):
    with open(_USERS_FILE, "w", encoding="utf-8") as f:
        _json.dump(u, f, indent=2, default=str)

def delete_user_doc(username):
    users = load_users()
    users.pop(username, None)
    save_users(users)
    fp = _data_file(username)
    if os.path.exists(fp):
        os.remove(fp)

def log_login(username):
    users = load_users()
    if username not in users:
        return
    rec  = users[username]
    now  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    hist = rec.get("login_history", [])
    hist.append(now)
    rec["login_history"] = hist[-50:]
    rec["last_login"]    = now
    save_user(username, rec)

def load_admin():
    if not os.path.exists(_ADMIN_FILE):
        default = {"password": hash_password("admin123"), "setup_done": False}
        save_admin(default)
        return default
    with open(_ADMIN_FILE, "r", encoding="utf-8") as f:
        return _json.load(f)

def save_admin(a):
    with open(_ADMIN_FILE, "w", encoding="utf-8") as f:
        _json.dump(a, f, indent=2, default=str)

def load_data(username=None):
    if not username:
        return {"expenses":[],"incomes":[],"savings_goals":[],"bills":[],"budget_limits":{}}
    fp = _data_file(username)
    d  = {}
    if os.path.exists(fp):
        with open(fp, "r", encoding="utf-8") as f:
            d = _json.load(f)
    d.setdefault("expenses", [])
    d.setdefault("incomes", [])
    d.setdefault("savings_goals", [])
    d.setdefault("bills", [])
    d.setdefault("budget_limits", {})
    seen, unique = set(), []
    for g in d["savings_goals"]:
        key = (g["name"].strip().lower(), g["target"], g["target_date"])
        if key not in seen:
            seen.add(key)
            unique.append(g)
    d["savings_goals"] = unique
    return d

def save_data(d, username=None):
    if not username:
        return
    fp = _data_file(username)
    with open(fp, "w", encoding="utf-8") as f:
        _json.dump(d, f, indent=2, default=str)


def run_auto_deductions(d):
    today      = date.today()
    this_month = today.strftime("%Y-%m")
    messages   = []

    for goal in d.get("savings_goals", []):
        if not goal.get("auto_deduct", False):
            continue
        target    = float(goal.get("target", 0))
        saved     = float(goal.get("saved", 0))
        try:
            target_dt = datetime.strptime(goal["target_date"], "%Y-%m-%d").date()
        except Exception:
            continue
        days_left = (target_dt - today).days
        remaining = max(target - saved, 0)
        if remaining <= 0 or days_left <= 0:
            continue
        months_left = max(days_left / 30, 1)
        monthly_amt = round(remaining / months_left, 2)
        if monthly_amt <= 0:
            continue
        log = goal.setdefault("deduction_log", {})
        if this_month in log:
            continue
        goal["saved"]    = round(saved + monthly_amt, 2)
        log[this_month]  = monthly_amt
        d["expenses"].append({
            "description": f"Auto-save: {goal['name']}",
            "amount":      monthly_amt,
            "category":    "Savings Goal",
            "date":        str(today),
            "note":        f"Auto-deducted for goal '{goal['name']}' ({this_month})"
        })
        messages.append(
            f"✅ Auto-deducted **Rs.{monthly_amt:,.0f}** for "
            f"**'{goal['name']}'** ({this_month})"
        )
    return messages

# ─── Session State ─────────────────────────────────────────────────────────────
if "logged_in"       not in st.session_state: st.session_state.logged_in       = False
if "username"        not in st.session_state: st.session_state.username        = ""
if "theme"           not in st.session_state: st.session_state.theme           = "dark"
if "forgot_step"     not in st.session_state: st.session_state.forgot_step     = 0
if "forgot_user"     not in st.session_state: st.session_state.forgot_user     = ""
if "admin_logged_in" not in st.session_state: st.session_state.admin_logged_in = False
if "data"         not in st.session_state:
    uname = st.session_state.get("username","")
    st.session_state.data = load_data(uname if uname else None)
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "editing_bill" not in st.session_state: st.session_state.editing_bill = None

# ─── CSS ───────────────────────────────────────────────────────────────────────
_dark = st.session_state.theme == "dark"
_bg        = "linear-gradient(135deg,#0f0c29,#1a1a2e,#16213e)" if _dark else "linear-gradient(135deg,#f0f2f6,#e8ecf3,#dde3ed)"
_text      = "#e0e0e0"   if _dark else "#1a1a2e"
_sidebar   = "rgba(255,255,255,0.04)" if _dark else "rgba(255,255,255,0.7)"
_metric    = "rgba(255,255,255,0.06)" if _dark else "rgba(255,255,255,0.8)"
_metric_b  = "rgba(255,255,255,0.1)"  if _dark else "rgba(108,99,255,0.15)"
_input_bg  = "rgba(255,255,255,.07)"  if _dark else "rgba(255,255,255,0.9)"
_input_b   = "rgba(255,255,255,.15)"  if _dark else "rgba(108,99,255,0.3)"
_tab_bg    = "rgba(255,255,255,.04)"  if _dark else "rgba(255,255,255,0.5)"
_tab_col   = "#aaa"      if _dark else "#555"
_chat_bot  = "rgba(255,255,255,.07)"  if _dark else "rgba(255,255,255,0.85)"
_chat_botb = "rgba(255,255,255,.12)"  if _dark else "rgba(108,99,255,0.2)"
_chat_meta = "#888"      if _dark else "#666"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&display=swap');
html,body,[class*="css"]{{font-family:'Sora',sans-serif;}}
.stApp{{background:{_bg};color:{_text};}}
[data-testid="stSidebar"]{{background:{_sidebar};border-right:1px solid rgba(255,255,255,0.08);}}
[data-testid="metric-container"]{{background:{_metric};border:1px solid {_metric_b};border-radius:16px;padding:16px;backdrop-filter:blur(10px);}}
h1,h2,h3{{font-family:'Sora',sans-serif;font-weight:700;color:{_text};}}
.stButton>button{{background:linear-gradient(135deg,#6c63ff,#4ecdc4);color:white;border:none;border-radius:10px;font-weight:600;padding:.5rem 1.5rem;transition:all .3s ease;}}
.stButton>button:hover{{transform:translateY(-2px);box-shadow:0 8px 25px rgba(108,99,255,.4);}}
.stTextInput>div>div>input,.stNumberInput>div>div>input,.stSelectbox>div>div{{background:{_input_bg};border:1px solid {_input_b};border-radius:10px;color:{_text};}}
.stTabs [data-baseweb="tab-list"]{{gap:8px;background:{_tab_bg};border-radius:12px;padding:4px;}}
.stTabs [data-baseweb="tab"]{{border-radius:8px;color:{_tab_col};font-weight:600;}}
.stTabs [aria-selected="true"]{{background:linear-gradient(135deg,#6c63ff,#4ecdc4);color:white!important;}}
.goal-card{{background:rgba(78,205,196,.1);border:1px solid rgba(78,205,196,.25);border-radius:12px;padding:12px 16px;margin:6px 0;}}
.chat-user{{background:linear-gradient(135deg,#6c63ff,#4a44cc);border-radius:18px 18px 4px 18px;padding:12px 18px;margin:8px 0 4px 20%;color:white;font-size:.95rem;}}
.chat-bot{{background:{_chat_bot};border:1px solid {_chat_botb};border-radius:18px 18px 18px 4px;padding:12px 18px;margin:8px 20% 4px 0;color:{_text};font-size:.95rem;}}
.chat-meta{{font-size:.75rem;color:{_chat_meta};margin:2px 8px 8px;}}
.budget-ok{{color:#4ecdc4;font-weight:700;}}
.budget-warn{{color:#f7b731;font-weight:700;}}
.budget-over{{color:#ff6b6b;font-weight:700;}}
</style>
""", unsafe_allow_html=True)

# ─── Login / Register Wall ────────────────────────────────────────────────────
if not st.session_state.logged_in:
    _d2 = st.session_state.theme == "dark"
    _card_bg   = "rgba(255,255,255,0.07)" if _d2 else "rgba(255,255,255,0.9)"
    _card_bord = "rgba(255,255,255,0.12)" if _d2 else "rgba(108,99,255,0.25)"
    st.markdown(f"""
    <div style="max-width:460px;margin:40px auto 0;text-align:center;">
      <div style="font-size:3rem;margin-bottom:6px;">💰</div>
      <h1 style="margin:0;font-size:2rem;">FinTrack</h1>
      <p style="color:#aaa;margin-top:4px;font-size:0.95rem;">Your AI Personal Finance Advisor</p>
    </div>""", unsafe_allow_html=True)

    _, mid, _ = st.columns([1,2,1])
    with mid:
        st.markdown(f"""<div style="background:{_card_bg};border:1px solid {_card_bord};
        border-radius:20px;padding:28px 32px;margin-top:16px;
        box-shadow:0 16px 48px rgba(0,0,0,0.25);">
        <p style="text-align:center;color:#aaa;font-size:0.82rem;margin:0 0 16px;">
        Sign in to access your personal finance dashboard</p></div>""", unsafe_allow_html=True)
        SECURITY_QUESTIONS = [
            "What is the name of your first pet?",
            "What is your mother's maiden name?",
            "What was the name of your primary school?",
            "What is your favourite movie?",
            "What city were you born in?",
            "What is your favourite food?",
            "What was your childhood nickname?",
        ]

        users_db = load_users()

        if st.session_state.forgot_step > 0:
            st.markdown("### 🔑 Reset Password")

            if st.session_state.forgot_step == 1:
                fp_user = st.text_input("Username", placeholder="Enter your username", key="fp_user")
                if fp_user.strip() and fp_user.strip() in users_db:
                    sec_q = users_db[fp_user.strip()].get("security_question", "")
                    if sec_q:
                        st.info(f"🔐 Security Question: **{sec_q}**")
                        fp_ans = st.text_input("Your Answer", placeholder="Type your answer", key="fp_ans")
                        c_ver, c_back = st.columns(2)
                        with c_ver:
                            if st.button("Verify →", use_container_width=True):
                                stored_ans = users_db[fp_user.strip()].get("security_answer", "")
                                if hash_password(fp_ans.strip().lower()) == stored_ans:
                                    st.session_state.forgot_step = 2
                                    st.session_state.forgot_user = fp_user.strip()
                                    st.rerun()
                                else:
                                    st.error("❌ Incorrect answer. Please try again.")
                        with c_back:
                            if st.button("← Back to Login", use_container_width=True):
                                st.session_state.forgot_step = 0
                                st.rerun()
                    else:
                        st.info("ℹ️ No security question is set for this account.")
                        rec = users_db[fp_user.strip()]
                        fp_dname = st.text_input("Enter your Display Name", placeholder="The name you registered with", key="fp_dname")
                        c_ver2, c_back_fb = st.columns(2)
                        with c_ver2:
                            if st.button("Verify →", use_container_width=True, key="fp_ver_fb"):
                                if fp_dname.strip().lower() == rec.get("display_name","").strip().lower():
                                    st.session_state.forgot_step = 2
                                    st.session_state.forgot_user = fp_user.strip()
                                    st.rerun()
                                else:
                                    st.error("❌ Display name doesn't match.")
                        with c_back_fb:
                            if st.button("← Back to Login", use_container_width=True, key="fp_back_fb"):
                                st.session_state.forgot_step = 0
                                st.rerun()
                elif fp_user.strip() and fp_user.strip() not in users_db:
                    st.error("Username not found. Please register first.")
                    if st.button("← Back to Login", use_container_width=True):
                        st.session_state.forgot_step = 0
                        st.rerun()
                else:
                    if st.button("← Back to Login", use_container_width=True):
                        st.session_state.forgot_step = 0
                        st.rerun()

            elif st.session_state.forgot_step == 2:
                st.success(f"✅ Identity verified for **{st.session_state.forgot_user}**. Set your new password below.")
                np1 = st.text_input("New Password", type="password", placeholder="Min 6 characters", key="fp_np1")
                np2 = st.text_input("Confirm New Password", type="password", placeholder="Repeat new password", key="fp_np2")
                c_set, c_back2 = st.columns(2)
                with c_set:
                    if st.button("💾 Set New Password", use_container_width=True):
                        if len(np1) < 6:
                            st.error("Password must be at least 6 characters.")
                        elif np1 != np2:
                            st.error("Passwords do not match.")
                        else:
                            users_db[st.session_state.forgot_user]["password"] = hash_password(np1)
                            save_user(st.session_state.forgot_user, users_db[st.session_state.forgot_user])
                            st.session_state.forgot_step = 0
                            st.session_state.forgot_user = ""
                            st.success("✅ Password reset! You can now log in.")
                            st.balloons()
                            st.rerun()
                with c_back2:
                    if st.button("← Back to Login", use_container_width=True):
                        st.session_state.forgot_step = 0
                        st.session_state.forgot_user = ""
                        st.rerun()

        else:
            auth_tab = st.radio("", ["🔐 Login", "📝 Register"], horizontal=True, label_visibility="collapsed")
            st.markdown("")

            if auth_tab == "🔐 Login":
                login_user = st.text_input("Username", placeholder="Enter your username", key="li_user")
                login_pass = st.text_input("Password", type="password", placeholder="Enter your password", key="li_pass")
                if st.button("Login →", use_container_width=True):
                    if not login_user.strip():
                        st.error("Please enter your username.")
                    elif login_user.strip() not in users_db:
                        st.error("Username not found. Please register first.")
                    elif users_db[login_user.strip()]["password"] != hash_password(login_pass):
                        st.error("Incorrect password.")
                    else:
                        st.session_state.logged_in = True
                        st.session_state.username  = login_user.strip()
                        st.session_state.data      = load_data(login_user.strip())
                        st.session_state.chat_history = []
                        log_login(login_user.strip())
                        st.rerun()
                st.markdown("")
                col_fp = st.columns([2,1,2])
                with col_fp[1]:
                    if st.button("Forgot Password?", use_container_width=True):
                        st.session_state.forgot_step = 1
                        st.rerun()

            else:
                reg_user  = st.text_input("Choose Username *", placeholder="e.g., nandini123", key="reg_user")
                reg_name  = st.text_input("Display Name *",   placeholder="e.g., Nandini", key="reg_name")
                reg_pass  = st.text_input("Password *", type="password", placeholder="Min 6 characters", key="reg_pass")
                reg_pass2 = st.text_input("Confirm Password *", type="password", placeholder="Repeat password", key="reg_pass2")
                st.markdown("**🔐 Security Question** *(used for password recovery)*")
                reg_sq    = st.selectbox("Select a security question", SECURITY_QUESTIONS, key="reg_sq")
                reg_sa    = st.text_input("Your Answer *", placeholder="Case-insensitive", key="reg_sa")
                if st.button("Create Account →", use_container_width=True):
                    errs = []
                    if not reg_user.strip():  errs.append("Username is required.")
                    if not reg_name.strip():  errs.append("Display name is required.")
                    if len(reg_pass) < 6:     errs.append("Password must be at least 6 characters.")
                    if reg_pass != reg_pass2: errs.append("Passwords do not match.")
                    if not reg_sa.strip():    errs.append("Security answer is required.")
                    if reg_user.strip() in users_db: errs.append("Username already taken.")
                    if errs:
                        for e in errs: st.error(e)
                    else:
                        users_db[reg_user.strip()] = {
                            "password":          hash_password(reg_pass),
                            "display_name":      reg_name.strip(),
                            "created":           str(date.today()),
                            "security_question": reg_sq,
                            "security_answer":   hash_password(reg_sa.strip().lower())
                        }
                        save_user(reg_user.strip(), users_db[reg_user.strip()])
                        save_data(load_data(reg_user.strip()), reg_user.strip())
                        st.success(f"✅ Account created! Welcome, **{reg_name.strip()}**! Switch to Login to sign in.")
    st.stop()

# ─── Logged-in ─────────────────────────────────────────────────────────────────
_current_user = st.session_state.username

_deduct_key  = f"auto_deducted_{date.today().strftime('%Y-%m')}_{_current_user}"
_this_month  = date.today().strftime("%Y-%m")

def _deduction_expense_exists(d, goal_name, month):
    for exp in d.get("expenses", []):
        if (exp.get("category") == "Savings Goal"
                and goal_name in exp.get("description", "")
                and exp.get("date", "").startswith(month)):
            return True
    return False

def _needs_deduction(d, month):
    for goal in d.get("savings_goals", []):
        if not goal.get("auto_deduct", False):
            continue
        if month in goal.get("deduction_log", {}):
            if not _deduction_expense_exists(d, goal["name"], month):
                return True
        else:
            target   = float(goal.get("target", 0))
            saved    = float(goal.get("saved", 0))
            try:
                tdt = datetime.strptime(goal["target_date"], "%Y-%m-%d").date()
            except Exception:
                continue
            if (tdt - date.today()).days > 0 and target - saved > 0:
                return True
    return False

if st.session_state.get(_deduct_key, False):
    if _needs_deduction(st.session_state.data, _this_month):
        for _g in st.session_state.data.get("savings_goals", []):
            if (_g.get("auto_deduct", False)
                    and _this_month in _g.get("deduction_log", {})
                    and not _deduction_expense_exists(st.session_state.data, _g["name"], _this_month)):
                del _g["deduction_log"][_this_month]
        st.session_state[_deduct_key] = False

if not st.session_state.get(_deduct_key, False):
    _deduct_msgs = run_auto_deductions(st.session_state.data)
    st.session_state[_deduct_key] = True
    if _deduct_msgs:
        save_data(st.session_state.data, _current_user)
        for _m in _deduct_msgs:
            st.toast(_m, icon="💰")
        st.rerun()

data = st.session_state.data
expenses_df = (pd.DataFrame(data["expenses"]) if data["expenses"]
               else pd.DataFrame(columns=["amount","category","date","description","note"]))
income_df   = (pd.DataFrame(data["incomes"])  if data["incomes"]
               else pd.DataFrame(columns=["amount","source","date","note"]))

total_income   = float(income_df["amount"].sum())   if not income_df.empty else 0.0
total_expenses = float(expenses_df["amount"].sum()) if not expenses_df.empty else 0.0
balance        = total_income - total_expenses
savings_rate   = (balance / total_income * 100)     if total_income > 0 else 0.0

# ─── Sidebar ───────────────────────────────────────────────────────────────────
users_db   = load_users()
disp_name  = users_db.get(_current_user, {}).get("display_name", _current_user)
st.sidebar.markdown("## 💰 FinTrack")
st.sidebar.markdown(f"👤 **{disp_name}** `@{_current_user}`")

theme_icon = "☀️ Light Mode" if st.session_state.theme == "dark" else "🌙 Dark Mode"
if st.sidebar.button(theme_icon, use_container_width=True):
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
    st.rerun()

if st.sidebar.button("🚪 Logout", use_container_width=True):
    st.session_state.logged_in    = False
    st.session_state.username     = ""
    st.session_state.data         = {}
    st.session_state.chat_history = []
    st.rerun()

st.sidebar.markdown("---")
_nav_pages = ["🏠 Dashboard","💸 Expenses","💼 Income","🎯 Savings Goals",
              "🧾 Bills","💰 Budget Limits","📚 Learn & Save","🔮 Future Predictions","🤖 AI Chatbot","⚙️ Profile"]
if st.session_state.admin_logged_in:
    _nav_pages.append("🛡️ Admin Panel")
page = st.sidebar.radio("Navigate", _nav_pages, label_visibility="collapsed")

st.sidebar.markdown("---")
if st.session_state.admin_logged_in:
    st.sidebar.markdown("<small style='color:#f7b731;'>🛡️ Admin mode active</small>", unsafe_allow_html=True)
    if st.sidebar.button("Exit Admin", use_container_width=True):
        st.session_state.admin_logged_in = False
        st.rerun()
else:
    with st.sidebar.expander("🛡️ Admin Login"):
        _adm_pw = st.text_input("Admin Password", type="password", key="adm_pw_sidebar")
        if st.button("Enter Admin", use_container_width=True, key="adm_login_btn"):
            _adm = load_admin()
            if hash_password(_adm_pw) == _adm["password"]:
                st.session_state.admin_logged_in = True
                st.rerun()
            else:
                st.error("Wrong admin password.")
st.sidebar.markdown("---")
st.sidebar.metric("💵 Balance",  f"Rs.{balance:,.0f}")
st.sidebar.metric("📥 Income",   f"Rs.{total_income:,.0f}")
st.sidebar.metric("📤 Expenses", f"Rs.{total_expenses:,.0f}")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📥 Export Data")

def _to_csv(df): return df.to_csv(index=False).encode("utf-8")

if not expenses_df.empty:
    st.sidebar.download_button("⬇️ Export Expenses CSV",
        data=_to_csv(expenses_df), file_name="fintrack_expenses.csv",
        mime="text/csv", use_container_width=True)
if not income_df.empty:
    st.sidebar.download_button("⬇️ Export Income CSV",
        data=_to_csv(income_df), file_name="fintrack_income.csv",
        mime="text/csv", use_container_width=True)
if data["savings_goals"]:
    goals_df = pd.DataFrame(data["savings_goals"])
    st.sidebar.download_button("⬇️ Export Goals CSV",
        data=_to_csv(goals_df), file_name="fintrack_goals.csv",
        mime="text/csv", use_container_width=True)

# ─── Local fallback chatbot ────────────────────────────────────────────────────
def _local_chatbot(q, income, expenses, bal, srate, cats, tips, d):
    q = q.lower()
    if any(w in q for w in ["overspend","most","highest","top","where"]):
        return f"Category breakdown:\n{cats}\n\nFocus on reducing the largest category first!"
    if any(w in q for w in ["save","saving","tip","advice","suggest","how"]):
        return "Personalised tips:\n" + "\n".join(tips[:3])
    if any(w in q for w in ["score","health","status","rate"]):
        score = SavingsAdvisor().savings_score(income, expenses, len(d["savings_goals"]))
        return (f"Savings Score: {score}/100\nRate: {srate:.1f}%\nBalance: Rs.{bal:,.0f}\n"
                + ("Excellent! Keep it up!" if score >= 70 else "Keep going, small changes add up!"))
    if any(w in q for w in ["goal","target","reach","when"]):
        if d["savings_goals"]:
            g = d["savings_goals"][0]
            pct = (g["saved"]/g["target"]*100) if g["target"] > 0 else 0
            return f"Goal '{g['name']}': {pct:.0f}% complete\nRs.{g['saved']:,.0f}/Rs.{g['target']:,.0f}"
        return "No goals yet. Go to Savings Goals to create one!"
    if any(w in q for w in ["bill","due","pay"]):
        if d["bills"]:
            today = date.today()
            lines = [f"- {b['name']}: Rs.{b['amount']:,.0f} due in "
                     f"{(datetime.strptime(b['due_date'],'%Y-%m-%d').date()-today).days} days"
                     for b in d["bills"]]
            return "Bills:\n" + "\n".join(lines)
        return "No bills yet."
    if any(w in q for w in ["balance","left","remain","how much"]):
        return f"Balance: Rs.{bal:,.0f} (Income Rs.{income:,.0f} minus Expenses Rs.{expenses:,.0f})"
    return "Ask me: 'Where am I overspending?', 'Give saving tips', 'My savings score', 'Bill status'"


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    _hour = datetime.now().hour
    _greet = "Good morning" if _hour < 12 else ("Good afternoon" if _hour < 17 else "Good evening")
    _disp  = users_db.get(_current_user, {}).get("display_name", _current_user)
    st.markdown(f"# 🏠 {_greet}, {_disp}!")
    st.markdown("Here's your financial snapshot for today.")

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Income",   f"Rs.{total_income:,.0f}")
    c2.metric("Total Expenses", f"Rs.{total_expenses:,.0f}",
              delta=f"-Rs.{total_expenses:,.0f}", delta_color="inverse")
    c3.metric("Net Balance",    f"Rs.{balance:,.0f}")
    total_saved_goals = sum(float(g.get("saved",0)) for g in data["savings_goals"])
    total_target_goals= sum(float(g.get("target",0)) for g in data["savings_goals"])
    c4.metric("Savings Rate",   f"{savings_rate:.1f}%")
    if data["savings_goals"]:
        c1.metric("Goals Progress", f"Rs.{total_saved_goals:,.0f}", delta=f"of Rs.{total_target_goals:,.0f} target")

    _auto_goals = [g for g in data["savings_goals"] if g.get("auto_deduct", False)]
    if _auto_goals:
        _total_monthly_commit = sum(
            max(float(g["target"]) - float(g["saved"]), 0) /
            max((datetime.strptime(g["target_date"], "%Y-%m-%d").date() - date.today()).days / 30, 1)
            for g in _auto_goals
            if (datetime.strptime(g["target_date"], "%Y-%m-%d").date() - date.today()).days > 0
               and float(g["target"]) - float(g["saved"]) > 0
        )
        _this_m = date.today().strftime("%Y-%m")
        _deducted_this_month = sum(
            g.get("deduction_log", {}).get(_this_m, 0) for g in _auto_goals
        )
        st.markdown(
            f'<div style="background:rgba(78,205,196,0.08);border:1px solid rgba(78,205,196,0.3);'
            f'border-radius:12px;padding:12px 18px;margin:8px 0;">'
            f'⚡ <b>{len(_auto_goals)} goal(s)</b> on auto-deduct — '
            f'<b>Rs.{_total_monthly_commit:,.0f}/month</b> committed &nbsp;|&nbsp; '
            f'<b style="color:#4ecdc4;">Rs.{_deducted_this_month:,.0f}</b> auto-saved this month</div>',
            unsafe_allow_html=True)

    if data["savings_goals"]:
        st.markdown("### 🎯 Savings Goals Snapshot")
        gcols = st.columns(min(len(data["savings_goals"]), 3))
        for gi, goal in enumerate(data["savings_goals"][:3]):
            t = float(goal["target"]); s = float(goal["saved"])
            p = min((s/t*100), 100) if t > 0 else 0
            rem = max(t - s, 0)
            bc = "#4ecdc4" if p >= 75 else ("#f7b731" if p >= 40 else "#ff6b6b")
            with gcols[gi]:
                st.markdown(
                    f'<div style="background:rgba(255,255,255,0.05);border:1px solid {bc}55;border-radius:14px;padding:14px 16px;">'
                    f'<div style="font-weight:700;font-size:0.95rem;margin-bottom:6px;">🎯 {goal["name"]}</div>'
                    f'<div style="font-size:1.3rem;font-weight:800;color:{bc};">{p:.0f}%</div>'
                    f'<div style="font-size:0.8rem;color:#aaa;margin:4px 0;">Rs.{s:,.0f} <span style="opacity:0.6">/ Rs.{t:,.0f}</span></div>'
                    f'<div style="font-size:0.78rem;color:#f7b731;">Rs.{rem:,.0f} to go</div>'
                    f'<div style="background:rgba(255,255,255,0.08);border-radius:6px;height:6px;margin-top:8px;">'
                    f'<div style="background:{bc};width:{p:.1f}%;height:6px;border-radius:6px;"></div></div>'
                    f'</div>',
                    unsafe_allow_html=True)
        if len(data["savings_goals"]) > 3:
            st.caption(f"+ {len(data['savings_goals'])-3} more goals — see Savings Goals page")
    st.markdown("---")

    col_l, col_r = st.columns([3,2])
    with col_l:
        st.markdown("### Monthly Spending Trend")
        if not expenses_df.empty:
            edf = expenses_df.copy()
            edf["date"] = pd.to_datetime(edf["date"])
            monthly = edf.groupby(edf["date"].dt.strftime("%Y-%m"))["amount"].sum().reset_index()
            monthly.columns = ["Month","Amount"]
            fig = px.bar(monthly, x="Month", y="Amount",
                         color="Amount", color_continuous_scale=["#6c63ff","#4ecdc4"])
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                              font_color=_text,showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No expense data yet.")
    with col_r:
        st.markdown("### By Category")
        if not expenses_df.empty:
            cat_data = expenses_df.groupby("category")["amount"].sum().reset_index()
            fig2 = px.pie(cat_data, values="amount", names="category",
                          hole=0.45, color_discrete_sequence=px.colors.sequential.Plasma_r)
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                               font_color=_text)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No data yet.")

    st.markdown("### Upcoming Bills")
    if data["bills"]:
        today = date.today()
        shown = 0
        for bill in data["bills"]:
            due = datetime.strptime(bill["due_date"],"%Y-%m-%d").date()
            days_left = (due - today).days
            if days_left <= 7:
                icon = "🔴" if days_left <= 2 else "🟡"
                st.warning(f"{icon} **{bill['name']}** — Rs.{bill['amount']:,.0f} due in **{days_left} days** ({bill['due_date']})")
                shown += 1
        if shown == 0:
            st.success("No bills due in the next 7 days.")
    else:
        st.info("No bills added yet.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: EXPENSES
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💸 Expenses":
    st.markdown("# 💸 Expense Tracker")
    tab1, tab2 = st.tabs(["➕ Add Expense", "📋 View & Analyse"])

    with tab1:
        entry_mode = st.radio(
            "How would you like to enter the expense description?",
            ["⌨️ Type Manually", "🎙️ Voice Recording"],
            horizontal=True,
            key="expense_entry_mode"
        )

        if entry_mode == "🎙️ Voice Recording":
            st.caption("Click **Start Recording**, speak clearly, then click **📋 Copy Text** and paste into the Description field below. Works in **Chrome / Edge** only.")
            import streamlit.components.v1 as _components
            _components.html("""
<!DOCTYPE html>
<html>
<body style="margin:0;padding:0;background:transparent;font-family:sans-serif;">
<div style="background:rgba(78,205,196,0.12);border:2px dashed rgba(78,205,196,0.6);
     border-radius:14px;padding:18px 20px;">
  <div id="voiceDisplay" style="min-height:36px;font-size:1rem;font-weight:600;
       color:#4ecdc4;margin-bottom:12px;word-break:break-word;text-align:center;
       font-style:italic;">Your spoken text will appear here...</div>
  <div style="display:flex;gap:10px;justify-content:center;flex-wrap:wrap;">
    <button id="voiceBtn" onclick="toggleVoice()"
      style="background:linear-gradient(135deg,#6c63ff,#4ecdc4);color:white;border:none;
             border-radius:10px;padding:10px 24px;font-size:0.92rem;cursor:pointer;font-weight:600;">
      🎤 Start Recording
    </button>
    <button id="copyBtn" onclick="copyVoiceText()" disabled
      style="background:#ccc;color:#555;border:none;
             border-radius:10px;padding:10px 20px;font-size:0.92rem;cursor:not-allowed;font-weight:600;">
      📋 Copy Text
    </button>
  </div>
  <p id="voiceStatus" style="margin-top:10px;color:#888;font-size:0.8rem;text-align:center;min-height:16px;"></p>
</div>
<script>
var recog = null;
var listening = false;
var capturedText = "";

function toggleVoice() {
  var SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    document.getElementById('voiceStatus').innerText = "Not supported — please use Google Chrome or Edge.";
    return;
  }
  if (listening) { recog.stop(); return; }
  capturedText = "";
  recog = new SR();
  recog.lang = 'en-IN';
  recog.continuous = true;
  recog.interimResults = true;

  recog.onstart = function() {
    listening = true;
    document.getElementById('voiceBtn').innerText = "⏹ Stop Recording";
    document.getElementById('voiceBtn').style.background = "linear-gradient(135deg,#ff6b6b,#ee5a24)";
    document.getElementById('voiceStatus').innerText = "🎙️ Listening... speak your expense now";
    document.getElementById('voiceDisplay').innerText = "";
    var cb = document.getElementById('copyBtn');
    cb.disabled = true; cb.style.background = "#ccc"; cb.style.color = "#555"; cb.style.cursor = "not-allowed";
  };

  recog.onresult = function(e) {
    var interim = "";
    for (var i = e.resultIndex; i < e.results.length; i++) {
      if (e.results[i].isFinal) capturedText += e.results[i][0].transcript + " ";
      else interim = e.results[i][0].transcript;
    }
    document.getElementById('voiceDisplay').innerText = (capturedText + interim).trim();
  };

  recog.onerror = function(e) {
    document.getElementById('voiceStatus').innerText = "⚠️ Error: " + e.error + " — allow mic access and try again.";
    listening = false;
    document.getElementById('voiceBtn').innerText = "🎤 Start Recording";
    document.getElementById('voiceBtn').style.background = "linear-gradient(135deg,#6c63ff,#4ecdc4)";
  };

  recog.onend = function() {
    listening = false;
    document.getElementById('voiceBtn').innerText = "🎤 Start Recording";
    document.getElementById('voiceBtn').style.background = "linear-gradient(135deg,#6c63ff,#4ecdc4)";
    if (capturedText.trim()) {
      document.getElementById('voiceStatus').innerText = "✅ Done! Click 'Copy Text', then paste it into the Description field below.";
      var cb = document.getElementById('copyBtn');
      cb.disabled = false;
      cb.style.background = "linear-gradient(135deg,#4ecdc4,#2ecc71)";
      cb.style.color = "white";
      cb.style.cursor = "pointer";
    } else {
      document.getElementById('voiceStatus').innerText = "Nothing captured — try again.";
    }
  };
  recog.start();
}

function copyVoiceText() {
  var text = capturedText.trim();
  if (!text) return;
  navigator.clipboard.writeText(text).then(function() {
    document.getElementById('voiceStatus').innerText = "📋 Copied! Now paste (Ctrl+V) into the Description field below ↓";
  }).catch(function() {
    document.getElementById('voiceStatus').innerText = "Auto-copy failed. Please manually select and copy the text above.";
  });
}
</script>
</body>
</html>
""", height=170)

        else:
            st.caption("Type a description below — the AI will auto-suggest the category as you type.")

        st.markdown("---")

        # Session-state defaults for parsed fields
        if "vp_desc"   not in st.session_state: st.session_state.vp_desc   = ""
        if "vp_amount" not in st.session_state: st.session_state.vp_amount = 0.0
        if "vp_cat"    not in st.session_state: st.session_state.vp_cat    = CATEGORIES[0]
        if "vp_note"   not in st.session_state: st.session_state.vp_note   = ""
        if "vp_date"   not in st.session_state: st.session_state.vp_date   = date.today()

        # Voice text input + Parse button
        if entry_mode == "🎙️ Voice Recording":
            st.markdown("**Step 2 — Paste your voice text and parse it:**")
            st.info("💡 You can speak **multiple expenses at once** — e.g. *'Nandini 1000 and auto 80 and coffee 50'*. All will be saved automatically!")
            voice_raw = st.text_input(
                "Paste voice text here",
                placeholder="e.g. 'Nandini 1000 and auto 80 and coffee 50'",
                label_visibility="collapsed",
                key="voice_raw_input"
            )

            if st.button("🤖 Auto-Parse & Fill Fields", use_container_width=True, key="parse_voice_btn"):
                if not voice_raw.strip():
                    st.warning("Paste your voice text first.")
                else:
                    with st.spinner("Analysing your voice entry..."):
                        parsed, err = parse_voice_expense(voice_raw.strip())

                    if err:
                        st.error(f"Parse failed: {err}. Fill in the fields manually.")

                    elif isinstance(parsed, list):
                        # ── MULTIPLE expenses detected ─────────────────────
                        valid = [p for p in parsed if p["amount"] > 0 and p["description"].strip()]
                        if not valid:
                            st.warning("Detected multiple segments but couldn't extract valid amounts. "
                                       "Make sure each expense includes a number, e.g. 'Nandini 1000 and auto 80'.")
                        else:
                            st.success(f"✅ Detected **{len(valid)} expense(s)** — saving all now!")
                            # Show a preview table before saving
                            preview_rows = []
                            for p in valid:
                                preview_rows.append({
                                    "Description": p["description"],
                                    "Amount (Rs.)": p["amount"],
                                    "Category": p["category"],
                                    "Date": p["date"],
                                })
                            st.table(pd.DataFrame(preview_rows))

                            for p in valid:
                                data["expenses"].append({
                                    "description": p["description"].strip(),
                                    "amount":      float(p["amount"]),
                                    "category":    p["category"],
                                    "date":        p.get("date", str(date.today())),
                                    "note":        p.get("note", ""),
                                })
                            save_data(data, _current_user)
                            st.session_state.data = data

                            for p in valid:
                                st.toast(
                                    f"✅ Rs.{p['amount']:,.0f} — {p['description']} [{p['category']}]",
                                    icon="💸"
                                )

                            # Reset form fields
                            st.session_state.vp_desc   = ""
                            st.session_state.vp_amount = 0.0
                            st.session_state.vp_cat    = CATEGORIES[0]
                            st.session_state.vp_note   = ""
                            st.session_state.vp_date   = date.today()
                            st.rerun()

                    else:
                        # ── SINGLE expense — fill form fields ──────────────
                        st.session_state.vp_desc   = parsed.get("description", voice_raw.strip())
                        st.session_state.vp_amount = float(parsed.get("amount", 0))
                        st.session_state.vp_cat    = parsed.get("category", CATEGORIES[0])
                        st.session_state.vp_note   = parsed.get("note", "")
                        try:
                            st.session_state.vp_date = datetime.strptime(
                                parsed.get("date", str(date.today())), "%Y-%m-%d").date()
                        except Exception:
                            st.session_state.vp_date = date.today()
                        st.success("✅ Parsed! Review the fields below and click Save.")
                        st.rerun()

        st.markdown("### 📝 Expense Details")
        col1, col2 = st.columns(2)
        with col1:
            exp_desc = st.text_input(
                "Description *",
                value=st.session_state.vp_desc,
                placeholder="e.g., Lunch at college canteen"
            )
            exp_amount = st.number_input(
                "Amount (Rs.) *",
                min_value=0.0, step=10.0,
                value=st.session_state.vp_amount
            )
            exp_date = st.date_input("Date", value=st.session_state.vp_date)
        with col2:
            cat_index = CATEGORIES.index(st.session_state.vp_cat) if st.session_state.vp_cat in CATEGORIES else 0
            exp_cat  = st.selectbox("Category", CATEGORIES, index=cat_index)
            exp_note = st.text_area(
                "Note (optional)",
                value=st.session_state.vp_note,
                placeholder="Any extra details..."
            )
            if exp_desc and exp_desc.strip():
                clf       = ExpenseClassifier()
                suggested = clf.predict_category(exp_desc)
                st.info(f"🤖 ML suggests: **{suggested}**")

        if st.button("💾 Save Expense", use_container_width=True):
            if not exp_desc or not exp_desc.strip():
                st.error("Please enter a description.")
            elif exp_amount <= 0:
                st.error("Please enter a valid amount greater than 0.")
            else:
                data["expenses"].append({
                    "description": exp_desc.strip(),
                    "amount":      float(exp_amount),
                    "category":    exp_cat,
                    "date":        str(exp_date),
                    "note":        exp_note or ""
                })
                save_data(data, _current_user)
                st.session_state.data = data
                st.session_state.vp_desc   = ""
                st.session_state.vp_amount = 0.0
                st.session_state.vp_cat    = CATEGORIES[0]
                st.session_state.vp_note   = ""
                st.session_state.vp_date   = date.today()
                st.success(f"✅ Saved Rs.{exp_amount:,.0f} for '{exp_desc.strip()}' under **{exp_cat}**!")
                st.rerun()

    with tab2:
        if not expenses_df.empty:
            edf = expenses_df.copy()
            edf["date"] = pd.to_datetime(edf["date"])
            c1,c2 = st.columns(2)
            with c1:
                filter_cat = st.selectbox("Filter by Category", ["All"] + CATEGORIES)
            with c2:
                months_avail = sorted(edf["date"].dt.strftime("%Y-%m").unique().tolist(), reverse=True)
                filter_month = st.selectbox("Filter by Month", ["All"] + months_avail)
            filtered = edf.copy()
            if filter_cat != "All":
                filtered = filtered[filtered["category"] == filter_cat]
            if filter_month != "All":
                filtered = filtered[filtered["date"].dt.strftime("%Y-%m") == filter_month]
            filtered_sorted = filtered.sort_values("date", ascending=False).reset_index()
            st.markdown(f"**{len(filtered_sorted)} record(s) &nbsp;|&nbsp; Total: Rs.{filtered_sorted['amount'].sum():,.0f}**")
            for ri, row in filtered_sorted.iterrows():
                orig_idx = int(row["index"])
                rc1, rc2, rc3, rc4, rc5 = st.columns([2,3,2,2,1])
                rc1.markdown(f"<small style='color:#aaa'>{str(row['date'])[:10]}</small>", unsafe_allow_html=True)
                rc2.markdown(f"**{row['description']}**")
                rc3.markdown(f"<span style='color:#aaa;font-size:0.85rem'>{row['category']}</span>", unsafe_allow_html=True)
                rc4.markdown(f"<span style='color:#4ecdc4;font-weight:700'>Rs.{row['amount']:,.0f}</span>", unsafe_allow_html=True)
                with rc5:
                    if st.button("🗑️", key=f"del_exp_{orig_idx}", help="Delete this expense"):
                        st.session_state.data["expenses"].pop(orig_idx)
                        save_data(st.session_state.data, _current_user)
                        st.rerun()
            if not filtered_sorted.empty:
                st.markdown("---")
                cat_sum = filtered_sorted.groupby("category")["amount"].sum().reset_index()
                fig = px.bar(cat_sum, x="category", y="amount",
                             color="amount", color_continuous_scale="Purples")
                fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",font_color=_text)
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No expenses recorded yet.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: INCOME
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💼 Income":
    st.markdown("# 💼 Income Tracker")
    tab1, tab2 = st.tabs(["➕ Add Income","📋 View Income"])
    SOURCES = ["Salary","Freelance","Part-time Job","Pocket Money",
               "Stipend","Business","Investment","Gift","Other"]
    with tab1:
        c1,c2 = st.columns(2)
        with c1:
            inc_source = st.selectbox("Source", SOURCES)
            inc_amount = st.number_input("Amount (Rs.) *", min_value=0.01, step=100.0,
                                          value=None, placeholder="Enter amount")
        with c2:
            inc_date = st.date_input("Date", value=date.today())
            inc_note = st.text_input("Note", placeholder="e.g., Monthly stipend")
        if st.button("💾 Save Income", use_container_width=True):
            if inc_amount is None or inc_amount <= 0:
                st.error("Please enter a valid amount.")
            else:
                data["incomes"].append({
                    "source": inc_source, "amount": float(inc_amount),
                    "date": str(inc_date), "note": inc_note or ""
                })
                save_data(data, _current_user)
                st.session_state.data = data
                st.success(f"Income of Rs.{inc_amount:,.0f} saved!")
                st.rerun()
    with tab2:
        if not income_df.empty:
            idf = income_df.copy()
            idf["date"] = pd.to_datetime(idf["date"])
            idf_sorted = idf.sort_values("date", ascending=False).reset_index()
            st.markdown(f"**{len(idf_sorted)} record(s) &nbsp;|&nbsp; Total: Rs.{idf_sorted['amount'].sum():,.0f}**")
            for ri, row in idf_sorted.iterrows():
                orig_idx = int(row["index"])
                ic1,ic2,ic3,ic4,ic5 = st.columns([2,3,2,2,1])
                ic1.markdown(f"<small style='color:#aaa'>{str(row['date'])[:10]}</small>", unsafe_allow_html=True)
                ic2.markdown(f"**{row['source']}**" + (f"  <small style='color:#aaa'>— {row['note']}</small>" if row.get('note') else ""), unsafe_allow_html=True)
                ic3.markdown("")
                ic4.markdown(f"<span style='color:#4ecdc4;font-weight:700'>Rs.{row['amount']:,.0f}</span>", unsafe_allow_html=True)
                with ic5:
                    if st.button("🗑️", key=f"del_inc_{orig_idx}", help="Delete this income"):
                        st.session_state.data["incomes"].pop(orig_idx)
                        save_data(st.session_state.data, _current_user)
                        st.rerun()
            st.markdown("---")
            src_sum = idf.groupby("source")["amount"].sum().reset_index()
            fig = px.pie(src_sum, values="amount", names="source",
                         title="Income Sources", color_discrete_sequence=px.colors.sequential.Teal)
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",font_color=_text)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No income recorded yet.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SAVINGS GOALS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Savings Goals":
    st.markdown("# 🎯 Savings Goals")
    tab1, tab2 = st.tabs(["➕ New Goal","📊 Track Goals"])

    with tab1:
        has_emergency = any("emergency" in g["name"].lower() for g in data["savings_goals"])
        if not has_emergency:
            with st.expander("🛡️ Quick-create Emergency Fund (Recommended)", expanded=True):
                st.markdown(
                    "<div style='background:rgba(255,107,107,0.08);border:1px solid rgba(255,107,107,0.3);"
                    "border-radius:12px;padding:14px 18px;margin-bottom:12px;'>"
                    "💡 <b>You don't have an Emergency Fund yet.</b> Financial experts recommend saving "
                    "<b>3–6 months of your monthly expenses</b> for unexpected events.</div>",
                    unsafe_allow_html=True)
                em_c1, em_c2, em_c3 = st.columns(3)
                with em_c1:
                    em_months = st.selectbox("Cover how many months?", [3, 4, 5, 6], index=1, key="em_months")
                with em_c2:
                    _suggested_target = max(total_expenses * em_months, 1000.0)
                    em_target = st.number_input("Target (Rs.)", min_value=100.0, step=500.0,
                                                value=_suggested_target, key="em_target")
                with em_c3:
                    em_date = st.date_input("Achieve by", value=date.today() + timedelta(days=365),
                                            min_value=date.today(), key="em_date")
                em_auto = st.toggle("⚡ Auto-deduct monthly", value=True, key="em_auto")
                if em_target > 0:
                    _em_days   = (em_date - date.today()).days
                    _em_months = max(_em_days / 30, 1)
                    _em_req    = round(em_target / _em_months, 2)
                    st.info(f"📐 Monthly auto-deduction required: **Rs.{_em_req:,.0f}** over {int(_em_months)} months")
                if st.button("🛡️ Create Emergency Fund Goal", use_container_width=True, key="em_create"):
                    _em_days2   = (em_date - date.today()).days
                    _em_months2 = max(_em_days2 / 30, 1)
                    _em_monthly = round(em_target / _em_months2, 2)
                    data["savings_goals"].append({
                        "name":          "Emergency Fund",
                        "target":        float(em_target),
                        "saved":         0.0,
                        "target_date":   str(em_date),
                        "created":       str(date.today()),
                        "auto_deduct":   em_auto,
                        "monthly_req":   _em_monthly,
                        "deduction_log": {},
                        "is_emergency":  True
                    })
                    save_data(data, _current_user)
                    st.session_state.data = data
                    if em_auto:
                        _msgs = run_auto_deductions(st.session_state.data)
                        if _msgs:
                            save_data(st.session_state.data, _current_user)
                            for _m in _msgs:
                                st.toast(_m, icon="🛡️")
                    st.success(f"🛡️ Emergency Fund created!" + (f" Rs.{_em_monthly:,.0f}/month auto-deducted." if em_auto else ""))
                    st.rerun()
        else:
            st.success("🛡️ You have an Emergency Fund goal — great financial habit!")

        st.markdown("---")
        st.markdown("### Create a New Savings Goal")
        c1,c2 = st.columns(2)
        with c1:
            goal_name   = st.text_input("Goal Name *", placeholder="e.g., New Laptop, Bike, Trip to Goa")
            goal_target = st.number_input("Target Amount (Rs.) *", min_value=0.0, step=500.0, value=0.0)
        with c2:
            goal_saved = st.number_input("Already Saved (Rs.)", min_value=0.0, step=100.0, value=0.0)
            goal_date  = st.date_input("Target Date", value=date.today() + timedelta(days=180), min_value=date.today())
            goal_auto  = st.toggle("⚡ Auto-deduct monthly", value=True)

        if goal_target > 0:
            _days_preview  = (goal_date - date.today()).days
            _months_prev   = max(_days_preview / 30, 1)
            _remaining_prev = max(float(goal_target) - float(goal_saved), 0)
            _monthly_prev  = _remaining_prev / _months_prev
            _color_prev    = "#4ecdc4" if _monthly_prev <= total_income * 0.3 else "#f7b731"
            st.markdown(
                f'<div style="background:rgba(78,205,196,0.08);border:1px solid rgba(78,205,196,0.3);'
                f'border-radius:12px;padding:14px 18px;margin:8px 0;">'
                f'<b>📐 Monthly Savings Required:</b> '
                f'<span style="font-size:1.2rem;font-weight:800;color:{_color_prev};">Rs.{_monthly_prev:,.0f}</span>'
                f'<br><small style="color:#aaa;">Over {int(_months_prev)} months until {goal_date}</small></div>',
                unsafe_allow_html=True)

        if st.button("🎯 Create Goal", use_container_width=True):
            errors = []
            if not goal_name or not goal_name.strip():
                errors.append("Goal Name cannot be empty.")
            if goal_target <= 0:
                errors.append("Target Amount must be greater than 0.")
            existing_keys = {
                (g["name"].strip().lower(), g["target"], g["target_date"])
                for g in data["savings_goals"]
            }
            new_key = (goal_name.strip().lower(), float(goal_target), str(goal_date))
            if new_key in existing_keys:
                errors.append("A goal with this name, target, and date already exists.")
            if errors:
                for e in errors:
                    st.error(f"⚠️ {e}")
            else:
                _days_new    = (goal_date - date.today()).days
                _months_new  = max(_days_new / 30, 1)
                _remain_new  = max(float(goal_target) - float(goal_saved), 0)
                _monthly_new = round(_remain_new / _months_new, 2)
                data["savings_goals"].append({
                    "name":          goal_name.strip(),
                    "target":        float(goal_target),
                    "saved":         float(goal_saved),
                    "target_date":   str(goal_date),
                    "created":       str(date.today()),
                    "auto_deduct":   goal_auto,
                    "monthly_req":   _monthly_new,
                    "deduction_log": {}
                })
                save_data(data, _current_user)
                st.session_state.data = data
                st.success(f"Goal **'{goal_name.strip()}'** created!")
                if goal_auto:
                    _msgs = run_auto_deductions(st.session_state.data)
                    if _msgs:
                        save_data(st.session_state.data, _current_user)
                        for _m in _msgs:
                            st.toast(_m, icon="💰")
                st.rerun()

    with tab2:
        goals = st.session_state.data["savings_goals"]
        if goals:
            for i, goal in enumerate(goals):
                target = float(goal["target"])
                saved  = float(goal["saved"])
                pct    = min((saved / target) * 100, 100) if target > 0 else 0
                due    = datetime.strptime(goal["target_date"],"%Y-%m-%d").date()
                days_l = (due - date.today()).days
                needed = max(target - saved, 0)
                mthly  = needed / max(days_l / 30, 1) if days_l > 0 else needed

                bar_color = "#4ecdc4" if pct >= 75 else ("#f7b731" if pct >= 40 else "#ff6b6b")
                remaining = max(target - saved, 0)
                status_label = "🏆 Completed!" if pct >= 100 else (f"📅 {days_l} days left" if days_l >= 0 else "⏰ Overdue!")
                st.markdown(
                    f'<div style="background:rgba(78,205,196,0.07);border:1px solid rgba(78,205,196,0.25);border-radius:16px;padding:18px 20px;margin:8px 0;">'
                    f'<div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px;">'
                    f'  <div><span style="font-size:1.1rem;font-weight:700;">🎯 {goal["name"]}</span><br>'
                    f'  <span style="color:#aaa;font-size:0.82rem;">{status_label} &nbsp;|&nbsp; Need Rs.{mthly:,.0f}/month</span></div>'
                    f'  <span style="font-size:1.5rem;font-weight:800;color:{bar_color};">{pct:.0f}%</span>'
                    f'</div>'
                    f'<div style="margin:12px 0 6px;display:flex;justify-content:space-between;font-size:0.9rem;">'
                    f'  <span>💰 Saved &nbsp;<b style="color:#4ecdc4;">Rs.{saved:,.0f}</b></span>'
                    f'  <span>🎯 Target &nbsp;<b>Rs.{target:,.0f}</b></span>'
                    f'  <span>⬜ Remaining &nbsp;<b style="color:#f7b731;">Rs.{remaining:,.0f}</b></span>'
                    f'</div>'
                    f'<div style="background:rgba(255,255,255,0.08);border-radius:8px;height:14px;overflow:hidden;">'
                    f'<div style="background:linear-gradient(90deg,{bar_color},{"#2ecc71" if pct>=75 else bar_color});width:{min(pct,100):.1f}%;height:14px;border-radius:8px;"></div>'
                    f'</div></div>',
                    unsafe_allow_html=True)

                is_auto   = goal.get("auto_deduct", False)
                deduct_log = goal.get("deduction_log", {})
                badge_col  = "#4ecdc4" if is_auto else "#888"
                badge_txt  = "⚡ Auto-deduct ON" if is_auto else "🔴 Manual only"

                ac1, ac2 = st.columns([4, 1])
                with ac1:
                    st.markdown(
                        f'<span style="background:{badge_col}22;color:{badge_col};border:1px solid {badge_col}55;'
                        f'border-radius:20px;padding:3px 12px;font-size:0.78rem;font-weight:600;">{badge_txt}</span>'
                        f'&nbsp;&nbsp;<small style="color:#aaa;">Monthly requirement: <b>Rs.{mthly:,.0f}</b></small>',
                        unsafe_allow_html=True)
                with ac2:
                    toggle_label = "Turn OFF ⚡" if is_auto else "Turn ON ⚡"
                    if st.button(toggle_label, key=f"tog_{i}", use_container_width=True):
                        st.session_state.data["savings_goals"][i]["auto_deduct"] = not is_auto
                        save_data(st.session_state.data, _current_user)
                        st.rerun()

                if deduct_log:
                    with st.expander(f"📋 Auto-deduction history ({len(deduct_log)} months)"):
                        hist_cols = st.columns(3)
                        for hi, (month, amt) in enumerate(sorted(deduct_log.items(), reverse=True)):
                            hist_cols[hi % 3].markdown(
                                f'<div style="background:rgba(78,205,196,0.07);border-radius:8px;'
                                f'padding:8px 12px;margin:3px 0;font-size:0.85rem;">'
                                f'📅 <b>{month}</b><br>'
                                f'<span style="color:#4ecdc4;font-weight:700;">Rs.{amt:,.0f}</span></div>',
                                unsafe_allow_html=True)

                gc1, gc2, gc3 = st.columns([3,1,1])
                with gc1:
                    deposit = st.number_input(
                        f"Deposit for goal {i+1}", min_value=0.0, step=100.0,
                        key=f"dep_{i}", label_visibility="collapsed",
                        placeholder=f"Add manual deposit to '{goal['name']}'")
                with gc2:
                    if st.button("➕ Add Deposit", key=f"addbtn_{i}", use_container_width=True):
                        if deposit > 0:
                            st.session_state.data["savings_goals"][i]["saved"] = saved + deposit
                            st.session_state.data["expenses"].append({
                                "description": f"Manual save: {goal['name']}",
                                "amount":       deposit,
                                "category":     "Savings Goal",
                                "date":         str(date.today()),
                                "note":         f"Manual deposit to goal '{goal['name']}'"
                            })
                            save_data(st.session_state.data, _current_user)
                            st.success(f"Rs.{deposit:,.0f} added to '{goal['name']}'!")
                            st.rerun()
                        else:
                            st.warning("Enter an amount > 0")
                with gc3:
                    if st.button("🗑️ Delete", key=f"delgoal_{i}", use_container_width=True):
                        st.session_state.data["savings_goals"].pop(i)
                        save_data(st.session_state.data, _current_user)
                        st.rerun()
                st.markdown("---")
        else:
            st.info("No savings goals yet. Go to ➕ New Goal tab to create one!")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: BILLS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧾 Bills":
    st.markdown("# 🧾 Recurring Bills")
    tab1, tab2 = st.tabs(["➕ Add Bill","📋 Manage Bills"])

    with tab1:
        st.markdown("### Add a New Bill")
        c1,c2 = st.columns(2)
        with c1:
            bill_name   = st.text_input("Bill Name *", placeholder="e.g., WiFi, Electricity, Rent")
            bill_amount = st.number_input("Amount (Rs.) *", min_value=0.0, step=50.0, value=0.0)
        with c2:
            bill_due  = st.date_input("Next Due Date", value=date.today() + timedelta(days=7))
            bill_freq = st.selectbox("Frequency", ["Monthly","Weekly","Quarterly","Yearly","One-time"])

        if st.button("🧾 Add Bill", use_container_width=True):
            if not bill_name or not bill_name.strip():
                st.error("Please enter a bill name.")
            elif bill_amount <= 0:
                st.error("Please enter a valid amount greater than 0.")
            else:
                data["bills"].append({
                    "name":      bill_name.strip(),
                    "amount":    float(bill_amount),
                    "due_date":  str(bill_due),
                    "frequency": bill_freq,
                    "paid":      False
                })
                save_data(data, _current_user)
                st.session_state.data = data
                st.success(f"Bill **'{bill_name.strip()}'** added!")
                st.rerun()

    with tab2:
        bills = st.session_state.data["bills"]
        if not bills:
            st.info("No bills added yet. Use the ➕ Add Bill tab to get started!")
        else:
            today = date.today()
            FREQ_DAYS = {"Weekly":7,"Monthly":30,"Quarterly":91,"Yearly":365,"One-time":0}

            for i, bill in enumerate(bills):
                due       = datetime.strptime(bill["due_date"],"%Y-%m-%d").date()
                days_left = (due - today).days
                paid      = bill.get("paid", False)

                if paid:
                    status_icon = "✅ PAID"; border = "rgba(78,205,196,0.5)"; bg = "rgba(78,205,196,0.08)"
                elif days_left < 0:
                    status_icon = "🔴 OVERDUE"; border = "rgba(255,80,80,0.5)"; bg = "rgba(255,80,80,0.08)"
                elif days_left <= 7:
                    status_icon = "🟡 DUE SOON"; border = "rgba(255,200,0,0.5)"; bg = "rgba(255,200,0,0.06)"
                else:
                    status_icon = "🟢 OK"; border = "rgba(78,205,196,0.3)"; bg = "rgba(78,205,196,0.04)"

                st.markdown(
                    f'<div style="background:{bg};border:1px solid {border};'
                    f'border-radius:12px;padding:14px 18px;margin:8px 0;">'
                    f'<span style="font-weight:700;font-size:1rem;">{status_icon}&nbsp;&nbsp;{bill["name"]}</span>'
                    f'&nbsp;&nbsp;<span style="color:#4ecdc4;font-weight:700;">Rs.{bill["amount"]:,.0f}</span>'
                    f'<br><small style="color:#aaa;">Due: {bill["due_date"]}&nbsp;|&nbsp;{bill["frequency"]}'
                    + (f'&nbsp;|&nbsp;<span style="color:#4ecdc4;">Marked Paid</span>' if paid else '')
                    + f'</small></div>',
                    unsafe_allow_html=True)

                bc1, bc2, bc3 = st.columns(3)
                with bc1:
                    label = "↩️ Mark Unpaid" if paid else "✅ Mark as Paid"
                    if st.button(label, key=f"paid_{i}", use_container_width=True):
                        if not paid:
                            st.session_state.data["expenses"].append({
                                "description": f"Bill: {bill['name']}",
                                "amount":      float(bill["amount"]),
                                "category":    "Bills",
                                "date":        str(date.today()),
                                "note":        f"Paid bill '{bill['name']}' (due {bill['due_date']})"
                            })
                            freq  = bill["frequency"]
                            delta = FREQ_DAYS.get(freq, 30)
                            if freq != "One-time" and delta > 0:
                                new_due = due + timedelta(days=delta)
                                st.session_state.data["bills"][i]["due_date"] = str(new_due)
                                st.session_state.data["bills"][i]["paid"]     = False
                            else:
                                st.session_state.data["bills"][i]["paid"] = True
                        else:
                            exps = st.session_state.data["expenses"]
                            for ei in range(len(exps) - 1, -1, -1):
                                e = exps[ei]
                                if (e.get("description") == f"Bill: {bill['name']}"
                                        and e.get("category") == "Bills"
                                        and e.get("amount") == float(bill["amount"])):
                                    exps.pop(ei); break
                            st.session_state.data["bills"][i]["paid"] = False
                        save_data(st.session_state.data, _current_user)
                        st.rerun()

                with bc2:
                    edit_label = "🔼 Close Edit" if st.session_state.editing_bill == i else "✏️ Edit Bill"
                    if st.button(edit_label, key=f"edit_{i}", use_container_width=True):
                        st.session_state.editing_bill = None if st.session_state.editing_bill == i else i
                        st.rerun()

                with bc3:
                    if st.button("🗑️ Delete", key=f"del_{i}", use_container_width=True):
                        st.session_state.data["bills"].pop(i)
                        save_data(st.session_state.data, _current_user)
                        st.session_state.editing_bill = None
                        st.rerun()

                if st.session_state.editing_bill == i:
                    with st.container():
                        st.markdown("**✏️ Edit Bill Details**")
                        ec1, ec2 = st.columns(2)
                        with ec1:
                            new_name   = st.text_input("Bill Name",   value=bill["name"],         key=f"en_{i}")
                            new_amount = st.number_input("Amount (Rs.)", value=float(bill["amount"]),
                                                          min_value=0.0, step=50.0,               key=f"ea_{i}")
                        with ec2:
                            new_due_v  = st.date_input("Due Date",    value=due,                  key=f"ed_{i}")
                            freq_opts  = ["Monthly","Weekly","Quarterly","Yearly","One-time"]
                            curr_idx   = freq_opts.index(bill["frequency"]) if bill["frequency"] in freq_opts else 0
                            new_freq   = st.selectbox("Frequency",    freq_opts, index=curr_idx,  key=f"ef_{i}")
                        sv1, sv2 = st.columns(2)
                        with sv1:
                            if st.button("💾 Save Changes", key=f"sv_{i}", use_container_width=True):
                                if not new_name.strip():
                                    st.error("Name cannot be empty.")
                                elif new_amount <= 0:
                                    st.error("Amount must be > 0.")
                                else:
                                    st.session_state.data["bills"][i].update({
                                        "name":      new_name.strip(),
                                        "amount":    float(new_amount),
                                        "due_date":  str(new_due_v),
                                        "frequency": new_freq
                                    })
                                    save_data(st.session_state.data, _current_user)
                                    st.session_state.editing_bill = None
                                    st.success(f"Bill '{new_name}' updated!")
                                    st.rerun()
                        with sv2:
                            if st.button("❌ Cancel", key=f"cx_{i}", use_container_width=True):
                                st.session_state.editing_bill = None
                                st.rerun()
                st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: BUDGET LIMITS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💰 Budget Limits":
    st.markdown("# 💰 Budget Limits")
    st.markdown("Set monthly spending limits per category and track how you're doing.")

    budget_limits = st.session_state.data.setdefault("budget_limits", {})
    this_month = date.today().strftime("%Y-%m")
    cat_spent_this_month = {}
    if not expenses_df.empty:
        edf_b = expenses_df.copy()
        edf_b["date"] = pd.to_datetime(edf_b["date"])
        monthly_exp = edf_b[edf_b["date"].dt.strftime("%Y-%m") == this_month]
        if not monthly_exp.empty:
            cat_spent_this_month = monthly_exp.groupby("category")["amount"].sum().to_dict()

    st.markdown("### ✏️ Set Monthly Limits")
    st.caption("Leave 0 to remove a limit for that category.")
    cols = st.columns(3)
    updated_limits = {}
    for idx, cat in enumerate(CATEGORIES):
        with cols[idx % 3]:
            current = float(budget_limits.get(cat, 0))
            new_val = st.number_input(cat, min_value=0.0, step=100.0, value=current, key=f"bl_{cat}")
            if new_val > 0:
                updated_limits[cat] = new_val

    if st.button("💾 Save Budget Limits", use_container_width=True):
        st.session_state.data["budget_limits"] = updated_limits
        save_data(st.session_state.data, _current_user)
        st.success("Budget limits saved!")
        st.rerun()

    st.markdown("---")
    st.markdown(f"### 📊 This Month's Spending vs Limits  ({this_month})")

    if not updated_limits and not budget_limits:
        st.info("No budget limits set yet. Enter limits above and click Save.")
    else:
        active_limits = budget_limits if budget_limits else updated_limits
        rows = []
        for cat, limit in active_limits.items():
            spent = cat_spent_this_month.get(cat, 0.0)
            pct   = (spent / limit * 100) if limit > 0 else 0
            status = "✅ OK" if pct <= 75 else ("⚠️ Warning" if pct <= 100 else "🔴 Over!")
            rows.append({"Category": cat, "Limit (Rs.)": limit,
                         "Spent (Rs.)": spent, "Used %": round(pct, 1), "Status": status})

        if rows:
            for row in rows:
                pct   = row["Used %"]
                color = "#4ecdc4" if pct <= 75 else ("#f7b731" if pct <= 100 else "#ff6b6b")
                bar   = min(pct, 100)
                st.markdown(
                    f'<div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);'
                    f'border-radius:12px;padding:14px 18px;margin:6px 0;">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<span style="font-weight:600;">{row["Category"]}</span>'
                    f'<span style="color:{color};font-weight:700;">{row["Status"]}</span></div>'
                    f'<div style="margin:6px 0;font-size:0.88rem;color:#aaa;">'
                    f'Rs.{row["Spent (Rs.)"]:,.0f} / Rs.{row["Limit (Rs.)"]:,.0f} '
                    f'&nbsp;—&nbsp; <b style="color:{color}">{pct:.1f}%</b></div>'
                    f'<div style="background:rgba(255,255,255,0.08);border-radius:8px;height:8px;">'
                    f'<div style="background:{color};width:{bar}%;height:8px;border-radius:8px;"></div></div></div>',
                    unsafe_allow_html=True)

            st.markdown("### 📈 Overview Chart")
            chart_df = pd.DataFrame(rows)
            fig = go.Figure()
            fig.add_bar(name="Spent", x=chart_df["Category"], y=chart_df["Spent (Rs.)"], marker_color="#6c63ff")
            fig.add_bar(name="Limit", x=chart_df["Category"], y=chart_df["Limit (Rs.)"], marker_color="rgba(78,205,196,0.4)")
            fig.update_layout(barmode="overlay", plot_bgcolor="rgba(0,0,0,0)",
                              paper_bgcolor="rgba(0,0,0,0)", font_color=_text,
                              legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, use_container_width=True)

            report_df = pd.DataFrame(rows)
            st.download_button("⬇️ Export Budget Report CSV",
                data=_to_csv(report_df), file_name=f"fintrack_budget_{this_month}.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ADMIN PANEL
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🛡️ Admin Panel":
    if not st.session_state.admin_logged_in:
        st.error("🔒 Access denied. Please login as Admin using the sidebar.")
        st.stop()

    st.markdown("# 🛡️ Admin Panel")
    st.markdown("*Full visibility into all registered users and their activity.*")

    all_users = load_users()
    admin_cfg = load_admin()

    total_users    = len(all_users)
    users_with_sq  = sum(1 for u in all_users.values() if u.get("security_question"))
    users_logged_in_today = sum(
        1 for u in all_users.values()
        if u.get("last_login","")[:10] == str(date.today())
    )
    ma1, ma2, ma3 = st.columns(3)
    ma1.metric("👥 Total Users",    total_users)
    ma2.metric("🟢 Logged in Today", users_logged_in_today)
    ma3.metric("🔐 Security Q Set",  f"{users_with_sq}/{total_users}")
    st.markdown("---")

    adm_t1, adm_t2, adm_t3 = st.tabs(["👥 All Users", "📊 Activity", "⚙️ Admin Settings"])

    with adm_t1:
        st.markdown("### 👥 Registered Users")
        if not all_users:
            st.info("No users registered yet.")
        else:
            search = st.text_input("🔍 Search by username or display name", placeholder="Type to filter...", key="adm_search")
            for uname, urec in sorted(all_users.items()):
                if search.strip() and search.lower() not in uname.lower() and search.lower() not in urec.get("display_name","").lower():
                    continue
                udata = load_data(uname)
                u_expenses = sum(float(e.get("amount",0)) for e in udata.get("expenses",[]))
                u_income   = sum(float(i.get("amount",0)) for i in udata.get("incomes",[]))
                u_goals    = len(udata.get("savings_goals",[]))
                u_bills    = len(udata.get("bills",[]))
                last_login = urec.get("last_login", "Never")
                login_count= len(urec.get("login_history", []))
                has_sq     = "✅" if urec.get("security_question") else "❌"
                with st.expander(f"👤 **{urec.get('display_name','—')}** `@{uname}`  —  Last login: {last_login}"):
                    ua1, ua2, ua3 = st.columns(3)
                    with ua1:
                        st.markdown(f"**Username:** `{uname}`")
                        st.markdown(f"**Display Name:** {urec.get('display_name','—')}")
                        st.markdown(f"**Registered:** {urec.get('created','—')}")
                        st.markdown(f"**Security Q:** {has_sq}")
                    with ua2:
                        st.metric("Total Income",   f"Rs.{u_income:,.0f}")
                        st.metric("Total Expenses", f"Rs.{u_expenses:,.0f}")
                        st.metric("Balance",        f"Rs.{u_income-u_expenses:,.0f}")
                    with ua3:
                        st.metric("Savings Goals",  u_goals)
                        st.metric("Bills",          u_bills)
                        st.metric("Logins",         login_count)
                    login_hist = urec.get("login_history", [])
                    if login_hist:
                        st.markdown("**📅 Recent Login History:**")
                        hist_md = " &nbsp;|&nbsp; ".join(f"<code>{t}</code>" for t in reversed(login_hist[-10:]))
                        st.markdown(hist_md, unsafe_allow_html=True)
                    st.markdown("")
                    da1, da2 = st.columns(2)
                    with da1:
                        if st.button(f"🔒 Reset Password", key=f"adm_rp_{uname}"):
                            st.session_state[f"adm_rp_show_{uname}"] = True
                    if st.session_state.get(f"adm_rp_show_{uname}"):
                        new_adm_pw = st.text_input("New password for this user", type="password", key=f"adm_rp_val_{uname}")
                        if st.button("✅ Confirm Reset", key=f"adm_rp_confirm_{uname}"):
                            if len(new_adm_pw) >= 6:
                                all_users[uname]["password"] = hash_password(new_adm_pw)
                                save_user(uname, all_users[uname])
                                st.success(f"Password reset for @{uname}")
                                del st.session_state[f"adm_rp_show_{uname}"]
                                st.rerun()
                            else:
                                st.error("Min 6 characters.")
                    with da2:
                        if uname != _current_user:
                            if st.button(f"🗑️ Delete User", key=f"adm_del_{uname}"):
                                st.session_state[f"adm_del_confirm_{uname}"] = True
                            if st.session_state.get(f"adm_del_confirm_{uname}"):
                                st.warning(f"Delete **@{uname}** and ALL their data?")
                                dc1, dc2 = st.columns(2)
                                with dc1:
                                    if st.button("Yes, Delete", key=f"adm_del_yes_{uname}"):
                                        delete_user_doc(uname)
                                        all_users.pop(uname, None)
                                        del st.session_state[f"adm_del_confirm_{uname}"]
                                        st.success(f"@{uname} deleted.")
                                        st.rerun()
                                with dc2:
                                    if st.button("Cancel", key=f"adm_del_no_{uname}"):
                                        del st.session_state[f"adm_del_confirm_{uname}"]
                                        st.rerun()

    with adm_t2:
        st.markdown("### 📊 Platform Activity Overview")
        if not all_users:
            st.info("No data yet.")
        else:
            rows = []
            for uname, urec in all_users.items():
                udata = load_data(uname)
                rows.append({
                    "Username":       uname,
                    "Display Name":   urec.get("display_name","—"),
                    "Registered":     urec.get("created","—"),
                    "Last Login":     urec.get("last_login","Never"),
                    "Total Logins":   len(urec.get("login_history",[])),
                    "Expenses":       len(udata.get("expenses",[])),
                    "Income Entries": len(udata.get("incomes",[])),
                    "Goals":          len(udata.get("savings_goals",[])),
                    "Bills":          len(udata.get("bills",[])),
                    "Total Income":   sum(float(i.get("amount",0)) for i in udata.get("incomes",[])),
                    "Total Expenses": sum(float(e.get("amount",0)) for e in udata.get("expenses",[])),
                    "Security Q":     "Yes" if urec.get("security_question") else "No",
                })
            df_all = pd.DataFrame(rows)
            st.dataframe(df_all, use_container_width=True, hide_index=True)
            st.markdown("---")
            if len(rows) > 1:
                reg_dates = [r["Registered"] for r in rows if r["Registered"] != "—"]
                if reg_dates:
                    reg_series = pd.Series(reg_dates).value_counts().sort_index()
                    fig_reg = px.bar(x=reg_series.index, y=reg_series.values,
                                     labels={"x":"Date","y":"Registrations"},
                                     title="User Registrations Over Time",
                                     color_discrete_sequence=["#6c63ff"])
                    fig_reg.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color=_text)
                    st.plotly_chart(fig_reg, use_container_width=True)
            st.download_button("⬇️ Export Full User Report CSV",
                data=df_all.to_csv(index=False).encode("utf-8"),
                file_name=f"fintrack_users_report_{date.today()}.csv", mime="text/csv")

    with adm_t3:
        st.markdown("### ⚙️ Admin Settings")
        st.markdown("#### 🔑 Change Admin Password")
        if not admin_cfg.get("setup_done"):
            st.warning("⚠️ You are using the **default admin password**. Please change it now!")
        adm_cur  = st.text_input("Current Admin Password", type="password", key="adm_cur")
        adm_new  = st.text_input("New Admin Password (min 8 chars)", type="password", key="adm_new")
        adm_new2 = st.text_input("Confirm New Password", type="password", key="adm_new2")
        if st.button("🔑 Update Admin Password"):
            if hash_password(adm_cur) != admin_cfg["password"]:
                st.error("Current password incorrect.")
            elif len(adm_new) < 8:
                st.error("New password must be at least 8 characters.")
            elif adm_new != adm_new2:
                st.error("Passwords don't match.")
            else:
                admin_cfg["password"]   = hash_password(adm_new)
                admin_cfg["setup_done"] = True
                save_admin(admin_cfg)
                st.success("✅ Admin password updated!")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PROFILE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Profile":
    st.markdown("# ⚙️ Profile & Settings")
    users_db_p = load_users()
    user_rec   = users_db_p.get(_current_user, {})

    if not user_rec.get("security_question"):
        st.warning("⚠️ You haven't set a **Security Question** yet! Go to the **🔐 Security Question** tab below to set one.")

    tab_p1, tab_p2, tab_p3, tab_p4 = st.tabs([
        "👤 My Profile", "🔑 Change Password", "🔐 Security Question", "🗑️ Danger Zone"
    ])

    with tab_p1:
        st.markdown("### Account Details")
        c1p, c2p = st.columns(2)
        with c1p:
            st.markdown(f"**Username:** `{_current_user}`")
            st.markdown(f"**Display Name:** {user_rec.get('display_name', '—')}")
            st.markdown(f"**Member Since:** {user_rec.get('created', '—')}")
            sq_set = bool(user_rec.get("security_question"))
            sq_badge_color = "#4ecdc4" if sq_set else "#ff6b6b"
            sq_badge_text  = "✅ Set" if sq_set else "❌ Not set"
            st.markdown(
                f'**Security Question:** <span style="background:{sq_badge_color}22;color:{sq_badge_color};'
                f'border:1px solid {sq_badge_color}55;border-radius:12px;padding:2px 10px;font-size:0.82rem;">'
                f'{sq_badge_text}</span>', unsafe_allow_html=True)
        with c2p:
            advisor_p = SavingsAdvisor()
            score_p   = advisor_p.savings_score(total_income, total_expenses, len(data["savings_goals"]))
            sc_color  = "#4ecdc4" if score_p >= 70 else ("#f7b731" if score_p >= 40 else "#ff6b6b")
            st.markdown(
                f'<div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);'
                f'border-radius:14px;padding:20px;text-align:center;">'
                f'<div style="font-size:0.85rem;color:#aaa;margin-bottom:4px;">Financial Health Score</div>'
                f'<div style="font-size:3rem;font-weight:800;color:{sc_color};">{score_p}</div>'
                f'<div style="font-size:0.8rem;color:#aaa;">out of 100</div>'
                f'</div>', unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("### Edit Display Name")
        new_dname = st.text_input("New Display Name", value=user_rec.get("display_name",""), key="new_dname")
        if st.button("💾 Update Name"):
            if new_dname.strip():
                users_db_p[_current_user]["display_name"] = new_dname.strip()
                save_user(_current_user, users_db_p[_current_user])
                st.success("Display name updated!")
            else:
                st.error("Name cannot be empty.")
        st.markdown("---")
        st.markdown("### 📊 Account Summary")
        s1,s2,s3,s4 = st.columns(4)
        s1.metric("Total Expenses Logged", len(data["expenses"]))
        s2.metric("Total Income Entries",  len(data["incomes"]))
        s3.metric("Savings Goals",         len(data["savings_goals"]))
        s4.metric("Bills Tracked",         len(data["bills"]))

    with tab_p2:
        st.markdown("### 🔑 Change Password")
        cp_old  = st.text_input("Current Password", type="password", key="cp_old")
        cp_new  = st.text_input("New Password (min 6 chars)", type="password", key="cp_new")
        cp_new2 = st.text_input("Confirm New Password", type="password", key="cp_new2")
        if st.button("🔑 Update Password"):
            errs_cp = []
            if hash_password(cp_old) != user_rec.get("password",""):
                errs_cp.append("Current password is incorrect.")
            if len(cp_new) < 6:
                errs_cp.append("New password must be at least 6 characters.")
            if cp_new != cp_new2:
                errs_cp.append("New passwords do not match.")
            if errs_cp:
                for e in errs_cp: st.error(e)
            else:
                users_db_p[_current_user]["password"] = hash_password(cp_new)
                save_user(_current_user, users_db_p[_current_user])
                st.success("✅ Password updated successfully!")

    with tab_p3:
        st.markdown("### 🔐 Security Question")
        SECURITY_QUESTIONS_P = [
            "What is the name of your first pet?",
            "What is your mother's maiden name?",
            "What was the name of your primary school?",
            "What is your favourite movie?",
            "What city were you born in?",
            "What is your favourite food?",
            "What was your childhood nickname?",
        ]
        curr_q = user_rec.get("security_question", "")
        if curr_q:
            st.success(f"✅ Security question is set: **{curr_q}**")
        else:
            st.error("❌ No security question set yet.")
        st.markdown("")
        curr_idx = SECURITY_QUESTIONS_P.index(curr_q) if curr_q in SECURITY_QUESTIONS_P else 0
        new_sq   = st.selectbox("Choose a Security Question", SECURITY_QUESTIONS_P, index=curr_idx, key="prof_sq")
        new_sa   = st.text_input("Your Answer *", placeholder="Type your answer (case-insensitive)", key="prof_sa")
        sq_pass  = st.text_input("Confirm with Current Password *", type="password", key="sq_pass")
        if st.session_state.get("sq_updated"):
            st.success("✅ Security question saved successfully!")
            del st.session_state["sq_updated"]
        if st.button("💾 Save Security Question", use_container_width=True):
            if not sq_pass:
                st.error("Please enter your current password to confirm.")
            elif hash_password(sq_pass) != user_rec.get("password",""):
                st.error("❌ Incorrect password.")
            elif not new_sa.strip():
                st.error("Answer cannot be empty.")
            else:
                users_db_p[_current_user]["security_question"] = new_sq
                users_db_p[_current_user]["security_answer"]   = hash_password(new_sa.strip().lower())
                save_user(_current_user, users_db_p[_current_user])
                st.session_state["sq_updated"] = True
                st.rerun()

    with tab_p4:
        st.markdown("### ⚠️ Danger Zone")
        st.warning("These actions are **irreversible**.")
        st.markdown("#### Clear All Data")
        if st.button("🗑️ Clear All My Financial Data", type="primary"):
            if "confirm_clear" not in st.session_state:
                st.session_state.confirm_clear = True
                st.warning("Click again to confirm clearing ALL your data.")
            else:
                empty = {"expenses":[],"incomes":[],"savings_goals":[],"bills":[],"budget_limits":{}}
                save_data(empty, _current_user)
                st.session_state.data = empty
                del st.session_state.confirm_clear
                st.success("All financial data cleared.")
                st.rerun()
        st.markdown("---")
        st.markdown("#### Delete Account")
        del_confirm = st.text_input("Type your username to confirm deletion:", key="del_confirm_input")
        if st.button("💀 Delete My Account", type="primary"):
            if del_confirm.strip() != _current_user:
                st.error("Username doesn't match — deletion cancelled.")
            else:
                delete_user_doc(_current_user)
                st.session_state.logged_in = False
                st.session_state.username  = ""
                st.session_state.data      = {}
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LEARN & SAVE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📚 Learn & Save":
    st.markdown("# 📚 Learn & Save")
    st.markdown("*Personalised resources — articles, videos, and Indian government schemes.*")

    def _res_card(title, desc, url, tag, tag_color="#6c63ff", icon="🔗"):
        st.markdown(
            f'<a href="{url}" target="_blank" style="text-decoration:none;">'
            f'<div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);'
            f'border-radius:14px;padding:16px 18px;margin:6px 0;cursor:pointer;">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">'
            f'<div style="flex:1;">'
            f'<div style="font-weight:700;font-size:0.97rem;color:#e0e0e0;margin-bottom:4px;">{icon} {title}</div>'
            f'<div style="font-size:0.83rem;color:#aaa;line-height:1.4;">{desc}</div>'
            f'</div>'
            f'<span style="background:{tag_color}22;color:{tag_color};border:1px solid {tag_color}55;'
            f'border-radius:20px;padding:2px 10px;font-size:0.75rem;font-weight:600;white-space:nowrap;">{tag}</span>'
            f'</div></div></a>', unsafe_allow_html=True)

    advisor_l = SavingsAdvisor()
    tips_l    = advisor_l.get_recommendations(
        expenses_df if not expenses_df.empty else pd.DataFrame(),
        total_income, balance, data["savings_goals"])

    st.markdown("## 🎯 Personalised For You")
    smart_recs = []
    if total_income > 0:
        if savings_rate < 10:
            smart_recs.append(("Your savings rate is very low — start with the basics of budgeting",
                "https://www.youtube.com/watch?v=HQzoZfc3GwQ",
                "📹 How to Save Money on a Low Income — Ankur Warikoo", "YouTube", "#ff6b6b"))
        elif savings_rate < 20:
            smart_recs.append(("You're saving but below the 20% benchmark — try the 50-30-20 rule",
                "https://www.youtube.com/watch?v=HQzoZfc3GwQ",
                "📹 50-30-20 Rule Explained", "YouTube", "#f7b731"))
        else:
            smart_recs.append(("Great savings rate! Time to make your money work — learn investing basics",
                "https://zerodha.com/varsity/module/introduction-to-stock-markets/",
                "📖 Introduction to Stock Markets — Zerodha Varsity", "Article", "#4ecdc4"))
    if not smart_recs:
        smart_recs.append(("Start your financial literacy journey here",
            "https://zerodha.com/varsity/",
            "📖 Zerodha Varsity — Complete Free Finance Course", "Article", "#4ecdc4"))
    for desc, url, title, tag, color in smart_recs[:5]:
        st.caption(f"💡 *{desc}*")
        _res_card(title, url, url, tag, tag_color=color, icon="📹" if tag == "YouTube" else "📖")

    st.markdown("---")
    t1, t2, t3 = st.tabs(["🏛️ Govt Schemes", "📹 YouTube", "📖 Articles"])
    with t1:
        st.markdown("### 🏛️ Indian Government Savings & Investment Schemes")
        schemes = [
            ("Public Provident Fund (PPF)", "15-year lock-in, 7.1% p.a. interest, tax-free returns.",
             "https://www.indiapost.gov.in/Financial/Pages/Content/PPF.aspx", "India Post", "#4ecdc4", "🏦"),
            ("Sukanya Samriddhi Yojana (SSY)", "For girl children below 10 years. 8.2% p.a., tax-free.",
             "https://www.nsiindia.gov.in/InternalPage.aspx?Id_Pk=89", "NSI India", "#6c63ff", "👧"),
            ("National Savings Certificate (NSC)", "5-year fixed savings, 7.7% p.a., Section 80C eligible.",
             "https://www.indiapost.gov.in/Financial/Pages/Content/NSC.aspx", "India Post", "#f7b731", "📜"),
            ("Atal Pension Yojana (APY)", "Guaranteed pension Rs.1000–5000/month after 60.",
             "https://www.npscra.nsdl.co.in/scheme-details.php", "NPS Trust", "#6c63ff", "🪙"),
            ("National Pension System (NPS)", "Market-linked pension with 80C + extra Rs.50k under 80CCD(1B).",
             "https://enps.nsdl.com/eNPS/NationalPensionSystem.html", "NSDL", "#f7b731", "📊"),
        ]
        for name, desc, url, source, color, icon in schemes:
            _res_card(name, desc, url, source, tag_color=color, icon=icon)
    with t2:
        st.markdown("### 📹 Recommended YouTube Videos")
        videos = [
            ("How to Save Money — Complete Guide", "Practical saving habits for students and young earners in India.",
             "https://www.youtube.com/watch?v=HQzoZfc3GwQ", "Ankur Warikoo"),
            ("Mutual Funds Explained — SIP Basics", "How SIPs work and how compounding makes you rich.",
             "https://www.youtube.com/watch?v=2oFsJmXCEFw", "Pranjal Kamra"),
            ("Stop Impulse Buying — Mindful Spending", "Techniques to avoid impulse purchases.",
             "https://www.youtube.com/watch?v=T5VeKpRjuUA", "Ankur Warikoo"),
        ]
        for title, desc, url, channel in videos:
            _res_card(title, desc, url, f"▶ {channel}", tag_color="#ff0000", icon="📹")
    with t3:
        st.markdown("### 📖 Articles & Free Courses")
        articles = [
            ("Zerodha Varsity — Complete Finance Education", "India's most comprehensive free finance education platform.",
             "https://zerodha.com/varsity/", "Zerodha", "#6c63ff"),
            ("ClearTax — 50-30-20 Budget Rule", "Detailed breakdown with Indian salary examples.",
             "https://cleartax.in/s/50-30-20-rule", "ClearTax", "#4ecdc4"),
            ("SEBI Investor Education", "Official investor awareness portal.",
             "https://investor.sebi.gov.in/", "SEBI", "#f7b731"),
        ]
        for title, desc, url, source, color in articles:
            _res_card(title, desc, url, source, tag_color=color, icon="📖")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: FUTURE PREDICTIONS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Future Predictions":
    st.markdown("# 🔮 Future Expense Predictions")
    forecaster = SpendingForecaster()

    if expenses_df.empty and income_df.empty:
        st.info("📊 Log at least a few expenses and incomes to unlock predictions.")
        st.stop()

    pred_tab1, pred_tab2, pred_tab3 = st.tabs([
        "📈 Spending Forecast", "💰 Income vs Expense Outlook", "🎯 Goal & Savings Runway"
    ])

    with pred_tab1:
        st.markdown("### 📈 Projected Monthly Spending")
        horizon = st.slider("Forecast horizon (months)", min_value=3, max_value=12, value=6, step=1)
        if not expenses_df.empty:
            edf_f = expenses_df.copy()
            edf_f["date"] = pd.to_datetime(edf_f["date"])
            monthly_exp = (edf_f.groupby(edf_f["date"].dt.to_period("M"))["amount"]
                           .sum().reset_index())
            monthly_exp.columns = ["period", "amount"]
            monthly_exp["month_num"] = range(len(monthly_exp))
            if len(monthly_exp) >= 2:
                from sklearn.linear_model import LinearRegression
                X = monthly_exp["month_num"].values.reshape(-1, 1)
                y = monthly_exp["amount"].values
                model = LinearRegression().fit(X, y)
                fitted = model.predict(X)
                future_nums  = np.array([[len(monthly_exp) + i] for i in range(horizon)])
                future_pred  = np.maximum(model.predict(future_nums), 0)
                last_period  = monthly_exp["period"].iloc[-1]
                future_months = [str(last_period + i + 1) for i in range(horizon)]
                all_months    = [str(p) for p in monthly_exp["period"]] + future_months
                all_predicted = list(fitted) + list(future_pred)
                fig = go.Figure()
                fig.add_trace(go.Bar(x=[str(p) for p in monthly_exp["period"]], y=list(y),
                    name="Actual", marker_color="#6c63ff", opacity=0.8))
                fig.add_trace(go.Scatter(x=all_months, y=all_predicted,
                    name="Trend / Forecast", mode="lines+markers",
                    line=dict(color="#4ecdc4", width=3, dash="dot"), marker=dict(size=7)))
                fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    font_color=_text, legend=dict(orientation="h"), margin=dict(t=30))
                st.plotly_chart(fig, use_container_width=True)
                avg_actual = float(np.mean(y)); avg_forecast = float(np.mean(future_pred))
                trend_pct  = ((avg_forecast - avg_actual) / avg_actual * 100) if avg_actual > 0 else 0
                mc1,mc2,mc3,mc4 = st.columns(4)
                mc1.metric("Avg Monthly (Actual)",   f"Rs.{avg_actual:,.0f}")
                mc2.metric("Avg Monthly (Forecast)", f"Rs.{avg_forecast:,.0f}", delta=f"{trend_pct:+.1f}%", delta_color="inverse")
                mc3.metric("Projected Yearly Spend", f"Rs.{avg_forecast*12:,.0f}")
                mc4.metric("Trend", f"{'🔴 Rising' if trend_pct>5 else ('🟢 Falling' if trend_pct<-5 else '🟡 Stable')}")
            else:
                st.info("Log expenses across at least 2 different months to enable forecasting.")
        else:
            st.info("No expense data yet.")

    with pred_tab2:
        st.markdown("### 💰 Income vs Expense — Future Outlook")
        horizon2 = st.slider("Outlook horizon (months)", 3, 24, 12, key="h2")
        avg_monthly_income  = float(income_df["amount"].mean()) if not income_df.empty else 0.0
        avg_monthly_expense = float(expenses_df["amount"].mean()) * 30 if not expenses_df.empty else 0.0
        future_labels   = [str(pd.Period(date.today(), "M") + i + 1) for i in range(horizon2)]
        future_incomes  = np.full(horizon2, avg_monthly_income)
        future_expenses = np.full(horizon2, avg_monthly_expense)
        future_balances = future_incomes - future_expenses
        cumulative      = np.cumsum(future_balances)
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=future_labels, y=list(future_incomes), name="Projected Income", marker_color="#4ecdc4", opacity=0.75))
        fig2.add_trace(go.Bar(x=future_labels, y=list(future_expenses), name="Projected Expenses", marker_color="#ff6b6b", opacity=0.75))
        fig2.add_trace(go.Scatter(x=future_labels, y=list(cumulative), name="Cumulative Balance",
            mode="lines+markers", line=dict(color="#f7b731", width=3), yaxis="y2"))
        fig2.update_layout(barmode="group", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color=_text, yaxis2=dict(overlaying="y", side="right", showgrid=False), margin=dict(t=30))
        st.plotly_chart(fig2, use_container_width=True)
        months_negative = int(np.sum(future_balances < 0))
        oi1,oi2,oi3,oi4 = st.columns(4)
        oi1.metric(f"Projected Income ({horizon2}mo)",   f"Rs.{float(np.sum(future_incomes)):,.0f}")
        oi2.metric(f"Projected Expenses ({horizon2}mo)", f"Rs.{float(np.sum(future_expenses)):,.0f}")
        oi3.metric(f"Net Balance ({horizon2}mo)",        f"Rs.{float(np.sum(future_balances)):,.0f}")
        oi4.metric("Months in Deficit", str(months_negative))

    with pred_tab3:
        st.markdown("### 🎯 Savings Goal Runway")
        if not data["savings_goals"]:
            st.info("No savings goals yet.")
        else:
            monthly_surplus = max(balance / max(len(expenses_df), 1), 0) if not expenses_df.empty else 0
            boost = st.slider("Simulate: boost monthly savings by Rs.", 0, 10000, 0, step=500, key="runway_boost")
            effective_surplus = monthly_surplus + boost
            for gi, goal in enumerate(data["savings_goals"]):
                target  = float(goal["target"]); saved = float(goal["saved"])
                remaining = max(target - saved, 0)
                due = datetime.strptime(goal["target_date"], "%Y-%m-%d").date()
                days_l = (due - date.today()).days
                if remaining <= 0:
                    st.success(f"🏆 **{goal['name']}** — Already completed!"); continue
                months_needed = (remaining / effective_surplus) if effective_surplus > 0 else float("inf")
                eta_date = date.today() + timedelta(days=int(months_needed * 30)) if months_needed != float("inf") else None
                on_track = eta_date is not None and eta_date <= due
                bar_color = "#4ecdc4" if on_track else "#ff6b6b"
                pct = min(saved / target * 100, 100)
                st.markdown(
                    f'<div style="background:rgba(255,255,255,0.04);border:1px solid {bar_color}44;'
                    f'border-radius:14px;padding:16px 20px;margin:10px 0;">'
                    f'<b>🎯 {goal["name"]}</b> &nbsp; <span style="color:{bar_color};">{"✅ On Track" if on_track else "⚠️ Behind"}</span><br>'
                    f'<small style="color:#aaa;">Rs.{saved:,.0f} / Rs.{target:,.0f} &nbsp;|&nbsp; {pct:.0f}% &nbsp;|&nbsp; Due {str(due)}</small><br>'
                    f'At Rs.{effective_surplus:,.0f}/month → '
                    f'{"complete in " + str(round(months_needed,1)) + " months" if eta_date else "insufficient savings rate"}'
                    f'</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: AI CHATBOT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 AI Chatbot":
    st.markdown("# 🤖 FinBot — AI Finance Chatbot")
    st.markdown("*Ask me anything about your finances. I analyse your real data!*")

    advisor    = SavingsAdvisor()
    forecaster = SpendingForecaster()

    cat_breakdown = ""
    if not expenses_df.empty:
        edf_c = expenses_df.copy()
        edf_c["date"] = pd.to_datetime(edf_c["date"])
        cat_totals    = edf_c.groupby("category")["amount"].sum().to_dict()
        cat_breakdown = ", ".join([f"{k}: Rs.{v:,.0f}" for k,v in cat_totals.items()])

    goals_text = "\n".join(
        [f"- {g['name']}: Rs.{g['saved']:,.0f}/Rs.{g['target']:,.0f} "
         f"({(g['saved']/g['target']*100) if g['target']>0 else 0:.0f}%)"
         for g in data["savings_goals"]]) or "No goals set."

    bills_text = "\n".join(
        [f"- {b['name']}: Rs.{b['amount']:,.0f} due "
         f"{(datetime.strptime(b['due_date'],'%Y-%m-%d').date()-date.today()).days} days"
         for b in data["bills"]]) or "No bills."

    ai_tips = advisor.get_recommendations(
        expenses_df if not expenses_df.empty else pd.DataFrame(),
        total_income, balance, data["savings_goals"])
    tips_text = "\n".join([f"- {t}" for t in ai_tips])

    SYSTEM_PROMPT = f"""You are FinBot, a smart and friendly AI financial advisor inside FinTrack.
You have access to the user's real financial data. Give specific, personalised, concise advice.
Use Rs. for currency. Keep replies under 200 words. Be encouraging and practical.
Never repeat a previous answer verbatim — always give a fresh angle or new tip.

=== USER FINANCIAL DATA ===
Income:       Rs.{total_income:,.0f}
Expenses:     Rs.{total_expenses:,.0f}
Balance:      Rs.{balance:,.0f}
Savings Rate: {savings_rate:.1f}%
Category Spending: {cat_breakdown or "No data yet."}
Savings Goals:
{goals_text}
Bills:
{bills_text}
ML Tips:
{tips_text}
==========================="""

    if not st.session_state.chat_history:
        st.markdown(
            '<div class="chat-bot">👋 Hi! I\'m <b>FinBot</b> — your AI finance advisor.<br>'
            'Try: <i>"Where am I overspending?"</i> or <i>"How can I save more?"</i></div>',
            unsafe_allow_html=True)

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-meta" style="text-align:right">{msg.get("time","")}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bot">🤖 {msg["content"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-meta">{msg.get("time","")}</div>', unsafe_allow_html=True)

    st.markdown("---")
    ci, cs, cc = st.columns([7,1,1])
    with ci:
        user_input = st.text_input("msg", label_visibility="collapsed",
                                   placeholder="Ask FinBot about your finances...")
    with cs:
        send_clicked = st.button("Send", use_container_width=True)
    with cc:
        if st.button("Clear", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("**Quick questions:**")
    qcols = st.columns(4)
    quick = ["Where am I overspending?","Give me 3 saving tips",
             "What's my savings score?","How to reach my goal?"]
    triggered_prompt = None
    for idx, qp in enumerate(quick):
        if qcols[idx].button(qp, key=f"qp_{idx}"):
            triggered_prompt = qp

    final_input = triggered_prompt or (user_input if send_clicked else None)

    if final_input and final_input.strip():
        now = datetime.now().strftime("%H:%M")
        st.session_state.chat_history.append({"role":"user","content":final_input.strip(),"time":now})

        api_messages = [{"role": m["role"], "content": m["content"]}
                        for m in st.session_state.chat_history
                        if m["role"] in ("user", "assistant")]

        with st.spinner("FinBot is thinking..."):
            try:
                import anthropic
                client   = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
                response = client.messages.create(
                    model="claude-haiku-4-5-20251001",
                    max_tokens=512,
                    temperature=0.9,
                    system=SYSTEM_PROMPT,
                    messages=api_messages)
                bot_reply = response.content[0].text
            except Exception:
                bot_reply = _local_chatbot(
                    final_input.strip(), total_income, total_expenses,
                    balance, savings_rate, cat_breakdown, ai_tips, data)

        st.session_state.chat_history.append(
            {"role":"assistant","content":bot_reply,"time":datetime.now().strftime("%H:%M")})
        st.rerun()

    if not expenses_df.empty:
        st.markdown("---")
        cf, cs2 = st.columns(2)
        with cf:
            st.markdown("### 📈 Spending Forecast")
            edf_f = expenses_df.copy()
            edf_f["date"] = pd.to_datetime(edf_f["date"])
            forecast = forecaster.forecast(edf_f)
            if forecast is not None:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=forecast["month"], y=forecast["actual"],
                                          mode="lines+markers", name="Actual",
                                          line=dict(color="#6c63ff",width=2)))
                fig.add_trace(go.Scatter(x=forecast["month"], y=forecast["predicted"],
                                          mode="lines+markers", name="Forecast",
                                          line=dict(color="#4ecdc4",width=2,dash="dash")))
                fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                                   font_color=_text,margin=dict(t=20))
                st.plotly_chart(fig, use_container_width=True)
        with cs2:
            st.markdown("### 🏆 Financial Health")
            score = advisor.savings_score(total_income, total_expenses, len(data["savings_goals"]))
            m1,m2 = st.columns(2)
            m1.metric("Savings Score", f"{score}/100")
            m2.metric("Savings Rate",  f"{savings_rate:.1f}%")
            if score >= 70:   st.success("Excellent financial discipline!")
            elif score >= 40: st.warning("Good — small tweaks can improve your score.")
            else:             st.error("Ask FinBot for personalised advice!")