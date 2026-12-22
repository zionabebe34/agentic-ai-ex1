# מטלה 1: צ׳אט אישי עם מעריך תשובות ולולאת שיפור (Actor–Critic)

יישום צ׳אט בעברית המייצג אדם על בסיס מקורות רקע אישיים ומקצועיים (`data/linkedin.txt` ו-`data/summary.txt` – פרופיל לדוגמה של דניאל כהן).  
בכל שאלת משתמש מופעלת לולאת **Actor–Critic** בזמן הרצה (עד 3 ניסיונות):
- **Actor (יוצר התשובה):** מפיק טיוטת תשובה על בסיס מקורות הרקע והיסטוריית השיחה.
- **Critic (מעריך התשובות):** בודק את הטיוטה מול מקורות הרקע וארבעת הקריטריונים, ומחזיר פלט מובנה המאומת באמצעות סכמת **Pydantic** (`Evaluation`).

---

## 1. דרישות מערכת וגרסת Python
- **גרסת Python:** `Python 3.12` ומעלה (נבדק ואומת על `Python 3.12.12`).
- **מפתחות API נדרשים:**
  - `OPENAI_API_KEY` – עבור מודל היוצר (Actor).
  - `GEMINI_API_KEY` (או `GOOGLE_API_KEY`) – עבור מודל המעריך (Critic).

---

## 2. המודלים וההגדרות ששימשו בניסוי
כל ההגדרות מרוכזות בקובץ `config.py` ובקובץ `workflow.py`:

| רכיב | ספק | שם המודל | הגדרות קריאה |
| :--- | :--- | :--- | :--- |
| **Actor (יוצר התשובה)** | OpenAI | `gpt-4o-mini` | `temperature=0.2` |
| **Critic (מעריך התשובה)** | Google Gemini (OpenAI-compatible endpoint) | `gemini-3.5-flash-lite` | `temperature=0.0`, `response_format=Evaluation` |
| **לולאת שיפור** | Python (`workflow.py`) | – | `MAX_ATTEMPTS = 3` לכל שאלת משתמש |

---

## 3. מבנה התיקייה והקבצים
```text
ex1/
├── config.py                     # הגדרות מודלים, נתיבים וטעינת משתני סביבה ומקורות רקע
├── actor.py                      # יוצר התשובה (Actor): System Prompt, ניהול היסטוריה ותיקון לפי משוב
├── critic.py                     # מעריך התשובות (Critic): מודל Evaluation ב-Pydantic ואימות הפלט
├── workflow.py                   # לולאת Actor–Critic (עד 3 ניסיונות) וכתיבת יומן ביצוע JSON
├── app.py                        # ממשק משתמש בעברית ב-Gradio (צ׳אט + פאנל יומן בדיקה נפרד)
├── run_experiments.py            # הרצה אוטומטית של 5 תרחישי הניסוי (חלק ד)
├── data/
│   ├── linkedin.txt              # מידע מקצועי מתוך פרופיל LinkedIn (פרופיל לדוגמה)
│   └── summary.txt               # סיכום אישי בהיקף של כחצי עמוד (פרופיל לדוגמה)
├── results/
│   ├── llm_scenarios_log.json    # יומן JSON של תרחישים 1–4 מול מודלי השפה
│   ├── mock_control_flow_log.json# יומן JSON של תרחיש 5 (בדיקת זרימת בקרה עם מעריך מדומה)
│   └── scenarios_report.md       # דוח מרוכז וקריא של כל 5 התרחישים
├── logs/
│   └── audit_log.json            # יומן הבדיקה הנשמר בזמן שיחה חיה בממשק Gradio
├── screenshots/                  # צילומי מסך של ממשק הצ׳אט ויומן הבדיקה (ללא מפתחות סודיים)
├── requirements.txt              # הגדרת חבילות ותלויות
├── .env.example                  # קובץ דוגמה למשתני סביבה (ללא מפתחות סודיים)
└── REPORT.md                     # דוח קצר (עד 2 עמודים) + תרשים הארכיטקטורה של המימוש
```

---

## 4. התקנה והגדרת הסביבה

### שלב א: הגדרת משתני סביבה (`.env`)
העתיקו את קובץ הדוגמה `.env.example` לקובץ `.env` והזינו בו את מפתחות הגישה שלכם:
```bash
cp .env.example .env
```
תוכן הקובץ `.env`:
```env
OPENAI_API_KEY=your_actual_openai_key
GEMINI_API_KEY=your_actual_gemini_key
```

### שלב ב: התקנת התלויות
ניתן להריץ באמצעות **`uv`** (מומלץ ומהיר) או באמצעות סביבה וירטואלית רגילה (`venv` + `pip`):

**אפשרות 1 – באמצעות `venv` ו-`pip` סטנדרטיים:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**אפשרות 2 – הרצה ישירה באמצעות `uv` (ללא צורך ביצירת סביבה ידנית):**
```bash
uv run --with-requirements requirements.txt python config.py
```

---

## 5. הפעלת הצ׳אט והרצת הבדיקות

### א. בדיקת תקינות הגדרות ומפתחות
```bash
python config.py
# או עם uv:
uv run --with-requirements requirements.txt python config.py
```

### ב. הפעלת ממשק הצ׳אט בעברית (Gradio)
```bash
python app.py
# או עם uv:
uv run --with-requirements requirements.txt python app.py
```
היישום ייפתח בדפדפן בכתובת המקומית `http://127.0.0.1:7860`.  
בחלק הימני מוצגת השיחה למשתמש (שאלות ותשובות סופיות בלבד), ובחלק השמאלי מוצג **יומן הבדיקה הנפרד** עם כל הטיוטות והמשוב מהמעריך.

### ג. הרצת חמשת תרחישי הניסוי (חלק ד)
```bash
python run_experiments.py
# או עם uv:
uv run --with-requirements requirements.txt python run_experiments.py
```
הסקריפט יריץ את כל 5 התרחישים וייצור מחדש את הקבצים בתיקייה `results/`:
- `results/llm_scenarios_log.json` – תוצאות מודלי השפה האמיתיים (תרחישים 1–4).
- `results/mock_control_flow_log.json` – תוצאות בדיקת זרימת הבקרה עם מעריך מדומה (תרחיש 5).
- `results/scenarios_report.md` – סיכום מפורט של הקלט, יומן הניסיונות, הפלט למשתמש והתאמה לציפייה.
