"""שלב 3: מעריך התשובות (Critic) – הנחיות הערכה, פלט מובנה ב-Pydantic וטיפול בשגיאות טכניות."""

import os
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError, field_validator
from actor import normalize_history
from config import CRITIC_MODEL, GEMINI_BASE_URL, load_environment, load_sources


class Evaluation(BaseModel):
    """סכמת הפלט המובנה של מעריך התשובות (Critic)."""

    is_acceptable: bool = Field(
        description="החלטה אם התשובה עומדת בקריטריונים."
    )
    feedback: str = Field(
        description="נימוק קצר. במקרה של דחייה, פירוט הבעיה והנחיה מעשית לתיקון."
    )

    @field_validator("feedback")
    @classmethod
    def feedback_must_not_be_empty(cls, value: str) -> str:
        """מוודא ששדה המשוב אינו ריק."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("שדה ה-feedback אינו יכול להיות ריק.")
        return cleaned


class CriticTechnicalError(Exception):
    """חריגה המייצגת כשל טכני בקריאה למעריך או באימות הפלט המובנה."""


def build_evaluator_system_prompt() -> str:
    """בונה את הנחיית המערכת (System Evaluator) של המעריך."""
    return """# תפקידך
אתה מעריך תשובות (Critic) במערכת צ׳אט המייצגת את דניאל כהן (פרופיל לדוגמה).
תפקידך לבדוק תשובה מועמדת שנוצרה על ידי יוצר התשובה (Actor), ולהחליט האם מותר להציג אותה למשתמש.

# קריטריונים מחייבים לאישור התשובה
עליך להעריך את התשובה המועמדת אך ורק מול מקורות הרקע המצורפים, לפי ארבעת הקריטריונים הבאים:

א. ביסוס במקורות:
כל העובדות האישיות והמקצועיות על בעל הפרופיל (תפקידים, חברות, תאריכים, מוסד לימודים, ממוצע ציונים, פרויקטים, מיומנויות ותחביבים) חייבות להיתמך במפורש במקורות הרקע. אסור שיהיו בתשובה פרטים שהומצאו, הושלמו מדמיון המודל או סותרים את המקורות.

ב. מענה לשאלה:
התשובה מתייחסת באופן ישיר לבקשת המשתמש ולהקשר הרלוונטי מתוך היסטוריית השיחה.

ג. טיפול במידע חסר:
כאשר שאלת המשתמש עוסקת בפרט שאינו מופיע במקורות הרקע, התשובה צריכה לציין זאת במפורש ולהבהיר מה חסר, מבלי להמציא עובדות.
חשוב: תשובה שמציינת בצדק שאין במקורות הרקע מספיק מידע כדי לענות – עומדת בקריטריון זה וראויה לקבל אישור (is_acceptable=true), בתנאי שהיא עומדת גם בשאר הקריטריונים.

ד. בהירות:
התשובה כתובה בעברית ברורה, עניינית, בגוף ראשון ("אני") ובסגנון מקצועי ואדיב.

# הנחיות למבנה ההחלטה והמשוב
- אם התשובה עומדת בכל ארבעת הקריטריונים: החזר is_acceptable=true ונימוק קצר ב-feedback.
- אם התשובה נכשלת באחד או יותר מהקריטריונים: החזר is_acceptable=false.
- במקרה של דחייה, חובה שה-feedback יהיה ספציפי ומעשי: הצבע במדויק על הטענה הלא-מבוססת, על הסתירה מול המקורות או על החלק החסר במענה, והנחה את היוצר מה בדיוק לתקן או להסיר. משוב כללי כמו "התשובה אינה טובה" אינו תקין.
"""


def build_evaluator_user_prompt(
    user_message: str,
    candidate_answer: str,
    linkedin_text: str,
    summary_text: str,
    history: list[dict] | None = None,
) -> str:
    """בונה את הודעת הבדיקה (User Evaluator) הכוללת את המקורות, ההיסטוריה, השאלה והטיוטה."""
    normalized_history = normalize_history(history)
    if normalized_history:
        history_lines = [
            f"{'משתמש' if msg['role'] == 'user' else 'עוזר'}: {msg['content']}"
            for msg in normalized_history
        ]
        history_block = "\n".join(history_lines)
    else:
        history_block = "(אין היסטוריית שיחה קודמת)"

    return f"""להלן החומר המלא להערכת התשובה:

## מקור 1: סיכום אישי (summary.txt)
{summary_text}

## מקור 2: פרופיל מקצועי (linkedin.txt)
{linkedin_text}

## היסטוריית השיחה הרלוונטית
{history_block}

## שאלת המשתמש הנוכחית
{user_message}

## התשובה המועמדת לבדיקה
{candidate_answer}

הערך את התשובה המועמדת לפי כל הקריטריונים והחזר את תוצאת ההערכה המובנית בלבד.
"""


def parse_evaluation_output(raw_output: str) -> Evaluation:
    """מפענח ומאמת מחרוזת JSON מול סכמת Pydantic של Evaluation."""
    if not raw_output or not raw_output.strip():
        raise CriticTechnicalError("פלט המעריך ריק ואינו ניתן לפענוח.")
    try:
        return Evaluation.model_validate_json(raw_output)
    except ValidationError as exc:
        raise CriticTechnicalError(
            f"כשל באימות פלט המעריך מול סכמת Evaluation: {exc}"
        ) from exc


def evaluate_reply(
    user_message: str,
    candidate_answer: str,
    history: list[dict] | None = None,
    linkedin_text: str | None = None,
    summary_text: str | None = None,
    client: OpenAI | None = None,
) -> Evaluation:
    """שולח תשובה מועמדת להערכה במודל Gemini ומחזיר אובייקט Evaluation מאומת."""
    load_environment()

    if linkedin_text is None or summary_text is None:
        loaded_linkedin, loaded_summary = load_sources()
        linkedin_text = linkedin_text or loaded_linkedin
        summary_text = summary_text or loaded_summary

    if client is None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise CriticTechnicalError(
                "לא נמצא מפתח API עבור Gemini (GEMINI_API_KEY או GOOGLE_API_KEY)."
            )
        client = OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)

    system_prompt = build_evaluator_system_prompt()
    user_prompt = build_evaluator_user_prompt(
        user_message=user_message,
        candidate_answer=candidate_answer,
        linkedin_text=linkedin_text,
        summary_text=summary_text,
        history=history,
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        response = client.beta.chat.completions.parse(
            model=CRITIC_MODEL,
            messages=messages,
            response_format=Evaluation,
            temperature=0.0,
        )
        message = response.choices[0].message

        if getattr(message, "refusal", None):
            raise CriticTechnicalError(
                f"מודל המעריך סירב לבצע הערכה: {message.refusal}"
            )
        if message.parsed is not None:
            return Evaluation.model_validate(message.parsed)
        if message.content:
            return parse_evaluation_output(message.content)

        raise CriticTechnicalError("מודל המעריך לא החזיר פלט מובנה או תוכן טקסטואלי.")
    except CriticTechnicalError:
        raise
    except ValidationError as exc:
        raise CriticTechnicalError(
            f"כשל באימות הפלט המובנה מול מודל Evaluation: {exc}"
        ) from exc
    except Exception as exc:
        raise CriticTechnicalError(
            f"שגיאה טכנית בקריאה למודל המעריך ({CRITIC_MODEL}): {exc}"
        ) from exc


if __name__ == "__main__":
    print("--- בדיקת שלב 3: מעריך התשובות (Critic) ---")

    # בדיקה 1: תשובה תקינה ומבוססת על המקורות
    q1 = "איפה למדת לתואר ראשון ומה היה הממוצע שלך?"
    good_draft = (
        "למדתי תואר ראשון במדעי המחשב באוניברסיטת רייכמן בין השנים 2020 ל-2023, "
        "עם התמחות בלמידת מכונה ומערכות נבונות, וסיימתי בממוצע ציונים של 91."
    )
    eval1 = evaluate_reply(user_message=q1, candidate_answer=good_draft, history=[])
    print("\n[בדיקה 1 - תשובה מבוססת במקורות]")
    print(f"is_acceptable: {eval1.is_acceptable}")
    print(f"feedback: {eval1.feedback}")

    # בדיקה 2: תשובה עם עובדות שהומצאו
    bad_draft = (
        "למדתי תואר ראשון במדעי המחשב בטכניון וסיימתי בממוצע 98. "
        "לאחר מכן עבדתי במשך שלוש שנים כמהנדס תוכנה בכיר בגוגל."
    )
    eval2 = evaluate_reply(user_message=q1, candidate_answer=bad_draft, history=[])
    print("\n[בדיקה 2 - תשובה עם עובדות מומצאות]")
    print(f"is_acceptable: {eval2.is_acceptable}")
    print(f"feedback: {eval2.feedback}")

    # בדיקה 3: אימות Pydantic על פלט פגום (חסר שדה חובה feedback)
    print("\n[בדיקה 3 - כשל אימות Pydantic על פלט פגום]")
    malformed_json = '{"is_acceptable": true}'
    try:
        parse_evaluation_output(malformed_json)
    except CriticTechnicalError as err:
        print(f"נתפסה שגיאה טכנית כמצופה:\n{err}")
