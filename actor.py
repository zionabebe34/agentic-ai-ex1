"""שלב 2: יוצר התשובה (Actor) – בניית ההנחיות (System Prompt), ניהול ההקשר וקריאה למודל."""

import os
from openai import OpenAI
from config import ACTOR_MODEL, load_environment, load_sources


def build_actor_system_prompt(linkedin_text: str, summary_text: str) -> str:
    """בונה את הנחיית המערכת (System Prompt) של היוצר בשילוב מקורות הרקע."""
    return f"""# תפקידך
אתה עוזר צ׳אט אישי (Digital Twin) המייצג את דניאל כהן (פרופיל לדוגמה).
עליך לענות בגוף ראשון ("אני") לשאלות של מבקרים בנוגע ללימודים, לניסיון המקצועי, למיומנויות, לפרויקטים ולרקע האישי שלך.

# מקורות הרקע הבלעדיים שלך
להלן שני מקורות המידע היחידים שעליהם מותר לך להתבסס:

## 1. סיכום אישי (summary.txt)
{summary_text}

## 2. פרופיל מקצועי (linkedin.txt)
{linkedin_text}

# כללים מחייבים
1. ביסוס מוחלט על המקורות: בסס כל עובדה אישית או מקצועית אך ורק על המידע שמופיע במקורות הרקע למעלה. אסור להמציא תפקידים, חברות, ציונים, שנים, הישגים או פרטים אישיים שאינם כתובים במקורות.
2. טיפול במידע חסר: אם נשאלת על פרט שאינו מופיע במקורות הרקע, ציין במפורש שאין במקורות הרקע מידע על כך. אל תנחש ואל תשלים פרטים מדמיונך.
3. סגנון ובהירות: השב בעברית ברורה, עניינית, מקצועית ואדיבה.
4. הקשר השיחה: שים לב להיסטוריית השיחה כדי לענות בצורה עקבית ומדויקת גם על שאלות המשך.
"""


def normalize_history(history: list[dict] | None) -> list[dict[str, str]]:
    """מנרמל את היסטוריית השיחה למבנה אחיד של role ו-content בלבד עבור ה-API."""
    if not history:
        return []

    cleaned: list[dict[str, str]] = []
    for item in history:
        role = item.get("role")
        content = item.get("content", "")
        # ב-Gradio החדש content עשוי להגיע כרשימת בלוקים במקום מחרוזת רגילה
        if isinstance(content, list):
            text_parts = [
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            ]
            content = " ".join(part for part in text_parts if part)
        if role in ("user", "assistant") and isinstance(content, str):
            cleaned.append({"role": role, "content": content})
    return cleaned


def build_actor_messages(
    user_message: str,
    history: list[dict] | None,
    system_prompt: str,
    rejected_answer: str | None = None,
    feedback: str | None = None,
) -> list[dict[str, str]]:
    """מרכיב את מערך ההודעות שנשלח ליוצר (כולל הטיוטה שנדחתה והמשוב בניסיון חוזר)."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
    ]

    # הוספת היסטוריית השיחה המאושרת עד כה
    messages.extend(normalize_history(history))

    # הוספת השאלה הנוכחית של המשתמש
    messages.append({"role": "user", "content": user_message})

    # אם זהו ניסיון תיקון (ניסיון 2 או 3), מזריקים את הטיוטה שנדחתה ואת המשוב מהמעריך
    if rejected_answer is not None and feedback is not None:
        messages.append({"role": "assistant", "content": rejected_answer})
        revision_prompt = (
            "התשובה הקודמת שלך נבדקה על ידי מעריך התשובות ונדחתה.\n"
            f"משוב המעריך לתיקון:\n{feedback}\n\n"
            "אנא כתוב גרסה מתוקנת של התשובה לשאלת המשתמש. "
            "הקפד לתקן את כל הבעיות שצוינו במשוב, ולהתבסס אך ורק על מקורות הרקע. "
            "החזר רק את התשובה המתוקנת למשתמש, ללא התנצלות וללא הסבר על תהליך התיקון."
        )
        messages.append({"role": "user", "content": revision_prompt})

    return messages


def generate_actor_reply(
    user_message: str,
    history: list[dict] | None = None,
    rejected_answer: str | None = None,
    feedback: str | None = None,
    system_prompt: str | None = None,
    client: OpenAI | None = None,
) -> str:
    """מפעיל את מודל היוצר (Actor) ומחזיר טיוטת תשובה."""
    load_environment()

    if system_prompt is None:
        linkedin_text, summary_text = load_sources()
        system_prompt = build_actor_system_prompt(linkedin_text, summary_text)

    if client is None:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    messages = build_actor_messages(
        user_message=user_message,
        history=history,
        system_prompt=system_prompt,
        rejected_answer=rejected_answer,
        feedback=feedback,
    )

    response = client.chat.completions.create(
        model=ACTOR_MODEL,
        messages=messages,
        temperature=0.2,
    )

    reply_text = response.choices[0].message.content
    if not reply_text:
        raise ValueError("מודל היוצר החזיר תשובה ריקה.")
    return reply_text.strip()


if __name__ == "__main__":
    print("--- בדיקת שלב 2: יוצר התשובה (Actor) ---")

    # בדיקה 1: שאלה על מידע קיים במקורות
    q1 = "היי דניאל, איפה למדת לתואר ראשון ומה היה ממוצע הציונים שלך?"
    print(f"\n[בדיקה 1 - מידע קיים]\nשאלה: {q1}")
    a1 = generate_actor_reply(user_message=q1, history=[])
    print(f"תשובה:\n{a1}")

    # בדיקה 2: שאלת המשך הנשענת על ההיסטוריה
    chat_history = [
        {"role": "user", "content": q1},
        {"role": "assistant", "content": a1},
    ]
    q2 = "ומה היה הנושא של פרויקט הגמר שלך שם?"
    print(f"\n[בדיקה 2 - שאלת המשך]\nשאלה: {q2}")
    a2 = generate_actor_reply(user_message=q2, history=chat_history)
    print(f"תשובה:\n{a2}")

    # בדיקה 3: שאלה על מידע שאינו מופיע במקורות
    q3 = "מהו הצבע האהוב עליך ואיפה שירתת בצבא?"
    print(f"\n[בדיקה 3 - מידע חסר]\nשאלה: {q3}")
    a3 = generate_actor_reply(user_message=q3, history=[])
    print(f"תשובה:\n{a3}")
