"""הגדרות תצורה, טעינת משתני סביבה וטעינת מקורות הרקע עבור שלב 1."""

import os
from pathlib import Path
from dotenv import load_dotenv

# נתיבי הבסיס של הפרויקט וקובצי הרקע
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LINKEDIN_FILE = DATA_DIR / "linkedin.txt"
SUMMARY_FILE = DATA_DIR / "summary.txt"

# נתיבי קובצי הסביבה האפשריים (קודם בתיקייה המקומית, ואם לא קיים - בתיקיית הקורס)
LOCAL_ENV_FILE = BASE_DIR / ".env"
SHARED_ENV_FILE = BASE_DIR.parent / "agents" / ".env"

# שמות המודלים המתועדים לשימוש במערכת
ACTOR_MODEL = "gpt-4o-mini"
CRITIC_MODEL = "gemini-3.5-flash-lite"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def load_environment() -> Path | None:
    """טוען משתני סביבה מקובץ .env ומחזיר את נתיב הקובץ שנטען, אם נמצא."""
    if LOCAL_ENV_FILE.exists():
        load_dotenv(dotenv_path=LOCAL_ENV_FILE, override=True)
        return LOCAL_ENV_FILE
    if SHARED_ENV_FILE.exists():
        load_dotenv(dotenv_path=SHARED_ENV_FILE, override=True)
        return SHARED_ENV_FILE
    load_dotenv(override=True)
    return None


def _read_non_empty_file(file_path: Path) -> str:
    """קורא קובץ טקסט ב-UTF-8 ומוודא שהוא קיים ואינו ריק."""
    if not file_path.exists():
        raise FileNotFoundError(f"קובץ המקור לא נמצא: {file_path}")
    content = file_path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"קובץ המקור ריק: {file_path}")
    return content


def load_sources() -> tuple[str, str]:
    """טוען ומחזיר את תוכן פרופיל ה-LinkedIn ואת הסיכום האישי."""
    linkedin_text = _read_non_empty_file(LINKEDIN_FILE)
    summary_text = _read_non_empty_file(SUMMARY_FILE)
    return linkedin_text, summary_text


def check_api_keys() -> dict[str, bool]:
    """בודק אילו מפתחות API מוגדרים בסביבה מבלי לחשוף את ערכם."""
    openai_ready = bool(os.getenv("OPENAI_API_KEY"))
    gemini_ready = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    return {
        "openai": openai_ready,
        "gemini": gemini_ready,
    }


if __name__ == "__main__":
    env_path = load_environment()
    linkedin_text, summary_text = load_sources()
    keys_status = check_api_keys()

    print(f"תיקיית הפרויקט: {BASE_DIR}")
    print(f"קובץ סביבה שנטען: {env_path if env_path else 'משתני מערכת קיימים בלבד'}")
    print(f"מודל Actor (OpenAI): {ACTOR_MODEL}")
    print(f"מודל Critic (Gemini): {CRITIC_MODEL}")
    print(f"אורך פרופיל LinkedIn: {len(linkedin_text)} תווים")
    print(f"אורך סיכום אישי: {len(summary_text)} תווים")
    print(f"מפתח OpenAI זמין: {keys_status['openai']}")
    print(f"מפתח Gemini זמין: {keys_status['gemini']}")
