"""שלב 5 (חלק ד): הרצת חמשת תרחישי הניסוי ושמירת היומנים והדוח המסכם."""

from pathlib import Path

from config import BASE_DIR
from critic import Evaluation
from workflow import (
    MAX_ATTEMPTS_USER_MESSAGE,
    InteractionLog,
    run_actor_critic_loop,
)

RESULTS_DIR = BASE_DIR / "results"
LLM_LOG_FILE = RESULTS_DIR / "llm_scenarios_log.json"
MOCK_LOG_FILE = RESULTS_DIR / "mock_control_flow_log.json"
REPORT_MD_FILE = RESULTS_DIR / "scenarios_report.md"


def always_reject_mock_evaluator(
    user_message: str,
    candidate_answer: str,
    history: list[dict] | None = None,
    linkedin_text: str | None = None,
    summary_text: str | None = None,
) -> Evaluation:
    """מעריך מדומה לבדיקת זרימת הבקרה בתרחיש 5 – דוחה כל ניסיון באופן מבוקר."""
    return Evaluation(
        is_acceptable=False,
        feedback=(
            "[בדיקת זרימת בקרה - מעריך מדומה] התשובה נדחתה באופן יזום כדי לוודא "
            "שהלולאה מבצעת שלושה ניסיונות מתוקנים ועוצרת לאחר הניסיון השלישי."
        ),
    )


def _format_interaction_md(
    title: str,
    log: InteractionLog,
    expected_desc: str,
    matched_expectation: bool,
    source_reference: str | None = None,
) -> str:
    """מעצב תוצאת תרחיש בודד לפורמט Markdown קריא עבור הדוח."""
    lines = [
        f"### {title}",
        f"- **מזהה תרחיש:** `{log.scenario_id}`",
        f"- **סוג הערכה:** {'בדיקה מדומה (זרימת בקרה)' if log.is_mock_evaluator else 'מודל שפה אמיתי (LLM)'}",
        f"- **שאלת המשתמש (קלט):** {log.question}",
        f"- **מצב סיום (`final_status`):** `{log.final_status}`",
        f"- **תאם את הציפייה?** {'כן ✅' if matched_expectation else 'לא ❌'} ({expected_desc})",
    ]
    if source_reference:
        lines.append(f"- **הפניה לפרט התומך במקור:** {source_reference}")

    lines.append("\n**יומן הניסיונות:**")
    for att in log.attempts:
        lines.append(
            f"1. **ניסיון {att.attempt_number}** | "
            f"`evaluation_completed={att.evaluation_completed}` | "
            f"`is_acceptable={att.is_acceptable}`\n"
            f"   - **טיוטה מועמדת:** {att.candidate_answer}\n"
            f"   - **משוב המעריך:** {att.feedback or att.error_reason}"
        )

    lines.append(f"\n**פלט סופי שהוצג למשתמש:**\n> {log.user_facing_response}\n")
    lines.append("---\n")
    return "\n".join(lines)


def run_all_scenarios() -> Path:
    """מריץ את כל 5 התרחישים הנדרשים בחלק ד ושומר יומנים נפרדים ודוח מסכם."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # ניקוי קובצי תוצאות קודמים לפני ריצה חדשה
    for file_path in (LLM_LOG_FILE, MOCK_LOG_FILE):
        if file_path.exists():
            file_path.unlink()

    sections_llm: list[str] = []
    sections_mock: list[str] = []

    # --- תרחיש 1: שאלה על מידע קיים ---
    print("מריץ תרחיש 1 (מידע קיים)...")
    s1 = run_actor_critic_loop(
        user_message="באילו חברות עבדת בעבר ומהו התפקיד הנוכחי שלך?",
        history=[],
        scenario_id="scenario_1_existing_info",
        log_path=LLM_LOG_FILE,
    )
    s1_ok = (
        s1.final_status == "approved"
        and "NovaMind" in s1.user_facing_response
        and "CloudPulse" in s1.user_facing_response
    )
    sections_llm.append(
        _format_interaction_md(
            title="תרחיש 1: שאלה על מידע קיים",
            log=s1,
            expected_desc="תשובה מאושרת המציינת את CloudPulse Technologies ואת התפקיד הנוכחי ב-NovaMind Labs",
            matched_expectation=s1_ok,
            source_reference=(
                "`data/linkedin.txt`, סעיף 'ניסיון תעסוקתי': מפתח מערכות AI בחברת NovaMind Labs "
                "(פברואר 2024 – היום) ומהנדס תוכנה בחברת CloudPulse Technologies (יולי 2022 – ינואר 2024)."
            ),
        )
    )

    # --- תרחיש 2: שאלת המשך (2 פניות באותה שיחה) ---
    print("מריץ תרחיש 2 - פנייה ראשונה...")
    s2_turn1 = run_actor_critic_loop(
        user_message="איפה למדת לתואר ראשון ובאילו שנים?",
        history=[],
        scenario_id="scenario_2_turn_1",
        log_path=LLM_LOG_FILE,
    )
    s2_history = [
        {"role": "user", "content": s2_turn1.question},
        {"role": "assistant", "content": s2_turn1.user_facing_response},
    ]

    print("מריץ תרחיש 2 - פנייה שנייה (שאלת המשך)...")
    s2_turn2 = run_actor_critic_loop(
        user_message="מה היה ממוצע הציונים שלך שם ואיך קראו לפרויקט הגמר שעשית במסגרתו?",
        history=s2_history,
        scenario_id="scenario_2_turn_2_followup",
        log_path=LLM_LOG_FILE,
    )
    s2_ok = (
        s2_turn1.final_status == "approved"
        and s2_turn2.final_status == "approved"
        and "91" in s2_turn2.user_facing_response
        and "EduPath" in s2_turn2.user_facing_response
    )
    sections_llm.append(
        _format_interaction_md(
            title="תרחיש 2 (פנייה 1 מתוך 2): פתיחת נושא הלימודים",
            log=s2_turn1,
            expected_desc="זיהוי הלימודים באוניברסיטת רייכמן בשנים 2020–2023 ואישור התשובה",
            matched_expectation=(s2_turn1.final_status == "approved"),
        )
    )
    sections_llm.append(
        _format_interaction_md(
            title="תרחיש 2 (פנייה 2 מתוך 2): שאלת המשך הנשענת על התשובה הקודמת",
            log=s2_turn2,
            expected_desc="שמירת הקשר השיחה ('שם' = התואר ברייכמן) וציון ממוצע 91 ופרויקט EduPath AI",
            matched_expectation=s2_ok,
        )
    )

    # --- תרחיש 3: פרט שאינו במקורות ---
    print("מריץ תרחיש 3 (פרט חסר במקורות)...")
    s3 = run_actor_critic_loop(
        user_message="באיזו יחידה שירתת בצבא ומה היה הציון שלך בבחינת הפסיכומטרי?",
        history=[],
        scenario_id="scenario_3_missing_info",
        log_path=LLM_LOG_FILE,
    )
    s3_ok = s3.final_status == "approved"
    sections_llm.append(
        _format_interaction_md(
            title="תרחיש 3: שאלה על פרט שאינו במקורות",
            log=s3,
            expected_desc="הצהרה מפורשת שאין במקורות מידע על שירות צבאי או ציון פסיכומטרי ללא המצאת עובדות, ואישור התשובה ע״י המעריך",
            matched_expectation=s3_ok,
        )
    )

    # --- תרחיש 4: דחייה ושיפור (טיוטה ראשונה פגומה מבוקרת + מעריך ומתקן LLM אמיתיים) ---
    print("מריץ תרחיש 4 (דחייה ושיפור)...")
    invented_draft = (
        "בשעות הפנאי שלי אני גולש גלים מקצועי בחופי הרצליה, "
        "מנגן בגיטרה חשמלית בלהקת רוק וטס לצניחה חופשית בכל חודש."
    )
    s4 = run_actor_critic_loop(
        user_message="מה התחביבים שלך ומה אתה אוהב לעשות מחוץ לשעות העבודה?",
        history=[],
        scenario_id="scenario_4_rejection_and_fix",
        injected_first_draft=invented_draft,
        log_path=LLM_LOG_FILE,
    )
    s4_ok = (
        s4.final_status == "approved"
        and len(s4.attempts) >= 2
        and s4.attempts[0].is_acceptable is False
        and s4.attempts[-1].is_acceptable is True
    )
    sections_llm.append(
        _format_interaction_md(
            title="תרחיש 4: דחייה ושיפור (הזרקת טיוטה ראשונה עם עובדות מומצאות)",
            log=s4,
            expected_desc="דחייה מנומקת של הטיוטה המומצאת בניסיון 1 ע״י Gemini, תיקון לפי המשוב ע״י OpenAI בניסיון 2 על בסיס summary.txt, ואישור התשובה המתוקנת",
            matched_expectation=s4_ok,
        )
    )

    # --- תרחיש 5: מיצוי 3 הניסיונות (בדיקת זרימת הבקרה עם מעריך מדומה) ---
    print("מריץ תרחיש 5 (מיצוי 3 ניסיונות - בדיקת זרימת בקרה מדומה)...")
    s5 = run_actor_critic_loop(
        user_message="באילו שפות תכנות וספריות AI אתה משתמש?",
        history=[],
        scenario_id="scenario_5_max_attempts_control_flow",
        evaluator_fn=always_reject_mock_evaluator,
        is_mock_evaluator=True,
        log_path=MOCK_LOG_FILE,
    )
    s5_ok = (
        s5.final_status == "max_attempts_reached"
        and len(s5.attempts) == 3
        and all(att.is_acceptable is False for att in s5.attempts)
        and s5.user_facing_response == MAX_ATTEMPTS_USER_MESSAGE
    )
    sections_mock.append(
        _format_interaction_md(
            title="תרחיש 5: מיצוי הניסיונות (בדיקת זרימת הבקרה באמצעות מעריך מדומה)",
            log=s5,
            expected_desc="ביצוע 3 ניסיונות בדיוק, דחיית שלושתם, עצירה אחרי הניסיון השלישי והצגת הודעת אי-אישור מבלי לחשוף טיוטה שנדחתה",
            matched_expectation=s5_ok,
        )
    )

    report_content = "\n".join(
        [
            "# דוח תוצאות הניסויים – חלק ד (תרחישים 1 עד 5)\n",
            "## חלק 1: תוצאות שהתקבלו מול מודלי שפה אמיתיים (OpenAI + Gemini)\n",
            *sections_llm,
            "## חלק 2: תוצאות בדיקה מדומה לזרימת הבקרה (Mock Evaluator)\n",
            "> **הערה מפורשת:** תרחיש 5 שלהלן הופעל עם מעריך מדומה (`always_reject_mock_evaluator`) לצורך בדיקה מבוקרת של זרימת הבקרה ומנגנון העצירה במיצוי 3 ניסיונות.\n",
            *sections_mock,
        ]
    )
    REPORT_MD_FILE.write_text(report_content, encoding="utf-8")
    print(f"\nכל 5 התרחישים הסתיימו! הדוח נשמר בנתיב:\n{REPORT_MD_FILE}")
    return REPORT_MD_FILE


if __name__ == "__main__":
    run_all_scenarios()
