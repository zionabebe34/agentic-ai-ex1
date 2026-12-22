"""שלב 4: לולאת יצירה–הערכה–תיקון (Actor-Critic) ותיעוד ביומן ביצוע (Audit Log)."""

from collections.abc import Callable
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from actor import build_actor_system_prompt, generate_actor_reply
from config import BASE_DIR, load_environment, load_sources
from critic import CriticTechnicalError, Evaluation, evaluate_reply

MAX_ATTEMPTS = 3
LOGS_DIR = BASE_DIR / "logs"
AUDIT_LOG_FILE = LOGS_DIR / "audit_log.json"

MAX_ATTEMPTS_USER_MESSAGE = (
    "לא התקבלה תשובה מאושרת במסגרת מגבלת הניסיונות (3 ניסיונות). "
    "אנא נסו לנסח את השאלה מחדש."
)
TECHNICAL_ERROR_USER_MESSAGE = (
    "אירעה שגיאה טכנית בעת הטיפול בשאלה ולכן התהליך נעצר. "
    "אנא נסו שוב מאוחר יותר."
)


class AttemptLog(BaseModel):
    """תיעוד של ניסיון בודד (1 עד 3) בתוך לולאת ה-Actor-Critic."""

    attempt_number: int = Field(description="מספר הניסיון (מתחיל מ-1)")
    candidate_answer: str | None = Field(
        default=None,
        description="התשובה המועמדת שהפיק היוצר (או None אם היוצר נכשל טכנית)",
    )
    evaluation_completed: bool = Field(
        description="האם שלב ההערכה הושלם בהצלחה (False במקרה של שגיאה טכנית)"
    )
    is_acceptable: bool | None = Field(
        default=None,
        description="החלטת המעריך (None אם ההערכה לא הושלמה עקב שגיאה טכנית)",
    )
    feedback: str | None = Field(
        default=None,
        description="משוב המעריך (None אם ההערכה לא הושלמה עקב שגיאה טכנית)",
    )
    error_reason: str | None = Field(
        default=None,
        description="פירוט הסיבה הטכנית במידה ואירעה שגיאה",
    )


class InteractionLog(BaseModel):
    """רשומת יומן מלאה עבור שאלת משתמש אחת."""

    scenario_id: str = Field(description="מזהה התרחיש או השיחה")
    timestamp: str = Field(description="חותמת זמן בפורמט ISO-8601")
    question: str = Field(description="טקסט השאלה שנשאלה על ידי המשתמש")
    final_status: Literal["approved", "max_attempts_reached", "technical_error"] = Field(
        description="מצב הסיום של הטיפול בשאלה"
    )
    user_facing_response: str = Field(
        description="ההודעה הסופית שהוצגה למשתמש (תשובה מאושרת או הודעת עצירה/שגיאה)"
    )
    is_mock_evaluator: bool = Field(
        default=False,
        description="האם נעשה שימוש במעריך מדומה לבדיקת זרימת הבקרה",
    )
    attempts: list[AttemptLog] = Field(
        default_factory=list,
        description="רשימת הניסיונות שבוצעו עבור שאלה זו",
    )


def append_to_audit_log(
    entry: InteractionLog,
    log_path: Path = AUDIT_LOG_FILE,
) -> None:
    """מוסיף רשומת שאלה חדשה לקובץ יומן הביצוע בפורמט JSON."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    existing_records: list[dict] = []
    if log_path.exists():
        raw_text = log_path.read_text(encoding="utf-8").strip()
        if raw_text:
            loaded = json.loads(raw_text)
            if isinstance(loaded, list):
                existing_records = loaded

    existing_records.append(entry.model_dump())
    log_path.write_text(
        json.dumps(existing_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_actor_critic_loop(
    user_message: str,
    history: list[dict] | None = None,
    scenario_id: str = "live_chat",
    max_attempts: int = MAX_ATTEMPTS,
    injected_first_draft: str | None = None,
    evaluator_fn: Callable[..., Evaluation] | None = None,
    is_mock_evaluator: bool = False,
    log_path: Path | None = AUDIT_LOG_FILE,
) -> InteractionLog:
    """מריץ את לולאת היצירה, ההערכה והתיקון (עד max_attempts ניסיונות) עבור שאלה אחת."""
    load_environment()
    timestamp = datetime.now(timezone.utc).isoformat()
    attempts_log: list[AttemptLog] = []
    eval_callable = evaluator_fn or evaluate_reply

    # טעינת מקורות הרקע ובניית הנחיית המערכת של היוצר
    try:
        linkedin_text, summary_text = load_sources()
        actor_system_prompt = build_actor_system_prompt(linkedin_text, summary_text)
    except Exception as exc:
        attempts_log.append(
            AttemptLog(
                attempt_number=1,
                candidate_answer=None,
                evaluation_completed=False,
                is_acceptable=None,
                feedback=None,
                error_reason=f"כשל בטעינת מקורות הרקע: {exc}",
            )
        )
        result = InteractionLog(
            scenario_id=scenario_id,
            timestamp=timestamp,
            question=user_message,
            final_status="technical_error",
            user_facing_response=TECHNICAL_ERROR_USER_MESSAGE,
            is_mock_evaluator=is_mock_evaluator,
            attempts=attempts_log,
        )
        if log_path is not None:
            append_to_audit_log(result, log_path)
        return result

    # איפוס משתני המשוב בתחילת שאלה חדשה
    rejected_answer: str | None = None
    last_feedback: str | None = None

    for attempt_num in range(1, max_attempts + 1):
        # 1. שלב היצירה (Actor) - או הזרקת טיוטה מבוקרת בניסיון 1 (עבור תרחיש 4)
        try:
            if attempt_num == 1 and injected_first_draft is not None:
                candidate = injected_first_draft
            else:
                candidate = generate_actor_reply(
                    user_message=user_message,
                    history=history,
                    rejected_answer=rejected_answer,
                    feedback=last_feedback,
                    system_prompt=actor_system_prompt,
                )
        except Exception as exc:
            attempts_log.append(
                AttemptLog(
                    attempt_number=attempt_num,
                    candidate_answer=None,
                    evaluation_completed=False,
                    is_acceptable=None,
                    feedback=None,
                    error_reason=f"שגיאה טכנית ביוצר התשובה (Actor): {exc}",
                )
            )
            result = InteractionLog(
                scenario_id=scenario_id,
                timestamp=timestamp,
                question=user_message,
                final_status="technical_error",
                user_facing_response=TECHNICAL_ERROR_USER_MESSAGE,
                is_mock_evaluator=is_mock_evaluator,
                attempts=attempts_log,
            )
            if log_path is not None:
                append_to_audit_log(result, log_path)
            return result

        # 2. שלב ההערכה והאימות מול Pydantic (Critic)
        try:
            evaluation = eval_callable(
                user_message=user_message,
                candidate_answer=candidate,
                history=history,
                linkedin_text=linkedin_text,
                summary_text=summary_text,
            )
            if not isinstance(evaluation, Evaluation):
                evaluation = Evaluation.model_validate(evaluation)
        except (CriticTechnicalError, Exception) as exc:
            attempts_log.append(
                AttemptLog(
                    attempt_number=attempt_num,
                    candidate_answer=candidate,
                    evaluation_completed=False,
                    is_acceptable=None,
                    feedback=None,
                    error_reason=str(exc),
                )
            )
            result = InteractionLog(
                scenario_id=scenario_id,
                timestamp=timestamp,
                question=user_message,
                final_status="technical_error",
                user_facing_response=TECHNICAL_ERROR_USER_MESSAGE,
                is_mock_evaluator=is_mock_evaluator,
                attempts=attempts_log,
            )
            if log_path is not None:
                append_to_audit_log(result, log_path)
            return result

        # תיעוד הניסיון שהושלם בהצלחה
        attempts_log.append(
            AttemptLog(
                attempt_number=attempt_num,
                candidate_answer=candidate,
                evaluation_completed=True,
                is_acceptable=evaluation.is_acceptable,
                feedback=evaluation.feedback,
            )
        )

        # 3. אישור: אם המעריך אישר את התשובה, מסיימים ומחזירים אותה להצגה למשתמש
        if evaluation.is_acceptable is True:
            result = InteractionLog(
                scenario_id=scenario_id,
                timestamp=timestamp,
                question=user_message,
                final_status="approved",
                user_facing_response=candidate,
                is_mock_evaluator=is_mock_evaluator,
                attempts=attempts_log,
            )
            if log_path is not None:
                append_to_audit_log(result, log_path)
            return result

        # 4. דחייה ותיקון: שומרים את הטיוטה שנדחתה ואת המשוב עבור הסיבוב הבא של היוצר
        rejected_answer = candidate
        last_feedback = evaluation.feedback

    # 5. מיצוי הניסיונות: כל 3 הניסיונות נדחו – עוצרים ולא מציגים טיוטה לא מאושרת
    result = InteractionLog(
        scenario_id=scenario_id,
        timestamp=timestamp,
        question=user_message,
        final_status="max_attempts_reached",
        user_facing_response=MAX_ATTEMPTS_USER_MESSAGE,
        is_mock_evaluator=is_mock_evaluator,
        attempts=attempts_log,
    )
    if log_path is not None:
        append_to_audit_log(result, log_path)
    return result


if __name__ == "__main__":
    print("--- בדיקת שלב 4: לולאת Actor-Critic ותיקון לפי משוב ---")
    test_q = "איפה למדת לתואר ראשון ומה היה ממוצע הציונים שלך?"
    flawed_draft = "למדתי תואר ראשון במדעי המחשב בטכניון וסיימתי בממוצע 98."

    outcome = run_actor_critic_loop(
        user_message=test_q,
        history=[],
        scenario_id="stage4_self_test",
        injected_first_draft=flawed_draft,
    )
    print(f"סטטוס סיום: {outcome.final_status}")
    print(f"מספר ניסיונות שבוצעו: {len(outcome.attempts)}")
    for att in outcome.attempts:
        print(
            f"\nניסיון {att.attempt_number}: is_acceptable={att.is_acceptable}\n"
            f"טיוטה: {att.candidate_answer}\n"
            f"משוב: {att.feedback}"
        )
    print(f"\nתשובה סופית למשתמש:\n{outcome.user_facing_response}")
