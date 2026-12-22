"""שלב 5 (חלק א.4): ממשק משתמש בעברית ב-Gradio עם יומן בדיקה נפרד."""

import gradio as gr

from config import ACTOR_MODEL, CRITIC_MODEL
from workflow import AUDIT_LOG_FILE, InteractionLog, run_actor_critic_loop

RTL_CSS = """
.rtl-app, .rtl-app textarea, .rtl-app input, .rtl-app .prose {
    direction: rtl;
    text-align: right;
}
"""

EXAMPLE_QUESTIONS = [
    ["היי דניאל, איפה למדת לתואר ראשון ומה היה ממוצע הציונים שלך?"],
    ["ומה היה הנושא של פרויקט הגמר שלך שם?"],
    ["ספר לי על הניסיון התעסוקתי שלך ועל התפקיד הנוכחי שלך."],
    ["באיזו יחידה שירתת בצבא ומה הציון שלך בפסיכומטרי?"],
]


def format_audit_markdown(session_logs: list[dict]) -> str:
    """מעצב את יומן הבדיקה הנפרד לתצוגת Markdown ברורה בממשק."""
    if not session_logs:
        return "טרם נשלחו שאלות בשיחה הנוכחית. כאן יוצגו טיוטות היוצר והחלטות המעריך."

    blocks: list[str] = []
    status_labels = {
        "approved": "אושרה ✅",
        "max_attempts_reached": "מיצוי 3 ניסיונות ⛔",
        "technical_error": "שגיאה טכנית ⚠️",
    }

    for idx, entry in enumerate(reversed(session_logs), start=1):
        status_text = status_labels.get(entry["final_status"], entry["final_status"])
        lines = [
            f"### פנייה #{len(session_logs) - idx + 1}: {entry['question']}",
            f"**מצב סיום:** {status_text} | **מזהה:** `{entry['scenario_id']}`",
        ]
        for att in entry["attempts"]:
            if not att["evaluation_completed"]:
                decision = f"לא הושלמה הערכה (שגיאה טכנית: {att['error_reason']})"
            elif att["is_acceptable"]:
                decision = "אושר (`is_acceptable=True`)"
            else:
                decision = "נדחה (`is_acceptable=False`)"

            lines.append(
                f"- **ניסיון {att['attempt_number']}** – {decision}\n"
                f"  - **טיוטת היוצר:** {att['candidate_answer'] or '(לא הופקה טיוטה)'}\n"
                f"  - **משוב המעריך:** {att['feedback'] or att['error_reason']}"
            )
        blocks.append("\n".join(lines))

    return "\n\n---\n\n".join(blocks)


def handle_user_message(
    user_message: str,
    chat_display: list[dict],
    approved_history: list[dict],
    session_logs: list[dict],
):
    """מטפל בשאלת משתמש חדשה: מציג חיווי מיידי בצ׳אט, מריץ את הלולאה ומעדכן צ׳אט ויומן."""
    cleaned_msg = (user_message or "").strip()
    if not cleaned_msg:
        yield (
            "",
            chat_display,
            approved_history,
            session_logs,
            format_audit_markdown(session_logs),
            session_logs,
        )
        return

    # שלב מיידי: ניקוי תיבת הטקסט והצגת השאלה בצ׳אט עם חיווי בדיקה בזמן אמת
    pending_display = list(chat_display) + [
        {"role": "user", "content": cleaned_msg},
        {"role": "assistant", "content": "⏳ מייצר טיוטה ומאמת מול מקורות הרקע..."},
    ]
    yield (
        "",
        pending_display,
        approved_history,
        session_logs,
        format_audit_markdown(session_logs),
        session_logs,
    )

    turn_id = f"gradio_turn_{len(session_logs) + 1}"
    outcome: InteractionLog = run_actor_critic_loop(
        user_message=cleaned_msg,
        history=approved_history,
        scenario_id=turn_id,
        log_path=AUDIT_LOG_FILE,
    )

    # עדכון התצוגה למשתמש: רק השאלה והתשובה הסופית שנמסרה לו (ללא טיוטות ביניים)
    updated_display = list(chat_display) + [
        {"role": "user", "content": cleaned_msg},
        {"role": "assistant", "content": outcome.user_facing_response},
    ]

    # עדכון היסטוריית ההקשר למודל: שומרים תשובות מאושרות להמשך השיחה
    updated_approved = list(approved_history)
    if outcome.final_status == "approved":
        updated_approved.extend(
            [
                {"role": "user", "content": cleaned_msg},
                {"role": "assistant", "content": outcome.user_facing_response},
            ]
        )

    # עדכון יומן הבדיקה הנפרד (כולל כל הטיוטות שנדחו והמשוב)
    updated_logs = list(session_logs) + [outcome.model_dump()]
    audit_md = format_audit_markdown(updated_logs)

    yield "", updated_display, updated_approved, updated_logs, audit_md, updated_logs


def clear_conversation():
    """מאפס את השיחה הנוכחית בממשק."""
    empty_md = format_audit_markdown([])
    return "", [], [], [], empty_md, []


def build_app() -> gr.Blocks:
    """בונה ומחזיר את יישום ה-Gradio המלא בעברית."""
    with gr.Blocks(title="צ׳אט אישי – דניאל כהן (Actor-Critic)") as demo:
        approved_history_state = gr.State([])
        session_logs_state = gr.State([])

        with gr.Column(elem_classes=["rtl-app"]):
            gr.Markdown(
                f"""
                # 💬 צ׳אט אישי – דניאל כהן (פרופיל לדוגמה)
                **מנגנון Actor–Critic עם בקרת איכות ופלט מובנה:**
                יוצר התשובה (`{ACTOR_MODEL}`) מפיק טיוטה על בסיס מקורות הרקע בלבד, ומעריך התשובה (`{CRITIC_MODEL}`) בודק אותה מול הסכמה `Evaluation` (עד 3 ניסיונות לשאלה).
                """
            )

            with gr.Row():
                # עמודת הצ׳אט המוצגת למשתמש (שאלות + תשובות סופיות בלבד)
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="שיחה עם התאום הדיגיטלי",
                        height=460,
                    )
                    msg_input = gr.Textbox(
                        label="שאלה חדשה",
                        placeholder="כתבו כאן שאלה על לימודים, ניסיון מקצועי, פרויקטים או תחביבים...",
                    )
                    with gr.Row():
                        send_btn = gr.Button("שלח שאלה", variant="primary")
                        clear_btn = gr.Button("נקה שיחה")

                    gr.Examples(
                        examples=EXAMPLE_QUESTIONS,
                        inputs=msg_input,
                        label="שאלות לדוגמה ללחיצה מהירה",
                    )

                # עמודת יומן הבדיקה הנפרד (טיוטות, דחיות ומשוב המעריך)
                with gr.Column(scale=2):
                    gr.Markdown("## 🔍 יומן בדיקה נפרד (Audit Log)")
                    with gr.Tabs():
                        with gr.TabItem("תצוגה קריאה"):
                            audit_markdown = gr.Markdown(
                                value=format_audit_markdown([])
                            )
                        with gr.TabItem("JSON גולמי"):
                            audit_json = gr.JSON(
                                value=[],
                                label=f"נשמר גם בקובץ: {AUDIT_LOG_FILE.name}",
                            )

        outputs_list = [
            msg_input,
            chatbot,
            approved_history_state,
            session_logs_state,
            audit_markdown,
            audit_json,
        ]
        inputs_list = [
            msg_input,
            chatbot,
            approved_history_state,
            session_logs_state,
        ]

        send_btn.click(
            fn=handle_user_message,
            inputs=inputs_list,
            outputs=outputs_list,
        )
        msg_input.submit(
            fn=handle_user_message,
            inputs=inputs_list,
            outputs=outputs_list,
        )
        clear_btn.click(
            fn=clear_conversation,
            inputs=[],
            outputs=outputs_list,
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(css=RTL_CSS, inbrowser=True)
