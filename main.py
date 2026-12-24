# main.py (Streamlit): Snap & Explain, an AI photo tutor
# The AI calls live in groq_vision.py
import streamlit as st

from groq_vision import explain_image, is_safe


def main():
    st.set_page_config(page_title="Snap & Explain", layout="centered")
    st.title("📸 Snap & Explain")
    st.info("Flow: Upload a photo → ask a question → the question is safety-checked → the AI explains the photo.")

    st.session_state.setdefault("history", [])

    with st.form("explain_form"):
        photo = st.file_uploader("Upload a photo (homework, diagram or object)", type=["png", "jpg", "jpeg"])
        question = st.text_area(
            "Your question",
            height=100,
            placeholder="Example: Solve this step by step.",
        )
        submit = st.form_submit_button("Explain")

    if submit:
        question = question.strip()

        if photo is None:
            st.warning("⚠️ Please upload a photo first.")
            return
        if not question:
            st.warning("⚠️ Please type a question about your photo.")
            return

        ok, reason = is_safe(question)
        if not ok:
            st.error(f"⚠️ Question blocked by the safety check ({reason}). "
                     "Ask about your homework, a diagram or an object.")
            return

        st.image(photo, caption="Your photo", width=350)
        with st.spinner("Looking at your photo..."):
            answer, err = explain_image(photo.getvalue(), question)

        if err:
            st.error(err)
            return

        st.session_state.history.append({"question": question, "answer": answer})

    if st.session_state.history:
        st.markdown("### Answers")
        for item in reversed(st.session_state.history):  # newest first
            st.markdown(f"**You:** {item['question']}")
            st.markdown(item["answer"])
            st.divider()

        text = "\n\n".join(f"Q: {h['question']}\nA: {h['answer']}" for h in st.session_state.history)
        st.download_button(
            "📥 Download Answers",
            text,
            "snap_and_explain_answers.txt",
            "text/plain",
        )


if __name__ == "__main__":
    main()
