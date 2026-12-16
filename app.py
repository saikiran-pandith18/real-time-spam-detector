import re
from pathlib import Path

import joblib
import streamlit as st


@st.cache_resource
def load_model():
    model_path = Path(__file__).with_name("spam_detector_model.pkl")
    return joblib.load(model_path)


model = load_model()


def find_risk_phrases(text):
    patterns = (
        ("Urgency language", r"\b(act now|limited time|urgent|immediately|expires? soon)\b"),
        ("Prize or reward", r"\b(winner|won|prize|reward|cash prize|lottery)\b"),
        ("Request to click", r"\b(click|tap|open|visit)\s+(here|now|this|the)?\s*(link|url)?"),
        ("Account verification", r"\b(verify|verification|confirm|update)\s+(your\s+)?(account|identity|password|details)\b"),
        ("Money request", r"\b(send money|wire transfer|pay now|gift card|cryptocurrency|bitcoin)\b"),
        ("Security code", r"\b(otp|one-time password|security code|password)\b"),
        ("Suspicious link", r"https?://|www\."),
        ("Bank or refund", r"\b(bank|refund|tax refund|fee|payment)\b"),
    )

    found = []
    lowercase_text = text.lower()
    for label, pattern in patterns:
        if re.search(pattern, lowercase_text):
            found.append(label)
    return found


def get_influential_terms(text, limit=6):
    vectorizer = model.named_steps["tfidfvectorizer"]
    classifier = model.named_steps["multinomialnb"]

    transformed = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    weight_differences = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]

    contributions = []
    row = transformed.tocsr()[0]
    for feature_index, tfidf_value in zip(row.indices, row.data):
        contributions.append(
            (tfidf_value * weight_differences[feature_index], feature_names[feature_index])
        )

    spam_terms = sorted(
        ((score, term) for score, term in contributions if score > 0),
        reverse=True,
    )[:limit]
    real_terms = sorted(
        ((-score, term) for score, term in contributions if score < 0),
        reverse=True,
    )[:limit]

    return [term for _, term in spam_terms], [term for _, term in real_terms]


st.set_page_config(
    page_title="Real-Time Spam & Fake News Detector",
    page_icon=":material/security:",
)
st.title("Real-Time AI spam and fake news detector")
st.write(
    "Paste a message or headline to check likely spam or fake-news patterns. "
    "This is a machine-learning aid, not definitive fact-checking."
)

user_input = st.text_area(
    "Message or headline",
    height=120,
    placeholder="Type or paste a message here...",
)

analyze = st.button("Analyze message", type="primary", icon=":material/search:")

if analyze or user_input.strip():
    if not user_input.strip():
        st.warning("Enter a message or headline before analyzing.")
    else:
        prediction = model.predict([user_input])[0]
        probabilities = model.predict_proba([user_input])[0]
        spam_confidence = probabilities[1] * 100
        real_confidence = probabilities[0] * 100
        predicted_confidence = max(spam_confidence, real_confidence)

        st.subheader("AI analysis result")

        risk_phrases = find_risk_phrases(user_input)
        spam_terms, real_terms = get_influential_terms(user_input)

        if prediction == 1:
            if spam_confidence >= 85:
                label = "High-risk spam or fake"
            elif spam_confidence >= 65:
                label = "Likely spam or fake"
            else:
                label = "Suspicious"

            st.error(label, icon=":material/report:")
            st.write(
                "The text contains patterns commonly found in spam, scams, or fake forwards."
            )
        else:
            if real_confidence >= 85:
                label = "Likely legitimate"
            else:
                label = "Possibly legitimate"

            st.success(label, icon=":material/check_circle:")
            st.write("The text appears more consistent with legitimate communication.")

        confidence_col, spam_col, real_col = st.columns(3)
        confidence_col.metric(
            "Prediction confidence",
            f"{predicted_confidence:.1f}%",
        )
        spam_col.metric("Spam / fake", f"{spam_confidence:.1f}%")
        real_col.metric("Legitimate", f"{real_confidence:.1f}%")

        st.progress(
            min(max(predicted_confidence / 100, 0.0), 1.0),
            text=f"{label}: {predicted_confidence:.1f}% confidence",
        )

        with st.container(border=True):
            st.markdown("**Highlighted risk phrases**")
            if risk_phrases:
                for phrase in risk_phrases:
                    st.write(f"- {phrase}")
            else:
                st.write("- No common scam or urgency patterns were detected.")

        if spam_terms or real_terms:
            term_col, influence_col = st.columns(2)
            with term_col:
                st.markdown("**Terms supporting the spam/fake result**")
                if spam_terms:
                    for term in spam_terms:
                        st.write(f"- {term}")
                else:
                    st.write("- No strong spam terms found.")
            with influence_col:
                st.markdown("**Terms supporting the legitimate result**")
                if real_terms:
                    for term in real_terms:
                        st.write(f"- {term}")
                else:
                    st.write("- No strong legitimate terms found.")
