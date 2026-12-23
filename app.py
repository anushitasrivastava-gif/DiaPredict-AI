    st.write(
        "The model was trained using 1,000 artificially generated "
        "educational records. Its outcome labels were generated "
        "using a synthetic teaching rule rather than verified "
        "clinical diagnoses."
    )

    st.subheader("Project Limitations")

    st.write(
        "The synthetic dataset does not represent real patients. "
        "The model's evaluation results cannot establish real-world "
        "medical accuracy or reliability. The system is intended "
        "only for demonstrating a machine-learning workflow."
    )



# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="border-top:1px solid rgba(128,128,128,0.45);
                padding-top:16px; margin-top:24px; text-align:center;">
        <strong>Project Disclaimer:</strong> DiaPredict AI is an educational
        demonstration trained on synthetic data. Its model scores are not
        actual diabetes-risk percentages, medical advice, or a diagnosis.
        It cannot identify a person's diabetes type. Consult a qualified
        healthcare professional for medical concerns.
        <br><br>
        © 2026 DiaPredict AI | Student Educational Project
    </div>
    """,
    unsafe_allow_html=True
)
