import streamlit as st
from model.model import Model

ml_sas = Model()
ml_sas.train()

st.title("ML-SAS", text_alignment="center")
st.subheader("Machine Learning-Based Symptom Analysis System", text_alignment="center")

defaults = {
    "symptoms": ["cough"],
    "diagnosis_disabled": False,
    "show_diseases": False,
    "disease_1": None,
    "disease_2": None,
    "disease_3": None,
    "prob_1": None,
    "prob_2": None,
    "prob_3": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state.setdefault(key, value)


def disable_diagnosis_on_no_symptoms():
    st.session_state.show_diseases = False
    if len(st.session_state.symptoms) == 0:
        st.session_state.diagnosis_disabled = True
    else:
        st.session_state.diagnosis_disabled = False


def get_diagnosis():
    diseases = ml_sas.predict(symptoms)
    disease_display = [("disease_1", "prob_1"), ("disease_2", "prob_2"), ("disease_3", "prob_3")]
    for (d_key, p_key), (disease, prob) in zip(disease_display, diseases):
        st.session_state.update({d_key: disease, p_key: f"{prob:.3%}"})
    st.session_state.show_diseases = True


with st.container(border=True, wrap=False, horizontal=True, horizontal_alignment="center", vertical_alignment="bottom"):
    symptoms = st.multiselect(
        f"Choose out of {len(ml_sas.symptoms)} symptoms:",
        key="symptoms",
        options=ml_sas.symptoms,
        accept_new_options=False,
        default=defaults["symptoms"],
        select_all=False,
        on_change=disable_diagnosis_on_no_symptoms,
    )

    diagnose_button = st.button(
        "Diagnose",
        key="diagnose",
        type="primary",
        icon=":material/troubleshoot:",
        disabled=st.session_state.diagnosis_disabled,
        on_click=get_diagnosis,
    )

# diseases_container =
if st.session_state.show_diseases:
    with st.container():
        col1, col2, col3 = st.columns(3, border=True, gap="xsmall", wrap=False)

    with col1:
        st.markdown(":red-badge[:material/skull: high probability]")
        st.text(st.session_state.disease_1)
        st.caption(st.session_state.prob_1)
    with col2:
        st.markdown(":orange-badge[:material/warning: medium probability]")
        st.text(st.session_state.disease_2)
        st.caption(st.session_state.prob_2)
    with col3:
        st.markdown(":gray-badge[:material/priority_high: low probability]")
        st.text(st.session_state.disease_3)
        st.caption(st.session_state.prob_3)
