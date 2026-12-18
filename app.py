import streamlit as st
from model.disease_model import DiseaseModel
from model.xray_model import XRayModel
import numpy as np

st.html("<style>.stMainBlockContainer { padding-top: 3rem; }</style>")

with st.bottom:
    st.caption(
        "Made by [Ehtisham Elahi](https://www.instagram.com/epic.elahi) and Sidra-tul-Muntaha. Visit the project on [GitHub](https://github.com/elahist/ML-SAS). Do not take the diagnosis seriously.",
        text_alignment="center",
    )


@st.cache_resource(show_spinner="Loading Disease model...")
def load_disease_model():
    disease_model = DiseaseModel()
    disease_model.train()
    return disease_model


@st.cache_resource(show_spinner="Loading X-Ray model....")
def load_xray_model():
    xray_model = XRayModel()
    xray_model.train()
    return xray_model


ml_sas = load_disease_model()
ml_xray = load_xray_model()

# st.title("ML-SAS", text_alignment="center")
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
    "prog_1": 0,
    "prog_2": 0,
    "prog_3": 0,
    # opencv
    "mode": "Diseases",
    "selected_ui": "Diseases",
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state.setdefault(key, value)


def add_symptom(symptom):
    st.session_state.symptoms = st.session_state.symptoms + [symptom]
    get_diagnosis()


def suggest_symptoms(diseases, n=6):
    classes = list(ml_sas.model.classes_)
    rows = [classes.index(d) for d in diseases]
    weights = np.exp(ml_sas.model.feature_log_prob_[rows]).mean(axis=0)
    ranked = [ml_sas.symptoms[i] for i in weights.argsort()[::-1]]
    return [s for s in ranked if s not in st.session_state.symptoms][:n]


def disable_diagnosis_on_no_symptoms():
    empty = len(st.session_state.symptoms) == 0
    st.session_state.diagnosis_disabled = empty

    if empty:
        st.session_state.show_diseases = False
    else:
        get_diagnosis()


def switch_between_modes():
    choice = st.session_state.ui_mode
    if choice is None:
        return
    st.session_state.selected_ui = choice


def get_diagnosis():
    choices = st.session_state.symptoms
    if not choices:
        return
    diseases = ml_sas.predict(choices)
    disease_display = [
        ("disease_1", "prob_1", "prog_1"),
        ("disease_2", "prob_2", "prog_2"),
        ("disease_3", "prob_3", "prog_3"),
    ]
    for (d_key, prob_key, prog_key), (disease, prob) in zip(disease_display, diseases):
        st.session_state.update({d_key: disease, prob_key: f"{prob:.3%}", prog_key: float(prob)})
    st.session_state.show_diseases = True


st.segmented_control(
    label="Choose model",
    key="ui_mode",
    options=["Diseases", "X-Ray"],
    default=defaults["mode"],
    on_change=switch_between_modes,
)

if st.session_state.selected_ui == "Diseases":
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            symptoms = st.multiselect(
                f"{len(st.session_state.symptoms)} out of {len(ml_sas.symptoms)} symptoms selected",
                key="symptoms",
                options=ml_sas.symptoms,
                select_all=False,
                on_change=disable_diagnosis_on_no_symptoms,
            )

            st.button(
                "Diagnose",
                key="diagnose",
                type="primary",
                icon=":material/troubleshoot:",
                disabled=st.session_state.diagnosis_disabled,
                on_click=get_diagnosis,
            )

    if st.session_state.show_diseases:
        with st.container():
            col1, col2, col3 = st.columns(3, border=True, gap="xsmall", wrap=False)

        with col1:
            st.markdown(":red-badge[:material/skull: high probability]")
            st.text(st.session_state.disease_1)
            st.caption(st.session_state.prob_1)
            st.progress(st.session_state.prog_1)
        with col2:
            st.markdown(":orange-badge[:material/warning: medium probability]")
            st.text(st.session_state.disease_2)
            st.caption(st.session_state.prob_2)
            st.progress(st.session_state.prog_2)

        with col3:
            st.markdown(":gray-badge[:material/priority_high: low probability]")
            st.text(st.session_state.disease_3)
            st.caption(st.session_state.prob_3)
            st.progress(st.session_state.prog_3)

    if st.session_state.show_diseases:
        st.caption("Do you also have any of these?")
        top = [st.session_state[f"disease_{i}"] for i in (1, 2, 3)]
        with st.container(horizontal=True):
            cols = st.columns(3)
            for i, symptom in enumerate(suggest_symptoms(top)):
                cols[i % 3].button(
                    symptom.capitalize(),
                    key=f"add_{symptom}",
                    on_click=add_symptom,
                    args=(symptom,),
                    width="stretch",
                )


if st.session_state.selected_ui == "X-Ray":
    # with st.container(border=True):
    xray_files = st.file_uploader(
        label="Upload your x-rays",
        accept_multiple_files=True,
        type="image/jpeg",
        key="xray",
    )

    if xray_files:
        predictions = ml_xray.predict(xray_files)

        if predictions is None:
            st.warning("Could not read one or more images.")
            st.stop()

        st.markdown(
            """
            <style>
            [data-testid="stImage"] img {
                height: 150px;
                width: 100%;
                object-fit: contain;
                border-radius: 6px;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        for i in range(0, len(xray_files), 3):
            cols = st.columns(3, vertical_alignment="top")
            for col, file, pred in zip(cols, xray_files[i : i + 3], predictions[i : i + 3]):
                with col:
                    with st.container(border=True):
                        st.image(file, use_container_width=True)
                        label = max(pred, key=pred.get)
                        confidence = pred[label] * 100

                        if label == "PNEUMONIA":
                            if confidence >= 80:
                                st.badge("PNEUMONIA", icon=":material/skull:", color="red")
                                delta_text, delta_color = "High Risk", "red"
                            elif confidence >= 65:
                                st.badge("PNEUMONIA", icon=":material/warning:", color="red")
                                delta_text, delta_color = "Uncertain", "orange"
                            else:
                                st.badge("PNEUMONIA", icon=":material/help:", color="red")
                                delta_text, delta_color = "Low Confidence", "green"
                        else:
                            if confidence >= 80:
                                st.badge("NORMAL", icon=":material/check_circle:", color="green")
                                delta_text, delta_color = "Very Confident", "green"
                            elif confidence >= 65:
                                st.badge("NORMAL", icon=":material/check_circle:", color="green")
                                delta_text, delta_color = "Likely Normal", "orange"
                            else:
                                st.badge("NORMAL", icon=":material/help:", color="green")
                                delta_text, delta_color = "Uncertain", "red"

                        st.metric(
                            label="Confidence",
                            value=f"{int(confidence)}%",
                            delta=delta_text,
                            delta_color=delta_color,
                        )
