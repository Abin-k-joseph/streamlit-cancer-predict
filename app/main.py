import streamlit as st
import pickle
import pandas as pd
import plotly.graph_objects as go
import numpy as np


def get_clean_data():
    data=pd.read_csv("data/data.csv")

    data= data.drop(['Unnamed: 32','id'],axis=1)

    data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B':0})

    return data

def add_sidebar():
    st.sidebar.header('Cell Nuclei Measurements')

    data = get_clean_data()

    slider_labels = [
    ("Tumor Size (Mean Radius)", "radius_mean"),
    ("Tumor Texture (Mean)", "texture_mean"),
    ("Tumor Perimeter (Mean)", "perimeter_mean"),
    ("Tumor Area (Mean)", "area_mean"),
    ("Tumor Smoothness (Mean)", "smoothness_mean"),
    ("Tumor Compactness (Mean)", "compactness_mean"),
    ("Tumor Concavity (Mean)", "concavity_mean"),
    ("Concave Points (Mean)", "concave points_mean"),
    ("Tumor Symmetry (Mean)", "symmetry_mean"),
    ("Tumor Complexity (Mean Fractal Dimension)", "fractal_dimension_mean"),

    ("Radius Variation (SE)", "radius_se"),
    ("Texture Variation (SE)", "texture_se"),
    ("Perimeter Variation (SE)", "perimeter_se"),
    ("Area Variation (SE)", "area_se"),
    ("Smoothness Variation (SE)", "smoothness_se"),
    ("Compactness Variation (SE)", "compactness_se"),
    ("Concavity Variation (SE)", "concavity_se"),
    ("Concave Points Variation (SE)", "concave points_se"),
    ("Symmetry Variation (SE)", "symmetry_se"),
    ("Fractal Dimension Variation (SE)", "fractal_dimension_se"),

    ("Worst Radius", "radius_worst"),
    ("Worst Texture", "texture_worst"),
    ("Worst Perimeter", "perimeter_worst"),
    ("Worst Area", "area_worst"),
    ("Worst Smoothness", "smoothness_worst"),
    ("Worst Compactness", "compactness_worst"),
    ("Worst Concavity", "concavity_worst"),
    ("Worst Concave Points", "concave points_worst"),
    ("Worst Symmetry", "symmetry_worst"),
    ("Worst Fractal Dimension", "fractal_dimension_worst")
]
    input_dict = {}

    for label, key in slider_labels:
       input_dict[key] = st.sidebar.slider(
            label,
            min_value =float(0),
            max_value = float(data[key].max()),
            value= float(data[key].mean())
        )
    
    return input_dict

def get_scaled_values(input_dict):
    data = get_clean_data()

    x = data.drop(['diagnosis'],axis=1)

    scaled_dict = {}

    for key,value in input_dict.items():
        max_val = x[key].max()
        min_val = x[key].min()
        scaled_value = (value - min_val ) / (max_val - min_val)
        scaled_dict[key] = scaled_value

    return scaled_dict

def get_radar_chart(input_data):

    input_data = get_scaled_values(input_data)

    categories = ['Radius','Texture','Perimeter','Area',
                  'Smoothness','Compactness','Concavity',
                  'Concave Points','Symmetry','Fractal Dimension']

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=[
            input_data['radius_mean'],input_data['texture_mean'],input_data['perimeter_mean'],
            input_data['area_mean'],input_data['smoothness_mean'],input_data['compactness_mean'],
            input_data['concavity_mean'],input_data['concave points_mean'],input_data['symmetry_mean'],
            input_data['fractal_dimension_mean']
        ],
        theta=categories,
        fill='toself',
        name='Mean Value'
    ))
    fig.add_trace(go.Scatterpolar(
        r=[
            input_data['radius_se'],input_data['texture_se'],input_data['perimeter_se'],
            input_data['area_se'],input_data['smoothness_se'],input_data['compactness_se'],
            input_data['concavity_se'],input_data['concave points_se'],input_data['symmetry_se'],
            input_data['fractal_dimension_se']
        ],
        theta=categories,
        fill='toself',
        name='Standard Error'
    ))

    fig.add_trace(go.Scatterpolar(
        r=[
            input_data['radius_worst'],input_data['texture_worst'],input_data['perimeter_worst'],
            input_data['area_worst'],input_data['smoothness_worst'],input_data['compactness_worst'],
            input_data['concavity_worst'],input_data['concave points_worst'],input_data['symmetry_worst'],
            input_data['fractal_dimension_worst']
        ],
        theta=categories,
        fill='toself',
        name='Worst Value'
    ))

    fig.update_layout(
    polar=dict(
        radialaxis=dict(
        visible=True,
        range=[0, 1]
        )),
    showlegend=True
    )

    return fig

def add_predictions(input_data):
    model = pickle.load(open('model/model.pkl','rb'))
    scaler =pickle.load(open('model/scaler.pkl','rb'))


    input_array = np.array(list(input_data.values())).reshape(1, -1)

    input_array_scaled= scaler.transform(input_array)

    prediction = model.predict(input_array_scaled)

    st.subheader('Cell cluster Prediction')
    st.write('The cell cluster is:')

    if prediction[0] == 0:
        st.write("<span class='diagnosis benign'>Benign</span>", unsafe_allow_html=True)
    else:
        st.write("<span class='diagnosis malicious'>Malicious</span>",unsafe_allow_html=True)

    st.write('Probability of being bening :',model.predict_proba(input_array_scaled)[0][0])
    st.write('Probability of being malicious:',model.predict_proba(input_array_scaled)[0][1])

    st.write('This app can assist medical professionals in making a diagnosis,but should not be used as a substitute for a professional diagnosis.')

def main():
    st.set_page_config(page_title='Breast Cancer Predictior',
                       page_icon=':female-doctor:',
                       layout='wide',
                       initial_sidebar_state='expanded'
                       )
    
    with open('assets/style.css') as f:
        st.markdown("<style>{}</style>".format(f.read()),unsafe_allow_html=True)

    input_data = add_sidebar()


    with st.container():
        st.title('Breast Cancer Predictor')
        st.write('Please connect this app to your cytologylab to help diagnose breast cancer from your tissue sample.This app predicts using a machine learning model whether a breast mass is benign or maligant based on the measurements it receives from your cytosis lab.You can also update the measurements by hand using the sliders in the sidebar.')

    col1 , col2 = st.columns([4,1])

    with col1:
        radar_chart = get_radar_chart(input_data)
        st.plotly_chart(radar_chart)
    with col2:
        add_predictions(input_data)


if __name__ == '__main__':
    main()