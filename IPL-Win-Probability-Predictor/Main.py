import pickle
import streamlit as st
import pandas as pd
import numpy as np


teams = ['Sunrisers Hyderabad',
 'Mumbai Indians',
 'Royal Challengers Bangalore',
 'Kolkata Knight Riders',
 'Kings XI Punjab',
 'Chennai Super Kings',
 'Rajasthan Royals',
 'Delhi Capitals']

cities = ['Hyderabad', 'Durban', 'Chandigarh', 'Mumbai', 'Chennai', 'Indore',
       'Delhi', 'Bengaluru', 'Jaipur', 'Bangalore', 'Centurion', 'Mohali',
       'Ranchi', 'Kolkata', 'Johannesburg', 'Cape Town', 'Pune',
       'Kimberley', 'Dharamsala', 'Visakhapatnam', 'East London',
       'Port Elizabeth', 'Cuttack', 'Sharjah', 'Ahmedabad', 'Abu Dhabi',
       'Nagpur', 'Raipur', 'Bloemfontein']

pipe = pickle.load(open('pipe.pkl', 'rb'))
st.title("IPL Win Predictor") 

col1, col2 = st.columns(2)
with col1:
    batting_team = st.selectbox("Select Batting Team", sorted(teams))
with col2:
    bowling_team = st.selectbox("Select Bowling Team", sorted(teams))

selected_city = st.selectbox("Select City", sorted(cities))
target = st.number_input("Target Score", min_value=0, step=1)

col3, col4, col5 = st.columns(3)
with col3:
    current_score = st.number_input("Current Score", min_value=0, step=1)
with col4:
    overs = st.number_input("Overs", min_value=0.0, step=0.1)
with col5:
    wickets = st.number_input("Wickets", min_value=0, step=1)

if st.button("Predict Probability"):
    if batting_team == bowling_team:
        st.warning("Batting and Bowling teams cannot be the same.")
    else:

        runs_left = target - current_score
        balls_left = 120 - (overs * 6)
        wickets_left = 10 - wickets
        crr = current_score / overs
        rrr = runs_left*6 / balls_left

        input_data = {
            'batting_team': batting_team,
            'bowling_team': bowling_team,
            'city': selected_city,
            'runs_left': runs_left,
            'balls_left': balls_left,
            'wickets_left': wickets_left,
            'total_runs_x': target,
            'crr': crr,
            'rrr': rrr,
        }

        input_df = pd.DataFrame([input_data])
        result = pipe.predict_proba(input_df)[:, :]
        loss = result[0][0]
        win = result[0][1]
        st.header(batting_team + "- " + str(round(win*100)) + "%")
        st.header(bowling_team + "- " + str(round(loss*100)) + "%")