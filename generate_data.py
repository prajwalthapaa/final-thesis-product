import pandas as pd
import random
from datetime import datetime, timedelta
import uuid

# Configuration
NUM_ROWS = 10000  # Increased to 10,000 rows

# Sample Data Pools
teams = ['MI', 'CSK', 'RCB', 'KKR', 'SRH', 'DC', 'RR', 'PBKS', 'GT', 'LSG']
venues = ['Mumbai', 'Chennai', 'Bangalore', 'Delhi', 'Hyderabad', 'Ahmedabad', 'Kolkata', 'Jaipur']
pitch_types = ['Flat', 'Green', 'Dusty', 'Hard']
weather_conditions = ['Humid', 'Dry', 'Cloudy', 'Hot']
batsmen = ['R. Sharma', 'V. Kohli', 'MS Dhoni', 'KL Rahul', 'S. Samson', 'D. Warner']
bowlers = ['J. Bumrah', 'Y. Chahal', 'R. Ashwin', 'M. Shami', 'B. Kumar', 'H. Pandya']
fielders = ['R. Jadeja', 'F. du Plessis', 'S. Iyer', 'A. Patel', 'S. Raina', 'K. Pandya']
wicket_types = ['caught', 'bowled', 'run out', 'lbw', 'stumped', 'hit wicket', None]

# Generate Random Match Date
def random_date(start_year=2018, end_year=2024):
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = end - start
    return (start + timedelta(days=random.randint(0, delta.days))).strftime('%Y-%m-%d')

# Generate Data Rows
def generate_ipl_data(num_rows):
    data = []
    for _ in range(num_rows):
        match_id = str(uuid.uuid4())[:8]
        match_date = random_date()
        team1, team2 = random.sample(teams, 2)
        over = random.randint(1, 20)
        ball = random.randint(1, 6)
        batsman = random.choice(batsmen)
        bowler = random.choice(bowlers)
        fielder = random.choice(fielders)
        wicket_type = random.choices(
            wicket_types,
            weights=[0.3, 0.2, 0.15, 0.15, 0.1, 0.05, 0.25]  # More chances of "caught"
        )[0]
        runs = random.choices([0, 1, 2, 3, 4, 6], weights=[0.3, 0.3, 0.1, 0.05, 0.2, 0.05])[0]
        venue = random.choice(venues)
        pitch_type = random.choice(pitch_types)
        weather = random.choice(weather_conditions)

        # Additional randomness for chart variation
        match_phase = random.choice(['Powerplay', 'Middle Overs', 'Death Overs'])
        pressure_level = random.choice(['Low', 'Medium', 'High'])

        data.append([
            match_id, match_date, team1, team2, over, ball,
            batsman, bowler, fielder, wicket_type,
            runs, venue, pitch_type, weather,
            match_phase, pressure_level
        ])
    return pd.DataFrame(data, columns=[
        'Match_ID', 'Date', 'Team1', 'Team2', 'Over', 'Ball',
        'Batsman', 'Bowler', 'Fielder', 'Wicket_Type',
        'Runs', 'Venue', 'Pitch_Type', 'Weather',
        'Match_Phase', 'Pressure_Level'
    ])

# Save Dataset to CSV
def main():
    df = generate_ipl_data(NUM_ROWS)
    df.to_csv("synthetic_catch_out_data.csv", index=False)
    print(f" Dataset saved as 'synthetic_catch_out_data.csv' with {NUM_ROWS} rows.")

if __name__ == "__main__":
    main()
