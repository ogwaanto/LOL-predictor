## Esports Early-Game Match Predictor: League of Legends

 ### Overview

- In competitive League of Legends, the first 10 minutes of a match are widely considered the most critical window for establishing a win condition. This project leverages foundational Machine Learning to analyze Diamond-ranked match data and predict the winning team based purely on early-game micro-statistics.

- Beyond simply predicting the winner, this project serves as an analytical scouting tool. By extracting feature importances from ensemble models, it provides data-driven recommendations to Esports coaches on which early-game objectives mathematically yield the highest win probabilities.

  ### Dataset
- Data is sourced from the Kaggle: League of Legends Diamond Ranked Games (10 min) dataset.

- Size: 9,879 matches × 40 features

- Target: blueWins (Binary: 1 = Blue Team Victory, 0 = Red Team Victory)

- Feature Highlights: Gold difference, experience difference, kills, deaths, dragons slain, heralds slain, vision score, and minion kills (CS).