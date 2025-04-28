# 🚀 Rocket Launch Weather Predictor | TDM SpOC 2025

## Overview

The **Rocket Launch Weather Predictor** is a Streamlit-based web application that provides weather forecasts for various rocket launch sites worldwide. Users can select a country (Russia, China, or Iran), choose a launch site, and receive detailed weather predictions for a specified launch date and lead time. The app integrates **Open-Meteo API** for fetching historical weather forecasts and displays launch sites interactively on a **Folium-powered map**. Using these detailed weather predictions, the site will determine the probability of a projectile launching from that specified location using a predictive model. 

## Features

- 🌍 **Interactive Map:** Displays multiple launch sites per country using **Folium**.
- 🏴 **Country-Based Selection:** Users can choose between **Russia, China, and Iran**.
- 📍 **Launch Site Markers:** Clicking on a site marker selects it for weather predictions.
- ⏳ **Dynamic Lead Time Selection:**
  - The lead time limit adjusts based on the selected launch date.
  - For example, you can specify how many hours out in the future you would like a prediction.
- 🌤 **Weather Forecasts:**
  - Temperature, humidity, wind speed, precipitation, and more.
  - Data retrieved from the **Open-Meteo API**.
- 🎯 **Launch Probability Prediction:**
  - Based on the weather predictions, a model calculates the probability of a successful rocket launch from the selected site.
- 🖥 **Streamlit Interface:** User-friendly UI for seamless interaction.

## Installation

### Prerequisites

Ensure you have **Python 3.12** installed.

### Setup

1. Clone the repository:
   ```sh
   git clone https://github.com/SpocTDM/spoc2025.git
   cd spoc2025/Finalized\ UI/
   ```
2. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```
3. Run the application:
   ```sh
   streamlit run main.py
   ```

## Usage

1. Select a **country** from the sidebar (Russia, China, or Iran).
2. Choose a **launch site** from the dropdown menu.
3. Pick a **launch date** .
4. Adjust the **lead time** (varies based on the launch date selection).
5. View the **interactive map** and weather forecast.
6. The **predictive model** will display the likelihood of a successful launch based on the selected weather conditions.

## Technologies Used

- **Streamlit** → UI Framework
- **Folium** → Interactive Maps
- **Open-Meteo API** → Weather Forecast Data
- **Pandas** → Data Processing
- **Requests Cache & Retry** → API Request Optimization
- **Machine Learning Model** → Predictive Model for Launch Probability
