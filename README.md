# ⚡ VoltVision: Electricity Load Analysis and Forecasting using Machine Learning 💡

This project uses modern Deep Learning (Long Short-Term Memory Neural Networks) to accurately forecast electricity demand. It ties historical energy load data with local weather components and national holidays to predict how much electricity the entire grid will need.

Project Link: https://voltvision.streamlit.app/

---

## 🚀 Quick Start: How to Run the Project

Running this project is extremely simple. Just follow these steps in your terminal!

**1. Create the Dataset**  
*This shrinks infinite data arrays into a fast, correlated `.csv` map.*
```bash
python 1_prepare_dataset.py
```

**2. Train the AI Model**  
*This tests the Artificial Intelligence using 50 repeating epochs.*
```bash
python 2_train_and_plot.py --epochs 50 --start 2017-01-01 --stop 2017-12-31
```

**3. View the Interactive Dashboard**  
*A brilliant web-based dashboard will pop up in your browser displaying your results!*
```bash
streamlit run app.py
```

---

## 🖥 How To Use The Web Dashboard (UI Guide)

Once the dashboard opens in your browser at `http://localhost:8501`, here is exactly what every feature means:

### The Control Sliders
*   **Select Validation Set:** During training, the AI splits its learning into multiple "Cross Validation" blocks to test itself. You can toggle this dropdown to shift the exact timeline sequence you are looking at.
*   **Time Window (Days):** Drag this slider left or right to zoom in or zoom out on the timeline! It will stretch the main graph between a highly-detailed 24-hour view all the way out to an ultra-wide 30-day view.

### The 4 Major Graphs
*   **1. Energy Grid Load Forecast vs Actual:** The main attraction. The golden line represents the *actual* amount of electricity the grid consumed. The mint green dotted line represents exactly what the AI *thought* was going to happen. If they match completely, you have 100% accuracy.
*   **2. Prediction Stability Mapping (Scatter Board):** A massive grid of purple dots mapped across a diagonal line. If the dots hug the "Perfect Line" tightly, your model is perfectly stable. If dots are spread everywhere like a shotgun, your AI is guessing wildly.
*   **3. Residual Error Distribution:** This crimson bar chart tracks the AI's mistakes. If the tallest mountain of bars sits directly perfectly on the zero `0-Error` line, your AI is unbiased. If the mountain leans left or right, it means your AI systematically over-estimates or under-estimates all the time.
*   **4. Hourly Periodic Accuracy:** The ultimate day-cycle check. It tracks the AI’s average performance specifically from `00:00 (Midnight)` to `23:00 (11 PM)`. It instantly reveals if your Neural Network struggles during "peak" 5:00 PM hours compared to quiet 3:00 AM hours.

### The Network Deployment Terminal
On the left-side navigation panel, you can click `⚙️ Retrain Neural Network`. 
This opens a special interface where you can pick new Start/Stop dates and type an exact number of "Neural Epochs" (training cycles). When you click **Compile Network**, a live terminal will spawn natively inside the web page streaming the training logs dynamically until the AI re-generates all the graphs for you natively!

---

## 🏗 What The Files Do

Everything has been completely modularized into 5 simple files:

*   📑 **`1_prepare_dataset.py`**: Compiles messy weather, time zones, and holiday arrays into one clean CSV file.
*   🧠 **`2_train_and_plot.py`**: The Artificial Intelligence engine. Slices the CSV into overlapping time blocks and trains the Neural Network on your datasets.
*   💻 **`app.py`**: A stunning User Interface built on **Streamlit**. Lets you click and drag through your AI's forecasting history visually.
*   🌐 **`api.py`**: A **FastAPI** web server. It keeps your AI model active so third-party applications can securely request predictions from it over the internet.

## 📈 Exploring The Output

After compiling the network, you will see your raw data dynamically populate into the `./results/lstm/multivariate/` folder:
*   `lstm_model.h5` *(The actual "Brain" that learned how to forecast the grid)*
*   `prediction.json` / `actuals.json` *(The raw numerical text dumps of the prediction vs baseline)*
