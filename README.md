# ⚽ SquadSync

### A Tactical Intelligence and Decision Support Platform for Football Analytics

SquadSync is an AI/ML-driven football analytics platform designed to transform raw football data into measurable insights, tactical intelligence, and evidence-grounded decision support.

Rather than functioning as a traditional statistics dashboard, SquadSync aims to build an intelligence pipeline that progresses from raw football events to features, patterns, tactical interpretation, prediction, and eventually natural-language access through a football-specific AI assistant.

---

## 🎯 Project Goals

SquadSync aims to provide two complementary modes:

### 👥 Fan Mode

Designed to help fans, students, and analysts understand:

- Match statistics
- Player performance
- Shot patterns
- Passing structures
- Tactical patterns
- Why certain events or changes occurred during a match

### 🧑‍🏫 Team / Coach Mode

Designed to support deeper analytical workflows such as:

- Squad intelligence
- Player profiling
- Player similarity
- Opponent analysis
- Team-style analysis
- Tactical comparison
- Evidence-grounded decision support

---

## 🏗️ Proposed Architecture

```text
Football Data Sources
        ↓
Data Ingestion & Cleaning
        ↓
Canonical Football Data Model
        ↓
Feature Engineering
        ↓
Match / Player / Team Intelligence
        ↓
Tactical Intelligence
        ↓
Prediction / Decision Support
        ↓
Evidence & Explanation Layer
        ↓
Football-Specific AI Assistant
        ↓
┌────────────────┬─────────────────┐
│    Fan Mode    │ Team/Coach Mode │
└────────────────┴─────────────────┘
```

The AI assistant is intended to act as an orchestration and explanation layer over the underlying analytics rather than generating unsupported football intelligence itself.

---

## ✅ Current Progress

### Data Pipeline

- StatsBomb Open Data integration
- Competition and season retrieval
- Match retrieval
- Event-level football data loading

### Match Analytics

Current match-level analysis includes:

- Goals
- Shots
- Shots on target
- Expected Goals (xG)
- Passes
- Completed passes
- Pass accuracy
- Pressures
- Carries

### Player Analytics

Current player-level analysis includes:

- Passes
- Completed passes
- Pass accuracy
- Shots
- Goals
- xG
- Carries
- Pressures
- Duels
- Interceptions

### Shot Map

Football pitch visualization of:

- Shot locations
- Expected-goal values
- Goals
- Team-level shooting output

### Passing Network

Graph-based passing analysis including:

- Player average passing positions
- Passing connections
- Passing volume
- Strongest passing combinations
- Degree centrality
- Betweenness centrality
- Network density

### Tactical Summary

The system can currently convert passing-network metrics into basic evidence-grounded natural-language observations.

Example:

```text
The highest-volume passer completed 44 passes.

The strongest passing route involved 10 completed passes.

The player with the highest degree centrality showed broad
direct connectivity within the team's passing network.
```

These observations describe measurable network patterns rather than claiming complete tactical explanations.

---

## 🧠 Planned AI / ML Components

The project roadmap includes:

- Player similarity modelling
- Player-role classification
- Team-style clustering
- Tactical pattern detection
- Match-outcome prediction
- Context-aware analysis
- Opponent intelligence
- Evidence-grounded decision support
- Football-specific AI assistant
- Retrieval-Augmented Generation (RAG) as an extension

Advanced research modules may include graph neural networks, near-real-time analysis, computer vision, and experimental reinforcement learning.

---

## 🛠️ Technology Stack

### Current

- Python
- Pandas
- NumPy
- StatsBomb Open Data
- statsbombpy
- Matplotlib
- mplsoccer
- NetworkX
- Scikit-learn

### Planned

- FastAPI
- PostgreSQL
- React / Next.js
- LLM API integration
- Vector retrieval / RAG

---

## 📁 Project Structure

```text
SquadSync/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── data/
│   │   └── load_data.py
│   │
│   ├── analytics/
│   │   ├── match_analysis.py
│   │   ├── player_analysis.py
│   │   ├── shot_map.py
│   │   └── passing_network.py
│   │
│   ├── features/
│   └── models/
│
├── app/
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/shivamsunny21/SquadSync.git
cd SquadSync
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running Current Modules

### Match Analysis

```bash
python src/analytics/match_analysis.py
```

### Player Analysis

```bash
python src/analytics/player_analysis.py
```

### Shot Map

```bash
python src/analytics/shot_map.py
```

### Passing Network

```bash
python src/analytics/passing_network.py
```

---

## 🗺️ Development Roadmap

```text
Data Foundation                ✅
Match Analytics                ✅
Player Analytics               ✅
Shot Analysis                  ✅
Passing Networks               ✅
Basic Tactical Summary         ✅

Multi-Match Player Dataset     🔄 Next
Feature Engineering            ⏳
Player Similarity              ⏳
Player Role Classification     ⏳
Team Style Clustering          ⏳
Tactical Pattern Detection     ⏳
Prediction                     ⏳
Decision Support               ⏳
Backend API                    ⏳
Web Interface                  ⏳
Football AI Assistant          ⏳
Evaluation                     ⏳
```

---

## ⚠️ Project Status

SquadSync is currently under active development as an academic major project.

The current outputs should be interpreted as analytical prototypes rather than professional coaching recommendations. Advanced capabilities depend on the quality and availability of suitable football data.

---

## 👨‍💻 Contributors

- Suvrat Joshi
- Sushant Jaiswal
- Shivam Venkatesh

### Project Mentor

**Prof. Lalit Sachan**

School of Computer Science  
University of Petroleum & Energy Studies (UPES), Dehradun

---

## 📌 Data

The current prototype uses **StatsBomb Open Data** for event-level football analytics.

Raw and generated datasets are excluded from this repository and can be regenerated through the project's data pipeline.

---

## 📄 License

A project license has not yet been selected.