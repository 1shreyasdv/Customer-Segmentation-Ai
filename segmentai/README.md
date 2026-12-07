# 🧠 SegmentAI: AI-Powered Customer Segmentation

Upload a customer CSV and SegmentAI clusters it with machine learning, names each segment from the data,
compares algorithms, and uses an LLM (Claude) to write business insights, answer questions, and
predict the segment of a new customer.

Full stack: **FastAPI + scikit-learn + Claude API** backend, **React + Recharts** frontend.

---

## 🤖 Where the AI is

| Layer | What it does |
|---|---|
| **Unsupervised ML** | K-Means with K chosen by silhouette score (elbow reported alongside), features scaled with StandardScaler |
| **Model comparison** | K-Means vs Gaussian Mixture vs Hierarchical (Ward) using silhouette, Davies-Bouldin and Calinski-Harabasz |
| **Data-driven profiling** | Each cluster is compared with the overall average (z-scores) and named from the result, e.g. high income + high spending = *Premium Customers*. Cluster numbers never decide the name |
| **Feature importance** | Between-cluster variance share (how strongly each feature separates the segments) |
| **Segment prediction** | A new customer is scaled and assigned to the nearest stored centroid, with a confidence per segment |
| **LLM insights (Claude)** | Executive summary, persona, tactics, channel, KPI and risk for every segment |
| **AI chat (Claude)** | Ask questions such as "Which segment should we prioritise?" |
| **Offline fallback** | Without an API key (or if the call fails) rule-based text is used, so the app always works |

**Privacy by design:** only aggregated segment statistics are sent to the model, never raw customer rows.

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10, 3.11 or 3.12 (scikit-learn 1.4 and numpy 1.26 have no wheels for 3.13)
- Node.js LTS

### 2. Backend
```bash
cd segmentai/backend
python -m venv venv
# Windows:  venv\Scripts\activate        Mac/Linux:  source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
uvicorn main:app --reload --port 8000
```

### 3. Optional: turn on Claude
Edit `backend/.env`:
```
SECRET_KEY=any-long-random-string
ANTHROPIC_API_KEY=your-key-here
ANTHROPIC_MODEL=claude-sonnet-5-5
```
Restart the backend. The AI Insights tab shows **Claude connected** when it works.

### 4. Frontend
```bash
cd segmentai/frontend
npm install
npm run dev
```

### 5. Open
- App: http://localhost:5173
- API docs: http://localhost:8000/docs

Demo logins (change these before any real deployment):
- Admin: `admin@segmentai.com` / `admin123`
- User: `user@segmentai.com` / `user123`

Try it with `sample_data/Mall_Customers.csv`.

---

## 🔌 API

| Method | Path | Purpose |
|---|---|---|
| POST | `/upload` | Upload a CSV (optional form field `features`: comma-separated columns) |
| GET | `/results/latest`, `/results/{id}`, `/results/history` | Analysis results |
| GET | `/ai/status` | Is Claude enabled? |
| POST | `/ai/insights/{upload_id}?refresh=false` | Segment insights (cached per analysis) |
| POST | `/ai/chat` | Ask the AI analyst a question |
| POST | `/ai/predict` | Predict the segment of a new customer |
| `/auth/*`, `/admin/*` | Login, registration, user and upload management | 

---

## 🧪 How the pipeline works

1. **Feature detection:** numeric columns only; IDs, constant and mostly-empty columns are excluded and reported.
2. **Preprocessing:** missing values filled with the median, then standardised.
3. **Choosing K:** K-Means for K = 2..8; K is the best silhouette among K >= 3 (two segments are rarely useful for marketing). The elbow K is reported for comparison.
4. **Final model:** K-Means with the chosen K. Centroids and scaler are stored for later predictions.
5. **Comparison:** the same K is fitted with two other algorithms and scored on three metrics.
6. **Profiling:** z-scores per segment, naming rules, share of customers and share of value, priority ranking.
7. **Visualisation:** PCA to 2D for the scatter plot.

## ⚠️ Limitations
- Silhouette around 0.3 to 0.4 means moderately separated clusters; segments are patterns, not facts. Validate with an A/B test.
- Naming rules rely on column names containing words like *income*, *spend*, *score*. Other datasets get generic names from their strongest feature.
- Passwords and the demo accounts are for local use only; set a real `SECRET_KEY`.
- Claude output depends on the model and is shown as suggestions, not guarantees.

## 📦 Tech stack
React 18, Vite, Recharts · FastAPI, SQLAlchemy, SQLite · scikit-learn, pandas, numpy · Anthropic Claude API · JWT (python-jose)
