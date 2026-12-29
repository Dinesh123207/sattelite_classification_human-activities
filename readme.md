<p align="center">
  <img src="./assets/readme-hero.svg" width="100%" alt="sattelite_classification_human-activities — Project Banner" />
</p>

# Satellite Classification — Human Activities

## Detailed Summary

Python machine-learning and computer-vision web application (`project_root/app.py`, `changeSegmentation/`) for classifying human activities and segmentation changes from satellite imagery, packaged with a `dockerfile` and Vercel deployment configuration (`vercel.json`).

## Architecture / Flow Diagram

```mermaid
flowchart LR
  IMG["Satellite Imagery Input"] --> APP["Python App (project_root/app.py)"]
  APP --> SEG["changeSegmentation/ & Model Runs (runs/)"]
  SEG --> UI["Static Web Output (static/)"]
  APP --> DEP["Vercel (vercel.json) / Docker (dockerfile)"]
```

## Process Flow

```mermaid
flowchart TD
  A["1. Load satellite image into project_root/app.py"] --> B["2. Preprocess & execute segmentation / classification pipeline"]
  B --> C["3. Write outputs under runs/ or serve via static/"]
  C --> D["4. Deploy via Docker or Vercel config"]
```

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend & ML** | Python (`project_root/app.py`, `requirements.txt`) |
| **Vision Module** | `changeSegmentation/` |
| **Frontend** | HTML / static assets |
| **Deployment** | Docker (`dockerfile`), Vercel (`vercel.json`) |
