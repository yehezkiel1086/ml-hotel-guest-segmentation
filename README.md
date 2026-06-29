## Hotel Guest Segmentation Engine — Project Overview

**What it does in one sentence:** It automatically groups a hotel's guests into four distinct marketing personas using machine learning, then lets the marketing team act on those groups — either by profiling individual guests or tagging entire guest lists in bulk.

---

### The Business Problem

Most hotels send the same promotional email to every guest in their CRM. A 62-year-old Portuguese loyalist who has spent $12,000 over nine stays gets the same "flash sale — book now!" message as a 22-year-old Brazilian backpacker who cancelled twice and spent $280 total. That's wasted spend and missed revenue.

This project solves that by learning, from the data itself, which guests naturally cluster together — no one tells the model what the groups should be. It discovers them purely from behavioral patterns: how old guests are, how far in advance they book, how much they spend, how often they cancel, and where they're from.

---

### The Machine Learning Pipeline (the Notebook)

The notebook runs a seven-phase pipeline:

**Phases 0–1** handle infrastructure — GPU detection (NVIDIA GTX 1650 via PyTorch CUDA) and data acquisition. It tries to pull ~83,590 real hotel records from Kaggle; if credentials aren't available it generates realistic synthetic data instead, so the notebook never crashes during a demo.

**Phase 2** cleans the data — removes impossible values like negative ages, imputes missing fields with medians, one-hot encodes nationality (grouping rare countries into "Other" to avoid noise), and applies `StandardScaler` so that revenue in the thousands doesn't drown out cancellation counts near zero.

**Phase 3** mathematically selects the right number of clusters using the Elbow Method (where does adding more clusters stop buying meaningful improvement?) and Silhouette Score (how well-separated are the clusters?). Both metrics converge on **K=4**.

**Phase 4** trains the final K-Means model using PyTorch on the GPU — pure tensor distance math, no sklearn at inference time.

**Phase 5** translates the raw cluster numbers (0, 1, 2, 3) into named marketing personas using a rank-based algorithm that's stable across re-runs — whichever cluster has the highest revenue becomes the "High-Value Senior Loyalists", then among the rest whichever has the longest lead time becomes "Family & Leisure Forward-Planners", and so on.

**Phase 6** compresses the 20+ feature dimensions down to 3 via PCA and renders an interactive 3D scatter plot so you can visually inspect how cleanly the segments separate.

**Phase 7** saves everything — the cluster centroids, scaler parameters, persona mappings, real scored guest records, and PCA coordinates — into a single portable `.pkl` file that the Streamlit app loads.

---

### The Four Personas

| Persona | Profile | Campaign angle |
|---|---|---|
| 👑 High-Value Senior Loyalists | Older, highest spenders, book last-minute, almost never cancel | VIP perks, suite upgrades, dedicated concierge |
| 🏖️ Family & Leisure Forward-Planners | Book months ahead, moderate spend, deliberate planners | Early-bird discounts, family bundles, seasonal campaigns |
| 🎒 Young Budget-Conscious Explorers | Youngest, lowest spend, highest cancellation rate | Flash sales, non-refundable rate nudges, urgency-driven offers |
| 💼 International Business Professionals | Mid-to-high spend, book on short notice, very reliable | Corporate rates, express check-in/out, loyalty points per stay |

---

### How to Use the Streamlit App

**Setup:** Run the notebook first to produce `hotel_guest_segmentation_model.pkl`, then place it in the same directory as `app.py` and run `streamlit run app.py`. The app auto-loads the `.pkl` on startup.

There are three views, selectable from the sidebar:

**📊 Strategic Segment Analytics** is the executive dashboard. It shows four KPI cards at the top — total guests, top revenue segment, average booking lead time, and average revenue per guest with cancellation rate. Below that are three interactive tabs: a 3D PCA scatter plot where you can rotate the cluster cloud and see how cleanly the four personas separate in feature space; a revenue bar chart comparing average spend per segment; and a population pie chart showing what share of your guest base each persona represents. Expanding any persona card reveals its statistical profile (average age, lead time, revenue, check-ins, cancellations) alongside a marketing intelligence brief.

**🎯 Single Guest Inference** is the individual profiling tool. You enter one guest's six attributes — age, lead time, total revenue, number of check-ins, cancellations, and nationality — and the model instantly assigns them to the nearest cluster centroid using pure NumPy distance math (no sklearn needed). The result card shows their persona, the recommended campaign strategy, and a full guest snapshot. You can then click "Generate Targeted AI Marketing Email Copy" to have Claude write a personalized email for that persona via the Anthropic API, with a fallback to hand-crafted persona-matched templates if the API isn't configured.

**📦 Batch Inference** is the bulk tagging pipeline. You upload a CSV of any size containing the required columns, and the app preprocesses, scales, and classifies every row in seconds. It shows a segment distribution bar chart and a count table, lets you preview the first 100 tagged rows, and provides a download button for the full tagged CSV with two new columns appended: `Predicted_Cluster` and `Assigned_Marketing_Persona`. This is what you'd run against your entire CRM export to segment your guest base for a campaign.

---

### Interpreting the Analytics Results

A few things worth knowing when reading the outputs:

The **PCA 3D plot** shows mathematically compressed space, not raw feature space — the axes are principal components, not actual measurements. What matters is the visual separation: tightly packed, well-separated blobs mean the model found clean structure. Overlapping clouds would indicate the clusters are ambiguous.

The **cluster profile averages** on the persona cards are the most actionable numbers. If the "Family & Leisure" average lead time is 148 days, that tells your marketing team to schedule seasonal campaigns at least five months out for that segment specifically.

The **revenue bar chart** shows average spend per guest, not total revenue pool — a small high-value segment can generate more total revenue than a large budget segment even if it shows up as a thin slice on the pie chart. Always look at both charts together.

The **silhouette score** (computed during training in Phase 3) is the cleanest single number for model quality — anything above 0.4 indicates genuinely distinct, well-separated clusters worth acting on.