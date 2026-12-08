# Customer Segmentation with K-Means

Interactive Streamlit dashboard: K-Means on Annual Income and Spending Score, with the Elbow Method.

Files: `app.py` (interface), `segmentation.py` (ML logic), `Mall_Customers.csv`, `requirements.txt`, `.streamlit/config.toml` (theme).

## 1. Run locally (Python 3.12 or newer)
Unzip, open a terminal in the project folder, then:

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS / Linux
    pip install -r requirements.txt
    streamlit run app.py

Open http://localhost:8501.

## 2. Create a GitHub repository
Sign in at github.com, click **+ > New repository**, name it `customer-segmentation`, choose **Public**, click **Create repository**.

## 3. Upload the files
1. Click **uploading an existing file**, drag in `app.py`, `segmentation.py`, `requirements.txt`, `README.md`, `Mall_Customers.csv`, then **Commit changes**.
2. Click **Add file > Create new file**, type `.streamlit/config.toml` as the name, paste the contents of that file, and commit. (Hidden folders are often skipped by drag and drop.)

All files must be at the top level of the repository, not inside another folder.

## 4. Deploy
1. Go to share.streamlit.io and sign in with GitHub.
2. Click **Create app** and choose to deploy from GitHub.
3. Repository: `your-name/customer-segmentation`, branch `main`, main file `app.py`.
4. In **Advanced settings** select Python **3.12**.
5. Click **Deploy** and wait a few minutes.

## 5. Get the public URL
Copy the address ending in `.streamlit.app`. Under the app's **Share** or settings menu, make sure anyone with the link can view it.

## 6. Test the deployed version
Open the URL in a private window (not signed in), then follow the checklist. Free apps sleep when unused, so open it shortly before presenting and wake it if asked.

## Live demo checklist
- [ ] Overview shows 200 customers
- [ ] Dataset explorer shows 5 columns and 0 missing values
- [ ] Elbow chart marks K = 5 (inertia 44,448)
- [ ] K-Means: move slider to 3, press **Run Clustering**, plot changes
- [ ] Return to 5, press **Run Clustering**
- [ ] Customer segments shows sizes 81, 39, 22, 35, 23 (clusters 0 to 4)
- [ ] Business insights shows five segments
- [ ] Keep a local copy running as a backup

## Assumptions and limitations
- **The notebook's saved graphs do not match this CSV.** Its saved preview shows CustomerID 96 as Female, 56, income 18, score 59; this file has Male, 24, 60, 52. The saved elbow graph shows about 22,000 at K = 5; this file gives 44,448. The app uses this CSV. Update slides that use the old graphs.
- The notebook's synthetic fallback data was left out.
- Same method as the notebook: no scaling, `n_init=10`, `random_state=42`, K = 1 to 10, missing rows dropped. The slider starts at 2 because one cluster is not a segmentation.
- K = 5 is a visual judgement from the elbow graph, not calculated automatically.
- Segment names use an added rule: more than half a standard deviation from the overall mean counts as high or low. Names can repeat for large K.
- K-Means is sensitive to outliers and prefers compact, round clusters.
