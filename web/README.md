# Fraud alert desk (web page)

Static page for Vercel. Set **Root Directory** to `web`, framework preset "Other", no build command.

| File | Contents |
|---|---|
| `index.html` | The page |
| `data.js` | Sorted anomaly scores of the 10,000 validation payments and the ranks of the frauds. No transactions |
| `forest.json` | The fitted Isolation Forest (200 trees), so the page can score input in the browser |

`python scripts/build_web_data.py --data-dir data` rebuilds both data files and stops if the validation PR-AUC is not 0.8024.
