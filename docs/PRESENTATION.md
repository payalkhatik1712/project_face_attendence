# Presentation content (suggested 10-slide deck)

1. **Title** — Face Recognition Based Attendance & Attendance Pattern Analysis Using Data Mining; Khatik Payal Kalyan; BSc Data Science.
2. **Problem and motivation** — Manual attendance takes time; historical records are difficult to summarize. This project tests a local prototype, not an automated high-stakes decision system.
3. **Objectives and scope** — Student registration, consented image capture, LBPH recognition, duplicate prevention, analysis and charts. macOS + webcam; local-only demonstration.
4. **Architecture** — Browser/Flask routes, OpenCV camera and Haar detector, LBPH model, SQLite, Pandas, scikit-learn K-Means, Matplotlib/Seaborn. Refer to the architecture diagram in `PROJECT_REPORT.md`.
5. **Database and workflow** — Students → face samples → model training → held daily session → present records → reports. Absence is derived only after a session is held.
6. **Face recognition method** — Haar frontal-face detection; grayscale face crops; LBPH model. Explain the confidence threshold and test it on a separate consented validation set.
7. **Data cleaning and mining** — Date parsing, duplicate removal, session-based percentages, transparent attendance-category rules, exploratory K-Means on standardized features.
8. **Dashboard and visualization** — Demonstrate the student list, capture page, camera attendance, CSV, daily/weekly/monthly trends, student metrics and cluster chart. Show only charts from your actual data.
9. **Testing, results, limitations** — Present your own measured test procedure and outcomes. If no valid test dataset exists, say so. Discuss lighting/pose errors, sample-size limits and why K-Means has no classification accuracy.
10. **Privacy, conclusion and future work** — Consent, limited retention, local access, manual alternative; future authentication, audit, course sessions and measured threshold evaluation.

## Presenter checklist

- Use consented data and remove identifying examples from public slides unless permission is explicit.
- Do not use fabricated sample data or invented accuracy values.
- Prepare a camera-independent walkthrough (screenshots or prerecorded demonstration) in case the classroom camera permission fails.
- Explain that clusters are exploratory and that attendance categories use stated thresholds.
