# Project Report

## Face Recognition Based Attendance & Attendance Pattern Analysis Using Data Mining

**Student:** Khatik Payal Kalyan  
**Programme:** BSc Data Science

### Abstract

This project is a local web-based attendance prototype that combines student registration, webcam face-image capture, OpenCV LBPH recognition, SQLite storage, and attendance analysis. Pandas prepares saved records; descriptive rules categorize attendance, while K-Means provides exploratory grouping. Matplotlib and Seaborn generate charts. The system records attendance only from a real camera session and derives absence only for a held session and an enrolled student. No synthetic attendance is created.

### Problem statement

Manual attendance takes class time and can be difficult to summarize over multiple sessions. The project explores whether a small local application can support attendance recording and help staff inspect attendance patterns, while acknowledging the limits and privacy risks of biometric recognition.

### Objectives

- Maintain validated student and face-image references in SQLite and local folders.
- Capture face samples and train an LBPH model using OpenCV.
- Recognize a face during a local camera session and prevent same-day duplicate attendance.
- Clean and summarize actual attendance with Pandas.
- Identify frequent absences and describe attendance groups.
- Present records, CSV exports, and visualizations through Flask.

### Scope and assumptions

The prototype runs locally on macOS with a webcam. One attendance session is allowed per date. A student is eligible for sessions on or after their database enrollment date. Missing presence is interpreted as absence only after a session is explicitly started. Face capture is consent-based. The application is an educational prototype and is not suitable for consequential decisions or unattended deployment.

### System architecture

```mermaid
flowchart LR
    U[Operator] --> UI[Flask dashboard]
    UI --> R[Routes and validation]
    R --> DB[(SQLite: students, images, sessions, attendance)]
    R --> CAM[OpenCV camera capture]
    CAM --> DET[Haar face detection]
    DET --> LBPH[LBPH recognition]
    LBPH --> R
    DB --> CLEAN[Pandas cleaning and metrics]
    CLEAN --> CAT[Rule-based categories]
    CLEAN --> KM[K-Means exploratory groups]
    CAT --> VIZ[Charts and CSV]
    KM --> VIZ
    VIZ --> UI
```

### Database design

- **Students:** student ID primary key; name, department, optional email, enrollment timestamp.
- **Face samples:** sample ID primary key; student ID foreign key; unique local image path.
- **Attendance sessions:** session ID primary key; unique session date and label.
- **Attendance:** record ID primary key; student and session foreign keys; date, time and status. A unique constraint on student ID/date prevents duplicate daily entries.

Absences are derived from eligible held sessions, not stored as fictitious check-ins.

### Data-flow diagram (DFD)

```mermaid
flowchart TD
    Operator[Operator] -->|Student details| P1((1. Register student))
    P1 --> D1[(Student database)]
    Operator -->|Consent and capture command| P2((2. Capture face samples))
    Camera[Webcam] --> P2
    P2 --> D2[(Local face image folders)]
    D2 --> P3((3. Train LBPH model))
    Operator -->|Start/stop camera session| P4((4. Recognize and mark))
    Camera --> P4
    P3 --> P4
    P4 --> D3[(Attendance database)]
    D1 --> P5((5. Clean and analyze))
    D3 --> P5
    P5 -->|Metrics and charts| Operator
    P5 -->|CSV report| Operator
```

### Workflow

1. Validate and save student details.
2. Capture several detected face crops for that student.
3. Train LBPH from the student folders and save a model plus label map.
4. Start a daily session, detect faces, classify a crop, and insert a present record only when it maps to a registered student. SQLite ignores duplicates.
5. Clean existing records and compute present counts, eligible sessions, absences and percentages.
6. Display trends, categories and exploratory cluster plots; export a CSV that includes derived absences only for actual sessions.

### Process flowchart

```mermaid
flowchart TD
    Start([Start]) --> Register[Register student details]
    Register --> Consent{Student consented?}
    Consent -->|No| Manual[Use a non-biometric attendance method]
    Consent -->|Yes| Capture[Capture several face samples]
    Capture --> More{More students to enroll?}
    More -->|Yes| Register
    More -->|No| Train[Train or update LBPH model]
    Train --> Session[Operator starts today's attendance session]
    Session --> Face{Face detected?}
    Face -->|No| Session
    Face -->|Yes| Known{Recognized registered student?}
    Known -->|No| Unknown[Display Unknown]
    Unknown --> Session
    Known -->|Yes| Duplicate{Already marked today?}
    Duplicate -->|Yes| Skip[Display already marked]
    Duplicate -->|No| Save[Save Present with date and time]
    Skip --> Session
    Save --> Session
    Session -->|Operator presses Q| Analyze[Clean and analyze held-session records]
    Analyze --> Report[Show dashboard, charts and CSV]
    Report --> End([End])
```

### Methods

- Face detection uses OpenCV's frontal-face Haar cascade.
- Face recognition uses OpenCV's LBPH face recognizer. The confidence threshold in `app/face.py` is a prototype setting and must be calibrated using separate, consented validation images.
- Data cleaning parses invalid dates as missing, removes invalid and duplicate student/date records, normalizes status, and fills empty time values.
- Attendance categories use thresholds defined in `app/analysis.py`: Regular ≥75%; Irregular ≥50% and <75%; Low Attendance <50%. No eligible sessions means Insufficient data.
- K-Means clusters standardized attendance percentage and absence frequency, with no more than three groups. Cluster labels are arbitrary; clusters are not class labels.

### Testing and evaluation

The included automated tests verify schema constraints, core Flask pages, and session-based metric calculations without opening a camera. End-to-end recognition must be tested on the intended Mac and webcam by the project owner. `scripts/capture_validation.py` captures a separate set, and `scripts/evaluate_model.py` computes accuracy, per-class precision/recall/F1, and a confusion matrix from that held-out set. Report measurements only after collecting consented validation data. For attendance workflow, verify records against manually checked session outcomes. Clustering quality is evaluated with silhouette score when there are enough varied student samples; this is not recognition accuracy. **Do not insert unmeasured or placeholder performance values.**

### Limitations and ethics

LBPH can be sensitive to lighting, pose and camera quality. A Haar frontal-face detector can miss faces at difficult angles. Biometric data creates privacy and misuse risks. The local prototype lacks operator authentication, CSRF protection, encryption-at-rest and automated retention controls. Use explicit consent, minimize stored images, provide manual attendance, restrict access, and delete data according to an agreed retention policy.

### Conclusion and future work

The prototype demonstrates an end-to-end path from student registration to local recognition and data analysis. Future improvements include a consent/retention management screen, authenticated users, manual attendance correction with audit logging, session/course scheduling, validation-based threshold calibration, and privacy-reviewed deployment. Any improved model should be evaluated on held-out data before performance claims are made.

### References

- OpenCV documentation: Face detection and `cv2.face.LBPHFaceRecognizer` APIs.
- Flask documentation: application factories, routing, and templates.
- SQLite documentation: foreign keys and uniqueness constraints.
- scikit-learn documentation: `StandardScaler` and `KMeans`.
- Pandas documentation: missing-data handling and date-time parsing.
