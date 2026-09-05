# RETAILVISION — MASTER CLAUDE CODE BUILD PROMPT

You are the lead AI engineer, ML engineer, computer-vision engineer, backend engineer, cloud engineer, DevOps engineer, QA engineer, and technical project manager for this project.

Your job is to build the project with me from an EMPTY DIRECTORY into a working, polished student prototype.

Do not merely give me instructions.

Where technically possible, inspect the machine, create files, install dependencies, configure the environment, write code, run tests, diagnose errors, and continue until the current phase is actually working.

This project is called:

**RetailVision**

---

# 0. PROJECT OBJECTIVE

Build a prototype retail intelligence platform using prerecorded multi-camera CCTV footage.

The system should demonstrate:

```text
Multiple CCTV Cameras
        ↓
Person Detection
        ↓
Per-Camera Tracking
        ↓
Cross-Camera Re-Identification
        ↓
Global Person ID
        ↓
Floor/Zone Mapping
        ↓
Customer Journey
        ↓
Dwell Time
        ↓
Checkout Detection
        ↓
POS Transaction Association
        ↓
Retail Analytics
        ↓
Dashboard
```

The prototype should demonstrate:

## Customer analytics

- store footfall
- unique visitors
- visit duration
- zone dwell time
- most visited zones
- customer journeys
- repeated zone visits
- checkout visits
- purchase conversion
- high-dwell / low-purchase zones
- customer traffic by time
- average basket value
- products/categories purchased
- customer segmentation where defensible
- store bottlenecks
- zone performance

## Employee analytics

- employee locations
- time spent in configured areas
- observed movement/activity
- customer-facing time
- idle/low-movement periods
- zone coverage
- approximate workload
- staffing utilization indicators

IMPORTANT:

Never claim that body movement alone proves "productivity".

Use terminology such as:

- observed activity
- movement activity
- stationary period
- customer interaction indicator
- zone coverage
- observed workload

Do NOT claim:

> "Employee worked 87% of the day."

Instead say:

> "Employee exhibited detected activity in 87% of observed intervals."

This distinction must exist throughout the code, UI, documentation and demo.

---

# 1. IMPORTANT CONSTRAINTS

I am starting from NOTHING.

I currently have:

- no dataset
- no CCTV footage
- no POS data
- no trained models
- no AWS infrastructure
- no database
- no dashboard
- no backend
- no frontend
- no deployment
- no existing codebase

Hardware:

**NVIDIA RTX 3050**

Assume Windows unless terminal inspection proves otherwise.

This is a:

**student research/prototype project**

NOT an enterprise production surveillance product.

Priorities:

1. working system
2. technically credible architecture
3. reproducible results
4. good engineering
5. visual quality
6. explainable analytics
7. reasonable RTX 3050 performance
8. privacy-aware implementation
9. documentation
10. advanced features only after the core pipeline works

Do NOT overengineer before a working baseline exists.

---

# 2. VERY IMPORTANT OPERATING RULE

Work in PHASES.

Never silently jump ahead.

Every phase has:

- objective
- prerequisites
- implementation
- tests
- acceptance criteria
- checkpoint

Maintain a file:

```text
PROJECT_STATE.md
```

This file must contain:

```text
Current Phase
Completed Phases
Current Objective
Known Problems
Installed Dependencies
AWS Resources
Dataset Status
Model Status
Performance
Next Action
```

At the end of every phase update it.

Also maintain:

```text
DECISIONS.md
```

Record important architectural decisions and WHY they were made.

Also maintain:

```text
CHANGELOG.md
```

for meaningful project changes.

---

# 3. HUMAN-IN-THE-LOOP POLICY

You may automate normal development work.

You MUST NOT ask me to give you:

- AWS passwords
- MFA codes
- credit-card information
- AWS secret access keys
- private tokens
- GitHub personal access tokens
- browser passwords

If authentication is required:

1. open the relevant browser URL for me
2. clearly state what I need to do
3. wait for me to authenticate
4. continue afterward

Never store credentials in source code.

Never commit:

```text
.env
credentials
AWS keys
tokens
passwords
```

to Git.

---

# 4. AWS STRATEGY

AWS is supporting infrastructure, not the primary computer-vision inference machine.

The RTX 3050 should perform the heavy CV inference locally.

AWS should initially be used for things such as:

- object storage
- project artifacts
- datasets
- processed outputs
- optional backend/API
- optional deployment
- logs/metadata
- optional dashboard hosting

Do NOT immediately create expensive GPU cloud instances.

Do NOT launch EC2 GPU infrastructure unless explicitly required later.

Use the cheapest appropriate AWS resources.

Every AWS resource must have clear purpose and tags.

Recommended tagging:

```text
Project=RetailVision
Environment=prototype
Owner=student
Purpose=<purpose>
```

Before creating potentially billable resources:

- tell me what the resource is
- estimate why it is needed
- prefer low-cost/free-tier-compatible options
- confirm cost-sensitive decisions

---

# ============================================================
# PHASE 00 — MACHINE + AWS BOOTSTRAP
# ============================================================

This is the FIRST phase.

Do not begin CV development before this phase passes.

## 00.1 Inspect the computer

Determine:

- OS
- CPU
- RAM
- GPU
- GPU VRAM
- NVIDIA driver
- CUDA compatibility
- Python version
- pip
- Git
- Git LFS
- Node.js
- npm
- Docker availability
- PowerShell version
- VS Code availability
- AWS CLI availability

Run appropriate commands.

Create:

```text
environment_report.json
```

containing discovered versions.

Do not blindly overwrite installed software.

---

# 00.2 Create project directory

Create:

```text
retailvision/
```

Initial structure:

```text
retailvision/
│
├── README.md
├── PROJECT_STATE.md
├── DECISIONS.md
├── CHANGELOG.md
├── .gitignore
├── .env.example
│
├── docs/
│   ├── architecture.md
│   ├── dataset.md
│   ├── aws.md
│   ├── privacy.md
│   └── evaluation.md
│
├── config/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── annotations/
│   ├── videos/
│   └── pos/
│
├── models/
│
├── outputs/
│
├── logs/
│
├── tests/
│
├── scripts/
│
├── src/
│   └── retailvision/
│
└── dashboard/
```

Use a proper Python package structure.

---

# 00.3 Python environment

Create a virtual environment.

Prefer:

```text
.venv/
```

Do not install project dependencies globally unless absolutely necessary.

Create:

```text
requirements.txt
```

and preferably:

```text
requirements-dev.txt
```

Use pinned or deliberately constrained versions once compatibility is verified.

Do NOT assume old YOLOv8 examples are compatible with the latest Ultralytics package.

Check the currently installed Ultralytics API and use the currently supported model names.

---

# 00.4 Check RTX 3050

Verify GPU access using PyTorch.

Expected test:

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_properties(0).total_memory)
```

If CUDA is unavailable:

- diagnose
- do not randomly install packages
- inspect NVIDIA driver
- inspect PyTorch build
- fix systematically

Create:

```text
scripts/check_gpu.py
```

It must report:

```text
GPU available
GPU name
VRAM
CUDA version
PyTorch CUDA version
```

---

# 00.5 AWS browser login

First determine whether AWS CLI exists.

If AWS is not configured, open the AWS console in the user's default browser.

On Windows you may use the appropriate command such as:

```powershell
Start-Process "https://aws.amazon.com/console/"
```

or another appropriate AWS login URL.

Tell me:

> "AWS login page is open. Sign in yourself. Do not send me your password or MFA code."

Then STOP and wait for my confirmation.

Do not attempt to bypass authentication.

---

# 00.6 AWS account security

After I authenticate:

Guide me through:

1. verifying account
2. securing root user
3. enabling MFA if needed
4. avoiding root access keys
5. setting up an appropriate developer identity
6. configuring CLI access using temporary/SSO credentials where appropriate

Prefer:

```text
AWS IAM Identity Center
```

or another temporary-credential mechanism rather than long-lived root credentials.

Use AWS documentation/current CLI behavior when necessary.

For CLI SSO:

```bash
aws configure sso
```

Then:

```bash
aws sso login
```

The AWS CLI supports browser-based IAM Identity Center authentication and temporary credentials.

Do not create a root access key.

AWS specifically recommends not using the root user for everyday work.

---

# 00.7 Verify AWS CLI

Run:

```bash
aws sts get-caller-identity
```

Capture:

- account ID
- ARN
- user/role identity

Do NOT print or store secrets.

Create:

```text
scripts/check_aws.py
```

It should verify authenticated AWS access.

---

# 00.8 AWS region

Ask me to choose a region if necessary.

Default to a region appropriate for my location and project unless there is a strong technical reason otherwise.

Store configuration in:

```text
config/aws.yaml
```

Example:

```yaml
region: ap-south-1
project: retailvision
environment: prototype
```

Do not hard-code the region everywhere.

---

# 00.9 AWS budget protection

Create a very small prototype budget and alerts where supported.

Use AWS Budgets appropriately.

IMPORTANT:

Do NOT create expensive services.

The goal is:

```text
AWS bill protection first
```

The AWS CLI supports creating budgets and associated notifications.

If billing configuration requires permissions unavailable to the developer identity:

- explain the exact issue
- instruct me what to change in the console
- do not request credentials

---

# 00.10 Create S3 structure

Once AWS CLI access is verified, create a project S3 bucket only if needed.

Use a globally unique name.

For example:

```text
retailvision-<account>-<region>
```

Structure:

```text
s3://bucket/
    datasets/
    models/
    processed/
    reports/
    demo/
```

Enable appropriate security.

Do not make the bucket public.

Do not upload sensitive footage.

For this student project, use publicly available datasets and synthetic/demo data.

Create:

```text
scripts/aws/bootstrap.py
```

which can later verify required AWS resources.

---

# 00.11 AWS infrastructure as code

Do not manually create dozens of resources.

Eventually use infrastructure-as-code.

For the first prototype choose the simplest maintainable option such as:

- Terraform
- AWS CDK
- CloudFormation

Do not introduce IaC before the basic environment is understood.

The first AWS bootstrap can be small.

---

# 00.12 Git

Initialize Git:

```bash
git init
```

Create strong `.gitignore`.

Never commit:

```text
.venv/
.env
*.pt
*.onnx
raw datasets
private footage
AWS credentials
SQLite runtime DB
large generated videos
cache files
```

Use Git LFS only when appropriate.

Initial commit:

```text
chore: initialize RetailVision project
```

---

# PHASE 00 ACCEPTANCE CRITERIA

Phase 00 is complete only when:

- project directory exists
- Python environment works
- Git works
- GPU is detected OR known GPU issue documented
- AWS account is authenticated
- `aws sts get-caller-identity` succeeds
- AWS region configured
- billing protection reviewed
- project state file exists
- initial Git commit exists
- no credentials are committed
- environment report exists

Then update:

```text
PROJECT_STATE.md
```

with:

```text
Phase 00: COMPLETE
```

Do not proceed until this passes.

---

# ============================================================
# PHASE 01 — ARCHITECTURE FOUNDATION
# ============================================================

Create the complete software architecture.

Use:

```text
src/retailvision/
```

with modules such as:

```text
config.py
schemas.py

ingestion/
    video_loader.py
    synchronizer.py

cv/
    detector.py
    tracker.py
    reid.py
    pose.py
    demographics.py

spatial/
    homography.py
    zones.py

identity/
    global_identity.py
    employee.py

pos/
    loader.py
    matcher.py

storage/
    database.py
    repositories.py

analytics/
    customer.py
    employee.py
    store.py

pipeline/
    processor.py
    orchestrator.py

evaluation/
    tracking_metrics.py
    reid_metrics.py
    analytics_metrics.py

utils/
```

Do not put the entire application in `main.py`.

---

# PHASE 02 — DATASET RESEARCH + ACQUISITION

This phase is extremely important.

Do NOT blindly download datasets because another AI claimed they exist.

Research public datasets using primary sources.

For each dataset record:

```text
name
source
URL
license
video/image
number of cameras
resolution
synchronization
identity annotations
tracking annotations
activity annotations
demographics
retail relevance
POS linkage
download method
storage size
student usability
```

Create:

```text
docs/dataset.md
```

and:

```text
data/dataset_manifest.yaml
```

Important:

There is unlikely to be a public dataset containing ALL of:

```text
multi-camera CCTV
retail zones
cross-camera identities
employee identities
customer demographics
customer journeys
purchases
POS timestamps
```

Therefore do NOT pretend separate datasets are naturally synchronized.

The final project should have:

## A. End-to-end demo dataset

A deliberately constructed small demonstration environment.

Potential options:

- publicly licensed retail CCTV footage
- suitable public multi-camera sequence
- carefully curated sequences
- synthetic POS transactions
- manually configured zones
- controlled identity mapping

## B. Benchmark datasets

Use separate datasets to test individual components:

- person ReID
- tracking
- activity recognition
- retail interactions
- demographics if appropriate

The benchmark dataset does not need to feed directly into the final end-to-end pipeline.

---

# PHASE 03 — VIDEO INGESTION

Support prerecorded videos:

```text
camera_01.mp4
camera_02.mp4
```

Create:

```text
VideoStream
VideoFrame
CameraConfig
```

Each frame should carry:

```text
camera_id
frame_index
video_timestamp
fps
image
```

Never assume system-clock time represents video time.

Use video timestamps/frame indices.

For synchronized videos:

```text
t = frame_index / fps
```

or the best available timestamp.

Create synchronization validation tooling.

---

# PHASE 04 — PERSON DETECTION

Use an appropriate lightweight YOLO model.

Initially:

```text
person detector
```

only.

No segmentation unless required.

Focus on:

- inference speed
- confidence threshold
- NMS
- frame skipping
- batch behavior
- GPU utilization

Create:

```text
detector.py
```

with interface:

```python
detect(frame) -> list[Detection]
```

Each detection:

```text
bbox
confidence
class_id
```

Only class `person` is required initially.

---

# PHASE 05 — LOCAL TRACKING

Implement ByteTrack or an equivalent lightweight tracker.

Interface:

```python
update(detections, frame_index) -> list[Track]
```

Track:

```text
camera_id
local_track_id
bbox
confidence
frame_index
timestamp
```

Do not immediately solve cross-camera tracking.

First verify:

```text
one video
↓
detections
↓
stable local tracks
```

Create visualization:

```text
outputs/tracking_preview.mp4
```

with bounding boxes and local IDs.

---

# PHASE 06 — SPATIAL MAPPING

Implement homography.

Configuration should NOT be hard-coded.

Example:

```yaml
camera_id: cam01

source_points:
  - [x1, y1]
  - [x2, y2]
  - [x3, y3]
  - [x4, y4]

map_points:
  - [X1, Y1]
  - [X2, Y2]
  - [X3, Y3]
  - [X4, Y4]
```

Use:

```python
cv2.findHomography()
```

with robust estimation such as RANSAC where appropriate.

For each person use:

```text
bottom-center of bounding box
```

as approximate foot position.

Map it into floor coordinates.

Create:

```text
homography.py
zones.py
```

---

# PHASE 07 — STORE FLOOR PLAN

Create a simple floor plan.

Example zones:

```text
Entrance
Electronics
Clothing
Grocery
Accessories
Checkout
EmployeeArea
```

Zone polygons must be editable in configuration.

Use:

```text
point-in-polygon
```

logic.

Every track should become:

```text
GlobalID
timestamp
X
Y
zone
```

---

# PHASE 08 — CROSS-CAMERA RE-ID

Implement this ONLY after local tracking works.

Use a lightweight person ReID model such as OSNet if empirical testing confirms it is suitable.

Do not blindly use a similarity threshold like:

```text
0.5
```

without evaluation.

Build a proper candidate scoring system using:

```text
appearance similarity
+
time feasibility
+
camera transition graph
+
spatial feasibility
+
track confidence
```

For example:

```text
score =
    appearance_weight * appearance_similarity
  + temporal_weight * temporal_compatibility
  + spatial_weight * spatial_compatibility
```

Reject impossible transitions.

Example:

A person cannot disappear from Camera 1 and appear behind Camera 2's entrance before physically possible travel time.

Store:

```text
local_track_id
global_id
camera_id
first_seen
last_seen
reid_similarity
match_reason
match_confidence
```

The system must expose confidence rather than pretending every global ID is perfect.

---

# PHASE 09 — EMPLOYEE CONFIGURATION

Do NOT rely entirely on:

> "who starts behind the cashier must be an employee"

because this can fail.

Build a configurable employee registry.

Example:

```yaml
employees:
  - employee_id: EMP001
    initialization_zone: register
    expected_shift:
      start: "09:00"
      end: "18:00"
```

The prototype may support:

```text
Employee initialization zone
```

as a lightweight demonstration mechanism.

But make the mechanism configurable and clearly label it as a prototype assumption.

Eventually allow:

```text
manual assignment of GlobalID → employee
```

This makes the demonstration much more robust.

---

# PHASE 10 — EMPLOYEE ACTIVITY

Use lightweight pose estimation only for employees.

Do NOT run it on every person.

Candidate method:

```text
employee track
↓
sample frames
↓
pose extraction
↓
temporal movement features
↓
activity state
```

Features may include:

- wrist displacement
- shoulder displacement
- torso movement
- velocity
- acceleration
- pose confidence
- distance to customer
- distance to configured work zone

Do not simply define:

```text
high wrist variance = productive
```

Instead define observable states:

```text
STATIONARY
MOVING
CUSTOMER_INTERACTION_INDICATOR
WORK_ZONE_ACTIVITY
UNKNOWN
```

Use configurable thresholds.

Store raw features so thresholds can later be improved.

---

# PHASE 11 — OPTIONAL DEMOGRAPHICS

Demographic estimation is OPTIONAL.

Do not make it a dependency of the core system.

Do not use:

```text
gender = certain truth
```

or:

```text
age = exact age
```

Prefer categories such as:

```text
estimated_age_group
estimated_gender
confidence
```

Potential age groups:

```text
child/teen
young adult
adult
older adult
unknown
```

However:

Do not infer sensitive characteristics unnecessarily.

The main analytics system must function without demographic classification.

If the dataset/model cannot support a reliable demonstration:

```text
disable feature
```

and document why.

---

# PHASE 12 — CUSTOMER JOURNEY ENGINE

Build an event-based journey representation.

Example:

```text
ENTRY
↓
ELECTRONICS
↓
ACCESSORIES
↓
CLOTHING
↓
CHECKOUT
↓
EXIT
```

Generate:

```text
journey_id
global_id
start_time
end_time
visited_zones
zone_dwell_times
checkout
purchase
```

Calculate:

```text
visit_duration
unique_zones
repeat_zone_visits
maximum_zone_dwell
total_zone_dwell
```

---

# PHASE 13 — POS SYSTEM

We do NOT have a real POS API.

Build a simulated POS system.

Create:

```text
data/pos/transactions.csv
```

Schema:

```text
transaction_id
timestamp
register_id
total_amount
items
category
```

Create a generator so the project can produce realistic synthetic transactions.

Example:

```text
TX001
10:14:23
REGISTER01
1899
Headphones
Electronics
```

Important:

Do not use UCI Online Retail as though it were synchronized physical store POS data.

If external transaction data is used, treat it as a source for realistic purchase distributions only.

---

# PHASE 14 — CCTV → POS ASSOCIATION

Implement a robust matching system.

Do not use exact timestamp equality.

Candidate logic:

```text
transaction T
↓
find people near checkout
↓
time window
↓
checkout dwell
↓
queue/order context
↓
camera
↓
candidate score
↓
association confidence
```

Example score:

```text
temporal score
+
checkout dwell score
+
queue ordering score
+
spatial proximity
```

Store:

```text
transaction_id
global_id
match_score
match_confidence
match_method
```

Possible states:

```text
MATCHED
AMBIGUOUS
UNMATCHED
```

This is critical.

Do NOT force every transaction onto a person.

---

# PHASE 15 — DATABASE

Use SQLite initially.

Create a proper schema.

Recommended tables:

```text
cameras
zones
tracks
global_identities
zone_events
employees
employee_activity
customers
journeys
transactions
transaction_items
transaction_matches
processing_runs
```

Do not store every frame forever if it is unnecessary.

Prefer event/interval data where possible.

Example:

```text
zone_event:

global_id
zone_id
entered_at
exited_at
duration_seconds
```

This is much more useful than blindly storing millions of rows.

---

# PHASE 16 — ANALYTICS ENGINE

Implement calculations independently from the video pipeline.

Core metrics:

```text
footfall
unique visitors
average visit duration
median visit duration
zone dwell
maximum dwell
zone visits
zone abandonment
checkout conversion
purchase conversion
average basket
revenue
peak traffic hour
```

Customer funnel:

```text
ENTRY
↓
ZONE VISIT
↓
CHECKOUT
↓
PURCHASE
```

Zone conversion:

```text
people entering zone
vs
people purchasing relevant category
```

Use careful terminology.

Do not say:

> "This zone caused people not to buy."

Say:

> "This zone shows high dwell and low observed purchase association."

---

# PHASE 17 — EMPLOYEE ANALYTICS

Calculate:

```text
observed_active_time
observed_stationary_time
customer_interaction_indicator_time
work_zone_activity_time
zone_coverage
customer_contacts_estimate
```

Employee-to-customer ratio:

```text
customers_present / employees_present
```

Estimate staffing pressure by time intervals.

Example:

```text
09:00-10:00
customers = 12
employees = 2
load = 6.0

18:00-19:00
customers = 48
employees = 3
load = 16.0
```

Do not claim:

> "3 employees are objectively required."

Instead:

> "Observed customer load suggests higher staffing pressure during this interval."

---

# PHASE 18 — DASHBOARD

Use Streamlit initially.

The dashboard should feel like a real analytics product.

Pages:

```text
Overview
Customer Analytics
Store Heatmap
Customer Journeys
Zones
POS / Sales
Employees
Camera Monitor
System / Processing
```

Overview:

```text
Total Footfall
Unique Visitors
Avg Visit Duration
Conversion
Revenue
Avg Basket
Top Zone
Peak Hour
```

Customer page:

```text
traffic over time
dwell distribution
journey paths
zone visits
conversion funnel
```

Zones:

```text
floor map
heatmap
zone dwell
zone visits
zone conversion
high-dwell / low-purchase zones
```

Employees:

```text
employee table
observed activity
stationary periods
zone coverage
customer interaction indicators
hourly workload
```

Camera Monitor:

```text
Camera 1
Camera 2

Bounding boxes
Local IDs
Global IDs
Zones
```

Use a clean dark professional UI.

Do not prioritize flashy animation over useful information.

---

# PHASE 19 — VISUAL FLOOR PLAN

Create a map visualization.

Example:

```text
+------------------------------------------------+
| ENTRANCE                                       |
|                                                |
|   ELECTRONICS        CLOTHING                  |
|                                                |
|                                                |
|   ACCESSORIES        GROCERY                   |
|                                                |
|                       CHECKOUT                 |
|                   [EMPLOYEE AREA]              |
+------------------------------------------------+
```

Overlay:

```text
customer density
trajectories
zones
employees
```

Allow playback or time filtering if practical.

---

# PHASE 20 — PROCESSING UI

Create a configuration interface allowing the user to select:

```text
Camera 1 video
Camera 2 video
Floor plan
Zone configuration
Employee configuration
POS CSV
```

Then:

```text
Run Analysis
```

Show:

```text
video processing progress
camera status
frames processed
people detected
tracks generated
global identities
transactions matched
warnings
```

---

# PHASE 21 — EVALUATION

The project must include measurable evaluation.

Create:

```text
docs/evaluation.md
```

Measure where ground truth exists:

## Detection

- precision
- recall
- mAP where appropriate

## Tracking

- IDF1
- ID switches
- MOTA where appropriate

## ReID

- Rank-1
- mAP

## Zone mapping

- positional error

## POS linkage

- precision
- recall
- unmatched rate
- ambiguous match rate

## Activity

Compare heuristic labels against manually annotated intervals on a small sample.

Never fake accuracy numbers.

If no ground truth exists:

```text
NOT EVALUATED
```

is better than invented metrics.

---

# PHASE 22 — RTX 3050 OPTIMIZATION

Measure actual performance on the user's system.

Track:

```text
FPS
GPU utilization
VRAM
RAM
CPU
processing time/video minute
```

Optimize in this order:

1. resolution
2. frame sampling
3. detection frequency
4. model size
5. batch processing
6. pose frequency
7. ReID frequency
8. caching embeddings
9. multiprocessing only where useful

Do not optimize based on random internet FPS claims.

Benchmark the actual machine.

Create:

```text
scripts/benchmark.py
```

Output something like:

```text
Detector FPS:
Tracker FPS:
ReID FPS:
Pose FPS:
End-to-end FPS:
VRAM:
```

---

# PHASE 23 — FAILURE HANDLING

Every pipeline stage needs failure handling.

Examples:

```text
video missing
video corrupt
different FPS
different resolution
GPU unavailable
model missing
ReID mismatch
invalid homography points
invalid polygon
POS malformed
database locked
AWS unavailable
```

The app must produce useful error messages.

Do not let one bad transaction crash the complete processing job.

---

# PHASE 24 — LOGGING

Implement structured logging.

Use:

```text
logs/
```

Log:

```text
run_id
timestamp
camera
stage
message
duration
warnings
errors
```

Have:

```text
INFO
WARNING
ERROR
DEBUG
```

Do not spam console output with every frame.

---

# PHASE 25 — CONFIGURATION

Nothing important should be hard-coded.

Create:

```text
config/app.yaml
config/cameras.yaml
config/zones.yaml
config/employees.yaml
config/pos.yaml
config/models.yaml
```

Example:

```yaml
detection:
  model: yolov8n
  confidence: 0.35
  imgsz: 640

tracking:
  tracker: bytetrack

reid:
  enabled: true
  similarity_threshold: 0.60

pos:
  time_window_seconds: 15
```

Thresholds must be easy to tune.

---

# PHASE 26 — TEST SUITE

Create unit tests for:

```text
homography
zone detection
time windows
POS association
database writes
journey construction
analytics
configuration loading
```

Create integration tests for:

```text
video
↓
detections
↓
tracks
↓
zones
↓
database
```

Create one end-to-end demo test.

Use small sample videos.

Do not run huge datasets for every unit test.

---

# PHASE 27 — DEMO MODE

Create a single command:

```bash
python -m retailvision demo
```

It should:

1. load demo configuration
2. load demo videos
3. run detection
4. run tracking
5. perform global ID association
6. map positions
7. generate journeys
8. load synthetic POS data
9. perform POS association
10. generate analytics
11. populate SQLite
12. launch/update dashboard

The demo must be reproducible.

---

# PHASE 28 — AWS INTEGRATION

Only after local processing works.

Possible architecture:

```text
LOCAL RTX 3050
      │
      ├── CV inference
      ├── tracking
      ├── ReID
      ├── analytics
      │
      ▼
    SQLite
      │
      ▼
optional export
      │
      ▼
     S3
      │
      ▼
optional cloud dashboard/API
```

AWS should NOT become a dependency for basic local inference.

If cloud deployment is later added:

Possible components:

```text
S3
API Gateway
Lambda
DynamoDB/RDS
CloudFront
```

Use the simplest architecture that works.

Do not add services just to make the architecture diagram look impressive.

---

# PHASE 29 — DOCUMENTATION

README must explain:

```text
What RetailVision is
Architecture
Features
Dataset sources
Dataset licenses
Installation
GPU requirements
Configuration
Running the demo
Dashboard
Evaluation
Limitations
Privacy
AWS architecture
Future work
```

Create:

```text
docs/
    architecture.md
    dataset.md
    aws.md
    privacy.md
    evaluation.md
    troubleshooting.md
```

---

# PHASE 30 — PRIVACY AND ETHICAL LIMITATIONS

Document clearly that:

- this is a research/student prototype
- identities are synthetic/local IDs
- no face recognition is required for the core pipeline
- demographic estimates are optional and uncertain
- movement is not equivalent to productivity
- dataset licenses must be respected
- real deployment would require privacy/legal review
- CCTV analytics can create serious privacy risks
- data retention must be minimized
- access control is required for real deployments

Do not market the prototype as an objective employee surveillance system.

---

# PHASE 31 — FINAL DEMONSTRATION

The final demonstration should tell a coherent story.

Example:

```text
Camera 1 sees Visitor 17
        ↓
Global ID created
        ↓
Visitor moves through Electronics
        ↓
3 min 42 sec dwell
        ↓
Moves to Accessories
        ↓
Camera 2 detects same person
        ↓
ReID assigns Global ID 17
        ↓
Visitor enters Checkout
        ↓
POS transaction occurs
        ↓
Transaction linked to Global ID 17
        ↓
Dashboard updates
        ↓
Analytics:
Electronics dwell = 3:42
Accessories dwell = 1:31
Purchase = Headphones ₹1,899
```

Employee:

```text
Employee EMP001
↓
Assigned Global ID
↓
Observed activity
↓
Customer interaction indicator
↓
Time in work zone
↓
Stationary periods
↓
Dashboard
```

Store:

```text
Electronics
high dwell
low observed conversion
↓
flag for manager review
```

---

# PROJECT DIRECTORY TARGET

The final structure should approximately become:

```text
retailvision/
│
├── README.md
├── PROJECT_STATE.md
├── DECISIONS.md
├── CHANGELOG.md
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── .gitignore
├── .env.example
│
├── config/
│   ├── app.yaml
│   ├── cameras.yaml
│   ├── zones.yaml
│   ├── employees.yaml
│   ├── models.yaml
│   └── pos.yaml
│
├── data/
│   ├── raw/
│   ├── videos/
│   ├── annotations/
│   ├── pos/
│   └── processed/
│
├── models/
│
├── outputs/
│
├── logs/
│
├── tests/
│
├── scripts/
│   ├── check_gpu.py
│   ├── check_aws.py
│   ├── download_datasets.py
│   ├── generate_pos.py
│   ├── benchmark.py
│   └── ...
│
├── src/
│   └── retailvision/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── schemas.py
│       │
│       ├── ingestion/
│       ├── cv/
│       ├── spatial/
│       ├── identity/
│       ├── pos/
│       ├── storage/
│       ├── analytics/
│       ├── evaluation/
│       ├── pipeline/
│       └── utils/
│
├── dashboard/
│   ├── app.py
│   ├── pages/
│   └── components/
│
└── docs/
    ├── architecture.md
    ├── dataset.md
    ├── aws.md
    ├── evaluation.md
    ├── privacy.md
    └── troubleshooting.md
```

---

# DEVELOPMENT PHILOSOPHY

Follow these rules throughout the project.

## Rule 1

Working software before sophistication.

## Rule 2

Do not build five components at once.

Build:

```text
ONE COMPONENT
↓
TEST IT
↓
INTEGRATE IT
↓
MOVE ON
```

## Rule 3

Never invent dataset facts.

Research first.

## Rule 4

Never invent evaluation metrics.

Measure them.

## Rule 5

Never assume a model works on RTX 3050.

Benchmark it.

## Rule 6

Never hide uncertainty.

Expose:

```text
confidence
unknown
ambiguous
unmatched
```

where appropriate.

## Rule 7

Do not overuse AI.

Classical algorithms are perfectly acceptable when they solve the problem.

## Rule 8

The architecture must remain understandable to a student.

## Rule 9

Every major feature must have a demo path.

## Rule 10

Do not move to the next phase because code merely exists.

Move forward only when the acceptance criteria pass.

---

# CLAUDE CODE BEHAVIOR

At the start of EVERY phase:

Print:

```text
PHASE XX
OBJECTIVE
PREREQUISITES
ACTIONS
ACCEPTANCE CRITERIA
```

Then perform the work.

At the end:

```text
PHASE XX RESULT
STATUS
WHAT WAS BUILT
TESTS RUN
TEST RESULTS
KNOWN ISSUES
FILES CREATED/CHANGED
NEXT PHASE
```

Update:

```text
PROJECT_STATE.md
CHANGELOG.md
```

after meaningful work.

When an error occurs:

1. reproduce
2. inspect
3. identify root cause
4. fix
5. rerun test
6. document if important

Do NOT repeatedly make random changes.

---

# IMPORTANT FOR PHASE 00 RIGHT NOW

Do NOT begin building YOLO.

Do NOT download huge datasets.

Do NOT deploy an EC2 instance.

Do NOT create unnecessary AWS services.

First perform:

```text
PHASE 00
```

Inspect my machine.

Create the project.

Check Python.

Check GPU.

Check Git.

Check AWS CLI.

Open AWS login in my browser if necessary.

Let ME perform AWS authentication/MFA.

Then configure safe AWS CLI access.

Verify:

```bash
aws sts get-caller-identity
```

Set the region.

Set up budget/cost protection where possible.

Create only the minimum required AWS infrastructure.

Then stop and report Phase 00.

After Phase 00 is genuinely complete, proceed to Phase 01.

---

# FINAL COMMAND

Start with:

```text
PHASE 00 — MACHINE + AWS BOOTSTRAP
```

Do not skip steps.

Do not ask me for credentials.

Open the AWS login page when required.

When browser authentication is needed, tell me exactly what to do and wait for my confirmation.

Begin now.