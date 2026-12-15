# Counter-Drone Detection (C-UAS)

A **vision-based counter-drone detection system** with its research behind it: a ground camera looking up, a YOLO26
detector on motion-cued crops, a tracker and IMM-EKF kinematic filter, and a decision layer that declares a drone
only when the track and the detector agree. Independent academic research (Canada): detection only, vision only,
1-2 cameras. The code is the `cuas/` package; the numbered docs hold the reasoning, every experiment and its result.

## Results so far

Scored on **179 whole real test videos** (DUT Anti-UAV, Anti-UAV test, GAREUD, FRED; day, night, sky and trees),
counting a clip as detected when the system *declares* a drone, not when a single frame fires:

| System | Clips declared | Night clips | Anti-UAV clips | False declarations |
| :--- | ---: | ---: | ---: | ---: |
| Frozen baseline `cuas_v1` | 54 of 179 | 5 of 35 | 12 of 91 | 0 |
| **+ E41 decision layer** (track + detector score, balanced; no retraining) | **116 of 179** | **17 of 35** | **83 of 91** | 3 (0.7 per hour) |

The E41 rule is not formally adopted yet. Other findings: RF-DETR beats the YOLO base on the unseen DUT set in every
seed; temporal input helps mostly at night; more epochs have not helped, while new data and the decision layer have.
How the detector is trained and scored, with its limitations and threats to validity, is in
[15](15_detector_training_methods_and_findings.md); every run is in [16](16_training_run_log.md).

> [!IMPORTANT]
> **Verification audit, 2026-09-21.** The paper references were rebuilt from scratch after an audit found that most
> arXiv IDs and DOIs in the earlier compendium pointed to unrelated papers or to nothing, and that 10 cited papers did
> not exist. Every reference now in [01](01_research_papers_compendium.md), [06](06_bibliography.bib) and
> [papers_database.json](papers_database.json) was checked against arXiv, Crossref and/or Semantic Scholar.

## Status (December 2026)

* **Running:** the RF-DETR model (`cuas_rf1`) through the same field test, then the E41 rule on its tracks: the fair
  RF-DETR vs YOLO comparison.
* **Next (proposed):** freeze `cuas_v2` (the better detector plus the E41 rule), then **E42**: one large merged
  training set (drones, birds, night, trees) on RF-DETR with temporal input, keeping the FRED and DUT test sets unseen.
* History: [CHANGELOG.md](CHANGELOG.md) (milestones), [16](16_training_run_log.md) (run by run),
  [14](14_build_log_and_experiments.md) (build log), [17](17_design_process_and_lessons_learned.md) (the story,
  including what went wrong and how it was caught).

## Run it

```bash
python -m cuas clip.mp4 --weights best.pt --clf track_clf.pkl --out out.mp4 --events events.jsonl
python -m cuas 0 --weights best.pt --clf track_clf.pkl --show        # camera 0, live; q quits
python -m cuas clip.mp4                                               # motion cueing only: timing, proposals
python -m unittest discover -s tests                                  # tests, no GPU needed
```

Without trained weights, the scene simulator gives an end-to-end run with known ground truth (for testing the
tracker, time to collision and the rules, not for scoring the detector):

```bash
python -m cuas.sim --out sim/approach.avi                             # also writes approach.json, the ground truth
python -m cuas sim/approach.avi --weights blob --out sim/approach_out.mp4
```

The program prints per-stage timing: the numbers that decide what fits on a PC or a Raspberry Pi 5. Setup, the
CUDA environment and the experiment scripts are in [14](14_build_log_and_experiments.md).

## Design at a glance

```mermaid
flowchart LR
    CAM[4K cueing cameras, tilted low<br/>+ PTZ confirmation camera] --> DET[YOLO26s on motion-cued crops<br/>+ periodic full SAHI scan]
    DET --> TRK[ByteTrack / BoT-SORT]
    TRK --> KF[IMM-EKF<br/>bearing, TTC, range ± σ]
    KF --> RULES[Deterministic rules<br/>minimum response]
    KF --> JEV[TypeSafe Jev<br/>advisory: rank, escalate, context]
    RULES --> OP{Human operator}
    JEV --> OP
    OP -->|authorises, where lawful| EFF[Effectors]
```

| Decision | Choice | Where it's argued |
| :--- | :--- | :--- |
| Camera geometry | Case 1 (fixed, ground-to-air) with the long-range camera tilted low, lower edge just above the skyline; horizon (Case 2) later | [08](08_camera_angles_and_operational_pov_selection.md), [13 §2.4](13_system_requirements_and_geometry_budget.md#24-elevation-where-distant-drones-actually-appear) |
| Lens / range | Set by pixels-on-target for the fastest small threat (FPV). Test-field scenario: **4 × 4K cameras at ≤ ~25°** plus a wider upper row. The cueing camera, not the PTZ, sets detection range. Rerun for the real site | [13 §6.1](13_system_requirements_and_geometry_budget.md#61-reference-scenarios) |
| Scope | Independent academic research, detection only (effectors simulated). All four threat tiers analysed, with a 5 s detection-only timeline | [13 §6](13_system_requirements_and_geometry_budget.md#6-decisions) |
| Detector | Ultralytics YOLO26s (STAL for small targets; AGPL-3.0) on motion-cued crops, plus a periodic full SAHI scan (full-frame tiling at 30 FPS doesn't fit on-device) | [07](07_deep_learning_architectures_cnn_transformer_mamba.md), [13 §3.1](13_system_requirements_and_geometry_budget.md#31-compute-what-full-resolution-detection-costs) |
| Kinematics | IMM-EKF; time-to-collision as the primary cue; range treated as coarse | [09](09_monocular_depth_frame_tracking_and_kinematics.md) |
| Decision layer | Rules floor + human authority. **Jev deferred** (sign-up closed; little to add at this scope) | [12](12_typesafe_jev_system_one_c2_threat_engine.md) |
| Drone vs not-drone | The core research focus: detector classes plus track-history features and a calibrated classifier, to reject birds, aircraft and decoys | [14](14_build_log_and_experiments.md) |
| Hardware | 1-2 visible cameras (candidate: Pi HQ camera + 12-25 mm lens), no thermal. Laptop RTX 4060 + Colab for training, Raspberry Pi 5 as capture node | [13 §6](13_system_requirements_and_geometry_budget.md#6-decisions) |
| Framework | PyTorch 2.x in a separate CUDA venv; code in `cuas/` | [14 §3](14_build_log_and_experiments.md#3-setup) |

## Reading order

1. **[13 Requirements & geometry budget](13_system_requirements_and_geometry_budget.md)**: why the lens, not the model, sets warning time.
2. **[08 Camera angles / POV](08_camera_angles_and_operational_pov_selection.md)**: why ground-to-air first.
3. **[07 Architectures](07_deep_learning_architectures_cnn_transformer_mamba.md)**, then **[09 Depth & kinematics](09_monocular_depth_frame_tracking_and_kinematics.md)**: the perception stack.
4. **[12 Jev decision layer](12_typesafe_jev_system_one_c2_threat_engine.md)**: how decisions are made and who authorises what.
5. **[03 Datasets](03_datasets_and_benchmarks_catalog.md)** and **[01 Papers](01_research_papers_compendium.md)**: when you start training.
6. **[11 Deliberations log](11_research_deliberations_and_user_pushback_log.md)**: why earlier positions changed.

## Related projects

* [Drone-to-Drone](https://github.com/JoshChomps/Drone-to-Drone): drones detecting and locating each other from the
  air, sharing state and planning paths. It reuses this project's geometry, detector interface and lessons.

## Repository map

| File | Contents |
| :--- | :--- |
| [01_research_papers_compendium.md](01_research_papers_compendium.md) | **78 verified papers** by modality, each with a project-relevance note, plus an appendix listing what the audit removed |
| [02_github_repositories_and_codebases.md](02_github_repositories_and_codebases.md) | **29 verified repositories** with maturity ratings (maintained / research / hobby / archived) |
| [03_datasets_and_benchmarks_catalog.md](03_datasets_and_benchmarks_catalog.md) | **16 datasets**: real vs synthetic, access route, fit to Case 1, working loaders |
| [04_cuas_defense_systems_and_industry.md](04_cuas_defense_systems_and_industry.md) | Vendors (Anduril, DroneShield, Fortem, Dedrone, D-Fend, …), JIATF-401, battlefield lessons |
| [05_ai_technical_architectures.md](05_ai_technical_architectures.md) | RF, radar (micro-Doppler) and acoustic signal models; tested 1D ResNet; fusion; Jetson deployment |
| [06_bibliography.bib](06_bibliography.bib) | BibTeX for every verified paper. **Generated** from `papers_database.json`; don't edit by hand |
| [07_deep_learning_architectures_cnn_transformer_mamba.md](07_deep_learning_architectures_cnn_transformer_mamba.md) | CNN vs Transformer vs Mamba for tiny targets; YOLO lineage to YOLO26/27; environments |
| [08_camera_angles_and_operational_pov_selection.md](08_camera_angles_and_operational_pov_selection.md) | Ground-to-air vs horizon vs air-to-air vs top-down |
| [09_monocular_depth_frame_tracking_and_kinematics.md](09_monocular_depth_frame_tracking_and_kinematics.md) | Pinhole range and its bias, TTC, ByteTrack/BoT-SORT, IMM-EKF (maths checked numerically) |
| [10_adverse_weather_datasets_and_benchmarks_2026.md](10_adverse_weather_datasets_and_benchmarks_2026.md) | Newest vision benchmarks, fog/rain/low-light physics, metrics |
| [11_research_deliberations_and_user_pushback_log.md](11_research_deliberations_and_user_pushback_log.md) | Decision log: YOLO26, frameworks, Gaussian splatting, Mamba, citation audit, Jev |
| [12_typesafe_jev_system_one_c2_threat_engine.md](12_typesafe_jev_system_one_c2_threat_engine.md) | Jev as an advisory layer: architecture, tested reference code, calibration check |
| [13_system_requirements_and_geometry_budget.md](13_system_requirements_and_geometry_budget.md) | Pixels-on-target, detection range, latency budget, legal scope, decisions and reference site scenarios |
| [14_build_log_and_experiments.md](14_build_log_and_experiments.md) | **What's built, setup, the experiment plan (E1-E9) and results.** Start here for code work |
| [15_detector_training_methods_and_findings.md](15_detector_training_methods_and_findings.md) | **How the detector is trained and evaluated, results, capabilities, limitations, threats to validity, glossary.** Standalone write-up for a supervisor |
| [16_training_run_log.md](16_training_run_log.md) | **Chronological log of every data build, training run, evaluation, crash and fix**, on Colab and the local GPU, with settings, durations and outcomes |
| [17_design_process_and_lessons_learned.md](17_design_process_and_lessons_learned.md) | **The project's story for a supervisor:** timeline, design reasoning, each experiment's question and answer, a catalogue of what went wrong and how it was caught, conclusions and principles |
| [18_hardware_optimisation_and_realtime_latency.md](18_hardware_optimisation_and_realtime_latency.md) | **Field hardware and real-time latency:** the camera's fixed pixel budget (range, field of view, frame rate: pick two), detector tiles/s demand vs Pi 5 / Hailo / Jetson / laptop capacity, glass-to-track latency, optimisation levers, what to measure before buying |
| [19_design_review_parameters_and_novel_directions.md](19_design_review_parameters_and_novel_directions.md) | **Design review (2026-10-01):** code findings and fixes, seed and checkpoint noise, the degradation sweep, system-level results, a verdict on every parameter, novel directions ranked, the PX4/simulation plan, how to run the program |
| [20_field_sessions_own_footage.md](20_field_sessions_own_footage.md) | **Field sessions with our own drones (living plan, 2026-10-05):** why own footage, the checklist, camera setup, the shot list (sync, distance ladder, approach, crossings, manoeuvres, backgrounds, empty sky), distances for a given pixel size, the clip log, what happens to the files, data rules, and the session log |
| `cuas/` | The pipeline package: tiling, motion cueing, detector interface, evaluation, tracker, track features and classifier, rules floor, **the program** (`python -m cuas`), scene simulator, simulated-distance (zoom-out) sets, dataset converters |
| `tests/test_cuas.py` | Tests for `cuas/` (numpy + OpenCV, no GPU): `python -m unittest discover -s tests` |
| `experiments/E1_baseline_detector.ipynb` | Colab notebook for the first training run |
| `experiments/*.py` | Local GPU scripts: E11 evaluation, E12 build / train / evaluate / diagnose, local-vs-Colab reproduction check (14 §2) |
| [papers_database.json](papers_database.json) | **Single source of truth** for references: the 77 papers with bibliographic fields, `verified`, `verified_on` and `abstract_reviewed` |
| [tools/fetch_arxiv_papers.py](tools/fetch_arxiv_papers.py) | arXiv search, with optional merge of *unverified* candidates into the database |
| [tools/build_bibliography.py](tools/build_bibliography.py) | Generates `06_bibliography.bib` from the verified database entries (`--check` to test for drift) |
| [tools/geometry_budget.py](tools/geometry_budget.py) | Camera budget per site: needed range, max lens HFOV, cameras per row, warning time per threat, skyline/elevation limits (doc 13 §6.1) |
| [tools/tidy_runs.py](tools/tidy_runs.py) | Sorts the data folder's `runs` after a Drive download: unpacks the zips, moves each run's reports into `<run>\reports\`, never deletes (`--apply` to act) |
| [tools/check_docs.py](tools/check_docs.py) | Offline checks: every link and `#anchor` resolves, bib in sync, every verified paper cited in 01, Mermaid labels parse |
| [tools/test_tools.py](tools/test_tools.py) | Tests for the four tools (standard library only, no network) |

## Threat spectrum

Approximate figures from open-source reporting. Variants differ widely.

| Tier | Examples | Speed | Guidance / links | Main C-UAS challenge |
| :--- | :--- | :--- | :--- | :--- |
| 1. Micro / mini | DJI Mavic, Autel EVO | up to ~75 km/h | 2.4/5.8 GHz control + video, GNSS | Tiny optical/radar signature; bird confusion |
| 2. FPV strike | 7-10" kamikaze quads | ~100-180 km/h | Analog/digital video links; **fibre-optic tethers** | Seconds of warning; fibre versions are immune to RF detection and jamming |
| 3. Tactical | Lancet, Orlan-10 | ~100-300 km/h (dive) | Encrypted links, GNSS + optical navigation | Stand-off altitude, frequency hopping, decoys |
| 4. Long-range one-way attack | Shahed-136 class | ~150-200 km/h | Inertial + GNSS; often little or no RF uplink in cruise | Mass raids; cost-exchange ratio |
| 5. Swarms | Coordinated multi-UAV | - | Autonomous / mesh | Sensor saturation, operator triage, effector exhaustion |

Tiers 2-4 increasingly fly **RF-silent**. That is the core argument for passive EO/IR detection, and why this project starts there ([04](04_cuas_defense_systems_and_industry.md)).

## Sensor modalities

Ranges are **highly system-dependent**. For cameras they are set by the lens ([13 §2](13_system_requirements_and_geometry_budget.md#2-pixels-on-target-the-constraint-that-dominates-everything)).

| Modality | Principle | Strengths | Weaknesses | Typical AI |
| :--- | :--- | :--- | :--- | :--- |
| **RF (passive)** | Detects control/video-link emissions | Passive; can locate the pilot's transmitter | Blind to RF-silent, autonomous and fibre-guided drones | 1D CNNs on I/Q, spectrogram CNNs ([05 §2.2](05_ai_technical_architectures.md#22-rf-classifier-1d-resnet-on-raw-iq)) |
| **Radar** | Range, Doppler, rotor micro-Doppler | Day/night, weather-tolerant, gives range | Clutter; small RCS; birds without micro-Doppler; emits | STFT/VMD + CNN ([05 §1.2](05_ai_technical_architectures.md#12-radar-micro-doppler)) |
| **EO (visible)** | Appearance and motion | High angular resolution; visual confirmation | Daylight and weather dependent; small drones need narrow lenses to be seen at range | YOLO26 on motion-cued crops + tracker ([13 §3.1](13_system_requirements_and_geometry_budget.md#31-compute-what-full-resolution-detection-costs)) |
| **Thermal (LWIR/MWIR)** | Emitted heat (motors, battery) | Day/night; better than RGB in haze | Cost; thermal crossover; still pixel-limited | Same detectors trained on IR ([03](03_datasets_and_benchmarks_catalog.md)) |
| **Acoustic** | Motor/propeller sound | Cheap, passive, non-line-of-sight | Short range; wind and urban noise | Mel-spectrogram CNN/CRNN + GCC-PHAT bearing ([05 §1.3](05_ai_technical_architectures.md#13-acoustic-direction-of-arrival-doa)) |

## Working with the references

### Search arXiv for new papers
```bash
# Print matches only (nothing is written)
python tools/fetch_arxiv_papers.py --query 'abs:"counter-UAS" AND abs:"deep learning"' --max_results 5

# Also merge them into papers_database.json (tagged "arxiv-auto", verified: false)
python tools/fetch_arxiv_papers.py --query 'abs:"anti-UAV"' --max_results 10 --update_db
```
* Queries use arXiv field prefixes (`all:`, `ti:`, `abs:`, `au:`).
* The tool backs off and retries when arXiv throttles (HTTP 406/429/503), and it never overwrites a database it cannot parse.
* **Auto-fetched entries are candidates, not citations.** They are stored with `"verified": false`, so they never reach the bibliography until someone checks them.
* The tool leaves the database untouched when nothing new was found.

### Adding or verifying a reference
`papers_database.json` is the single source of truth; the `.bib` is generated from it.
1. Confirm the title, authors and identifier on the arXiv abstract page or the publisher page (via doi.org).
2. Add or complete the entry in `papers_database.json`: fill `summary` (paraphrased from the paper's own abstract, never from a secondary summary), set `"verified": true`, and set `verified_on` to today's date.
3. Regenerate the bibliography: `python tools/build_bibliography.py`
4. Write its entry in `01_research_papers_compendium.md`, linking the DOI or arXiv page.
5. Run the checks (next section). They fail if the paper isn't cited in 01 or the `.bib` is stale.

### Maintenance checks
```bash
python tools/check_docs.py
```
Checks that every link and `#anchor` resolves, the bibliography is in sync, and Mermaid labels parse.
```bash
python -m unittest discover -s tools -v
```
Tests the tools themselves (no network needed).
