# Vision-Based Autonomous Driving Car

**26th China Robotics & AI Competition (2024) — National 2nd Prize** · top 25% of 60 teams

Team captain of a 3-person team · Deployed on **NVIDIA Jetson**

An autonomous model car that follows lanes with a CNN steering model and reacts to traffic signs and lights detected by YOLOv5. Two perception processes run in parallel so sign detection never blocks steering.

## System architecture

```mermaid
flowchart LR
    LC[Lane camera] --> HSV[HSV lane mask<br/>120×120] --> CNN[CNN steering regressor<br/>PaddlePaddle]
    SC[Sign camera] --> YOLO[YOLOv5 detector<br/>conf ≥ 0.80] --> RULES[Rule-based<br/>speed / stop logic]
    RULES -- multiprocessing queue --> CTRL
    CNN --> CTRL[Vehicle control<br/>steering + speed]
    CTRL -- serial --> CHASSIS[Chassis controller]
```

## Pipeline

| Stage | Script | What it does |
| --- | --- | --- |
| 1. Data collection | `Data_Coll.py` | Drive the car with a joystick (`/dev/input/js0`); saves each camera frame with its steering angle as a training pair |
| 2. Dataset split | `Create_Data_Liet.py` | Builds `train.list` / `test.list` |
| 3. Annotation | external tool ([labelImg](https://github.com/HumanSignal/labelImg)) | Bounding-box labelling of traffic signs for YOLOv5 |
| 4. Training | `Train_Model.py` | CNN steering regressor in PaddlePaddle — 3×120×120 input, MSE loss, Adam (lr 1e-3), batch 32, 60 epochs; keeps the model with the lowest test loss |
| 5. Inference | `Auto_Driver.py` | Runs lane following and sign detection as two processes and sends commands to the chassis over serial |

## Results

- **Over 95% traffic-sign recognition accuracy** in testing
- Recognised elements: speed limits, pedestrian crossings, traffic lights, warning signs, lane-change and turn signs
- National 2nd Prize, ranked in the top 25% of 60 teams

## Tech stack

Python · PaddlePaddle · PyTorch / YOLOv5 · OpenCV · Python multiprocessing · Linux · NVIDIA Jetson · serial communication

## Known limitations

Looking back at the competition code, these are what I would change:

- **Inference runs on the CPU.** YOLOv5 uses `select_device('cpu')` and the lane CNN uses `fluid.CPUPlace()`, so the Jetson GPU is unused. CUDA or TensorRT would raise the frame rate considerably.
- **Blocking call in the control loop.** The pedestrian-crossing stop uses `time.sleep(1.2)`; steering is frozen and camera frames queue up meanwhile. A timestamp-based state machine would avoid this.
- **Event-log I/O grows with the run.** Each detection reads and rewrites the whole `event_log.json`; appending JSON Lines would keep it constant-time.
- **Hand-tuned distance thresholds.** Sign distance is judged by fixed bounding-box areas, which need re-calibrating for a different camera or mounting height.
- Uses PaddlePaddle's legacy `fluid` static-graph API.

## Note

This repository archives the main source code from the competition. Some helper modules, the training data and model weights are not included, so it is not runnable on its own. A Chinese overview of the scripts is in [README_zh.md](README_zh.md).
