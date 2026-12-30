# Autonomous Drone Target Tracking

A simulated drone finds a moving car, follows it and recovers when the car
disappears from view. It uses only its onboard camera and depth sensor.

![The drone keeps following the car after it passes behind a tree](results/altitude_fix/demo.gif)

*The car goes behind a tree. The drone predicts where it will come out, then
picks it up again.*

## Results

- **Followed the car to the end** of a 93 second run.
- **1.4 m median error** in the estimated position of the car.
- **Rejected all 31 false detections** and kept 99% of the correct ones.

## The Story: Losing the Car, and Fixing It

### 1. The problem

In the first version, the drone lost the car after about 63 seconds and never
found it again. The car was still in the picture, but YOLO had stopped
detecting it.

### 2. Finding the cause

I measured how often YOLO found the car at each camera angle, over two repeated
runs. An angle of 0° looks straight ahead and 90° looks straight down.

| Camera angle below horizontal | Run A: car found | Run B: car found |
|:---:|---:|---:|
| 20-30° | 77% | 68% |
| 30-40° | 85% | 86% |
| 40-50° | 92% | 95% |
| 50-60° | 52% | 26% |
| 60-70° | 17% | 18% |
| 70-80° | 12% | 7% |

Detection worked best between 30° and 50° and collapsed above that. The drone
was meant to stay 8 m above the car, but it kept climbing past 50 m. The camera
ended up looking down at the roof, and YOLO no longer recognised the car. The
detector was failing, but the cause was the height control.

![Before the fix, height above the car keeps climbing](results/baseline/main_plots/eval_flight_log_2_station.png)

*Before: the height (green) keeps climbing. Grey areas show when the car was
not being detected.*

### 3. The fix

The base motor speed was set slightly too high, which caused the slow climb. I
lowered it from 74 to 71 and raised the target height from 8 m to 20 m, a height
the drone could hold.

![After the fix, height above the car stays steady](results/altitude_fix/main_plots/eval_flight_log_2_station.png)

*After: the height settles close to the 20 m target.*

### 4. Before and after

| Measurement | Before | After |
|---|---:|---:|
| Still tracking at the end | No | Yes |
| Longest gap once tracking starts | 20.7 s | 2.3 s |
| Median height error | 27.0 m | 2.8 m |
| Median position error | 1.73 m | 1.42 m |

Each column is one run, so small differences should be read with care.

## How It Works

1. **Detect:** YOLOv8n looks for the car in the camera image.
2. **Filter:** detections too far from the predicted position are rejected.
3. **Predict:** a Kalman filter estimates the position and speed of the car,
   which carries the drone through short gaps.
4. **Plan:** the drone aims for a point behind and above the car. If the car is
   lost, it predicts, then searches, then flies home.
5. **Control:** PID controllers turn that target into four propeller speeds.
6. **Check:** a safety layer checks every motor command before it is sent.

The true position of the car is used only to aim the camera on the first frame
and to measure the results. It is never used for tracking or control.

The equations, all measurements and every plot are in
[docs/details.md](docs/details.md).

## Run It

Built with Python, YOLOv8n, OpenCV and the Webots simulator.

```bash
pip install -r requirements.txt

# Run the 55 unit tests (Webots not needed)
PYTHONPATH=src python tests/test_drone_tracker.py

# Rebuild the plots and results from the saved flight
python evaluation/evaluate.py results/altitude_fix/raw/flight_log.csv.gz
```

To fly it, install Webots and set it to use the same Python environment. Then
use `src/drone_tracker.py` as the drone controller and `webots/car_mover.py` as
the supervisor that moves the car.

## Known Limitations

- **Following distance:** the drone falls back to about 50 m early in the flight,
  then settles about 21 m from the car instead of the 12 m requested. I have not
  found the cause yet.
- **Height of the car:** the depth reading sometimes picks up a surface behind
  the car, so its estimated position briefly jumps by up to 25 m.
- **Motion model:** the filter assumes the car moves in a straight line, but it
  drives in a circle.
- **Speed:** the simulation runs at about a quarter of real time.
