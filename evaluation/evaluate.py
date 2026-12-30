"""
Drone Tracking Evaluation

Turns flight logs into ten plots each and one summary table. The true car
position comes from the simulator and is never seen by the controller.
"""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")  # save plots without opening windows

# Requested position relative to the car, as set for the logged run [m]
FOLLOW_BACK_M = 12.0
FOLLOW_UP_M = 20.0
# Camera image size [px]
FRAME_W, FRAME_H = 400, 240
# Mission states, numbered as in drone_tracker.py
STATE_NAMES = {1: "STARTING", 2: "FOLLOWING", 3: "GUESSING",
               4: "SEARCHING", 5: "GOING_HOME"}
LOST_STATES = (3, 4)        # shaded on the plots
# Thresholds tried when suggesting DETECT_CONF
TRY_CONF = np.arange(0.02, 0.96, 0.01)
# Viewing angle bins [degrees]
ANGLE_BINS = np.arange(0.0, 95.0, 10.0)
# Time window shown in plot 7 [s]
WINDOW_FROM, WINDOW_TO = 55.0, 70.0
# Smallest error shown, since a log axis cannot show zero [m]
FLOOR_M = 0.05

# Lift settings copied from drone_tracker.py, used only in plot 10
BASE_LIFT = 71.0
LIFT_OFFSET = 0.6
LIFT_GAIN = 3.0
LIFT_DAMP = 0.3

# Columns read from the flight log
WANTED = ("time_s", "dt_s", "state", "saw_it", "took", "conf",
          "detect_ms", "wall_s",
          "me_x_m", "me_y_m", "me_z_m",
          "thing_x_m", "thing_y_m", "thing_z_m", "doubt_m",
          "raw_x_m", "raw_y_m", "raw_z_m",
          "true_x_m", "true_y_m", "true_z_m",
          "goal_x_m", "goal_y_m", "goal_z_m", "mean_motor",
          "centre_u_px", "centre_v_px", "on_car")


def load(path):
    """Load a flight log, filling any missing column with nan.

    Args:
        path: flight log, .csv or .csv.gz

    Returns:
        dict of column arrays, plus the missing and empty column names
    """
    rows = np.genfromtxt(path, delimiter=",", names=True)
    have = set(rows.dtype.names or ())
    out = {}
    for name in WANTED:
        out[name] = (np.asarray(rows[name], dtype=float) if name in have
                     else np.full(len(rows), np.nan))
    out["_missing"] = [n for n in WANTED if n not in have]
    # Columns that exist but hold no data
    out["_empty"] = [n for n in WANTED
                     if n in have and not np.isfinite(out[n]).any()]
    out["_name"] = os.path.splitext(os.path.basename(path))[0]
    out["_steps"] = len(rows)
    return out


def _spans(time_s, flag):
    """Return the (start, end) times of each run of True in flag."""
    spans, start = [], None
    for i, on in enumerate(flag):
        if on and start is None:
            start = time_s[i]
        elif not on and start is not None:
            spans.append((start, time_s[i]))
            start = None
    if start is not None:
        spans.append((start, time_s[-1]))
    return spans


def _shade_lost(ax, d):
    lost = np.isin(d["state"], LOST_STATES)
    for a, b in _spans(d["time_s"], lost):
        ax.axvspan(a, b, color="0.85", zorder=0)


def plot_positions(d, out):
    """Plot 1: true, measured and estimated position on each axis."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for ax, axis in zip(axes, "xyz"):
        _shade_lost(ax, d)
        ax.plot(d["time_s"], d[f"true_{axis}_m"], lw=2.2, color="tab:orange",
                label="true")
        # Dots, because the detector runs only every fourth step
        ax.plot(d["time_s"], d[f"raw_{axis}_m"], ".", ms=3.0,
                color="tab:green", label="measured (sensor)")
        ax.plot(d["time_s"], d[f"thing_{axis}_m"], lw=1.3, color="tab:blue",
                label="Kalman estimate")
        ax.set_ylabel(f"{axis}  (m)")
        ax.grid(alpha=0.3)
    axes[0].set_title(f"{d['_name']}  -  where the car really was, where it "
                      f"was measured, where it was believed to be")
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[-1].set_xlabel("simulation time (s)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_station(d, out):
    """Plot 2: follow distance and height against the requested values."""
    flat = np.hypot(d["me_x_m"] - d["true_x_m"], d["me_y_m"] - d["true_y_m"])
    high = d["me_z_m"] - d["true_z_m"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    _shade_lost(axes[0], d)
    axes[0].plot(d["time_s"], flat, color="tab:blue")
    axes[0].axhline(FOLLOW_BACK_M, ls="--", color="0.4",
                    label=f"asked for {FOLLOW_BACK_M:.0f} m")
    axes[0].set_ylabel("flat distance to car (m)")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(alpha=0.3)
    _shade_lost(axes[1], d)
    axes[1].plot(d["time_s"], high, color="tab:green")
    axes[1].axhline(FOLLOW_UP_M, ls="--", color="0.4",
                    label=f"asked for {FOLLOW_UP_M:.0f} m")
    axes[1].set_ylabel("height above car (m)")
    axes[1].set_xlabel("simulation time (s)")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(alpha=0.3)
    axes[0].set_title(f"{d['_name']}  -  holding station on the car")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_centring(d, out):
    """Plot 3: car offset from the image centre, and detection times."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, 1]})
    for ax, key, half, what in ((axes[0], "centre_u_px", FRAME_W / 2.0,
                                 "sideways, off centre (px)"),
                                (axes[1], "centre_v_px", FRAME_H / 2.0,
                                 "up and down, off centre (px)")):
        _shade_lost(ax, d)
        ax.plot(d["time_s"], d[key], ".", ms=2.5, color="tab:purple")
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.axhline(half, ls="--", color="tab:red", label="edge of frame")
        ax.axhline(-half, ls="--", color="tab:red")
        ax.set_ylabel(what)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(alpha=0.3)
    fired = np.isfinite(d["conf"]) & (d["conf"] > 0)
    took = d["took"] > 0
    axes[2].plot(d["time_s"][fired], np.full(fired.sum(), 1.0), "|",
                 ms=8, color="tab:orange", label="detected")
    axes[2].plot(d["time_s"][took], np.full(took.sum(), 0.6), "|",
                 ms=8, color="tab:green", label="measure accepted")
    axes[2].set_ylim(0.3, 1.3)
    axes[2].set_yticks([])
    axes[2].set_xlabel("simulation time (s)")
    axes[2].legend(loc="upper right", ncol=2, fontsize=9)
    axes[0].set_title(f"{d['_name']}  -  keeping the car in the picture")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_cost(d, out):
    """Plot 4: detector time and simulation speed against real time."""
    ran = np.isfinite(d["detect_ms"]) & (d["detect_ms"] > 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if ran.any():
        axes[0].hist(d["detect_ms"][ran], bins=40, color="tab:orange")
        axes[0].axvline(float(np.median(d["detect_ms"][ran])), ls="--",
                        color="0.2",
                        label=f"median {np.median(d['detect_ms'][ran]):.0f} ms")
        axes[0].legend(fontsize=9)
    else:
        axes[0].text(0.5, 0.5, "no detect_ms in this log", ha="center")
    axes[0].set_xlabel("detector time (ms)")
    axes[0].set_ylabel("frames")
    axes[0].grid(alpha=0.3)
    good = np.isfinite(d["wall_s"])
    if good.sum() > 20:
        # Rolling rate, so short stalls stay visible
        win = max(10, good.sum() // 60)
        sim = d["time_s"][good]
        wall = d["wall_s"][good]
        rate = ((sim[win:] - sim[:-win]) / np.maximum(wall[win:] - wall[:-win],
                                                     1e-9))
        axes[1].plot(sim[win:], rate, color="tab:blue")
        axes[1].axhline(1.0, ls="--", color="0.4", label="real time")
        axes[1].legend(fontsize=9)
        axes[1].set_ylim(bottom=0)
    else:
        axes[1].text(0.5, 0.5, "no wall_s in this log", ha="center")
    axes[1].set_xlabel("simulation time (s)")
    axes[1].set_ylabel("sim seconds per real second")
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"{d['_name']}  -  what it cost to run")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def pick_conf(conf, on_car):
    """Suggest a DETECT_CONF value from the recorded detections.

    Args:
        conf: detector confidence of each box
        on_car: 1 if the box is on the true car, else 0

    Returns:
        dict with best_j (best split by Youden's J) and no_junk (lowest
        threshold that rejects every false box), or None if a class is empty
    """
    good = conf[on_car > 0.5]
    bad = conf[on_car <= 0.5]
    if not good.size or not bad.size:
        return None
    keep_good = np.array([(good >= t).mean() for t in TRY_CONF])
    keep_bad = np.array([(bad >= t).mean() for t in TRY_CONF])
    best_j = float(TRY_CONF[int(np.argmax(keep_good - keep_bad))])
    clean = TRY_CONF[keep_bad <= 0.0]
    no_junk = float(clean[0]) if clean.size else float("nan")
    return {"best_j": best_j, "no_junk": no_junk,
            "kept_at_j": float(keep_good[int(np.argmax(keep_good - keep_bad))]),
            "good": good, "bad": bad}


def load_detections(path):
    """Load detections.csv, which has one row per box before gating.

    Returns None if the file is missing or empty.
    """
    if not os.path.exists(path):
        return None
    rows = np.genfromtxt(path, delimiter=",", names=True)
    if rows.size == 0:
        return None
    return {k: np.atleast_1d(np.asarray(rows[k], dtype=float))
            for k in rows.dtype.names}


def gate_scores(det):
    """Score the gate against the true car position.

    Returns:
        precision: accepted boxes that were on the car [%]
        recall: boxes on the car that were accepted [%]
        false accept: wrong boxes that were accepted [%]
    """
    if det is None:
        return None
    good = np.isfinite(det["on_car"])
    chosen = (det["chosen"] > 0.5) & good
    on = (det["on_car"] > 0.5) & good
    off = good & ~on
    kept_right = float((chosen & on).sum())
    return {
        "gate prec %": (100.0 * kept_right / chosen.sum()
                        if chosen.any() else float("nan")),
        "gate recall %": (100.0 * kept_right / on.sum()
                          if on.any() else float("nan")),
        "false accept %": (100.0 * float((chosen & off).sum()) / off.sum()
                           if off.any() else float("nan")),
    }


def plot_conf(det, name, out):
    """Plot 5: confidence of true and false boxes, to choose DETECT_CONF.

    Record the log with DETECT_CONF near zero, or low scores will be missing.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if det is None:
        axes[0].text(0.5, 0.5, "no detections.csv beside this log",
                     ha="center", va="center")
        axes[0].axis("off")
        axes[1].axis("off")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        return None
    conf, on, t = det["conf"], det["on_car"], det["time_s"]
    chosen = det["chosen"] > 0.5
    have = np.isfinite(on) & np.isfinite(conf)
    conf, on, t, chosen = conf[have], on[have], t[have], chosen[have]
    good, bad = conf[on > 0.5], conf[on <= 0.5]
    bins = np.linspace(0, 1, 41)
    axes[0].hist(bad, bins=bins, color="tab:red", alpha=0.65,
                 label=f"not the car  (n={bad.size})")
    axes[0].hist(good, bins=bins, color="tab:green", alpha=0.65,
                 label=f"the car  (n={good.size})")
    said = pick_conf(conf, on)
    if said:
        axes[0].axvline(said["best_j"], ls="--", color="0.2",
                        label=f"best split {said['best_j']:.2f}")
        if said["no_junk"] == said["no_junk"]:
            axes[0].axvline(said["no_junk"], ls=":", color="0.2",
                            label=f"no junk above {said['no_junk']:.2f}")
    axes[0].set_xlabel("detector confidence")
    axes[0].set_ylabel("detections offered")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].plot(t[on <= 0.5], conf[on <= 0.5], ".", ms=3, color="tab:red",
                 label="not the car")
    axes[1].plot(t[on > 0.5], conf[on > 0.5], ".", ms=3, color="tab:green",
                 label="the car")
    # Ring the boxes that the gate accepted
    axes[1].plot(t[chosen], conf[chosen], "o", ms=6, mfc="none",
                 mec="0.2", mew=0.7, label="gate kept it")
    if said:
        axes[1].axhline(said["best_j"], ls="--", color="0.2")
    axes[1].set_xlabel("simulation time (s)")
    axes[1].set_ylabel("detector confidence")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"{name}  -  choosing DETECT_CONF from every box offered")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return said


def view_angle(d):
    """Return the angle of the true car below horizontal [degrees].

    0 is straight ahead and 90 is straight down.
    """
    flat = np.hypot(d["me_x_m"] - d["true_x_m"], d["me_y_m"] - d["true_y_m"])
    high = d["me_z_m"] - d["true_z_m"]
    return np.degrees(np.arctan2(high, np.maximum(flat, 0.1)))


def angle_at(d, times):
    """Interpolate the viewing angle [degrees] at the given times [s]."""
    ang = view_angle(d)
    good = np.isfinite(ang) & np.isfinite(d["time_s"])
    if not good.any():
        return np.full(len(times), np.nan)
    return np.interp(times, d["time_s"][good], ang[good])


def plot_recall_by_angle(d, det, out):
    """Plot 6: share of detector steps that found the car, by angle.

    Not strict recall, because steps with the car out of frame count as misses.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ran = np.isfinite(d["detect_ms"]) & (d["detect_ms"] > 0)
    if det is None or not ran.any():
        ax.text(0.5, 0.5, "needs detections.csv and detect_ms", ha="center")
        ax.axis("off")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        return
    # Detector steps with at least one box on the car
    hit_times = set(np.round(det["time_s"][det["on_car"] > 0.5], 4).tolist())
    t_ran = np.round(d["time_s"][ran], 4)
    found = np.array([t in hit_times for t in t_ran])
    ang = view_angle(d)[ran]
    middles, rates, counts = [], [], []
    for lo, hi in zip(ANGLE_BINS[:-1], ANGLE_BINS[1:]):
        inside = np.isfinite(ang) & (ang >= lo) & (ang < hi)
        if inside.sum() < 5:        # too few samples
            continue
        middles.append((lo + hi) / 2.0)
        rates.append(100.0 * found[inside].mean())
        counts.append(int(inside.sum()))
    ax.bar(middles, rates, width=8.0, color="tab:blue")
    for x, y, n in zip(middles, rates, counts):
        ax.text(x, y + 1.5, f"n={n}", ha="center", fontsize=8, color="0.3")
    ax.set_xlabel("viewing angle below horizontal (degrees)")
    ax.set_ylabel("steps that found the car (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"{d['_name']}  -  does the detector fail as the view "
                 f"goes overhead?")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_window(d, det, out):
    """Plot 7: angle, detections and state between WINDOW_FROM and WINDOW_TO."""
    keep = (d["time_s"] >= WINDOW_FROM) & (d["time_s"] <= WINDOW_TO)
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 1]})
    ang = view_angle(d)
    axes[0].plot(d["time_s"][keep], ang[keep], color="tab:blue")
    # Green: side view, like the training images. Red: near overhead
    axes[0].axhspan(0, 45, color="tab:green", alpha=0.10)
    axes[0].axhspan(60, 90, color="tab:red", alpha=0.10)
    axes[0].axhline(45, ls="--", color="0.4", lw=0.9)
    axes[0].axhline(60, ls="--", color="0.4", lw=0.9)
    axes[0].set_ylabel("viewing angle (deg)")
    axes[0].set_ylim(0, 95)
    axes[0].grid(alpha=0.3)
    if det is not None:
        inside = (det["time_s"] >= WINDOW_FROM) & (det["time_s"] <= WINDOW_TO)
        on = inside & (det["on_car"] > 0.5)
        acc = on & (det["chosen"] > 0.5)
        axes[1].plot(det["time_s"][on], np.full(on.sum(), 1.0), "|", ms=10,
                     color="tab:green", label="car offered")
        axes[1].plot(det["time_s"][acc], np.full(acc.sum(), 0.6), "|", ms=10,
                     color="tab:blue", label="gate accepted")
    axes[1].set_ylim(0.3, 1.3)
    axes[1].set_yticks([])
    axes[1].legend(loc="upper right", ncol=2, fontsize=9)
    axes[2].step(d["time_s"][keep], d["state"][keep], where="post",
                 color="tab:purple")
    axes[2].set_yticks(sorted(STATE_NAMES))
    axes[2].set_yticklabels([STATE_NAMES[k] for k in sorted(STATE_NAMES)],
                            fontsize=8)
    axes[2].set_xlabel("simulation time (s)")
    axes[2].grid(alpha=0.3)
    axes[0].set_xlim(WINDOW_FROM, WINDOW_TO)
    axes[0].set_title(f"{d['_name']}  -  what happened between "
                      f"{WINDOW_FROM:.0f} and {WINDOW_TO:.0f} s")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_conf_by_angle(d, det, out):
    """Plot 8: detector confidence against viewing angle."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if det is None:
        ax.text(0.5, 0.5, "needs detections.csv", ha="center")
        ax.axis("off")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        return
    ang = angle_at(d, det["time_s"])
    good = np.isfinite(ang) & np.isfinite(det["conf"])
    on = good & (det["on_car"] > 0.5)
    off = good & ~(det["on_car"] > 0.5)
    ax.plot(ang[off], det["conf"][off], ".", ms=3, color="tab:red",
            label="not the car")
    ax.plot(ang[on], det["conf"][on], ".", ms=3, color="tab:green",
            label="the car")
    # Median confidence on the car in each angle bin
    middles, mids = [], []
    for lo, hi in zip(ANGLE_BINS[:-1], ANGLE_BINS[1:]):
        inside = on & (ang >= lo) & (ang < hi)
        if inside.sum() < 5:
            continue
        middles.append((lo + hi) / 2.0)
        mids.append(float(np.median(det["conf"][inside])))
    if middles:
        ax.plot(middles, mids, "-o", color="0.2", lw=1.6, ms=5,
                label="median on the car")
    ax.set_xlabel("viewing angle below horizontal (degrees)")
    ax.set_ylabel("detector confidence")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title(f"{d['_name']}  -  confidence against viewing angle")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_error(d, out):
    """Plot 9: position error over time, with the final gap shaded."""
    err = np.linalg.norm(
        np.column_stack([d[f"thing_{a}_m"] - d[f"true_{a}_m"] for a in "xyz"]),
        axis=1)
    took = d["took"] > 0
    fig, ax = plt.subplots(figsize=(11, 4.5))
    # Log scale shows both the tracking error and the final loss
    ax.plot(d["time_s"], np.maximum(err, FLOOR_M), color="tab:blue", lw=1.3,
            label="|Kalman estimate - true|")
    ax.set_yscale("log")
    ax.set_ylim(bottom=FLOOR_M)
    # Mark accepted measurements along the bottom of the plot
    on_axis = ax.get_xaxis_transform()
    ax.plot(d["time_s"][took], np.full(took.sum(), 0.03), "|", ms=14, mew=1.4,
            color="tab:green", transform=on_axis, clip_on=False,
            label="measure accepted")
    # Shade the final stretch with no accepted measurement
    if took.any():
        last = int(np.flatnonzero(took)[-1])
        began, ended = d["time_s"][last], d["time_s"][-1]
        if ended - began > 0.5:
            ax.axvspan(began, ended, color="tab:red", alpha=0.10)
            ax.annotate(f"{max(err[last], FLOOR_M):.1f} m",
                        (began, max(err[last], FLOOR_M)),
                        textcoords="offset points", xytext=(-4, 8),
                        ha="right", fontsize=9, color="0.2")
            if np.isfinite(err[-1]):
                ax.annotate(f"{max(err[-1], FLOOR_M):.1f} m",
                            (ended, max(err[-1], FLOOR_M)),
                            textcoords="offset points", xytext=(-4, 8),
                            ha="right", fontsize=9, color="tab:red")
            ax.text((began + ended) / 2.0, 0.93,
                    f"no accepted measure for {ended - began:.1f} s",
                    transform=on_axis, ha="center", fontsize=9,
                    color="tab:red")
    ax.set_xlabel("simulation time (s)")
    ax.set_ylabel("position error (m), log scale")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.set_title(f"{d['_name']}  -  the estimate is accurate while it is fed")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def reconstructed_vertical_speed(d):
    """Rebuild the vertical speed estimate used by the controller [m/s]."""
    z = d["me_z_m"]
    dt = d["dt_s"]
    speed = np.full(len(z), np.nan)
    if not len(z):
        return speed

    filtered = 0.0
    speed[0] = filtered
    for i in range(1, len(z)):
        if (not np.isfinite(z[i]) or not np.isfinite(z[i - 1])
                or not np.isfinite(dt[i]) or dt[i] <= 1e-6):
            speed[i] = filtered
            continue
        raw = (z[i] - z[i - 1]) / dt[i]
        filtered = 0.7 * filtered + 0.3 * raw
        speed[i] = filtered
    return speed


def plot_lift_diagnosis(d, out):
    """Plot 10: altitude, vertical speed, lift terms and motor speed."""
    time_s = d["time_s"]
    altitude = d["me_z_m"]
    goal_altitude = d["goal_z_m"]
    height_gap = goal_altitude - altitude
    vertical_speed = reconstructed_vertical_speed(d)

    height_term = LIFT_GAIN * np.clip(
        height_gap + LIFT_OFFSET, -1.0, 1.0) ** 3
    damping_term = -LIFT_DAMP * vertical_speed
    lift_push = height_term + damping_term
    controller_base = BASE_LIFT + lift_push
    sent_mean = d["mean_motor"]

    fig, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=True)

    axes[0].plot(time_s, altitude, label="drone altitude")
    axes[0].plot(time_s, goal_altitude, "--", label="goal altitude")
    axes[0].set_ylabel("altitude (m)")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].plot(time_s, height_gap)
    axes[1].axhline(0.0, ls="--", color="0.4")
    axes[1].set_ylabel("height gap (m)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(time_s, vertical_speed)
    axes[2].axhline(0.0, ls="--", color="0.4")
    axes[2].set_ylabel("vertical speed\n(m/s)")
    axes[2].grid(alpha=0.3)

    axes[3].plot(time_s, height_term, label="height term")
    axes[3].plot(time_s, damping_term, label="damping term")
    axes[3].plot(time_s, lift_push, lw=1.8, label="net lift_push")
    axes[3].axhline(0.0, ls="--", color="0.4")
    axes[3].set_ylabel("lift change")
    axes[3].legend(loc="upper right", ncol=3, fontsize=9)
    axes[3].grid(alpha=0.3)

    axes[4].plot(time_s, controller_base, label="BASE_LIFT + lift_push")
    axes[4].plot(time_s, sent_mean, label="mean motor after safety")
    axes[4].axhline(BASE_LIFT, ls="--", color="0.4",
                    label=f"BASE_LIFT = {BASE_LIFT:.1f}")
    axes[4].set_ylabel("motor speed")
    axes[4].set_xlabel("simulation time (s)")
    axes[4].legend(loc="upper right", ncol=3, fontsize=9)
    axes[4].grid(alpha=0.3)

    axes[0].set_title(
        f"{d['_name']}  -  altitude and lift calculation through time")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def summarise(d, det=None):
    """Return one summary row for a run, using medians and 95th percentiles."""
    est_err = np.linalg.norm(
        np.column_stack([d[f"thing_{a}_m"] - d[f"true_{a}_m"] for a in "xyz"]),
        axis=1)
    raw_err = np.linalg.norm(
        np.column_stack([d[f"raw_{a}_m"] - d[f"true_{a}_m"] for a in "xyz"]),
        axis=1)
    flat = np.hypot(d["me_x_m"] - d["true_x_m"], d["me_y_m"] - d["true_y_m"])
    high = d["me_z_m"] - d["true_z_m"]
    off = np.hypot(d["centre_u_px"], d["centre_v_px"])
    took = d["took"] > 0
    fired = np.isfinite(d["conf"]) & (d["conf"] > 0)
    ran = np.isfinite(d["detect_ms"]) & (d["detect_ms"] > 0)
    on = d["on_car"]
    labelled = np.isfinite(on) & fired

    # Longest time without an accepted measurement [s]
    worst = 0.0
    if len(d["time_s"]) > 1:
        for a, b in _spans(d["time_s"], ~took):
            worst = max(worst, b - a)

    def q(values, p):
        values = values[np.isfinite(values)]
        return float(np.percentile(values, p)) if values.size else float("nan")

    row = {
        "run": d["_name"],
        "seconds": float(np.nanmax(d["time_s"]) - np.nanmin(d["time_s"])),
        "detect %": 100.0 * fired.sum() / max(d["_steps"], 1),
        "on car %": (100.0 * on[labelled].mean() if labelled.any()
                     else float("nan")),
        "accepted %": 100.0 * took.sum() / max(d["_steps"], 1),
        "est err p50": q(est_err, 50),
        "est err p95": q(est_err, 95),
        "meas err p50": q(raw_err, 50),
        "follow err p50": q(np.abs(flat - FOLLOW_BACK_M), 50),
        "height err p50": q(np.abs(high - FOLLOW_UP_M), 50),
        "off centre p95": q(off, 95),
        "conf p50": q(d["conf"][fired], 50),
        "detect ms p50": q(d["detect_ms"][ran], 50),
        "worst gap s": worst,
    }
    # Use nan when there is no detections file, to keep columns the same
    row.update(gate_scores(det) or
               {"gate prec %": float("nan"), "gate recall %": float("nan"),
                "false accept %": float("nan")})
    return row


def show_table(rows):
    keys = list(rows[0].keys())
    width = {k: max(len(k), *(len(_fmt(r[k])) for r in rows)) for k in keys}
    line = "  ".join(k.rjust(width[k]) for k in keys)
    print("\n" + line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(_fmt(r[k]).rjust(width[k]) for k in keys))


def _fmt(value):
    if isinstance(value, str):
        return value
    if value != value:          # nan
        return "-"
    return f"{value:.1f}"


def main():
    paths = sys.argv[1:] or ["flight_log.csv"]
    rows = []
    for path in paths:
        if not os.path.exists(path):
            print(f"no such log: {path}")
            continue
        d = load(path)
        if d["_missing"]:
            print(f"{path}: missing columns, filled with nan: "
                  f"{', '.join(d['_missing'])}")
        if d["_empty"]:
            print(f"{path}: columns present but entirely nan: "
                  f"{', '.join(d['_empty'])}")
        stem = f"eval_{d['_name']}"
        plot_positions(d, f"{stem}_1_positions.png")
        plot_station(d, f"{stem}_2_station.png")
        plot_centring(d, f"{stem}_3_centring.png")
        plot_cost(d, f"{stem}_4_cost.png")
        # Look beside the log first, then in the current folder
        beside = os.path.dirname(path)
        det = (load_detections(os.path.join(beside,
                                            f"{d['_name']}_detections.csv"))
               or load_detections(os.path.join(beside, "detections.csv"))
               or load_detections(f"{d['_name']}_detections.csv")
               or load_detections("detections.csv"))
        said = plot_conf(det, d["_name"], f"{stem}_5_confidence.png")
        plot_recall_by_angle(d, det, f"{stem}_6_recall_by_angle.png")
        plot_window(d, det, f"{stem}_7_window.png")
        plot_conf_by_angle(d, det, f"{stem}_8_conf_by_angle.png")
        plot_error(d, f"{stem}_9_error.png")
        plot_lift_diagnosis(d, f"{stem}_10_lift_diagnosis.png")
        print(f"{path}: wrote {stem}_1..10.png")
        if said:
            print(f"  DETECT_CONF: best split {said['best_j']:.2f} "
                  f"(keeps {100 * said['kept_at_j']:.0f}% of the car), "
                  f"no junk above {said['no_junk']:.2f}")
        elif det is None:
            print("  no detections.csv, so plot 5 is empty. Fly once with "
                  "DETECT_CONF = 0.01 and it will be written beside the log.")
        gate = gate_scores(det)
        if gate:
            print(f"  gate: kept the car {gate['gate recall %']:.0f}% of the "
                  f"time it was offered, was right {gate['gate prec %']:.0f}% "
                  f"of the time it accepted, "
                  f"let through {gate['false accept %']:.0f}% of the junk")
        rows.append(summarise(d, det))
    if not rows:
        return
    show_table(rows)
    keys = list(rows[0].keys())
    with open("eval_summary.csv", "w") as handle:
        handle.write(",".join(keys) + "\n")
        for r in rows:
            handle.write(",".join(str(r[k]) for k in keys) + "\n")
    print("\nwrote eval_summary.csv")


if __name__ == "__main__":
    main()