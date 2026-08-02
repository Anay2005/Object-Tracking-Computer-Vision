"""Turn flight logs into ten plots and one table.

WHAT THIS IS FOR
    The controller cannot mark its own homework. It can say a measure
    was accepted and an estimate was made, and those numbers look
    identical whether the box was round the car or round a house. Only
    the truth from the simulator settles it, and the truth must never
    reach the controller.

    So: the Supervisor writes the car's real position into the LOG only.
    Nothing in drone_tracker.py reads it. That separation is the whole
    reason these numbers mean anything, and it is worth saying out loud
    in any write up.

WHAT IT DRAWS
    1  true position against measured against Kalman estimate
    2  follow distance and height error against what was asked for
    3  how far off centre the box sat, and when the detector fired
    4  detector time and how fast the simulation actually ran
    5  what the detector scored on the car against what it scored on
       everything else, which is how DETECT_CONF gets chosen
    6  how often the car was found, bucketed by viewing angle
    7  one stretch frame by frame: angle, boxes offered, boxes accepted,
       and the state, so the ORDER of a failure can be read off
    8  confidence against viewing angle, which sags before 6 falls over
    9  how far the estimate was from the truth, against time, with the
       accepted measures marked and the final gap shaded
    10 altitude, vertical speed, lift terms, and motor command against time
    plus a summary table across every log given, for comparing runs.

WHY THE VIEWING ANGLE KEEPS APPEARING
    A car photographed from the side is what COCO was trained on. A car
    seen from straight above is a roof, and the detector has almost
    never met one. So the angle between the drone and the car predicts
    detection better than range does, and plots 6, 7 and 8 exist to
    show that rather than assert it.

HOW TO RUN
    python evaluate.py flight_log.csv
    python evaluate.py baseline.csv yolo.csv windy.csv

    One set of plots per log, named after it. One table across all of
    them, printed and written to eval_summary.csv.

CHOOSING DETECT_CONF
    Plot 5 only means something if the log was NOT censored. A run made
    with DETECT_CONF at 0.25 never records anything below 0.25, so the
    histogram of junk is missing exactly the part you need to see. Make
    one run with DETECT_CONF = 0.01, plot it, then set the threshold
    from where the two humps stop overlapping.

WHAT THE LOG MUST CONTAIN
    The columns are listed in WANTED below. Anything missing is filled
    with nan and the plot that needed it says so rather than lying. The
    header written by Telemetry.save has to match these names.
"""
import os
import sys

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")          # write files, do not open windows
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib is not installed for this python:")
    print("   ", sys.executable)
    print(f'    uv pip install --python "{sys.executable}" matplotlib')
    raise SystemExit(1)

# CONSTANT: what the drone was asked to do, so the plots can draw the
# line it was aiming at rather than leaving the reader to guess.
FOLLOW_BACK_M = 12.0
FOLLOW_UP_M = 20.0
# CONSTANT: the picture size, for turning a box centre into an offset
# from the middle of the frame.
FRAME_W, FRAME_H = 400, 240
# CONSTANT: State enum values, in the order auto() hands them out.
STATE_NAMES = {1: "STARTING", 2: "FOLLOWING", 3: "GUESSING",
               4: "SEARCHING", 5: "GOING_HOME"}
LOST_STATES = (3, 4)        # shaded on the plots as "not seeing it"
# CONSTANT: thresholds tried when suggesting a value for DETECT_CONF.
TRY_CONF = np.arange(0.02, 0.96, 0.01)
# CONSTANT: how the viewing angle is bucketed. Ten degree steps, because
# the interesting question is not the exact angle but roughly where the
# detector stops recognising a car, and that boundary is soft.
ANGLE_BINS = np.arange(0.0, 95.0, 10.0)
# CONSTANT: the stretch drawn frame by frame, in seconds. Set this to
# whatever window a loss happened in.
WINDOW_FROM, WINDOW_TO = 55.0, 70.0
# CONSTANT: the smallest error the log plot will show. A log axis has no
# room for zero, and an error under this is beyond what the measurement
# itself can resolve, so drawing it more precisely would be a fiction.
FLOOR_M = 0.05

# CONSTANTS copied from drone_tracker.py. They are used only to reconstruct
# the lift calculation from the values already stored in flight_log.csv.
BASE_LIFT = 71.0
LIFT_OFFSET = 0.6
LIFT_GAIN = 3.0
LIFT_DAMP = 0.3

WANTED = ("time_s", "dt_s", "state", "saw_it", "took", "conf",
          "detect_ms", "wall_s",
          "me_x_m", "me_y_m", "me_z_m",
          "thing_x_m", "thing_y_m", "thing_z_m", "doubt_m",
          "raw_x_m", "raw_y_m", "raw_z_m",
          "true_x_m", "true_y_m", "true_z_m",
          "goal_x_m", "goal_y_m", "goal_z_m", "mean_motor",
          "centre_u_px", "centre_v_px", "on_car")


def load(path):
    """Read a log, and give back nan columns for anything not in it.
    Filling with nan rather than refusing means an old log still draws
    the plots it has the data for, and the rest say what is missing
    instead of quietly drawing a flat line at zero.
    """
    rows = np.genfromtxt(path, delimiter=",", names=True)
    have = set(rows.dtype.names or ())
    out = {}
    for name in WANTED:
        out[name] = (np.asarray(rows[name], dtype=float) if name in have
                     else np.full(len(rows), np.nan))
    out["_missing"] = [n for n in WANTED if n not in have]
    # A column that is present but entirely nan is worse than a missing
    # one, because nothing warns and the plot just comes out blank.
    out["_empty"] = [n for n in WANTED
                     if n in have and not np.isfinite(out[n]).any()]
    out["_name"] = os.path.splitext(os.path.basename(path))[0]
    out["_steps"] = len(rows)
    return out


def _spans(time_s, flag):
    """Start and end times of every run of True in flag.
    Used for shading the stretches where the thing was not being seen,
    which is far easier to read than a line jumping between levels.
    """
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
    """1. Truth against the raw measure against the filter's estimate.
    Three rows and not one, because a single distance hides WHICH axis
    went wrong, and every failure this system had was in z.
    """
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for ax, axis in zip(axes, "xyz"):
        _shade_lost(ax, d)
        # Truth is drawn first and thickest, so the other two are read as
        # departures from it rather than as three equal opinions.
        ax.plot(d["time_s"], d[f"true_{axis}_m"], lw=2.2, color="tab:orange",
                label="true")
        # Measurements are dots, not a line. They arrive one every fourth
        # step and each one is a separate noisy opinion, so joining them
        # up would draw a smoothness that is not there.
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
    """2. Follow distance and height, against what was asked for.
    This is the mission, stated as two numbers. Everything else in the
    system exists to hold these two lines on their dashes.
    """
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
    """3. How far off centre the box sat, and when the detector fired.
    A box near the edge is about to leave the picture, so this is the
    early warning that a loss is coming. Split into sideways and up and
    down, because they have different causes: sideways is the nose not
    keeping up, up and down is the gimbal.
    """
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
    """4. What the detector cost, and whether the simulation kept up.
    Real time factor is simulated seconds per wall clock second. Under
    one means the controller is the bottleneck, which changes what the
    other plots mean, so it belongs beside them and not in a footnote.
    """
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
        # Rolling, because a single ratio hides the stalls.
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
    """Suggest a DETECT_CONF from what the run actually produced.
    Two answers, because they answer different questions. The first is
    the threshold that best separates the two, by Youden's J, which is
    simply how much more of the car is kept than of the junk. The second
    is the lowest threshold that lets no junk through at all, which is
    what matters here because ONE false positive can capture the filter
    and never give it back.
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
    """Read detections.csv, one row per box the detector offered.
    This is the file that makes a threshold choosable. The flight log
    only records the box that SURVIVED the gate, so its confidences are
    the scores of things already judged to be the car. Reading a
    threshold off that would be choosing a filter using data the filter
    had already filtered, and the junk hump would be empty by
    construction rather than by merit.
    """
    if not os.path.exists(path):
        return None
    rows = np.genfromtxt(path, delimiter=",", names=True)
    if rows.size == 0:
        return None
    return {k: np.atleast_1d(np.asarray(rows[k], dtype=float))
            for k in rows.dtype.names}


def gate_scores(det):
    """How well the gate told the car from everything else.
    precision       when it accepted a box, how often was it the car
    recall          of the genuine car boxes offered, how many it kept
    false accept    of the wrong boxes offered, how many got through
    Three numbers and not one, because they fail in opposite ways and
    only together say whether the gate is worth having. High precision
    with low recall means it is throwing the car away to stay safe, and
    the filter starves. High recall with a high false acceptance rate
    means it is keeping everything and deciding nothing, and one house
    eventually captures the track.
    All three need on_car, which comes from the truth, so they are
    evaluation only and the controller never sees them.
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
    """5. What the detector scored on the car, against everything else.
    A single number for a threshold is an argument. Two histograms that
    do not overlap is an answer.
    Only honest if the run was made with DETECT_CONF near zero. With it
    set higher, everything below it was thrown away before it could be
    written down, and the junk hump is missing exactly the part that
    decides where the line should go.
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
    # Rings on the ones the gate kept, so it is visible whether the gate
    # is already doing the job a threshold would be asked to do.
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
    """How far below horizontal the true car sits, in degrees.
    Zero is straight ahead, ninety is straight down. This is the number
    the detector actually cares about: a car photographed from the side
    is what COCO was trained on, and a roof is not.
    Worked out from the truth, so evaluation only.
    """
    flat = np.hypot(d["me_x_m"] - d["true_x_m"], d["me_y_m"] - d["true_y_m"])
    high = d["me_z_m"] - d["true_z_m"]
    return np.degrees(np.arctan2(high, np.maximum(flat, 0.1)))


def angle_at(d, times):
    """The viewing angle at each of the given times.
    detections.csv holds one row per box and the flight log one row per
    step, so the two have to be joined on time before an angle can be
    put against a confidence. Interpolating is safe here because the
    angle changes slowly next to the step rate.
    """
    ang = view_angle(d)
    good = np.isfinite(ang) & np.isfinite(d["time_s"])
    if not good.any():
        return np.full(len(times), np.nan)
    return np.interp(times, d["time_s"][good], ang[good])


def plot_recall_by_angle(d, det, out):
    """6. Did the detector stop working as the view went overhead?
    The denominator is every step the detector RAN, not every step the
    car was visible, because visibility is not logged. So this is not
    recall in the strict sense: a step where the car was genuinely out
    of frame counts as a miss. It still answers the question that
    matters, which is whether success falls away with angle.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ran = np.isfinite(d["detect_ms"]) & (d["detect_ms"] > 0)
    if det is None or not ran.any():
        ax.text(0.5, 0.5, "needs detections.csv and detect_ms", ha="center")
        ax.axis("off")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        return
    # Which steps offered at least one box that was really on the car.
    hit_times = set(np.round(det["time_s"][det["on_car"] > 0.5], 4).tolist())
    t_ran = np.round(d["time_s"][ran], 4)
    found = np.array([t in hit_times for t in t_ran])
    ang = view_angle(d)[ran]
    middles, rates, counts = [], [], []
    for lo, hi in zip(ANGLE_BINS[:-1], ANGLE_BINS[1:]):
        inside = np.isfinite(ang) & (ang >= lo) & (ang < hi)
        if inside.sum() < 5:        # too few to mean anything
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
    """7. One stretch, frame by frame, with everything on one axis.
    A summary says a run failed. This says WHEN, and in what order: the
    angle steepening, then the car stopping being offered, then the gate
    having nothing to accept, then the state falling through GUESSING to
    SEARCHING. The order is the argument.
    """
    keep = (d["time_s"] >= WINDOW_FROM) & (d["time_s"] <= WINDOW_TO)
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 1]})
    ang = view_angle(d)
    axes[0].plot(d["time_s"][keep], ang[keep], color="tab:blue")
    # The band where the detector was trained, and the band where a car
    # is a roof. Drawn rather than described.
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
    """8. Does confidence fall as the view goes overhead?
    Plot 6 asks whether the detector found the car at all. This asks how
    sure it was when it did, which is the softer and earlier signal: the
    scores sag well before the detections stop, so this is where a
    threshold set too high starts costing you.
    """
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
    # A median through the car scores, so the trend is readable through
    # the scatter rather than argued about.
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
    """9. How wrong the estimate was, and when it went wrong.
    One line, because this is the claim the whole system rests on: the
    filter is accurate while it is being fed, and only wanders once it
    is not. Anything else is an excuse.
    The accepted measures are marked underneath and the final stretch
    without any is shaded, so the two halves of that sentence can be
    read off rather than argued. The number annotated at each end of the
    shading is what coasting cost, in metres, which is also the case for
    or against a turn rate model.
    """
    err = np.linalg.norm(
        np.column_stack([d[f"thing_{a}_m"] - d[f"true_{a}_m"] for a in "xyz"]),
        axis=1)
    took = d["took"] > 0
    fig, ax = plt.subplots(figsize=(11, 4.5))
    # Log scale, because the interesting range runs from a few tens of
    # centimetres while tracking to tens of metres while lost. On a
    # linear axis the working part of the run is a flat line on the
    # floor and the only thing visible is the failure.
    ax.plot(d["time_s"], np.maximum(err, FLOOR_M), color="tab:blue", lw=1.3,
            label="|Kalman estimate - true|")
    ax.set_yscale("log")
    ax.set_ylim(bottom=FLOOR_M)
    # Accepted measures live along the bottom of the axis, placed in
    # axes fraction so they sit just inside it whatever the log limits
    # turn out to be. Zero has no home on a log scale.
    on_axis = ax.get_xaxis_transform()
    ax.plot(d["time_s"][took], np.full(took.sum(), 0.03), "|", ms=14, mew=1.4,
            color="tab:green", transform=on_axis, clip_on=False,
            label="measure accepted")
    # The last stretch with nothing accepted, shaded to the end.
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
    """Recreate Controller.guess_own_speed for the vertical axis."""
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
    """10. Show every quantity in the altitude and lift calculation."""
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
    """One row of the table. Medians and 95th, not means.
    A mean over a run that ends in a crash says almost nothing. The 95th
    is the number that decides whether the thing is usable, because it
    is the bad moments that lose the car.
    """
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

    # Longest stretch with no accepted measure, in seconds. This is the
    # number that says whether an occlusion was survived or not.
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
    # The three gate scores always appear, as nan when there is no
    # detections file, so every run in the table has the same columns
    # and they can be read down as well as across.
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
        # Every box offered, not just the one that survived the gate.
        # Named beside the log if there is one, else the plain name the
        # controller writes.
        det = (load_detections(f"{d['_name']}_detections.csv")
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