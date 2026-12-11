"""
Final Grade Calculator — Computer Vision, Fall 2026 (Colorado School of Mines)

Estimates your final grade with the grading policy in the course syllabus:

  1. Late homework: each week late reduces the homework score by 20%
     (up to 1 week late: 80%, 2 weeks: 60%, 3 weeks: 40%, 4 weeks: 20%).
  2. The lowest homework score is dropped. The remaining homework is scaled to 60 points.
  3. The lowest exam score is dropped. The remaining exams are scaled to 40 points.
  4. Final grade = homework + exams (out of 100).
  5. Amended final grade = final grade + bonus points (at most 10), capped at 100.
  6. The letter grade uses the amended final grade rounded to the nearest
     whole number (0.5 rounds up).

Usage (in the course cv environment):

    conda activate cv
    python cv_grade_calculator.py            # opens the calculator window
    python cv_grade_calculator.py --no-gui   # text mode: reads my_grades.csv

Your entries are saved to my_grades.csv, in the same folder as this script,
and loaded again the next time you run the calculator.
"""

import argparse
import csv
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

# ---------------------------------------------------------------------------
# Course configuration
# ---------------------------------------------------------------------------

HOMEWORK = [
    ("HW01", "Working with Images"),
    ("HW02", "Filtering"),
    ("HW03", "Laplacian Pyramids"),
    ("HW04", "Hybrid Images with Fourier Transform"),
    ("HW05", "Edge Detection with Canny"),
    ("HW06", "Feature Point Detection"),
    ("HW07", "Feature Matching"),
    ("HW08", "Document Boundary Detection"),
    ("HW09", "Tracking with Optical Flow"),
    ("HW10", "Camera Simulation and Calibration"),
    ("HW11", "3D Reconstruction"),
    ("HW12", "Digit Recognition"),
]
HW_POINTS = 5.0  # points possible for each homework

EXAMS = ["Exam 1", "Exam 2", "Exam 3", "Exam 4"]
EXAM_POINTS = 10.0  # points possible for each exam

# Bonus points are added directly to the final grade.
BONUS = [
    ("Bonus HW01", "Circular Speed Signs", 1.5),  # (id, title, points possible)
    ("Bonus HW02", "Vision Transformers", 1.5),
]

HW_WEIGHT = 60.0
EXAM_WEIGHT = 40.0
MAX_BONUS = 10.0
LATE_PENALTY_PER_WEEK = 0.20
MAX_WEEKS_LATE = 4  # 5 or more weeks late receives zero

LETTER_GRADES = [  # (minimum rounded grade, letter)
    (93, "A"), (90, "A-"), (87, "B+"), (83, "B"), (80, "B-"), (77, "C+"),
    (73, "C"), (70, "C-"), (67, "D+"), (63, "D"), (60, "D-"), (0, "F"),
]

GRADES_FILE = Path(__file__).resolve().parent / "my_grades.csv"


# ---------------------------------------------------------------------------
# Grade computation
# ---------------------------------------------------------------------------

def late_multiplier(weeks_late):
    """Fraction of the homework score kept when submitted `weeks_late` weeks late."""
    if weeks_late <= 0:
        return 1.0
    if weeks_late > MAX_WEEKS_LATE:
        return 0.0
    return round(1.0 - LATE_PENALTY_PER_WEEK * weeks_late, 10)


def round_half_up(x):
    """Round to the nearest whole number; 0.5 rounds up (e.g., 92.5 -> 93)."""
    return int(Decimal(f"{x:.6f}").quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def letter_grade(rounded_grade):
    for minimum, letter in LETTER_GRADES:
        if rounded_grade >= minimum:
            return letter
    return "F"


def drop_lowest(scores):
    """Index of the lowest score (the first one if there is a tie)."""
    return min(range(len(scores)), key=lambda i: scores[i])


@dataclass
class GradeResult:
    hw_counted: list          # homework scores after late penalty (blank = 0)
    hw_dropped: int           # index of the dropped homework
    hw_points: float          # sum of the kept homework scores
    hw_possible: float        # points possible for the kept homework
    hw_score: float           # out of HW_WEIGHT
    exam_counted: list
    exam_dropped: int
    exam_points: float
    exam_possible: float
    exam_score: float         # out of EXAM_WEIGHT
    final: float              # out of 100
    bonus_entered: float
    bonus: float              # after the MAX_BONUS cap
    amended: float            # final + bonus, capped at 100
    rounded: int
    letter: str
    missed_hw: list = field(default_factory=list)
    missed_exams: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def compute_grade(hw_scores, hw_weeks_late, exam_scores, bonus_scores):
    """
    Compute the final grade.

    hw_scores:      12 homework scores (out of 5, before any late penalty); None = blank
    hw_weeks_late:  12 integers, weeks late for each homework (0 = on time)
    exam_scores:    4 exam scores (out of 10); None = blank
    bonus_scores:   bonus points earned; None = blank
    Blank scores count as zero.
    """
    hw_counted = [
        (score or 0.0) * late_multiplier(weeks)
        for score, weeks in zip(hw_scores, hw_weeks_late)
    ]
    hw_dropped = drop_lowest(hw_counted)
    hw_points = sum(s for i, s in enumerate(hw_counted) if i != hw_dropped)
    hw_possible = HW_POINTS * (len(hw_counted) - 1)
    hw_score = hw_points / hw_possible * HW_WEIGHT

    exam_counted = [score or 0.0 for score in exam_scores]
    exam_dropped = drop_lowest(exam_counted)
    exam_points = sum(s for i, s in enumerate(exam_counted) if i != exam_dropped)
    exam_possible = EXAM_POINTS * (len(exam_counted) - 1)
    exam_score = exam_points / exam_possible * EXAM_WEIGHT

    final = hw_score + exam_score
    bonus_entered = sum(b or 0.0 for b in bonus_scores)
    bonus = min(bonus_entered, MAX_BONUS)
    amended = min(final + bonus, 100.0)
    rounded = round_half_up(amended)

    missed_hw = [HOMEWORK[i][0] for i, s in enumerate(hw_scores) if s is None]
    missed_exams = [EXAMS[i] for i, s in enumerate(exam_scores) if s is None]
    warnings = []
    if len(missed_hw) >= 2:
        warnings.append(f"{len(missed_hw)} homework scores are blank. Two or more "
                        "missed homework assignments result in an Incomplete grade.")
    if len(missed_exams) >= 2:
        warnings.append(f"{len(missed_exams)} exam scores are blank. Two or more "
                        "missed exams result in an Incomplete grade.")
    if bonus_entered > MAX_BONUS:
        warnings.append(f"Bonus points are capped at {MAX_BONUS:g}.")

    return GradeResult(
        hw_counted, hw_dropped, hw_points, hw_possible, hw_score,
        exam_counted, exam_dropped, exam_points, exam_possible, exam_score,
        final, bonus_entered, bonus, amended, rounded, letter_grade(rounded),
        missed_hw, missed_exams, warnings,
    )


# ---------------------------------------------------------------------------
# Reading, checking, and saving entries
# ---------------------------------------------------------------------------

def all_items():
    """(id, label, points possible, has weeks-late option) for every entry."""
    items = [(hw_id, f"{hw_id}: {title}", HW_POINTS, True) for hw_id, title in HOMEWORK]
    items += [(exam, exam, EXAM_POINTS, False) for exam in EXAMS]
    items += [(b_id, f"{b_id}: {title}", points, False) for b_id, title, points in BONUS]
    return items


def parse_score(text, points_possible):
    """Return (score or None, error message or None)."""
    text = text.strip()
    if not text:
        return None, None
    try:
        score = float(text)
    except ValueError:
        return None, f"'{text}' is not a number"
    if score < 0 or score > points_possible:
        return None, f"{text} is outside 0-{points_possible:g}"
    return score, None


def parse_weeks(text):
    text = text.strip()
    if not text:
        return 0, None
    try:
        weeks = int(float(text))
    except ValueError:
        return 0, f"weeks late '{text}' is not a whole number"
    if weeks < 0 or weeks != float(text):
        return 0, f"weeks late '{text}' is not a whole number of 0 or more"
    return weeks, None


def compute_from_entries(entries):
    """
    entries: {item id: (score text, weeks-late text)}.
    Returns (GradeResult, {item id: error message}).
    """
    errors = {}
    values = {}
    for item_id, _, points, has_late in all_items():
        score_text, weeks_text = entries.get(item_id, ("", ""))
        score, err = parse_score(score_text, points)
        weeks, weeks_err = parse_weeks(weeks_text) if has_late else (0, None)
        if err or weeks_err:
            errors[item_id] = err or weeks_err
        values[item_id] = (score, weeks)

    result = compute_grade(
        [values[hw_id][0] for hw_id, _ in HOMEWORK],
        [values[hw_id][1] for hw_id, _ in HOMEWORK],
        [values[exam][0] for exam in EXAMS],
        [values[b_id][0] for b_id, _, _ in BONUS],
    )
    return result, errors


def load_entries(path=GRADES_FILE):
    entries = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                item_id = (row.get("item") or "").strip()
                entries[item_id] = ((row.get("score") or "").strip(),
                                    (row.get("weeks_late") or "").strip())
    return entries


def save_entries(entries, path=GRADES_FILE):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "score", "weeks_late"])
        for item_id, _, _, has_late in all_items():
            score_text, weeks_text = entries.get(item_id, ("", ""))
            writer.writerow([item_id, score_text, weeks_text if has_late else ""])


def summary_lines(result):
    """Grade summary as aligned text lines."""
    return "\n".join([
        f"Homework  {result.hw_points:6.2f} / {result.hw_possible:g}"
        f"  ->  {result.hw_score:6.2f} / {HW_WEIGHT:g}",
        f"Exams     {result.exam_points:6.2f} / {result.exam_possible:g}"
        f"  ->  {result.exam_score:6.2f} / {EXAM_WEIGHT:g}",
        f"Final grade          {result.final:6.2f} / 100",
        f"Bonus points         {'+' + format(result.bonus, '.2f'):>6}",
        f"Amended final grade  {result.amended:6.2f}",
    ])


def format_report(result):
    lines = ["Homework (after late penalties):"]
    for i, (hw_id, _) in enumerate(HOMEWORK):
        note = "  (dropped)" if i == result.hw_dropped else ""
        lines.append(f"  {hw_id}: {result.hw_counted[i]:5.2f}{note}")
    lines.append("Exams:")
    for i, exam in enumerate(EXAMS):
        note = "  (dropped)" if i == result.exam_dropped else ""
        lines.append(f"  {exam}: {result.exam_counted[i]:5.2f}{note}")
    lines += ["", summary_lines(result),
              f"Letter grade         {result.letter}  (rounded grade: {result.rounded})"]
    for warning in result.warnings:
        lines.append(f"Warning: {warning}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Text mode
# ---------------------------------------------------------------------------

def run_text_mode():
    if not GRADES_FILE.exists():
        save_entries({})
        print(f"Created {GRADES_FILE}")
        print("Open it in a text editor or spreadsheet, fill in the 'score' column\n"
              "(and 'weeks_late' for late homework), save it, and run this command again.")
        return

    result, errors = compute_from_entries(load_entries())
    if errors:
        print(f"Please fix these entries in {GRADES_FILE}:")
        for item_id, message in errors.items():
            print(f"  {item_id}: {message}")
        sys.exit(1)
    print(format_report(result))


# ---------------------------------------------------------------------------
# Calculator window
# ---------------------------------------------------------------------------

LATE_CHOICES = ["On time"] + [f"{w} week{'s' if w > 1 else ''}"
                              for w in range(1, MAX_WEEKS_LATE + 1)]


def run_gui():
    import tkinter as tk
    from tkinter import messagebox, ttk

    from tkinter import font as tkfont

    root = tk.Tk()
    root.title("CV Final Grade Calculator - Fall 2026")
    bold_font = tkfont.nametofont("TkDefaultFont").copy()
    bold_font.configure(weight="bold")
    big_font = tkfont.nametofont("TkDefaultFont").copy()
    big_font.configure(size=20, weight="bold")
    mono_font = tkfont.nametofont("TkFixedFont").copy()
    mono_font.configure(size=11)

    entries = load_entries()
    score_vars, late_vars, score_widgets, counted_labels = {}, {}, {}, {}
    normal_bg = None

    main = ttk.Frame(root, padding=12)
    main.grid(sticky="nsew")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    left = ttk.Frame(main)
    left.grid(row=0, column=0, sticky="n")
    right = ttk.Frame(main, padding=(20, 0, 0, 0))
    right.grid(row=0, column=1, sticky="n")

    def add_rows(parent, title, items, show_late, show_counts=True):
        box = ttk.LabelFrame(parent, text=title, padding=8)
        box.pack(fill="x", pady=(0, 10))
        headers = ["", "Score", "Late" if show_late else "", "Counts" if show_counts else ""]
        for col, text in enumerate(headers):
            ttk.Label(box, text=text, font=bold_font).grid(
                row=0, column=col, padx=4, sticky="w")
        for r, (item_id, label, points, has_late) in enumerate(items, start=1):
            score_text, weeks_text = entries.get(item_id, ("", ""))
            ttk.Label(box, text=f"{label}  (/{points:g})").grid(
                row=r, column=0, sticky="w", padx=4, pady=1)
            score_vars[item_id] = tk.StringVar(value=score_text)
            widget = tk.Entry(box, textvariable=score_vars[item_id], width=7,
                              justify="right")
            widget.grid(row=r, column=1, padx=4, pady=1)
            score_widgets[item_id] = widget
            if has_late:
                weeks, _ = parse_weeks(weeks_text)
                choice = LATE_CHOICES[min(weeks, MAX_WEEKS_LATE)]
                late_vars[item_id] = tk.StringVar(value=choice)
                ttk.Combobox(box, textvariable=late_vars[item_id], values=LATE_CHOICES,
                             state="readonly", width=9).grid(row=r, column=2, padx=4, pady=1)
            if show_counts:
                counted_labels[item_id] = ttk.Label(box, text="", width=14)
                counted_labels[item_id].grid(row=r, column=3, sticky="w", padx=4)

    items = all_items()
    n_hw, n_exam = len(HOMEWORK), len(EXAMS)
    add_rows(left, "Homework", items[:n_hw], True)
    exam_col = ttk.Frame(right)
    exam_col.pack(fill="x")
    add_rows(exam_col, "Exams", items[n_hw:n_hw + n_exam], False)
    add_rows(exam_col, "Bonus points", items[n_hw + n_exam:], False, show_counts=False)

    summary = ttk.LabelFrame(right, text="Your grade", padding=10)
    summary.pack(fill="x")
    summary_text = tk.StringVar()
    ttk.Label(summary, textvariable=summary_text, font=mono_font,
              justify="left").pack(anchor="w")
    letter_text = tk.StringVar()
    ttk.Label(summary, textvariable=letter_text, font=big_font).pack(
        anchor="w", pady=(8, 0))
    warning_text = tk.StringVar()
    ttk.Label(summary, textvariable=warning_text, foreground="#b00020", wraplength=330,
              justify="left").pack(anchor="w", pady=(6, 0))

    footer = ttk.Frame(right)
    footer.pack(fill="x", pady=(10, 0))
    ttk.Label(footer, text=f"Saved automatically to {GRADES_FILE.name}",
              foreground="#555555").pack(side="left")

    def current_entries():
        result = {}
        for item_id, var in score_vars.items():
            weeks = ""
            if item_id in late_vars:
                weeks = str(LATE_CHOICES.index(late_vars[item_id].get()))
            result[item_id] = (var.get(), weeks)
        return result

    def update(*_):
        nonlocal normal_bg
        current = current_entries()
        result, errors = compute_from_entries(current)

        for item_id, widget in score_widgets.items():
            if normal_bg is None:
                normal_bg = widget.cget("background")
            widget.configure(background="#ffd6d6" if item_id in errors else normal_bg)

        for i, (hw_id, _) in enumerate(HOMEWORK):
            text = f"{result.hw_counted[i]:.2f}"
            if i == result.hw_dropped:
                text += "  dropped"
            counted_labels[hw_id].configure(text=text)
        for i, exam in enumerate(EXAMS):
            text = f"{result.exam_counted[i]:.2f}"
            if i == result.exam_dropped:
                text += "  dropped"
            counted_labels[exam].configure(text=text)

        summary_text.set(summary_lines(result))
        if errors:  # show only the input errors until they are fixed
            letter_text.set("Letter grade: ?")
            warning_text.set("\n".join(f"{item_id}: {msg}" for item_id, msg in errors.items()))
        else:
            letter_text.set(f"Letter grade: {result.letter}  ({result.rounded})")
            warning_text.set("\n".join(result.warnings))

        try:
            save_entries(current)
        except OSError as exc:
            warning_text.set(f"Could not save {GRADES_FILE.name}: {exc}")

    def clear_all():
        if messagebox.askyesno("Clear all", "Clear all entered grades?"):
            for var in score_vars.values():
                var.set("")
            for var in late_vars.values():
                var.set(LATE_CHOICES[0])

    ttk.Button(footer, text="Clear all", command=clear_all).pack(side="right")

    for var in list(score_vars.values()) + list(late_vars.values()):
        var.trace_add("write", update)
    update()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="CV final grade calculator")
    parser.add_argument("--no-gui", action="store_true",
                        help=f"text mode: read grades from {GRADES_FILE.name}")
    args = parser.parse_args()

    if args.no_gui:
        run_text_mode()
        return
    try:
        run_gui()
    except Exception as exc:  # e.g., no display available
        if exc.__class__.__name__ != "TclError":
            raise
        print(f"Could not open the calculator window ({exc}).")
        print("Running in text mode instead.\n")
        run_text_mode()


if __name__ == "__main__":
    main()
