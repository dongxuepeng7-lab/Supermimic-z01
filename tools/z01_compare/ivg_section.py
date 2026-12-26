"""Render the English IV-G insert for the B-only stage. Run after ivg_report.py."""

import argparse
import csv
import json
import shutil
from pathlib import Path

SUBSECTION = r"""\subsection{Robustness Against Payload Variations and External \mbox{Disturbances}}
\label{sec:zero-shot}
We froze the five final B policies from Section~IV-F and changed only the simulated plant or the applied force. We kept $\phi_{\mathrm{id}}$, observation transforms and termination rules fixed across conditions. The archived B manifest differs from Table~\ref{tab:params} in four entries. It sets the left hip pitch and roll armatures, right hip pitch armature and left ankle pitch damping to zero. Zero-shot refers to the disturbance conditions. Training used the same clip library.

\subsubsection{Payload and inertia mismatch}
We added a point mass at the torso link's center of mass. The two loads were 15\% and 30\% of the 13.87-kg torso mass (2.08 and 4.16~kg). For each seed, clip and lower-limb link, we drew a factor uniformly from $[0.8,1.2]$ and scaled all three principal moments together. Both loads and the inertia-only control shared these 12 factors. We also repeated the unmodified plant in the same batch. Across 163 clips per seed, mean completion was @REF@\% on this reference and @INERTIA@\% with inertia perturbations alone. With the two loads, completion was @L15@\% and @L30@\%, respectively (Fig.~\ref{fig:robust}(a)). The corresponding changes from the repeated reference were @D15@ and @D30@~pp. The repeated reference and archived evaluations differed on @DIFF@ of 815 outcomes, which limits the interpretation of small differences.

\subsubsection{Mid-stance pushes}
Of 91 walking, running and sprinting clips, 77 contained a complete reference step with horizontal root speed of at least 0.5~m/s at mid-stance and enough time for follow-up. We estimated stance from reference foot height and speed. We branched from the same simulated state and policy history at the midpoint of the first qualifying stance. A 100-ms horizontal pulse acted to the left of the reference travel direction. We distributed force across body centers in proportion to mass, giving zero net moment about the whole-body center of mass. Survival required avoiding termination through 1~s after the pulse ended.

Of 385 starts, @N@ reached the scheduled onset (@RATE@\%). @SURV@ For the reference support leg, we counted 5-ms samples at the actuator limit from touchdown to contralateral touchdown. We averaged the fraction of time at the limit over exposed steps within each seed, then over seeds. From 0 to 140~N, knee saturation (330~N\,m) changed from @K0@\% to @K1@\%, and ankle pitch saturation (75~N\,m) from @A0@\% to @A1@\%. @HIGH@ Ankle pitch reached its limit much more often than the knee. Higher forces did not consistently increase knee saturation. The survival test showed a ceiling effect. These measurements cannot establish a systematic overestimate of command response or a robustness advantage over the aligned comparator, whose perturbed rollouts are unavailable.

\begin{figure*}[!t]
\centering
\includegraphics[width=.99\textwidth]{robustness.pdf}
\caption{Frozen B policies under perturbed dynamics and lateral pushes. (a) Ref. denotes the repeated reference plant, I denotes inertia mismatch alone, and both added loads include I. (b) The upper curve conditions on reaching the scheduled onset. The dashed curve includes all starts. (c), (d) Fraction of the reference step spent at the support knee and ankle pitch torque limits. Thin lines show individual seeds and heavy lines show five-seed means.}
\label{fig:robust}
\end{figure*}
"""


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("manuscript", type=Path)
    args = cli.parse_args()
    if (args.data / "aligned_summary.json").exists():
        raise ValueError(
            "Use a joint interpretation after the reference becomes available."
        )
    obj = json.loads((args.data / "B_summary.json").read_text())
    with (args.data / "B_audit.csv").open() as f:
        audit = [x for x in csv.DictReader(f) if x["test"] == "payload"]
    n = len(audit)
    if n != 5 or len(set(r["seed"] for r in audit)) != 5:
        raise ValueError("The manuscript requires all five actors")
    changed = sum(int(r["changed_flags"]) for r in audit)
    primary = obj["ivg01"]
    high = obj["ivg_high"]
    if any(r["partial_step"] or r["short_pulse"] for r in primary.values()):
        raise ValueError("Review incomplete steps before typesetting")
    if not all(r["reached"] == r["survived"] for r in primary.values()):
        raise ValueError("Update the survival description for the observed counts")
    surv = "All exposed trials survived at 0, 60, 100 and 140~N (Fig.~\\ref{fig:robust}(b))."
    if all(r["reached"] == r["survived"] for r in high.values()):
        extra = f"In a separate exploratory block, all {high['0']['reached']} exposed trials per level survived at 0, 200, 300 and 400~N."
    else:
        extra = (
            "In the exploratory block, "
            + ", ".join(str(high[f]["survived"]) for f in ["0", "200", "300", "400"])
            + " of "
            + str(high["0"]["reached"])
            + " exposed trials survived at 0, 200, 300 and 400~N, respectively."
        )
    values = {
        "@N@": str(primary["0"]["reached"]),
        "@RATE@": f'{100*primary["0"]["reached"]/385:.2f}',
        "@DIFF@": str(changed),
        "@SURV@": surv,
        "@HIGH@": extra,
    }
    for marker, key in zip(
        ["REF", "INERTIA", "L15", "L30"], ["Reference", "Inertia", "15%", "30%"]
    ):
        values[f"@{marker}@"] = f"{obj[key]['completion_pct']['mean']:.2f}"
    for key in ["15", "30"]:
        x = -obj[key + "%"]["loss_pp"]["mean"]
        values[f"@D{key}@"] = f"${x:+.2f}$" if abs(x) > 0.005 else "$0.00$"
    for i, force in enumerate(["0", "140"]):
        for marker, measure, precision in [
            ("K", "knee_pitch_pct", 3),
            ("A", "ankle_pitch_pct", 2),
        ]:
            values[f"@{marker}{i}@"] = (
                f"{primary[force][measure]['mean']:.{precision}f}"
            )
    text = SUBSECTION
    for k, v in values.items():
        text = text.replace(k, v)
    assert "@" not in text
    (args.manuscript / "robustness.tex").write_text(text)
    shutil.copyfile(
        args.data / "robustness.pdf", args.manuscript / "figures/robustness.pdf"
    )
    body = args.manuscript / "body_en.tex"
    src = body.read_text()
    anchor = r"\input{discussion_en}"
    if r"\input{robustness}" not in src:
        assert src.count(anchor) == 1
        body.write_text(src.replace(anchor, r"\input{robustness}" + "\n\n" + anchor))


if __name__ == "__main__":
    main()
