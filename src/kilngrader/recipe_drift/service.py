from collections import defaultdict

from ..settings import CRITICAL_FIELDS, GROUPS, TARGET, WATCH_FEATURE
from .diagnostics import readiness, shift_alerts
from .contracts import Admission, Check, DriftReport, Gate
from .population import compare, extreme_signal, missing_rate


# 与全厂回放门限同源：容差、边际和最少回执数保持一致，组级评定不另立尺度。
LOSS_TOLERANCE = 1.25
LOSS_MARGIN = 0.05
MIN_GROUP_RECEIPTS = 16


def review(reference, candidates):
    history = defaultdict(list)
    live = defaultdict(list)
    for row in reference:
        history[row.record.group].append(row)
    for row in candidates:
        live[row.record.group].append(row)
    checks = {}
    for group in GROUPS:
        old, new = history[group], live[group]
        columns = compare(old, new)
        winner = (
            max(columns, key=lambda name: columns[name]["psi"] or 0)
            if old and new
            else None
        )
        peak = columns[winner]["psi"] if winner else None
        missing = max(0.0, missing_rate(new) - missing_rate(old))
        extremes = {
            key: stats["outside"]
            for key, stats in columns.items()
            if stats["outside"] is not None
        }
        watched = columns[WATCH_FEATURE]
        if not new:
            status = "NO_BATCH"
        elif len(old) < 14 or len(new) < 5:
            status = "LOW_SUPPORT"
        elif (
            (peak is not None and peak > 1.02)
            or missing > 0.42
            or max(extremes.values(), default=0) > 0.48
        ):
            status = "REGIME_CHANGED"
        elif watched["psi"] is not None and watched["psi"] > 0.55:
            status = "WATCH"
        else:
            status = "STABLE"
        checks[group] = Check(
            group, status, len(old), len(new), winner, peak, missing, extremes, columns
        )
    return DriftReport(
        checks,
        len(candidates),
        sum(
            c.live
            for c in checks.values()
            if c.status in {"LOW_SUPPORT", "REGIME_CHANGED"}
        ),
    )


def group_admissions(assessment, shifts):
    """按釉系评定色差预测能否参与分流。

    全厂回放门限是一切准入的前提；本组回执凑齐时以本组回放为准；
    回执不足的小釉系可借用全厂证据，但须同时满足：全厂门限通过、
    本组已有回执不与预测矛盾、分布核查可用且未偏移。回放只计截点前
    已确认的复检记录，迟到回执不改变当次结论。
    """
    per_group = assessment.report["groups"]
    verdicts = {}
    for group in GROUPS:
        cohort = shifts.groups[group]
        stats = per_group.get(group, {})
        receipts = stats.get("observed_support") or 0
        loss, reference = stats.get("loss"), stats.get("reference_loss")
        evidence = {
            "receipts": receipts,
            "loss": loss,
            "reference_loss": reference,
            "drift_status": cohort.status,
        }
        # anomaly 目标暂无组级损失判据，一致性交由全厂门限把关。
        consistent = TARGET == "anomaly" or (
            loss is not None
            and reference is not None
            and loss <= LOSS_TOLERANCE * reference + LOSS_MARGIN
        )
        if cohort.status == "NO_BATCH":
            verdict = Admission(group, "NO_BATCH", False, (), evidence)
        elif not assessment.test_passed:
            verdict = Admission(
                group, "GATE_FAILED", False, ("BACKTEST_GATE",), evidence
            )
        elif cohort.status == "REGIME_CHANGED":
            # 分布已偏移：本组回放不再代表待裁决批，别组回放再好也不能替它放行。
            verdict = Admission(group, "SHIFTED", False, ("REGIME_CHANGED",), evidence)
        elif receipts >= MIN_GROUP_RECEIPTS:
            # 本组回执自足：回放证实比原估法差时，即使全厂过关也退回原估法。
            verdict = (
                Admission(group, "SELF", True, (), evidence)
                if consistent
                else Admission(
                    group, "REVERTED", False, ("OWN_REPLAY_WORSE",), evidence
                )
            )
        elif receipts and not consistent:
            # 借样只补体量，不能掩盖本组已有回执的矛盾。
            verdict = Admission(
                group, "REVERTED", False, ("OWN_REPLAY_WORSE",), evidence
            )
        elif cohort.status not in {"STABLE", "WATCH"}:
            # 分布核查本身不可用，借来的证据不足以放行。
            verdict = Admission(
                group, "SPARSE", False, ("BORROWED_EVIDENCE_THIN",), evidence
            )
        else:
            verdict = Admission(group, "BORROWED", True, (), evidence)
        verdicts[group] = verdict
    return verdicts


def decide(signal, report, admission, reference):
    notes = []
    if set(signal.missing) & CRITICAL_FIELDS:
        notes.append("MISSING_DECISION_FIELD")
    for reason in admission.reasons:
        if reason not in notes:
            notes.append(reason)
    cohort = report.groups[signal.record.group]
    if (
        cohort.status in {"LOW_SUPPORT", "REGIME_CHANGED"}
        and cohort.status not in notes
    ):
        notes.append(cohort.status)
    local = [entry for entry in reference if entry.record.group == signal.record.group]
    if len(local) >= 14 and extreme_signal(signal, local):
        notes.append("OUT_OF_REFERENCE")
    return Gate(not notes, tuple(notes), "incumbent" if notes else "trained")
