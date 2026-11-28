from kilngrader.cone_validation.contracts import Assessment
from kilngrader.recipe_drift.contracts import Admission, Check, DriftReport
from kilngrader.recipe_drift.service import decide, group_admissions
from kilngrader.engine import plan
from kilngrader.settings import DEFAULT_DAY, GROUPS


def _assessment(groups, passed=True):
    return Assessment((), None, passed, {"overall": {}, "groups": groups})


def _shifts(statuses):
    checks = {
        group: Check(
            group, statuses.get(group, "STABLE"), 80, 12, None, None, 0.0, {}, {}
        )
        for group in GROUPS
    }
    return DriftReport(checks, 48, 0)


def _stats(loss, reference, receipts):
    return {
        "loss": loss,
        "reference_loss": reference,
        "observed_support": receipts,
        "support": receipts,
    }


def test_self_sufficient_group_admitted_on_own_replay():
    verdicts = group_admissions(
        _assessment({GROUPS[0]: _stats(0.3, 0.9, 20)}), _shifts({})
    )
    assert verdicts[GROUPS[0]].state == "SELF"
    assert verdicts[GROUPS[0]].admitted
    assert verdicts[GROUPS[0]].evidence["receipts"] == 20


def test_proven_worse_own_replay_reverts_despite_factory_pass():
    # 本组回放已证实预测比原估法差，即使全厂过关也退回原估法。
    verdicts = group_admissions(
        _assessment({GROUPS[0]: _stats(1.0, 0.5, 20)}), _shifts({})
    )
    verdict = verdicts[GROUPS[0]]
    assert verdict.state == "REVERTED" and not verdict.admitted
    assert "OWN_REPLAY_WORSE" in verdict.reasons
    assert all(
        verdicts[group].state == "BORROWED" for group in GROUPS[1:]
    )


def test_small_group_borrows_when_stable_and_consistent():
    # 小釉系等本组回执凑齐会错过排窑，满足借样条件即可先用预测。
    verdicts = group_admissions(
        _assessment({GROUPS[1]: _stats(0.3, 0.9, 5)}), _shifts({})
    )
    verdict = verdicts[GROUPS[1]]
    assert verdict.state == "BORROWED" and verdict.admitted


def test_small_group_with_contradicting_receipts_cannot_borrow():
    # 借样只补体量：本组已有回执显示失准时，借来的证据不能让它过关。
    verdicts = group_admissions(
        _assessment({GROUPS[1]: _stats(1.2, 0.5, 5)}), _shifts({})
    )
    verdict = verdicts[GROUPS[1]]
    assert verdict.state == "REVERTED" and not verdict.admitted
    assert "OWN_REPLAY_WORSE" in verdict.reasons


def test_shifted_group_cannot_be_admitted_by_borrowing():
    # 本组样本分布已偏移，别组回放再好也不能替它放行。
    for receipts in (5, 20):
        verdicts = group_admissions(
            _assessment({GROUPS[3]: _stats(0.1, 0.9, receipts)}),
            _shifts({GROUPS[3]: "REGIME_CHANGED"}),
        )
        verdict = verdicts[GROUPS[3]]
        assert verdict.state == "SHIFTED" and not verdict.admitted
        assert "REGIME_CHANGED" in verdict.reasons


def test_unverifiable_distribution_blocks_borrowing():
    verdicts = group_admissions(
        _assessment({GROUPS[2]: _stats(0.2, 0.8, 3)}),
        _shifts({GROUPS[2]: "LOW_SUPPORT"}),
    )
    verdict = verdicts[GROUPS[2]]
    assert verdict.state == "SPARSE" and not verdict.admitted
    assert "BORROWED_EVIDENCE_THIN" in verdict.reasons


def test_factory_gate_failure_reverts_everything():
    verdicts = group_admissions(
        _assessment({GROUPS[0]: _stats(0.1, 0.9, 30)}, passed=False), _shifts({})
    )
    assert all(verdict.state == "GATE_FAILED" for verdict in verdicts.values())
    assert all("BACKTEST_GATE" in verdict.reasons for verdict in verdicts.values())


def test_reverted_group_falls_back_to_incumbent(learning):
    *_, history, _ = learning
    group = GROUPS[1]
    peer = [row for row in history if row.record.group == group]
    report = _shifts({})
    gate = Admission(group, "REVERTED", False, ("OWN_REPLAY_WORSE",), {})
    clean = next(row for row in peer if not row.missing)
    verdict = decide(clean, report, gate, peer)
    assert not verdict.allowed and verdict.source == "incumbent"
    assert "OWN_REPLAY_WORSE" in verdict.reasons


def test_borrowed_group_signal_uses_trained_source(learning):
    *_, history, _ = learning
    group = GROUPS[2]
    peer = [row for row in history if row.record.group == group]
    gate = Admission(group, "BORROWED", True, (), {})
    clean = next(row for row in peer if not row.missing)
    verdict = decide(clean, _shifts({}), gate, peer)
    assert verdict.allowed and verdict.source == "trained"


def test_late_recheck_missing_replay_cutoff_keeps_admission(packet, report):
    # 迟到的复检记录赶不上回放截点（snapshot-1），当次准入结果不变。
    first, last = report.body["evaluation"]["holdout_days"]
    late = {row["case_id"] for row in packet["outcomes"] if row["available"] >= DEFAULT_DAY}
    candidate = next(
        row
        for row in packet["observations"]
        if first <= row["day"] <= last and row["case_id"] not in late
    )
    packet["outcomes"].append(
        {
            "case_id": candidate["case_id"],
            "available": DEFAULT_DAY,
            "value": 30.0,
            "occurred": True,
        }
    )
    result = plan(packet).body
    assert result["intake"]["labels"] == report.body["intake"]["labels"] + 1
    assert result["evaluation"] == report.body["evaluation"]
    assert result["admission"] == report.body["admission"]


def test_current_archive_group_verdicts(report):
    admission = report.body["admission"]
    assert set(admission["groups"]) == set(GROUPS)
    states = {name: row["state"] for name, row in admission["groups"].items()}
    assert states["墨釉装饰"] == "SHIFTED"
    assert all(states[group] == "SELF" for group in GROUPS if group != "墨釉装饰")
    assert admission["admitted"] == [group for group in GROUPS if group != "墨釉装饰"]
