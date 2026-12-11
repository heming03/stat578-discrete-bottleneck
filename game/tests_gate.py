"""Tests of the decision logic in gate.py on fabricated summaries: every branch of the pre-registered rules, so that the verdict on the real data
cannot be a matter of interpretation after the fact.   python tests_gate.py"""
import copy

import gate


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    assert cond, name


def iv(m, h, n=3):
    return [m, m - h, m + h, n]


def inter(raw=(11.0, 0.8, (11.2, 11.5, 10.8)), norm=(0.31, 0.03, (0.32, 0.33, 0.30)), logit=(0.34, 0.05, (0.35, 0.36, 0.32)), n=3):
    d = {"per_seed": {}}
    for scale, (m, h, per) in (("raw", raw), ("norm", norm), ("logit", logit)):
        d[scale] = {"confirmatory s2-4": iv(m, h, n), "exploratory s0-1": iv(m, h, 2)}
        d["per_seed"][scale] = {str(s): v for s, v in zip((2, 3, 4), per)}
        d["per_seed"][scale].update({"0": m, "1": m})
    return d


def sel(rho, dcls, perm=0.05, bright=0.04, n=(3, 3)):
    return {"spearman": rho, "d_class": dcls, "n": list(n), "d_probe": {"perm6": perm, "bright3": bright}, "dC": {}}


def base():
    return {"interaction": {gate.TARGET: inter(), "7 bits": inter(raw=(4.0, 1.0, (4.0, 4.0, 4.0)))},
            "selection_strict": {"one-hot V=4": sel(0.7, -0.2), gate.TARGET: sel(0.8, -0.3)}, "selection_all": {}}


def test_everything_supported():
    v = gate.decide(base())
    check("HA supported, HB supported, gate EXTEND", v["HA"]["status"] == "SUPPORTED" and v["HB"]["status"] == "SUPPORTED" and v["gate"] == "EXTEND")
    check("... and the claims list the interaction and the selection", len(v["may_claim"]) >= 2)
    check("... HA': 4.0 / 11.0 = 0.36 is between the thresholds: unresolved", v["HA_prime"]["status"] == "UNRESOLVED")


def test_ha_branches():
    s = base()
    s["interaction"][gate.TARGET] = inter(raw=(-2.0, 0.5, (-2.0, -2.1, -1.9)), norm=(-0.05, 0.01, (-0.05, -0.05, -0.05)), logit=(-0.1, 0.02, (-0.1, -0.1, -0.1)))
    v = gate.decide(s)
    check("negative interaction on every scale: REFUTED, STOP", v["HA"]["status"] == "REFUTED" and v["gate"] == "STOP")
    s = base()
    s["interaction"][gate.TARGET] = inter(norm=(-0.05, 0.01, (-0.05, -0.05, -0.05)))
    v = gate.decide(s)
    check("raw positive but normalised negative: NOT CLAIMED (scale-dependent), STOP", v["HA"]["status"] == "NOT CLAIMED" and v["gate"] == "STOP")
    s = base()
    s["interaction"][gate.TARGET] = inter(raw=(2.0, 3.0, (4.0, 3.0, -1.0)))
    v = gate.decide(s)
    check("positive on average but not in every seed and the interval reaches 0: UNRESOLVED, STOP", v["HA"]["status"] == "UNRESOLVED" and v["gate"] == "STOP")
    s = base()
    s["interaction"][gate.TARGET] = inter(n=2)
    check("fewer than three confirmatory seeds: INCOMPLETE", gate.decide(s)["gate"] == "INCOMPLETE")


def test_hb_branches():
    s = base()
    s["selection_strict"] = {"one-hot V=4": sel(0.1, -0.2), gate.TARGET: sel(0.8, -0.3)}
    v = gate.decide(s)
    check("one qualifying channel: HB PARTIAL, the gate's 'at least one channel' is met: EXTEND, but HB is not claimed", v["HB"]["status"] == "PARTIAL" and v["gate"] == "EXTEND" and len(v["may_claim"]) == 1)
    s["selection_strict"] = {"one-hot V=4": sel(0.1, -0.2), gate.TARGET: sel(0.05, -0.3)}
    v = gate.decide(s)
    check("correlation below 0.2 in all channels: HB REFUTED, gate STOP even though HA holds", v["HB"]["status"] == "REFUTED" and v["gate"] == "STOP")
    s["selection_strict"] = {"one-hot V=4": sel(0.9, 0.1), gate.TARGET: sel(0.8, 0.0)}
    v = gate.decide(s)
    check("class information of the word does not fall anywhere: HB REFUTED (general degradation), STOP", v["HB"]["status"] == "REFUTED" and v["gate"] == "STOP")
    s["selection_strict"] = {"one-hot V=4": sel(0.4, -0.2), gate.TARGET: sel(0.3, -0.3)}
    v = gate.decide(s)
    check("moderate correlations (0.3-0.4) with the class falling: HB UNRESOLVED, STOP", v["HB"]["status"] == "UNRESOLVED" and v["gate"] == "STOP")
    s["selection_strict"] = {}
    check("no strict word information: INCOMPLETE", gate.decide(s)["gate"] == "INCOMPLETE")
    s = base()
    s["selection_strict"][gate.TARGET] = sel(0.8, -0.3, perm=-0.05, bright=0.02)
    r = gate.decide(s)["HB"]["channels"][gate.TARGET]
    check("the backbone-probe check is reported separately and does not change the verdict", r["qualifies"] and not r["backbone_probes_rise"])


def test_ha_prime_branches():
    s = base()
    s["interaction"]["7 bits"] = inter(raw=(8.0, 1.0, (8, 8, 8)))
    check("ratio 8 / 11 = 0.73: capacity-like", gate.decide(s)["HA_prime"]["status"] == "CAPACITY-LIKE")
    s["interaction"]["7 bits"] = inter(raw=(1.5, 1.0, (1.5, 1.5, 1.5)))
    check("ratio 1.5 / 11 = 0.14: format-like", gate.decide(s)["HA_prime"]["status"] == "FORMAT-LIKE")
    s["interaction"][gate.TARGET] = inter(raw=(-1.0, 1.0, (-1.0, -1.0, -1.0)))
    check("I(V=128) <= 0: the ratio is undefined", gate.decide(s)["HA_prime"]["status"] == "UNDEFINED")
    s = base()
    del s["interaction"]["7 bits"]
    check("no 7-bit result: HA' INCOMPLETE", gate.decide(s)["HA_prime"]["status"] == "INCOMPLETE")


def test_report_text():
    v = gate.decide(base())
    txt = gate.report(v)
    check("the report names the gate and the claims that must not be made", "GATE: EXTEND" in txt and "Never claim" in txt and "mutual information" in txt)


if __name__ == "__main__":
    for t in (test_everything_supported, test_ha_branches, test_hb_branches, test_ha_prime_branches, test_report_text):
        t()
    print("all gate tests passed")
