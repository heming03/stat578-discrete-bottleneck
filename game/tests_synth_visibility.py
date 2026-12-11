"""Tests of synth_visibility.py.   python tests_synth_visibility.py     (CPU, seconds)"""
import synth_data as S
import synth_visibility as V

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def test_shares():
    s1 = V.pixel_variance_shares(1.0)
    check("at c = 1 the background carries most of the pixel variance (%.3f) and the colour little (%.3f)" % (s1["bg"], s1["colour"]), 0.8 < s1["bg"] < 0.95 and s1["colour"] < 0.02)
    check("every share is in [0, 1] and the main effects do not exceed the total", all(0 <= v <= 1 for v in s1.values()) and sum(s1.values()) <= 1.0 + 1e-9)
    shares = [V.pixel_variance_shares(c)["bg"] for c in (1.0, 0.5, 0.25, 0.1, 0.05)]
    check("the background's share falls strictly with its contrast: %s" % " ".join("%.3f" % x for x in shares), all(a > b for a, b in zip(shares, shares[1:])))
    check("the colour's share rises when the background's contrast falls", V.pixel_variance_shares(0.05)["colour"] > V.pixel_variance_shares(1.0)["colour"])
    check("the contrast setting is restored after the computation", S.BG_CONTRAST == 1.0)
    check("a second call with the same contrast returns the same numbers (cache)", V.pixel_variance_shares(0.25) == V.pixel_variance_shares(0.25))


def test_winner():
    info = S.cross_view_information(S.CONDITIONS["colour_shared"])
    w1, r1 = V.predicted_winner(info, 1.0)
    w2, r2 = V.predicted_winner(info, 0.05)
    check("colour shared: the data-level product names the background at c = 1 and the colour at c = 0.05 (%s %.1f, %s %.1f)" % (w1, r1, w2, r2), w1 == "bg" and w2 == "colour")
    d = dict(S.CONDITIONS["colour_shared"])
    d["colour"] = 1.0
    w3, _ = V.predicted_winner(S.cross_view_information(d), 0.05)
    check("colour unshared (no information): the colour is never the winner", w3 != "colour")


if __name__ == "__main__":
    test_shares()
    test_winner()
    print("all synth_visibility tests passed" if not failures else "%d test(s) failed: %s" % (len(failures), failures))
    raise SystemExit(1 if failures else 0)
