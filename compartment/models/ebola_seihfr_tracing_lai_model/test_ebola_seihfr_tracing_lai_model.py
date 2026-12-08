"""Tests for ebola_seihfr_tracing_lai_model.

Analytic checks (reproduction numbers, Legrand Tables 3-4, calibration of the
DRC 2026 defaults) run in the fast suite; checks that integrate the ODE are
marked ``integration``.

Run:
    python -m pytest tests/test_ebola_seihfr_tracing_lai_model.py -v -m "integration or not integration"
"""

import copy
import json
import os
import pathlib
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from compartment.cloud_helpers.s3 import record_and_upload_validation
from compartment.helpers import load_config_from_json
from compartment.models.ebola_seihfr_tracing_lai_model.model import (
    _CLOCK_ON,
    _STOP_DAYS,
    _SINGLE_EFFECT_INTERVENTIONS,
    _TIMING_FIELDS,
    _TIMING_ONLY_INTERVENTIONS,
    EbolaSeihfrTracingLaiModel as M,
    _cfr_at_delay,
    _found_at_onset_share,
    _found_ill_rate,
    _found_ill_wait,
    _late_onset_wait,
    _routing,
)
from compartment.simulation_manager import SimulationManager

MODEL_DIR = pathlib.Path(__file__).resolve().parent.parent / "compartment" / "models" / "ebola_seihfr_tracing_lai_model"
EXAMPLE = json.loads((MODEL_DIR / "example-config.json").read_text())


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _build(cfg):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(cfg, f)
        path = f.name
    try:
        config = load_config_from_json(path)
    finally:
        os.unlink(path)
    config["data"]["getSimulationJob"]["Disease"]["disease_type"] = M.DISEASE_TYPE
    ok, cleaned = record_and_upload_validation("test", config, M.MODEL_KEY, environment=None, mode="local")
    assert ok
    return M(cleaned)


def _run(cfg):
    model = _build(cfg)
    out = SimulationManager(model).run_simulation()
    out = out[..., 0] if out.ndim == 3 else out
    return model, {c: out[:, i] for i, c in enumerate(model.compartment_list)}


def _levers(model, t, prop_inf=0.0):
    """(c, f, theta, delay) on day ``t`` of a dated run (clocks at zero)."""
    st = {c: np.zeros(1) for c in model.compartment_list}
    return tuple(float(np.asarray(v).ravel()[0]) if np.ndim(v) else float(v)
                 for v in model._tracing_and_case_finding(t, prop_inf, st, {}))


def _schema_defaults():
    s = M._cached_schema
    disease = {p.name: p.default for p in s.disease_parameters}
    edges = {e.variable_name: e.parameter.default for e in s.transmission_edges}
    interventions = {i.id: {p.name: p.default for p in i.parameters} for i in s.interventions}
    return disease, edges, interventions


# Contact tracing and case finding run while their entry is in the Interventions
# panel (timing only); how much they do is set by Disease-block parameters, so
# their fields carry their own names. These are the Disease-block values
# model.md documents.
_TRACING_ON = {"tracing_completeness": 26.8, "tracing_follow_up": 86.0}
_TRACING_OFF = {"tracing_completeness": 0.0}
_CASE_FINDING_ON = {"case_finding_theta": 80.0, "case_finding_delay_cut": 25.0}

_ALL = ("community_intervention", "hospital_intervention", "funeral_intervention")
_RESPONSE = _ALL + ("contact_tracing",)            # the default: tracing on
_RESPONSE_CF = _RESPONSE + ("case_finding",)      # ... and case finding on


def _drc_config(interventions=_RESPONSE,
                overrides=None, intervention_overrides=None, population=300000,
                seed_pct=0.02, end_date="2027-03-01"):
    """Config built from the schema defaults (DRC 2026), response from day 0."""
    disease, edges, ivs = _schema_defaults()
    disease.update(overrides or {})
    items = []
    for name in interventions:
        vals = dict(ivs[name], **(intervention_overrides or {}).get(name, {}))
        item = {"Intervention": {"name": name.upper(), "display_name": name},
                "start_date": "2026-09-01", "end_date": None}
        for key in ("transmission_percentage", "adherence_min", "start_date", "end_date",
                    "start_threshold", "end_threshold"):
            if vals.get(key) is not None:
                item[key] = vals[key]
        items.append(item)
    edge = lambda src, tgt, val, key: {  # noqa: E731
        "transmission_edge": {"source": src, "target": tgt, "value_type": "DAYS"}, "value": val,
        "FieldConfigs": {"items": [{"field_key": "value", "has_variance": False, "disease_param": key}]}}
    return {
        "start_date": "2026-09-01", "end_date": end_date,
        "Disease": {"disease_type": M.DISEASE_TYPE, **disease},
        "TransmissionEdges": {"items": [edge("E", "I", edges["alpha"], "ALPHA"),
                                        edge("F", "D", edges["gamma_f"], "GAMMA_F")]},
        "Interventions": {"items": items},
        "admin_zones": [{"name": "zone", "center_lat": 1.56, "center_lon": 30.25,
                         "population": population, "infected_population": seed_pct}],
    }


def _gulu_config(interventions=True):
    """Legrand's Gulu, Uganda 2000 scenario, with the extensions switched off.

    This was the shipped example-config until the example moved to DRC 2026, so
    the values live here now: betas are Legrand's per-week figures divided by 7,
    s_etc = 0 sends every death in H to F as in the paper, and p_alert / p_swab /
    p_detect_rec = 100 switch off the 2026 ascertainment layer. The start date
    (9 Sep 2000) is the one fitted value, chosen to give ~425 onsets.
    """
    cfg = copy.deepcopy(EXAMPLE)
    cfg["start_date"], cfg["end_date"] = "2000-09-09", "2001-02-28"
    cfg["Disease"].update(
        betaI=3.532 / 7, betaH=0.012 / 7, betaF=0.462 / 7,
        gamma_h=4.2, gamma_i=10.0, gamma_d=8.0,
        theta_target=80.0, delta_target=53.0,
        gamma_h_t=2.8, theta_t_target=95.0, kappa_t=100.0,
        cfr_or_day=1.0, s_etc=0.0,
        community_ramp_days=0.0, hospital_ramp_days=0.0, funeral_ramp_days=0.0,
        #                      ^ Legrand's three interventions are steps
        listing_delay=2.0, p_alert=100.0, p_swab=100.0,
        tracing_ramp_days=7.0, case_finding_ramp_days=7.0, p_detect_rec=100.0,
        tracing_completeness=0.0, tracing_follow_up=0.0,
        case_finding_theta=0.0, case_finding_delay_cut=0.0,
        #                      ^ Legrand has neither tracing nor case finding
    )
    cfg["TransmissionEdges"]["items"][0]["value"] = 12.0   # incubation
    cfg["TransmissionEdges"]["items"][1]["value"] = 2.0    # death to burial
    cfg["admin_zones"] = [{"name": "Gulu District, Uganda (2000)",
                           "center_lat": 2.78, "center_lon": 32.3,
                           "population": 470000, "infected_population": 0.0019149}]
    if interventions:
        # adherence_min = 100 so the framework's rate x (1 - adherence x reduction)
        # collapses to Legrand's single effect size rate x (1 - z).
        cfg["Interventions"] = {"items": [
            {"Intervention": {"name": name, "display_name": name},
             "adherence_min": 100.0,
             "transmission_percentage": pct, "start_date": "2000-10-15", "end_date": None}
            for name, pct in (("community_intervention", 88.0),
                              ("hospital_intervention", 100.0),
                              ("funeral_intervention", 100.0))]}
    else:
        cfg["Interventions"] = {"items": []}
    return cfg


def _legrand_config(name):
    """Legrand 2007 Table 3/4 presets (per-week betas / 7), no interventions."""
    cfg = _gulu_config(interventions=False)
    if name == "kikwit":
        cfg["Disease"].update(betaI=0.588 / 7, betaH=0.794 / 7, betaF=7.653 / 7, gamma_h=5.0,
                              gamma_i=10.0, gamma_d=9.6, theta_target=80.0, delta_target=81.0)
        cfg["TransmissionEdges"]["items"][0]["value"] = 7.0
    return cfg


# ---------------------------------------------------------------------------
# Faithfulness to Legrand et al. 2007
# ---------------------------------------------------------------------------

def _legrand_competing_risk_R(betaI, betaH, betaF, theta, Dh, Di, Dd, delta, Df):
    """R by route from Legrand's Table 2 transitions, written independently of the
    model: one shared exit rate from I and from H, with theta1/delta1/delta2
    derived so the hospitalised share is theta and the overall CFR is delta."""
    gh, gi, gd = 1 / Dh, 1 / Di, 1 / Dd
    gih, gdh = 1 / (Di - Dh), 1 / (Dd - Dh)
    d1 = delta * gi / (delta * gi + (1 - delta) * gd)
    d2 = delta * gih / (delta * gih + (1 - delta) * gdh)
    w = theta * (gi * (1 - d1) + gd * d1)
    t1 = w / (w + (1 - theta) * gh)
    out_I = gh * t1 + gi * (1 - t1) * (1 - d1) + gd * (1 - t1) * d1
    p_IH, p_IF = gh * t1 / out_I, gd * (1 - t1) * d1 / out_I
    out_H = gih * (1 - d2) + gdh * d2
    p_HF = gdh * d2 / out_H
    return betaI / out_I, p_IH * betaH / out_H, (p_IF + p_IH * p_HF) * betaF * Df


@pytest.mark.parametrize("name, published", [
    ("kikwit", (0.5, 0.4, 1.8)),   # Legrand Table 4 (rounded)
    ("gulu", (2.6, 0.01, 0.1)),
])
def test_r0_by_route_equals_legrand_formulation_and_table4(name, published):
    model = _build(_legrand_config(name))
    d = model
    legrand = _legrand_competing_risk_R(
        d.betaI, d.betaH, d.betaF, d.theta_target / 100, d.gamma_h, d.gamma_i, d.gamma_d,
        d.delta_target / 100, 1 / float(d.gamma_f))
    routes = model.reproduction_numbers()["by_route_untraced"]
    ours = (routes["community"], routes["treatment_centre"], routes["burial"])
    assert ours == pytest.approx(legrand, rel=1e-6)          # same mean stage times
    assert ours == pytest.approx(published, abs=0.06)          # Table 4


@pytest.mark.integration
def test_gulu_regression():
    """Regression: with the fitted start date Gulu gives ~425 onsets.
    (The start date was fitted to 425, so this guards behaviour, not validity.)"""
    _, o = _run(_gulu_config())
    onsets = float(o["I_total"][-1]) + 9  # + index cases seeded in I
    assert onsets == pytest.approx(425, rel=0.03)
    assert float(o["E_T_total"][-1]) == pytest.approx(0.0, abs=1e-3)


@pytest.mark.integration
def test_shipped_example_config_is_the_drc_scenario():
    """The example config ships the DRC 2026 defaults with the response switched on."""
    disease, _, _ = _schema_defaults()
    for key in ("betaI", "betaH", "betaF", "theta_target", "delta_target", "p_alert", "p_swab"):
        assert EXAMPLE["Disease"][key] == pytest.approx(disease[key]), key
    # Every intervention value must match the schema default too: an earlier version
    # of this file refreshed only the Disease block after a recalibration, leaving the
    # intervention effect sizes stale and the shipped config internally inconsistent.
    _, _, ivs = _schema_defaults()
    for item in EXAMPLE["Interventions"]["items"]:
        iid = item["Intervention"]["name"]
        if iid in _TIMING_ONLY_INTERVENTIONS:
            assert set(item) - {"Intervention"} <= _TIMING_FIELDS, iid   # timing only
            continue
        assert item["transmission_percentage"] == pytest.approx(
            ivs[iid]["transmission_percentage"]), iid
        if "adherence_min" in item:
            assert item["adherence_min"] == pytest.approx(ivs[iid]["adherence_min"]), iid
    names = {i["Intervention"]["name"] for i in EXAMPLE["Interventions"]["items"]}
    # contact tracing is on, case finding (no entry) is off
    assert names == {"community_intervention", "hospital_intervention",
                     "funeral_intervention", "contact_tracing"}
    for key in ("tracing_completeness", "tracing_follow_up",
                "case_finding_theta", "case_finding_delay_cut"):
        assert EXAMPLE["Disease"][key] == pytest.approx(disease[key]), key
    # all four measures start together, one day into the run
    assert {i["start_date"] for i in EXAMPLE["Interventions"]["items"]} == {"2026-05-15"}
    assert EXAMPLE["start_date"] == "2026-05-14"
    model, o = _run(EXAMPLE)
    assert float(o["E_T_total"][-1]) > 0.0           # the traced chain is exercised
    assert float(o["I_total"][-1]) > 0.0
    cfg = {i["Intervention"]["name"]: i for i in EXAMPLE["Interventions"]["items"]}
    # a transmission intervention prevents coverage x effectiveness of its route
    eff = lambda iid: (cfg[iid]["adherence_min"] / 100.0  # noqa: E731
                       * cfg[iid]["transmission_percentage"] / 100.0)
    assert model.reproduction_numbers(
        betaI=model.betaI * (1 - eff("community_intervention")),
        betaH=model.betaH * (1 - eff("hospital_intervention")),
        betaF=model.betaF * (1 - eff("funeral_intervention")),
        completeness=EXAMPLE["Disease"]["tracing_completeness"] / 100.0,
        follow_up=EXAMPLE["Disease"]["tracing_follow_up"] / 100.0,
    )["Rc"] == pytest.approx(0.83, abs=0.02)


# ---------------------------------------------------------------------------
# DRC 2026 defaults and contact tracing (analytic)
# ---------------------------------------------------------------------------

def _post(model, completeness=None, follow_up=None, betaI=None, **kw):
    disease, _, ivs = _schema_defaults()
    # the effect of a transmission intervention is coverage x effectiveness
    z = lambda k: (ivs[k]["adherence_min"] / 100.0  # noqa: E731
                   * ivs[k]["transmission_percentage"] / 100.0)
    return model.reproduction_numbers(
        betaI=model.betaI * (1 - z("community_intervention")) if betaI is None else betaI,
        betaH=model.betaH * (1 - z("hospital_intervention")),
        betaF=model.betaF * (1 - z("funeral_intervention")),
        completeness=_TRACING_ON["tracing_completeness"] / 100.0
        if completeness is None else completeness,
        follow_up=_TRACING_ON["tracing_follow_up"] / 100.0
        if follow_up is None else follow_up, **kw)


def test_drc_defaults_reproduce_calibration_targets():
    """R0, its route split and the two calibrated intervention defaults."""
    model = _build(_drc_config(overrides=_TRACING_ON))
    r0 = model.reproduction_numbers()
    # R0 = 2.16: Bayesian calibration to Ituri's confirmed cases and deaths,
    # 31 May - 25 Oct 2026 (posterior median 2.17, 95% CrI 1.88-2.55); the default
    # set is the posterior draw nearest the marginal medians (see evidence.md).
    assert r0["R_untraced"] == pytest.approx(2.16, abs=0.02)
    split = {k: v / r0["R_untraced"] for k, v in r0["by_route_untraced"].items()}
    assert split == pytest.approx({"community": 0.85, "treatment_centre": 0.015, "burial": 0.135},
                                  abs=0.005)
    # betaH is set as a treatment-centre effectiveness, not a bare rate: a patient-day in
    # admission transmits about 15% as much as a patient-day in the community.
    assert model.betaH / model.betaI == pytest.approx(0.151, abs=0.01)
    r = _post(model)
    # Community reduction and listing completeness from the same Bayesian fit:
    # Rc 0.84 (posterior 0.79-0.88; Ituri's plateau 1 Aug - 25 Oct 2026 gives 0.83).
    # Listing completeness is fitted to the share of confirmed cases who were known
    # contacts in the run (15% by 12 July 2026, CDC MMWR 75(35)).
    assert r["Rc"] == pytest.approx(0.84, abs=0.02)
    assert r["known_contact_share_confirmed"] == pytest.approx(0.15, abs=0.02)


def _reported_shares(model):
    """The sitrep indicators as the model implies them (see evidence.md, "From parameters to the reported indicators")."""
    th, de = model.theta_target / 100, model.delta_target / 100
    p_rec, p_n = model.p_detect_rec / 100, model.p_notify / 100
    confirmed = th + (1 - th) * (de * p_n + (1 - de) * p_rec)
    return {
        "ascertainment": confirmed,
        "confirmed_cfr": de * (th + (1 - th) * p_n) / confirmed,
        "community_share_of_confirmed_deaths": (1 - th) * p_n / (th + (1 - th) * p_n),
        "confirmed_ever_admitted": th / confirmed,
        "intra_cte_deaths_per_confirmed": th * de / confirmed,
        "confirmed_without_outcome": (1 - de) * (1 - th) * p_rec / confirmed,
    }


# INSP SitRep 167, data 28 Oct 2026: 10,274 confirmed, 4,992 deaths, 2,766 discharged
# ("gueris", treatment-centre only by definition), 1,052 currently in treatment centres,
# leaving 1,464 (14.25%) with no recorded outcome.
_EVER_ADMITTED_BRACKET = (0.556, 0.698)   # (D_cte+gueris+in_care)/C  ..  1-D_comm/C
_NO_OUTCOME_RESIDUAL = 0.1425             # upper bound: shared with absconders and lag


def test_severity_defaults_match_the_reported_2026_indicators():
    """theta and p_detect_rec are inverted from the community death share and the
    crude confirmed CFR; everything else is an independent check NOT used in the fit."""
    s = _reported_shares(_build(_drc_config(overrides=_TRACING_ON)))
    # fitted
    assert s["community_share_of_confirmed_deaths"] == pytest.approx(0.621, abs=0.01)
    assert s["confirmed_cfr"] == pytest.approx(0.486, abs=0.01)
    # not fitted
    lo, hi = _EVER_ADMITTED_BRACKET
    assert lo <= s["confirmed_ever_admitted"] <= hi
    assert s["intra_cte_deaths_per_confirmed"] == pytest.approx(0.1843, abs=0.005)
    # A never-admitted detected survivor cannot be recorded as discharged, so it can
    # only sit in the no-recorded-outcome residual, which it shares with absconders.
    assert s["confirmed_without_outcome"] <= _NO_OUTCOME_RESIDUAL
    # Ascertainment: epiforecasts put infections at 16,300-19,700 against 8,116
    # confirmed at 27 Sep, implying 0.41-0.50 (its numerator includes infections not
    # yet symptomatic, so this is a soft lower-bound check).
    assert 0.38 <= s["ascertainment"] <= 0.52


def test_tracing_runs_only_while_its_intervention_is_listed():
    """Contact tracing is on exactly while its entry is in the Interventions panel.

    Without the entry nobody is listed, whatever the tracing parameters say, and
    the run equals one with listing completeness 0; with it, c applies.
    """
    params = {p.name for p in M._cached_schema.disease_parameters}
    assert not params & {"tracing_enabled", "tracing_start_day", "tracing_end_day"}

    off = _build(_drc_config(interventions=_ALL, overrides=_TRACING_ON))
    assert _levers(off, 200.0)[0] == 0.0
    _, o_off = _run(_drc_config(interventions=_ALL, overrides=_TRACING_ON))
    _, o_zero = _run(_drc_config(overrides=_TRACING_OFF))
    for key in ("Confirmed", "ConfirmedDeaths", "E_total"):
        assert o_off[key][-1] == pytest.approx(o_zero[key][-1], rel=1e-6), key
    assert o_off["E_T_total"][-1] == 0.0 and o_off["E_L_total"][-1] == 0.0

    on = _build(_drc_config(overrides=_TRACING_ON))
    assert _levers(on, 200.0)[0] == pytest.approx(_TRACING_ON["tracing_completeness"] / 100.0)


def test_case_finding_runs_only_while_its_intervention_is_listed():
    """Case finding is on exactly while its entry is in the Interventions panel.

    The example has no entry, so the scenario values of the case-finding
    parameters (80% admitted, delay cut by 25%) change nothing until it is added.
    """
    params = {p.name: p for p in M._cached_schema.disease_parameters}
    assert not set(params) & {"case_finding_enabled", "case_finding_start_day",
                              "case_finding_end_day"}
    assert params["case_finding_theta"].default == 80.0
    assert params["case_finding_delay_cut"].default == 25.0

    off = _build(_drc_config(overrides=_TRACING_ON))
    _, _, theta, delay = _levers(off, 200.0)
    assert theta == pytest.approx(off.theta_target / 100.0)
    assert delay == pytest.approx(off.gamma_h)

    on = _build(_drc_config(interventions=_RESPONSE_CF, overrides=_TRACING_ON))
    _, _, theta, delay = _levers(on, 200.0)
    assert theta == pytest.approx(0.80)
    assert delay == pytest.approx(on.gamma_h * 0.75)


@pytest.mark.integration
def test_tracing_alone_does_not_need_the_transmission_interventions():
    """Removing the three transmission interventions leaves tracing on.

    Before tracing had its own entry, an empty intervention list was the only
    sign of the framework's control run, so deleting the three switched tracing
    off as well. Tracing alone must equal tracing with the three kept at 0%.
    """
    _, alone = _run(_drc_config(interventions=("contact_tracing",), overrides=_TRACING_ON))
    zero = {iid: {"transmission_percentage": 0.0} for iid in _ALL}
    _, kept = _run(_drc_config(overrides=_TRACING_ON, intervention_overrides=zero))
    assert float(alone["E_T_total"][-1]) > 0.0
    for key in ("Confirmed", "E_total", "E_T_total", "KnownContact_total"):
        assert alone[key][-1] == pytest.approx(kept[key][-1], rel=1e-5), key


def test_notified_share_is_alerted_times_swabbed():
    """The notified share is not entered: p_notify = p_alert x p_swab for untraced
    deaths, and p_swab alone for traced contacts, whose death is always alerted.
    The death-weighted swab coverage of death alerts measured over October 2026 is
    0.669, which is the default of p_swab and so a ceiling on the notified share."""
    model = _build(_drc_config(overrides=_TRACING_ON))
    assert model.p_swab == pytest.approx(66.9)
    assert model.p_notify == pytest.approx(model.p_alert * model.p_swab / 100)
    assert model.p_notify == pytest.approx(57.0, abs=0.01)     # the calibrated value
    assert model.p_notify_t == pytest.approx(model.p_swab)
    assert model.p_notify <= model.p_notify_t <= 66.9 + 1e-9
    names = {p.name for p in M._cached_schema.disease_parameters}
    assert {"p_alert", "p_swab"} <= names and not {"p_notify", "p_notify_t"} & names
    # an alert share of 100% leaves only the swab step, in both chains
    full = _build(_drc_config(overrides={**_TRACING_ON, "p_alert": 100.0}))
    assert full.p_notify == pytest.approx(full.p_notify_t)


def test_p_notify_is_not_identified_by_the_reported_indicators():
    """Documented identifiability limit: p_notify is not recoverable from the published
    indicators. For ANY p_notify, theta can be re-derived from the community share of
    confirmed deaths (A) and p_detect_rec from the confirmed CFR (B), and the two
    remaining indicators then come out exactly the same -- so they carry no
    information about p_notify."""
    model = _build(_drc_config(overrides=_TRACING_ON))
    base = _reported_shares(model)
    A, B = base["community_share_of_confirmed_deaths"], base["confirmed_cfr"]
    de = model.delta_target / 100
    for p_n in (0.60, 0.75, 0.95):
        th = p_n / (p_n + A / (1 - A))                      # invert A
        den = de * (th + (1 - th) * p_n) / B                # invert B
        p_r = (den - th - (1 - th) * de * p_n) / ((1 - th) * (1 - de))
        # p_notify is derived, so move it through the alert share (swab share at 100%)
        model.p_alert, model.p_swab = p_n * 100, 100.0
        model.theta_target, model.p_detect_rec = th * 100, p_r * 100
        s = _reported_shares(model)
        assert s["community_share_of_confirmed_deaths"] == pytest.approx(A, abs=1e-6)
        assert s["confirmed_cfr"] == pytest.approx(B, abs=1e-6)
        assert s["confirmed_ever_admitted"] == pytest.approx(base["confirmed_ever_admitted"], abs=1e-6)
        assert s["confirmed_without_outcome"] == pytest.approx(base["confirmed_without_outcome"], abs=1e-6)
        assert 0.0 < p_r < 1.0 and 0.0 < th < 1.0


def test_tracing_never_raises_rc_when_treatment_centres_are_safer_than_community():
    """Regression for 'tracing backfires': across the schema ranges, with or
    without case finding, full tracing never raises Rc while admission transmits
    less per day than the community (betaH_eff <= betaI_eff)."""
    model = _build(_drc_config(overrides=_TRACING_ON))
    params = {p.name: p for p in M._cached_schema.disease_parameters}
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(600):
        for name in ("gamma_h", "gamma_i", "gamma_d", "theta_target", "delta_target",
                     "gamma_h_t", "theta_t_target", "kappa_t", "listing_delay", "p_alert",
                     "p_swab",
                     "p_detect_rec", "s_etc", "betaI", "betaH", "betaF"):
            setattr(model, name, float(rng.uniform(params[name].default_min, params[name].default_max)))
        bI = model.betaI * rng.uniform(0.05, 1)
        bH = model.betaH * rng.uniform(0, 1)
        bF = model.betaF * rng.uniform(0, 1)
        if bH > bI:
            continue
        cf = {} if rng.random() < 0.5 else {
            "theta": rng.uniform(model.theta_target / 100, 1), "delay": model.gamma_h * rng.uniform(0.5, 1)}
        off = model.reproduction_numbers(betaI=bI, betaH=bH, betaF=bF, **cf)["Rc"]
        on = model.reproduction_numbers(betaI=bI, betaH=bH, betaF=bF, completeness=1, follow_up=1, **cf)["Rc"]
        assert on <= off + 1e-9
        checked += 1
    assert checked > 400


def test_traced_cfr_is_derived_from_the_delay():
    """Every CFR comes from one odds ratio per day without admission.

    delta_target is the CFR at the baseline delay (gamma_h). A traced case is
    admitted sooner and dies less often; a case never admitted stays out until
    death (gamma_d) and dies more often; case finding shortens the untraced
    delay and lowers that CFR too. None of the three is a free parameter.
    """
    model = _build(_drc_config(overrides=_TRACING_ON))
    de = model.delta_target / 100.0
    r = model.reproduction_numbers()
    # default OR 1.09: traced 7.0 -> 4.7 d, never admitted 7.0 -> 11 d
    assert r["delta_traced"] == pytest.approx(0.251, abs=0.005)
    assert r["delta_never_admitted"] == pytest.approx(0.366, abs=0.005)
    assert r["delta_untraced"] == pytest.approx(de, abs=1e-6)       # at the baseline delay
    assert r["delta_traced"] < de < r["delta_never_admitted"]
    # case finding shortens the untraced delay, so that CFR falls as well
    faster = model.reproduction_numbers(delay=float(model.gamma_h) * 0.75)
    assert faster["delta_untraced"] < de
    assert faster["delta_never_admitted"] == pytest.approx(r["delta_never_admitted"], abs=1e-9)
    # delta_target is DEFINED as the CFR of a case admitted at Dh = gamma_h, so
    # entering a different Dh leaves the admitted CFR at delta and moves the
    # others relative to it: at Dh = 5 a never-admitted case waits 6 days longer
    # than an admitted one instead of 4, so it dies more often
    quick = _build(_drc_config(overrides={**_TRACING_ON, "gamma_h": 5.0})).reproduction_numbers()
    assert quick["delta_untraced"] == pytest.approx(de, abs=1e-6)
    assert quick["delta_never_admitted"] > r["delta_never_admitted"]
    assert quick["delta_traced"] > r["delta_traced"]        # only 0.3 d sooner than Dh now
    # an odds ratio of 1 gives every case the same CFR (Legrand)
    model.cfr_or_day = 1.0
    flat = model.reproduction_numbers()
    for key in ("delta_traced", "delta_untraced", "delta_never_admitted"):
        assert flat[key] == pytest.approx(de, abs=1e-6)
    # and the traced CFR is monotone in the delay advantage
    model.cfr_or_day = 1.09
    model.gamma_h_t = 1.3
    assert model.reproduction_numbers()["delta_traced"] < 0.251


def test_admission_raises_the_confirmed_share_of_traced_cases():
    """Traced cases are confirmed more often, with no separate parameter for it:
    being admitted implies a test, so a higher theta_T feeds detection directly.
    Values at the defaults (never-admitted cases die more often than under
    Legrand's single CFR, and so more of them are swabbed post mortem)."""
    r = _build(_drc_config(overrides=_TRACING_ON)).reproduction_numbers()
    assert r["confirmed_share_untraced"] == pytest.approx(0.431, abs=0.01)
    assert r["confirmed_share_traced"] == pytest.approx(0.853, abs=0.01)


@pytest.mark.integration
def test_s_etc_zero_reproduces_legrands_single_burial_route():
    """Legrand sends every death in H to F. With s_etc = 0 so does this model,
    so every death passes through F and F_total equals all deaths."""
    _, o = _run(_drc_config(overrides={"s_etc": 0.0}))
    assert float(o["F_total"][-1]) == pytest.approx(float(o["Deaths_total"][-1]), rel=1e-3)
    # at the default every death in treatment centres is buried safely instead
    _, o2 = _run(_drc_config(overrides=_TRACING_ON))
    assert float(o2["F_total"][-1]) < float(o2["Deaths_total"][-1])


def test_tracing_has_a_ceiling_set_by_case_detection():
    model = _build(_drc_config(overrides=_TRACING_ON))
    full = _post(model, completeness=1.0, follow_up=1.0)
    assert full["traced_share"] < 0.5
    more = _post(model, completeness=1.0, follow_up=1.0, theta=0.8)
    assert more["traced_share"] > full["traced_share"]


# ---------------------------------------------------------------------------
# Simulation checks
# ---------------------------------------------------------------------------

# the whole response: the three interventions plus tracing and case finding
_ALL_ON = {**_TRACING_ON, **_CASE_FINDING_ON}


@pytest.mark.integration
def test_conservation_and_tracker_identities_with_staggered_interventions():
    # cfr_or_day 1.0: the realised-CFR check at the end is Legrand's single-CFR
    # identity, which holds only when every case shares one CFR.
    cfg = _drc_config(interventions=_RESPONSE_CF, overrides={**_ALL_ON, "cfr_or_day": 1.0})
    items = cfg["Interventions"]["items"]
    # tracing on day 11, case finding on day 31
    for item, start in zip(items, ["2026-09-20", "2026-10-01", "2026-10-10",
                                   "2026-09-12", "2026-10-02"]):
        item["start_date"], item["end_date"] = start, None
    model, o = _run(cfg)
    live = [c for c in model.compartment_list
            if not c.endswith("_total") and c not in M.CUMULATIVE_OUTPUTS]
    N = sum(o[c] for c in live)
    assert np.max(np.abs(N - N[0])) / N[0] < 1e-5
    assert min(float(o[c].min()) for c in model.compartment_list) > -1e-3
    seed = float(o["I"][0])
    downstream = sum(o[c][-1] for c in live if c not in ("S", "E", "E_T", "E_L"))
    end = -1
    # X_total counts all chains; X_T_total and E_L_total are parts of it
    assert o["E_total"][end] == pytest.approx(
        o["E"][end] + o["E_T"][end] + o["E_L"][end] + o["I_total"][end], rel=1e-3)
    assert o["E_T_total"][end] + o["E_L_total"][end] <= o["E_total"][end]
    assert 0.0 < o["FoundIll_total"][end] <= o["E_L_total"][end]
    assert o["I_total"][end] + seed == pytest.approx(downstream, rel=1e-3)
    assert o["E_T_total"][end] <= o["E_total"][end]
    assert o["I_T_total"][end] <= o["I_total"][end]
    assert o["H_T_total"][end] <= o["H_total"][end]
    assert o["Deaths_total"][end] == pytest.approx(o["F"][end] + o["D"][end], rel=1e-3)
    assert o["R_total"][end] == pytest.approx(o["R"][end], rel=1e-3)
    assert o["E_T_total"][end] <= o["Listed_total"][end] <= o["E_total"][end]
    assert o["KnownContact_total"][end] <= o["Confirmed"][end]
    deaths, recs = o["Deaths_total"][end], o["R_total"][end]
    assert deaths / (deaths + recs) == pytest.approx(model.delta_target / 100, abs=0.01)
    # tracing started on day 11, so nothing enters the traced chain before then
    assert float(o["E_T_total"][10]) == pytest.approx(0.0, abs=1e-9)
    assert float(o["E_T_total"][-1]) > 0.0


@pytest.mark.integration
def test_more_tracing_means_fewer_cases():
    onsets = []
    for completeness, follow_up in [(0.0, 82.0), (32.2, 82.0), (100.0, 100.0)]:
        cfg = _drc_config(overrides={"tracing_completeness": completeness,
                                     "tracing_follow_up": follow_up})
        o = _run(cfg)[1]
        onsets.append(float(o["I_total"][-1]))
    assert onsets[0] > onsets[1] > onsets[2]


@pytest.mark.integration
@pytest.mark.parametrize("completeness, grows", [(0.20, True), (0.80, False)])
def test_next_generation_rc_predicts_growth(completeness, grows):
    """Rc from reproduction_numbers() > 1 iff the simulated epidemic grows.

    The community reduction is weakened to 47% (from the calibrated 60.9%) so that
    the two tracing levels straddle Rc = 1; at the defaults Rc is below 1 either way.
    """
    z_comm = 47.0
    cfg = _drc_config(population=10**9, seed_pct=1e-5, end_date="2027-09-01",
                      overrides={**_TRACING_ON, "tracing_completeness": completeness * 100},
                      intervention_overrides={
                          "community_intervention": {"transmission_percentage": z_comm}})
    model, o = _run(cfg)
    rc = _post(model, completeness=completeness, betaI=model.betaI * (1 - z_comm / 100))["Rc"]
    inc = np.diff(o["E_total"])
    assert len(inc) > 260
    assert (rc > 1) == grows
    assert (inc[250] / inc[150] > 1) == grows


@pytest.mark.integration
def test_transmission_interventions_ramp_independently():
    """Each transmission intervention ramps over its own scale-up period.

    0 means a step (Legrand); a longer ramp means less early control and so more
    cases; and the control run, which empties intervention_dict, is unaffected.
    """
    def cases(**ramps):
        _, o = _run(_drc_config(overrides=ramps, end_date="2027-03-01"))
        return float(o["Confirmed"][-1])

    base = cases()
    step = cases(community_ramp_days=0.0)
    slow = cases(community_ramp_days=180.0)
    assert step < base < slow                      # ramp length controls early spread
    # the hospital term carries 1.5% of R0, the burial term 13.5%, so their ramps
    # move the total far less than the community one does
    assert abs(cases(hospital_ramp_days=0.0) - base) < abs(step - base) / 10
    assert cases(funeral_ramp_days=0.0) < base

    # the counterfactual must not see the ramps at all
    def control(**ramps):
        model = _build(_drc_config(overrides=ramps, end_date="2027-03-01"))
        model.intervention_dict = {}
        out = SimulationManager(model).run_simulation()
        out = out[..., 0] if out.ndim == 3 else out
        return float(out[-1, model.compartment_list.index("Confirmed")])

    assert control() == pytest.approx(control(community_ramp_days=0.0), rel=1e-9)


@pytest.mark.integration
def test_control_run_has_no_tracing():
    model = _build(_drc_config(interventions=_RESPONSE_CF, overrides=_ALL_ON))
    model.intervention_dict = {}
    out = SimulationManager(model).run_simulation()
    out = out[..., 0] if out.ndim == 3 else out
    col = {c: i for i, c in enumerate(model.compartment_list)}
    assert out[-1, col["E_T_total"]] == pytest.approx(0.0, abs=1e-6)
    assert out[-1, col["Listed_total"]] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.integration
def test_delay_longer_than_infectious_period_does_not_crash():
    """Uncertainty samples can produce such values; they must not abort a batch."""
    _, o = _run(_drc_config(overrides={"gamma_h": 20.0, "gamma_h_t": 15.0, "gamma_i": 1.0}))
    assert np.isfinite(o["I_total"][-1])


@pytest.mark.integration
def test_cumulative_outputs_reach_the_delivered_series():
    """``Confirmed`` and ``ConfirmedDeaths`` must survive the framework's filter.

    The output formatter drops every column whose name ends in ``_total`` from
    the delivered time series, so a cumulative counter is visible to a user
    only if it is named without that suffix AND is a display group of its own.
    Both also have to be monotone. The other counters are hidden on purpose, by
    that same suffix, and stay available inside the model.
    """
    from compartment.helpers import (
        compute_jax_compartment_deltas,
        get_compartment_delta_grouping,
    )

    model, o = _run(_drc_config(overrides=_TRACING_ON))
    grouping = get_compartment_delta_grouping(M, model.compartment_list)
    for name in M.CUMULATIVE_OUTPUTS:
        assert name in model.compartment_list
        assert not name.endswith("_total"), "the formatter would drop it"
        assert grouping[name] == [name], "needs its own display series"
        assert o[name][-1] > 0
        assert np.all(np.diff(o[name]) >= -1e-6), "a running total cannot fall"

    out = SimulationManager(model).run_simulation()
    out = out[..., 0] if out.ndim == 3 else out
    deltas = compute_jax_compartment_deltas(
        out[:, :, None], M.DISEASE_TYPE, 1, model.compartment_list, model_class=M)
    for name in M.CUMULATIVE_OUTPUTS:
        assert deltas[name] == pytest.approx(float(o[name][-1]), rel=1e-6)

    # the situation-report indicator c was calibrated to (a hidden counter): 15% of
    # confirmed cases by 12 July 2026; exact for end-of-run totals (dated at infection)
    assert o["KnownContact_total"][-1] / o["Confirmed"][-1] == pytest.approx(0.15, abs=0.03)
    # ascertainment: confirmed cases sit well below onsets
    onsets = o["I_total"][-1]
    assert 0.30 < o["Confirmed"][-1] / onsets < 0.50


@pytest.mark.integration
def test_delivered_series_are_legrands_compartments_plus_two_counters():
    """The platform gets nine series: S, E, I, H, F, R, D, Confirmed, ConfirmedDeaths.

    The tracing chains are merged into Legrand's compartments for display, so
    E, I and H are delivered as untraced + listed contacts, and the totals the
    framework reports for those groups count every chain. Everything else the
    model tracks is hidden by the ``_total`` suffix.
    """
    from compartment.helpers import (
        compute_jax_compartment_deltas,
        get_compartment_delta_grouping,
    )

    model, o = _run(_drc_config(overrides=_TRACING_ON))
    grouping = get_compartment_delta_grouping(M, model.compartment_list)
    assert list(grouping) == ["S", "E", "I", "H", "F", "R", "D", "Confirmed", "ConfirmedDeaths"]
    assert grouping["E"] == ["E", "E_T", "E_L"]
    assert grouping["I"] == ["I", "I_T", "I_L"]
    assert grouping["H"] == ["H", "H_T"]
    assert list(M._cached_schema.to_artifact_dict()["compartment_display_order"]) == list(grouping)
    # every compartment is either delivered through a group or hidden by suffix
    delivered = {c for members in grouping.values() for c in members}
    for c in model.compartment_list:
        assert c in delivered or c.endswith("_total"), c
    for hidden in ("Deaths_total", "KnownContact_total", "Listed_total"):
        assert hidden in model.compartment_list

    out = SimulationManager(model).run_simulation()
    out = out[..., 0] if out.ndim == 3 else out
    deltas = compute_jax_compartment_deltas(
        out[:, :, None], M.DISEASE_TYPE, 1, model.compartment_list, model_class=M)
    # the reported total for a merged group counts both chains
    assert o["E_T_total"][-1] > 0
    assert deltas["E"] == pytest.approx(float(o["E_total"][-1]), rel=1e-6)
    assert deltas["I"] == pytest.approx(float(o["I_total"][-1]), rel=1e-6)
    assert deltas["H"] == pytest.approx(float(o["H_total"][-1]), rel=1e-6)
    # and those totals really cover every chain: each infection has left E or is
    # still in it, in one chain or another
    assert float(o["E_total"][-1]) == pytest.approx(
        float(o["E"][-1] + o["E_T"][-1] + o["E_L"][-1] + o["I_total"][-1]), rel=1e-3)


@pytest.mark.integration
def test_cumulative_outputs_do_not_enter_the_force_of_infection():
    """N must be people, not counters.

    CUMULATIVE_OUTPUTS carry no ``_total`` suffix so the framework publishes
    them, which also means a name-suffix test cannot keep them out of the
    population sum. If they leak into N they inflate it monotonically and
    silently dilute transmission - worst in the no-intervention control run,
    where the counters grow to a large fraction of the population.

    Injecting a counter offset changes nothing a person can be infected by, so
    the epidemic must be bit-for-bit unchanged.
    """
    model = _build(_drc_config(interventions=_RESPONSE_CF, overrides=_ALL_ON, end_date="2027-03-01"))
    base = SimulationManager(model).run_simulation()
    base = base[..., 0] if base.ndim == 3 else base

    col = {c: i for i, c in enumerate(model.compartment_list)}
    offset = float(base[:, col["S"]].max())          # same order as the population
    model2 = _build(_drc_config(interventions=_RESPONSE_CF, overrides=_ALL_ON, end_date="2027-03-01"))
    start = np.array(model2.prepare_initial_state())   # (compartments, zones)
    for name in M.CUMULATIVE_OUTPUTS:
        start[col[name], ...] += offset
    model2.population_matrix = start
    bumped = SimulationManager(model2).run_simulation()
    bumped = bumped[..., 0] if bumped.ndim == 3 else bumped

    # rel catches the large compartments, abs the ones that have decayed to ~0;
    # with the counters inside N the gap is 2.4% on a 300k zone, far above both.
    for name in ("S", "E", "I", "H", "E_T", "I_T", "H_T", "E_L", "I_L", "F", "R", "D",
                 "E_total", "E_T_total", "E_L_total", "I_total", "H_total"):
        assert bumped[-1, col[name]] == pytest.approx(
            float(base[-1, col[name]]), rel=1e-5, abs=1e-2), \
            f"{name} moved when a counter was bumped"


def test_declared_fields_match_what_the_model_reads():
    """Declared fields, and their labels, must match what the model can use.

    All four activation fields are declared and all four are read by
    ``_active``: a start/end date pair, or a start/end prevalence threshold.
    Both generic effect-size fields are declared too, carrying the model's own
    labels rather than the framework's "Adherence" / "Transmission Reduction".
    """
    ivs = {i.id: i for i in M._cached_schema.interventions}
    assert set(ivs) == {"community_intervention", "hospital_intervention",
                        "funeral_intervention", "contact_tracing", "case_finding"}
    # contact tracing and case finding carry the four timing fields only
    for iid in _TIMING_ONLY_INTERVENTIONS:
        assert {p.name for p in ivs[iid].parameters} == _TIMING_FIELDS, iid
    for iid, iv in ivs.items():
        if iid in _TIMING_ONLY_INTERVENTIONS:
            continue
        fields = {p.name: p for p in iv.parameters}
        for name in ("start_date", "end_date", "start_threshold", "end_threshold"):
            assert name in fields, (iid, name)        # every activation path works
        for name in ("adherence_min", "transmission_percentage"):
            assert name in fields, (iid, name)
            # relabelled away from the framework's generic names
            assert fields[name].label not in ("Adherence", "Transmission Reduction"), \
                (iid, name, fields[name].label)
    # the three transmission interventions keep coverage x effectiveness
    assert ivs["funeral_intervention"].parameters[0].default == 70.0
    for iid in ("community_intervention", "hospital_intervention"):
        assert {p.name: p.default for p in ivs[iid].parameters}["adherence_min"] == 100.0


def test_threshold_hysteresis_matches_the_framework():
    """Threshold activation must follow the framework's own switching rule.

    ``RuntimeIntervention.compute_threshold_status`` carries a boolean state;
    ``_threshold_active`` reads the scale-up clock instead, which is above zero
    exactly while the intervention has been running. The resulting behaviour has
    to agree: off below the start threshold, on at or above it, and once on it
    stays on until prevalence falls to or below the end threshold. Once off, the
    clock empties within _STOP_DAYS, so switching on again needs the start
    threshold and starts the scale-up from zero.
    """
    m = _build(_drc_config())
    act = lambda iv, prop, clock: float(  # noqa: E731
        m._threshold_active(iv, prop, np.float64(clock)))

    iv = SimpleNamespace(start_threshold=0.01, end_threshold=0.002)
    assert act(iv, 0.005, 0.0) == 0.0       # below start, never ran: off
    assert act(iv, 0.010, 0.0) == 1.0       # at the start threshold: on
    assert act(iv, 0.050, 0.0) == 1.0       # above it: on
    assert act(iv, 0.005, 0.3) == 1.0       # inside the band, running: stays on
    assert act(iv, 0.002, 0.3) == 0.0       # at the end threshold: off
    assert act(iv, 0.000, 0.3) == 0.0       # below it: off
    # a clock that has emptied no longer counts as "already on"
    assert act(iv, 0.005, _CLOCK_ON / 2) == 0.0

    # no end threshold: once on it never switches off, as in the framework
    iv_no_end = SimpleNamespace(start_threshold=0.01, end_threshold=None)
    assert act(iv_no_end, 0.0, 0.3) == 1.0
    assert act(iv_no_end, 0.0, 0.0) == 0.0

    # an end threshold with no start threshold can never switch on
    iv_end_only = SimpleNamespace(start_threshold=None, end_threshold=0.002)
    assert act(iv_end_only, 0.9, 0.3) == 0.0

    # the clock is the share of the scale-up done: 0 to 1 over the scale-up
    # period while on, emptied within _STOP_DAYS once off
    deriv = lambda on, clock, days: float(  # noqa: E731
        m._elapsed_deriv(np.float64(on), np.float64(clock), np.float64(days)))
    assert deriv(1.0, 0.0, 95.0) == pytest.approx(1 / 95)   # active, room to rise
    assert deriv(1.0, 1.0, 95.0) == 0.0                     # active, scale-up complete
    assert deriv(0.0, 0.4, 95.0) == pytest.approx(-1 / _STOP_DAYS)   # off: emptying
    assert deriv(0.0, 0.0, 95.0) == 0.0                     # off and empty
    # a step (scale-up 0) still fills the clock, over one day, so that it can latch
    assert deriv(1.0, 0.0, 0.0) == pytest.approx(1.0) and deriv(1.0, 1.0, 0.0) == 0.0


def test_stopping_is_quick_whatever_the_scale_up():
    """Scale-up is gradual, stopping is not: an intervention is back at zero
    strength _STOP_DAYS after its end date, or after prevalence falls to its end
    threshold, however long its scale-up period."""
    assert _STOP_DAYS <= 0.5
    m = _build(_drc_config())
    start = m.start_date_ordinal
    dated = SimpleNamespace(start_date_ordinal=start, end_date_ordinal=start + 200,
                            start_threshold=None, end_threshold=None)
    strength = lambda t: float(m._ramp(dated, t, 0.0, np.float64(0.0), 95.0)[0])  # noqa: E731
    assert strength(47.5) == pytest.approx(0.5)                     # half way up
    assert strength(200.0) == pytest.approx(1.0)                    # full on the end date
    assert strength(200.0 + _STOP_DAYS / 2) == pytest.approx(0.5)   # stopping
    assert strength(200.0 + _STOP_DAYS) == pytest.approx(0.0)       # stopped
    assert strength(250.0) == 0.0

    by_threshold = SimpleNamespace(start_date_ordinal=None, end_date_ordinal=None,
                                   start_threshold=0.01, end_threshold=0.002)
    ramp = lambda prop, clock: tuple(  # noqa: E731
        float(v) for v in m._ramp(by_threshold, 0.0, prop, np.float64(clock), 95.0))
    assert ramp(0.005, 1.0) == (1.0, 1.0)            # in the band, fully scaled up, on
    assert ramp(0.02, 0.2) == (pytest.approx(0.2), 1.0)     # switched on, scaling up
    # at the end threshold it is off, and the clock - which is the strength -
    # empties from full within _STOP_DAYS
    strength_now, on = ramp(0.002, 1.0)
    assert on == 0.0 and strength_now == pytest.approx(1.0)
    emptying = float(m._elapsed_deriv(np.float64(0.0), np.float64(1.0), np.float64(95.0)))
    assert 1.0 + emptying * _STOP_DAYS == pytest.approx(0.0)


@pytest.mark.integration
def test_threshold_activated_interventions_fire():
    """A prevalence threshold must actually switch an intervention on.

    A threshold just above the seeded prevalence fires within weeks and has to
    bite; one set at 99% can never be reached and has to leave transmission
    alone. The scale-up clock separates the two activation paths: it runs only
    on the threshold branch, and a dated run must leave it at zero so that no
    existing configuration changes answer now that thresholds work.
    """
    def by_threshold(start, end=None, **overrides):
        cfg = _drc_config(overrides=overrides)
        for item in cfg["Interventions"]["items"]:
            item["start_date"] = None
            item["end_date"] = None
            item["start_threshold"] = start      # percent; the framework /100s it
            item["end_threshold"] = end
        return cfg

    m_lo, lo = _run(by_threshold(0.05))
    _, hi = _run(by_threshold(99.0))
    _, dated = _run(_drc_config())

    # fires: the clock fills (scale-up complete) and the epidemic is held down
    assert lo["community_elapsed_total"][-1] == pytest.approx(1.0, abs=1e-4)
    assert lo["E_total"][-1] < 0.5 * hi["E_total"][-1]
    # unreachable threshold: the clock never starts and nothing is applied
    assert hi["community_elapsed_total"][-1] == pytest.approx(0.0, abs=1e-6)
    # dated activation uses the closed-form branch and leaves the clock at zero
    assert dated["community_elapsed_total"][-1] == pytest.approx(0.0, abs=1e-6)
    assert dated["E_total"][-1] < hi["E_total"][-1]

    # with an end threshold the interventions stop when prevalence falls to it,
    # prevalence climbs back, and they start again from zero at the start
    # threshold. A one-week scale-up makes that cycle fit inside this run; the
    # run has to complete, and stopping has to cost infections.
    quick = dict(community_ramp_days=7.0, hospital_ramp_days=7.0, funeral_ramp_days=7.0)
    _, held = _run(by_threshold(0.05, None, **quick))
    _, cyc = _run(by_threshold(0.05, 0.045, **quick))
    clock = np.asarray(cyc["community_elapsed_total"])
    first_full = int(np.argmax(clock > 0.99))
    assert clock[first_full] > 0.99 and clock[first_full:].min() < _CLOCK_ON   # stopped
    assert clock[-1] > _CLOCK_ON or clock[first_full:].max() > 0.99           # and came back
    assert np.isfinite(cyc["E_total"]).all()
    assert cyc["E_total"][-1] > held["E_total"][-1]


def test_tracing_and_case_finding_follow_their_dates():
    """Start and end dates of the two timing-only entries gate their levers.

    They use the same scale-up and quick stop as the other interventions.
    """
    cfg = _drc_config(interventions=_RESPONSE_CF, overrides=_ALL_ON)
    for item in cfg["Interventions"]["items"]:
        if item["Intervention"]["name"].lower() in _TIMING_ONLY_INTERVENTIONS:
            item["start_date"], item["end_date"] = "2026-09-11", "2026-12-10"   # days 10, 100
    m = _build(cfg)
    days = m.tracing_ramp_days
    assert _levers(m, 9.0)[0] == 0.0                                    # not started
    assert _levers(m, 10.0 + days / 2)[0] == pytest.approx(m.tracing_completeness / 200)
    assert _levers(m, 100.0)[0] == pytest.approx(m.tracing_completeness / 100)
    assert _levers(m, 100.0 + _STOP_DAYS / 2)[0] == pytest.approx(m.tracing_completeness / 200)
    c, _, theta, delay = _levers(m, 100.0 + _STOP_DAYS)                 # stopped
    assert c == 0.0
    assert theta == pytest.approx(m.theta_target / 100) and delay == pytest.approx(m.gamma_h)


@pytest.mark.integration
def test_stopping_tracing_part_way_through_costs_cases():
    """An end date has to show up in the epidemic, not just in the ramp."""
    _, keeps = _run(_drc_config(interventions=_RESPONSE_CF, overrides=_ALL_ON))
    cfg = _drc_config(interventions=_RESPONSE_CF, overrides=_ALL_ON)
    for item in cfg["Interventions"]["items"]:
        if item["Intervention"]["name"].lower() in _TIMING_ONLY_INTERVENTIONS:
            item["end_date"] = "2026-10-31"                              # day 60
    _, stops = _run(cfg)
    infections = lambda o: float(o["E_total"][-1])  # noqa: E731
    assert infections(stops) > infections(keeps)
    # and the traced chain stops growing once tracing is wound down
    traced = np.asarray(stops["E_T_total"])
    assert traced[-1] - traced[-30] < 0.01 * (traced[-1] + 1.0)


@pytest.mark.integration
def test_tracing_and_case_finding_start_on_a_threshold():
    """Like the other interventions, the two can be switched on by prevalence.

    A threshold above anything the run reaches leaves them off; one just above
    the seeded prevalence fills their scale-up clocks and puts people in E_T.
    """
    def by_threshold(pct):
        cfg = _drc_config(interventions=_RESPONSE_CF, overrides=_ALL_ON)
        for item in cfg["Interventions"]["items"]:
            if item["Intervention"]["name"].lower() in _TIMING_ONLY_INTERVENTIONS:
                item["start_date"], item["start_threshold"] = None, pct
        return _run(cfg)[1]

    never, fires = by_threshold(99.0), by_threshold(0.05)
    assert float(never["E_T_total"][-1]) == pytest.approx(0.0, abs=1e-6)
    assert float(never["tracing_elapsed_total"][-1]) == pytest.approx(0.0, abs=1e-6)
    assert float(fires["tracing_elapsed_total"][-1]) == pytest.approx(1.0, abs=1e-4)
    assert float(fires["case_finding_elapsed_total"][-1]) == pytest.approx(1.0, abs=1e-4)
    assert float(fires["E_T_total"][-1]) > 0.0
    assert float(fires["E_total"][-1]) < float(never["E_total"][-1])


@pytest.mark.integration
def test_transmission_interventions_apply_coverage_times_effectiveness():
    """The two fields must multiply, and a missing coverage must not zero it.

    The framework turns an absent ``adherence_min`` into 0.0, which would
    silently disable the intervention rather than leave it at full coverage, so
    __init__ fills it in. A coverage that IS given has to be honoured.
    """
    def cases(**over):
        _, o = _run(_drc_config(intervention_overrides=over))
        return float(o["Confirmed"][-1])

    base = cases()
    # halving coverage is the same as halving effectiveness
    half_cov = cases(community_intervention={"adherence_min": 50.0})
    half_eff = cases(community_intervention={"transmission_percentage": 60.9 / 2})
    assert half_cov == pytest.approx(half_eff, rel=1e-6)
    assert half_cov > base                                  # less control, more cases
    # zero coverage is the same as no intervention at all
    none_cov = cases(community_intervention={"adherence_min": 0.0})
    none_eff = cases(community_intervention={"transmission_percentage": 0.0})
    assert none_cov == pytest.approx(none_eff, rel=1e-6)

    # a config that omits coverage entirely must still run at full coverage
    cfg = _drc_config(overrides=_TRACING_ON)
    for item in cfg["Interventions"]["items"]:
        if item["Intervention"]["name"] in _SINGLE_EFFECT_INTERVENTIONS:
            item.pop("adherence_min", None)
    _, o = _run(cfg)
    assert float(o["Confirmed"][-1]) == pytest.approx(base, rel=1e-9)


@pytest.mark.integration
def test_confirmed_deaths_give_the_confirmed_case_cfr():
    """``ConfirmedDeaths / Confirmed`` is the confirmed-case CFR, chain by chain.

    A confirmed death is a death after admission (every admitted case is
    confirmed) or a community death that is notified and swabbed. Both counters
    are booked on the day of the confirming event, so the closed forms hold once
    the outbreak is over: the run is long enough for every case to finish, and
    the seeded cases (untraced, already ill) count with the untraced chain.
    With tracing off the totals must equal the untraced closed form; with
    tracing on, the three chains weighted by their infections, which is what
    exposes the tracing chains pulling the CFR below the untraced value. A
    listed-late case is an untraced case until found and a traced one after, so
    its closed form is the two mixed by the chance of being found.
    """
    def closed_forms(m):
        pc = lambda v: float(v) / 100.0  # noqa: E731
        de, th, dh = pc(m.delta_target), pc(m.theta_target), float(m.gamma_h)
        th_t = max(pc(m.theta_t_target), th)
        dh_t = min(float(m.gamma_h_t), dh)
        # one rule for every CFR, as in equation(): odds x OR per day not admitted
        at = lambda days: float(_cfr_at_delay(de, m.cfr_or_day, days, dh))  # noqa: E731
        de_t, de_c = at(dh_t), at(max(float(m.gamma_d), dh))
        pr = pc(m.p_detect_rec)
        out = {}
        for key, theta, delay, cfr, notify in (("u", th, dh, de, pc(m.p_notify)),
                                               ("t", th_t, dh_t, de_t, pc(m.p_notify_t))):
            r = {k: float(v) for k, v in _routing(theta, delay, float(m.gamma_i),
                                                   float(m.gamma_d), cfr, de_c,
                                                   s_etc=pc(m.s_etc)).items()}
            out[key] = (r["p_IH"] + notify * r["p_IF"] + pr * r["p_IR"],   # confirmed
                        r["p_IH"] * r["p_H_die"] + notify * r["p_IF"])      # confirmed death
            if key == "u":
                leave = r["out_I"]
        # written out independently of _found_ill_rate
        a, L = float(m.alpha), float(m.listing_delay)
        still = np.exp(-a * L)
        p_before, p_during = a / (a + leave), leave / (a + leave) * (1 - still)
        wait = (p_before * (1 / leave + L)
                + p_during * (L - 1 / a + L * still / (1 - still))) / (p_before + p_during)
        found = (1 / wait) / (leave + 1 / wait)
        out["l"] = tuple((1 - found) * out["u"][i] + found * out["t"][i] for i in (0, 1))
        return out

    long_run = "2029-09-01"          # every case has recovered or died by then
    m_off, off = _run(_drc_config(overrides=_TRACING_OFF, end_date=long_run))
    cf = closed_forms(m_off)
    seed = float(off["I"][0])
    ever = float(off["E_total"][-1]) + seed
    assert float(off["Confirmed"][-1]) == pytest.approx(ever * cf["u"][0], rel=1e-4)
    assert float(off["ConfirmedDeaths"][-1]) == pytest.approx(ever * cf["u"][1], rel=1e-4)

    m_on, on = _run(_drc_config(overrides=_TRACING_ON, end_date=long_run))
    cf = closed_forms(m_on)
    wt, wl = float(on["E_T_total"][-1]), float(on["E_L_total"][-1])
    wu = float(on["E_total"][-1]) - wt - wl + float(on["I"][0])   # + seeded cases
    assert wl > 0.0
    assert float(on["Confirmed"][-1]) == pytest.approx(
        wu * cf["u"][0] + wt * cf["t"][0] + wl * cf["l"][0], rel=1e-4)
    assert float(on["ConfirmedDeaths"][-1]) == pytest.approx(
        wu * cf["u"][1] + wt * cf["t"][1] + wl * cf["l"][1], rel=1e-4)
    ratio = float(on["ConfirmedDeaths"][-1] / on["Confirmed"][-1])
    assert ratio < cf["u"][1] / cf["u"][0]          # traced cases lower it
    cd = np.asarray(on["ConfirmedDeaths"])
    assert np.all(np.diff(cd) >= -1e-6)
    assert np.all(cd <= np.asarray(on["Confirmed"]) + 1e-6)


@pytest.mark.integration
def test_confirmed_counts_never_run_ahead_of_events():
    """Counted on the day of confirmation, the two series can never exceed
    what has actually happened, even in an outbreak growing fast at the end of
    the run (no community control). Counted at infection, confirmed deaths
    used to overtake all deaths in such a run."""
    zero = {"community_intervention": {"transmission_percentage": 0.0}}
    _, o = _run(_drc_config(overrides=_TRACING_ON, intervention_overrides=zero))
    assert float(o["E_total"][-1]) > 0.3 * 300000          # still a big, growing outbreak
    cd, deaths = np.asarray(o["ConfirmedDeaths"]), np.asarray(o["Deaths_total"])
    assert np.all(cd <= deaths + 1e-3)
    # every confirmed case has been admitted, has died or has recovered
    left_I = np.asarray(o["H_total"]) + np.asarray(o["Deaths_total"]) + np.asarray(o["R_total"]) \
        - (np.asarray(o["H_total"]) - np.asarray(o["H"]) - np.asarray(o["H_T"]))
    assert np.all(np.asarray(o["Confirmed"]) <= left_I + 1e-3)


def test_tracing_and_case_finding_have_their_own_scale_up_periods():
    """Each of the five measures has its own scale-up period. Contact tracing and
    case finding used to share one; here tracing is at full scale after 10 days
    while case finding, given 40, is a quarter of the way."""
    names = {p.name for p in M._cached_schema.disease_parameters}
    assert {"tracing_ramp_days", "case_finding_ramp_days", "community_ramp_days",
            "hospital_ramp_days", "funeral_ramp_days"} <= names
    assert "ramp_days" not in names
    m = _build(_drc_config(interventions=_RESPONSE_CF, overrides={
        **_TRACING_ON, **_CASE_FINDING_ON,
        "tracing_ramp_days": 10.0, "case_finding_ramp_days": 40.0}))
    theta0, theta1 = m.theta_target / 100, _CASE_FINDING_ON["case_finding_theta"] / 100
    cut = _CASE_FINDING_ON["case_finding_delay_cut"] / 100
    completeness, _, theta, delay = _levers(m, 10.0)
    assert completeness == pytest.approx(m.tracing_completeness / 100)        # fully on
    assert theta == pytest.approx(theta0 + 0.25 * (theta1 - theta0))          # a quarter
    assert delay == pytest.approx(m.gamma_h * (1 - 0.25 * cut))
    completeness, _, theta, delay = _levers(m, 40.0)
    assert theta == pytest.approx(theta1) and delay == pytest.approx(m.gamma_h * (1 - cut))


def test_found_ill_rate_is_one_over_the_mean_wait():
    """``_found_ill_rate`` against a direct simulation of the wait.

    A contact is listed when the source leaves the community (rate ``out_I``)
    plus the listing delay. For contacts whose own symptoms start before that,
    the wait from onset to listing has mean 1 / rate.
    """
    rng = np.random.default_rng(1)
    for out_I, alpha, L in ((0.0958, 0.125, 1.0), (0.2, 0.125, 3.0), (0.0958, 0.125, 0.0)):
        n = 600_000
        listed_at = rng.exponential(1 / out_I, n) + L
        onset_at = rng.exponential(1 / alpha, n)
        wait = (listed_at - onset_at)[listed_at > onset_at]
        assert float(_found_ill_rate(out_I, alpha, L)) == pytest.approx(1 / wait.mean(), rel=0.01)


@pytest.mark.integration
def test_contacts_found_ill_join_the_traced_chain():
    """A listed contact who is already ill when listed is an ordinary case until
    the team finds them, and a traced contact from then on.

    With tracing off the chain is empty. With tracing on, the share of the
    contacts waiting in I_L who are found before they leave the community is
    rho / (out_I + rho), they count as known contacts, and tracing therefore
    achieves more than following up incubating contacts alone would. Contacts
    whose source is detected sooner are partly counted as found at onset: they
    enter E_T directly, on top of the followed-up share of the contacts listed
    while incubating.
    """
    _, off = _run(_drc_config(overrides=_TRACING_OFF))
    assert float(off["E_L_total"][-1]) == pytest.approx(0.0, abs=1e-6)
    assert float(off["FoundIll_total"][-1]) == pytest.approx(0.0, abs=1e-6)

    model, on = _run(_drc_config(overrides=_TRACING_ON, end_date="2027-11-01"))
    r = _post(model)
    late = float(on["E_L_total"][-1])
    found = float(on["FoundIll_total"][-1])
    f = _TRACING_ON["tracing_follow_up"] / 100.0
    at_onset = float(on["E_T_total"][-1]) - f * float(on["Listed_total"][-1])
    assert late > 0.0 and found > 0.0 and at_onset > 0.0
    out_I = r["chains"]["untraced"]["out_I"]
    rho = r["found_ill_rate"]
    # the epidemic is over by the end of the run, so almost no one is left in E_L / I_L
    assert (found - at_onset) / late == pytest.approx(rho / (out_I + rho), rel=0.02)
    # most late contacts have an untraced source, so few are counted as found at onset
    assert at_onset < 0.2 * late
    # found-ill contacts are admitted more often than untraced cases, less than traced ones
    ch = r["chains"]
    assert ch["untraced"]["admitted"] < ch["late"]["admitted"] < ch["traced"]["admitted"]
    assert ch["traced"]["R"] < ch["late"]["R"] < ch["untraced"]["R"]
    # they are counted among the known contacts
    in_time_traced = f * r["listed_share"]
    assert r["known_contact_share_confirmed"] > (
        (ch["traced"]["q"] * in_time_traced
         + ch["untraced"]["q"] * (r["listed_share"] - in_time_traced))
        / (ch["traced"]["q"] * r["traced_share"] + ch["late"]["q"] * r["late_share"]
           + ch["untraced"]["q"] * (1 - r["traced_share"] - r["late_share"])))


def test_found_at_onset_share_reproduces_the_faster_finding_rate():
    """I_L has one finding rate (that of a contact of an untraced source). A
    contact found faster is split: a share x straight into the traced chain, the
    rest into I_L. That split must give the faster rate's own two averages: the
    share found while ill, and the days ill in the community before being found
    or leaving.
    """
    for out_I, rho_ref, rho_j in ((0.0958, 0.0949, 0.161), (0.0958, 0.0949, 1.96),
                                  (0.3, 0.05, 0.051), (0.0958, 0.0949, 0.0949)):
        x = float(_found_at_onset_share(1.0 / rho_j, rho_ref, out_I))
        assert 0.0 <= x <= 1.0
        found = x + (1 - x) * rho_ref / (out_I + rho_ref)
        days_ill = (1 - x) / (out_I + rho_ref)
        assert found == pytest.approx(rho_j / (out_I + rho_j), rel=1e-5)
        assert days_ill == pytest.approx(1.0 / (out_I + rho_j), rel=1e-5)
    # a source already known with no listing delay: found at onset, all of them
    assert float(_found_at_onset_share(0.0, 0.0949, 0.0958)) == pytest.approx(1.0)
    # a source detected later than an untraced one never gives a negative share
    assert float(_found_at_onset_share(1.0 / 0.05, 0.0949, 0.0958)) == 0.0


def test_found_ill_wait_for_each_kind_of_source():
    """The mean wait from onset to listing, against a direct simulation, for a
    source detected after one stage (untraced, traced), after two (a listed-late
    case who is found and then detected as a traced case), and for a source
    already known (the wait is what is left of the listing delay).
    """
    rng = np.random.default_rng(7)
    n, alpha = 800_000, 0.125
    onset = rng.exponential(1 / alpha, n)
    for L in (1.0, 3.0):
        one = rng.exponential(1 / 0.1642, n) + L
        two = rng.exponential(1 / 0.1907, n) + rng.exponential(1 / 0.1642, n) + L
        known = np.full(n, L)
        for listed_at, model_wait in (
                (one, _found_ill_wait(0.1642, alpha, L)),
                (two, _found_ill_wait(0.1907, alpha, L, then_out_I=0.1642)),
                (known, _late_onset_wait(alpha, L))):
            wait = (listed_at - onset)[listed_at > onset]
            assert float(model_wait) == pytest.approx(wait.mean(), rel=0.01)
    # a very short listing delay: half of it on average, and no loss of digits
    assert float(_late_onset_wait(alpha, 1e-3)) == pytest.approx(0.5e-3, rel=1e-3)
    assert float(_late_onset_wait(alpha, 0.0)) == 0.0
    assert float(_late_onset_wait(alpha, 0.08)) == pytest.approx(
        0.08 * (0.5 + alpha * 0.08 / 12), rel=1e-3)        # where the two forms meet


def test_finding_rate_depends_on_the_source():
    """A contact of a traced source is found sooner than a contact of an
    untraced one, and a contact of a source already known sooner still. The
    more of the sources are traced, the more that matters.
    """
    model = _build(_drc_config(overrides=_TRACING_ON))
    r = _post(model)
    rates, shares = r["found_ill_rates"], r["found_at_onset_shares"]
    assert rates["traced"] > rates["untraced"] == r["found_ill_rate"]
    assert rates["late_own_exit"] > rates["late_found_first"] > rates["untraced"]
    assert 0.0 < shares["late_found_first"] < shares["traced"] < shares["known"] < 1.0
    # listed late = waiting in I_L + counted as found at onset
    assert r["listed_late_share"] > r["late_share"] > 0.0
    assert r["traced_share"] > _TRACING_ON["tracing_follow_up"] / 100.0 * r["listed_share"]
    # with every contact listed and followed, traced sources are common
    full = _post(model, completeness=1.0, follow_up=1.0)
    at_onset = lambda x: x["listed_late_share"] - x["late_share"]  # noqa: E731
    assert at_onset(full) / full["listed_late_share"] > 2 * at_onset(r) / r["listed_late_share"]


@pytest.mark.integration
def test_full_tracing_with_any_listing_delay_stays_non_negative():
    """The split of new infections between the chains can never go negative,
    also with every contact listed and followed and with no listing delay."""
    states = ("S", "E", "I", "H", "F", "R", "D", "E_T", "I_T", "H_T", "E_L", "I_L")
    for delay in (0.0, 0.01, 7.0):
        _, o = _run(_drc_config(overrides={"tracing_completeness": 100.0,
                                           "tracing_follow_up": 100.0,
                                           "listing_delay": delay}))
        assert all(np.isfinite(o[k]).all() for k in states)
        assert min(float(o[k].min()) for k in states) > -1e-3
        untraced = float(o["E_total"][-1] - o["E_T_total"][-1] - o["E_L_total"][-1])
        assert untraced > 0.0

