"""Ebola SEIHFR model (Legrand et al. 2007) with contact tracing and case finding.

Base model: Legrand J, Grais RF, Boelle PY, Valleron AJ, Flahault A.
"Understanding the dynamics of Ebola epidemics." Epidemiol Infect.
2007;135(4):610-621. doi:10.1017/S0950268806007217.

The untraced chain is Legrand's model as published: the same three competing
exits from I, the same two from H, and the same derived routing probabilities
theta1, delta1, delta2 (his Table 2). Four additions, all documented in
model.md:

1. **R and D are separate.** Legrand's single "removed" compartment holds
   survivors and buried dead together; here recoveries go to R and burials to
   D. Pure bookkeeping -- both are absorbing and non-infectious.
2. **Safe burial of deaths in treatment centres.** Cases who are never admitted are
   as in Legrand: they leave I for F (death) or R (recovery), and every such
   death gets a traditional funeral. The change is for deaths in H only.
   Legrand sends those to F as well; here a share ``s_etc`` goes straight to D
   instead. With s_etc = 1 no death in treatment centres feeds the funeral route.
3. **Source-based contact tracing**, as parallel chains. A new infection can
   be traced only if its source case is ever detected. If the contact is listed
   while still incubating, they are followed up and run through E_T / I_T / H_T
   with their own admitted share, delay, infectiousness, death notification and
   -- derived from the delay -- case-fatality ratio. If they are listed only
   after symptoms have started (E_L / I_L), they are an ordinary case until the
   team finds them, and join the traced chain from then on (after Browne,
   Gulbudak and Webb 2015). How soon they are found depends on how soon their
   source is detected, so it is worked out per kind of source (untraced,
   traced, listed late, already known). Case finding (the ``case_finding_*``
   parameters) changes the untraced admitted share and delay (a scenario after
   Rivers et al. 2014). Both run while their entry (``contact_tracing``,
   ``case_finding``) is in the Interventions panel, on its dates or thresholds;
   the entry carries only those four timing fields.
4. **The CFR depends on the wait for admission.** Legrand has one CFR. Here the
   odds of death rise by ``cfr_or_day`` per day without admission, so traced
   cases die less often and never-admitted cases more often (``_cfr_at_delay``).
   Set it to 1.0 to reproduce Legrand.

H means admitted to an Ebola treatment centre (ETC) or transit centre; a case
at home or in a general ward is still in I.

Legrand has no contact tracing. His Discussion only suggests it could speed up
hospitalisation after symptom onset, which is the mechanism added here: traced
cases are admitted more often (80% vs 26%) and sooner (4.7 vs 7.0 d).

Scope: tracing is home follow-up, as in DRC 2026. It does not fit a
quarantine-based response such as Kenya's, where 92-98.5% of listed contacts
were quarantined; see model.md.
"""

import logging
import math

import jax.numpy as jnp
import numpy as np

from compartment.model import Model, ValueType
from compartment.parameters import CompartmentDef

logger = logging.getLogger(__name__)

_MIN_DELAY_DAYS = 0.5    # floor on any onset-to-admission delay
# Floor on the stay in H: Di - Dh for survivors and Dd - Dh for deaths, i.e. the
# time from onset to recovery or death, minus the time from onset to admission.
_MIN_GAP_DAYS = 1.0
_EPS = 1e-12
# Stopping is quick, not gradual: a measure that ends is at zero strength
# _STOP_DAYS later, whatever its scale-up period. It is not instantaneous
# because the solver cannot step across a jump that large.
_STOP_DAYS = 0.25
# The scale-up clock of a threshold-activated intervention runs from 0 to 1,
# the share of its scale-up completed. A clock above _CLOCK_ON means "already
# switched on".
_CLOCK_ON = 1e-4
_CLOCK_MIN_DAYS = 1.0    # a step still takes a day to fill the clock, so it can latch


def _routing(theta, Dh, Di, Dd, delta, delta_comm=None, *, s_etc):
    """Legrand's derived routing and the per-day exit rates of I and H.

    A case in I has three exits that race each other: admission after Dh days,
    recovery after Di, death after Dd. Left to race, the share admitted would be
    set by those durations alone (45% at the defaults, 7 / 12 / 11 d), not by
    the user. Legrand's fix is to put a weight on each exit and solve for it:

    * ``theta1`` weights the admission exit so that exactly ``theta`` of cases
      are admitted (26% at the defaults needs theta1 = 0.174);
    * ``delta2`` weights the death exit from H so that admitted cases die at
      ``delta``. This is the CFR the user enters (delta_target: the CFR of a
      case admitted after Dh days, 29%; it needs delta2 = 0.246);
    * ``delta1`` weights the death exit from I so that cases never admitted die
      at ``delta_comm``. The user does not enter this one: it is derived from
      delta_target by ``_cfr_at_delay`` (36.6%; it needs delta1 = 0.346).

    The user sets theta, delta_target and the three durations; theta1, delta1
    and delta2 are internal (Legrand Table 2 caption). Returns flow RATES (per day)
    plus the exit probabilities, which under competing exponential risks are
    independent of the time of exit -- the property the tracing weights rely on.

    ``delta`` is the CFR of the ADMITTED arm, which is what the 2026 identity
    measures (intra-CTE deaths / ever-admitted confirmed cases). ``delta_comm``
    is the CFR of cases who are never admitted. ``equation`` gets both from
    delta_target by one rule, ``_cfr_at_delay``: the odds of death rise by
    ``cfr_or_day`` for each extra day without admission. So ``delta`` equals
    delta_target when admission comes after the entered Dh, is lower when it
    comes sooner (traced cases 25.1%, or case finding), and ``delta_comm`` is
    higher. Left out, ``delta_comm`` equals ``delta``, which is
    Legrand's single-CFR assumption. ``cfr_overall`` is returned as the realised
    CFR of the chain, which equals ``delta`` only when the two arms agree.

    Deaths in H are split here by ``s_etc``: that share is buried safely
    (H -> D), the rest go to a traditional funeral (H -> F). Legrand sends them
    all to F, which is ``s_etc = 0``. ``s_etc`` is keyword-only and required, so
    a caller cannot fall back to Legrand's routing by forgetting it.

    The gaps ``Di - Dh`` and ``Dd - Dh`` are floored so that a sampled delay at
    or beyond the course length cannot produce a negative duration.
    """
    # --- Rates (per day) = 1 / duration (days); g = Legrand's gamma ---------
    Dh = jnp.maximum(Dh, _MIN_DELAY_DAYS)  # onset -> admission, floored at 0.5 d
    gh = 1.0 / Dh                          # admission rate          (gamma_h)
    gi = 1.0 / Di                          # recovery rate, in I     (gamma_i)
    gd = 1.0 / Dd                          # death rate, in I        (gamma_d)
    # In H, the rest of the course: onset-to-outcome minus the time already
    # spent before admission, floored at 1 d.
    gih = 1.0 / jnp.maximum(Di - Dh, _MIN_GAP_DAYS)  # recovery rate, in H  (gamma_ih)
    gdh = 1.0 / jnp.maximum(Dd - Dh, _MIN_GAP_DAYS)  # death rate, in H     (gamma_dh)

    # --- Legrand's weights, solved so the target shares come out exactly ---
    # CFR of cases never admitted (from _cfr_at_delay); delta if not given
    dc = delta if delta_comm is None else jnp.clip(delta_comm, 1e-6, 1.0 - 1e-6)
    # delta1: weight on the death exit from I, so cases never admitted die at dc
    d1 = dc * gi / (dc * gi + (1.0 - dc) * gd + _EPS)
    # delta2: weight on the death exit from H, so admitted cases die at delta
    d2 = delta * gih / (delta * gih + (1.0 - delta) * gdh + _EPS)
    # theta1: weight on the admission exit, so exactly theta of cases are admitted
    # (w = theta x the combined rate of the two non-admission exits)
    w = theta * (gi * (1.0 - d1) + gd * d1)
    t1 = w / (w + (1.0 - theta) * gh + _EPS)

    # --- Exit rates from I (per day, per person in I) -----------------------
    to_H = gh * t1                         # admitted
    to_R = gi * (1.0 - t1) * (1.0 - d1)    # recovers, never admitted
    to_F = gd * (1.0 - t1) * d1            # dies, never admitted (body to F)
    out_I = to_H + to_R + to_F + _EPS      # total exit rate; 1 / out_I = mean time in I

    # --- Exit rates from H (per day, per person in H) -----------------------
    h_die = gdh * d2                       # all deaths in H
    h_to_D = s_etc * h_die                 # ... buried safely (H -> D)
    h_to_F = (1.0 - s_etc) * h_die         # ... given a traditional funeral (H -> F)
    h_to_R = gih * (1.0 - d2)              # recovers in H
    out_H = h_die + h_to_R + _EPS          # total exit rate; 1 / out_H = mean stay in H

    # p_* = probability of each exit = its rate / the total exit rate.
    # _EPS (1e-12) only guards against dividing by zero.
    return {
        "to_H": to_H, "to_R": to_R, "to_F": to_F, "out_I": out_I,
        "h_to_D": h_to_D, "h_to_F": h_to_F, "h_to_R": h_to_R, "out_H": out_H,
        "p_IH": to_H / out_I, "p_IF": to_F / out_I, "p_IR": to_R / out_I,
        "p_HD": h_to_D / out_H, "p_HF": h_to_F / out_H,
        "p_H_die": h_die / out_H,         # CFR of the admitted arm
        # realised CFR of the chain: community deaths + deaths after admission
        "cfr_overall": (to_F + to_H * (h_die / out_H)) / out_I,
    }


def _late_onset_wait(alpha_rate, listing_delay):
    """Mean wait (days) from onset to listing when onset falls in the listing delay.

    The time from the start of the delay to onset is exponential (rate
    ``alpha_rate``) cut off at the delay L, with mean 1/alpha - L*s/(1 - s),
    s = exp(-alpha*L); the wait is what is left of L. For a short delay the
    closed form loses all its digits, so its series L*(1/2 + alpha*L/12) is
    used instead. This is also the whole wait of a contact whose source was
    already known when it infected them (an admitted case, a notified body).
    """
    u = alpha_rate * listing_delay
    still = jnp.exp(-u)
    exact = (listing_delay - 1.0 / alpha_rate
             + listing_delay * still / jnp.maximum(1.0 - still, 1e-12))
    return jnp.where(u < 1e-2, listing_delay * (0.5 + u / 12.0), exact)


def _found_ill_wait(out_I, alpha_rate, listing_delay, then_out_I=None):
    """Mean wait (days), from onset to listing, of a contact already ill when listed.

    A contact is listed once their source case is detected, which takes the
    source's remaining time in the community plus the listing delay. For a
    contact whose symptoms have started before that, the wait from their own
    onset is one of two things:

    * onset came before the source was detected: the rest of the source's time
      in the community (mean 1 / out_I, whatever has already passed), plus the
      listing delay;
    * onset came during the listing delay: what is left of that delay.

    ``then_out_I`` is for a source that is detected only after a second stage:
    a listed-late case who is found (leaving I_L at ``out_I``) and is detected
    when they then leave I_T (at ``then_out_I``). Onset can then also fall in
    the second stage, with only that stage and the listing delay left to wait.
    """
    still = jnp.exp(-alpha_rate * listing_delay)       # P(incubation outlasts the delay)
    during = _late_onset_wait(alpha_rate, listing_delay)
    p_before = alpha_rate / (alpha_rate + out_I)
    if then_out_I is None:
        p_during = out_I / (alpha_rate + out_I) * (1.0 - still)
        total = p_before * (1.0 / out_I + listing_delay) + p_during * during
        return total / (p_before + p_during)
    p_second = out_I / (alpha_rate + out_I) * alpha_rate / (alpha_rate + then_out_I)
    p_during = (out_I / (alpha_rate + out_I) * then_out_I / (alpha_rate + then_out_I)
                * (1.0 - still))
    total = (p_before * (1.0 / out_I + 1.0 / then_out_I + listing_delay)
             + p_second * (1.0 / then_out_I + listing_delay) + p_during * during)
    return total / (p_before + p_second + p_during)


def _found_ill_rate(out_I, alpha_rate, listing_delay):
    """Rate (per day) at which a listed contact who is already ill is found.

    1 / (mean wait from onset to listing), see ``_found_ill_wait``. Treating
    the wait as exponential is an approximation, as in Browne, Gulbudak and
    Webb (2015). The rate depends on how soon the source is detected, so it is
    worked out per kind of source (see ``_found_at_onset_share``).
    """
    return 1.0 / _found_ill_wait(out_I, alpha_rate, listing_delay)


def _found_at_onset_share(wait, rho_ref, out_I):
    """Share of a source's listed-late contacts that enter the traced chain directly.

    I_L is one compartment, so it has one finding rate: ``rho_ref``, that of a
    contact of an untraced source. A contact whose source is detected sooner
    waits less (``wait`` days, i.e. rate 1/wait > rho_ref). Rather than a
    compartment per kind of source, a share x of those contacts is counted as
    found at onset (they enter E_T) and the rest waits in I_L at ``rho_ref``:

        x = 1 - (out_I + rho_ref) / (out_I + 1/wait)

    With that x both averages of the faster rate are reproduced exactly: the
    share found while ill, (1/wait) / (out_I + 1/wait), and the mean days ill
    in the community before being found or leaving, 1 / (out_I + 1/wait).
    ``out_I`` is the rate at which the contact, once ill, leaves the community
    on their own (the untraced chain's). Written with ``wait`` so that a source
    already known (wait -> 0) gives x -> 1 without dividing by zero.
    """
    x = 1.0 - (out_I + rho_ref) * wait / (1.0 + out_I * wait)
    return jnp.clip(x, 0.0, 1.0)


def _cfr_at_delay(delta, or_per_day, days_unadmitted, ref_days):
    """CFR of a case who goes ``days_unadmitted`` days after onset without admission.

    The one rule behind every CFR in the model: the odds of death rise by
    ``or_per_day`` for each additional day without admission. The direction is
    Rosello et al. (eLife 2015; Kikwit 1995, Isiro 2012 Bundibugyo, Boende 2014:
    odds x1.11 per day not hospitalised) and Lindblade et al. (EID 2015: ETC
    admission halves the hazard of death); the default magnitude is calibrated.

    ``delta`` and ``ref_days`` are a pair: delta (delta_target) is the CFR of a
    case admitted after ref_days = Dh (the parameter gamma_h) days. Entering
    Dh = 7 and delta = 29% says "a case admitted 7 days after onset dies 29% of
    the time". Every other CFR follows from how its wait differs from Dh:

    * a traced case is admitted sooner (gamma_h_t), so it dies less often;
    * an untraced case is admitted sooner than Dh once case finding shortens
      the delay, so it dies less often;
    * a case never admitted stays out of a treatment centre until death (gamma_d), so it dies
      more often.

    An odds ratio of 1 gives every case the same CFR, which is Legrand.
    """
    # Keep delta strictly between 0 and 1, so the odds delta / (1 - delta) below
    # stay finite (delta = 100% would divide by zero). No effect on real values.
    de = jnp.clip(delta, 1e-6, 1.0 - 1e-6)
    # CFR -> odds, then x OR once per day of difference from the reference wait.
    # Defaults (delta 0.29, odds 0.408, OR 1.09, reference 7.0 d):
    #   traced, admitted at 4.7 d:   x 1.09^(4.7 - 7) = x 0.820 -> 25.1%
    #   never admitted, until 11 d:  x 1.09^(11 - 7)  = x 1.412 -> 36.6%
    odds = de / (1.0 - de) * jnp.power(or_per_day, days_unadmitted - ref_days)
    return odds / (1.0 + odds)  # odds -> CFR


# The three transmission interventions: each multiplies one transmission
# coefficient by (1 - coverage x effectiveness). A coverage left out of the
# config is read as 100%, not 0 (see __init__).
_SINGLE_EFFECT_INTERVENTIONS = frozenset(
    {"community_intervention", "hospital_intervention", "funeral_intervention"}
)

# The two interventions that change no transmission coefficient. They only
# schedule a measure whose size is set by disease parameters, so their entries
# in the Interventions panel carry the four timing fields and nothing else.
_TIMING_ONLY_INTERVENTIONS = ("contact_tracing", "case_finding")
_TIMING_FIELDS = frozenset({"start_date", "end_date", "start_threshold", "end_threshold"})

# Each intervention carries a clock: a compartment holding the share of its
# scale-up completed, from 0 to 1. Its strength is read from that clock rather
# than from the calendar, which is what lets a prevalence threshold activate it
# - a threshold can switch on at any time, so there is no fixed date to scale up
# from. The _total suffix keeps these five out of the delivered time series
# (the framework drops every such column) and out of the population sum N.
_ELAPSED_COMPARTMENT = {
    "community_intervention": "community_elapsed_total",
    "hospital_intervention": "hospital_elapsed_total",
    "funeral_intervention": "funeral_elapsed_total",
    "contact_tracing": "tracing_elapsed_total",
    "case_finding": "case_finding_elapsed_total",
}

# The framework labels every intervention's two generic fields "Adherence" and
# "Transmission Reduction". For these three that is nearly right, but coverage
# and effectiveness say it better, so they are relabelled here. The results UI
# may or may not honour the label, so every description also spells it out.
_FIELD_LABELS = {
    "community_intervention": {"adherence_min": "Coverage",
                               "transmission_percentage": "Effectiveness"},
    "hospital_intervention": {"adherence_min": "Coverage",
                              "transmission_percentage": "Effectiveness"},
    "funeral_intervention": {"adherence_min": "Safe-Burial Completion",
                             "transmission_percentage": "Effectiveness"},
}


class EbolaSeihfrTracingLaiModel(Model):
    """Legrand's SEIHFR Ebola model with contact tracing and case finding."""

    # The two cumulative counters published as output series in their own
    # right: the pair to set against a situation report. They are running
    # totals, so they are NOT part of the population sum (S, E, I, H, F, R, D
    # and the tracing compartments E_T, I_T, H_T, E_L, I_L); anything checking
    # that sum must skip them. Every other counter is
    # hidden behind the framework's ``_total`` filter (see _TOTAL_COMPARTMENTS).
    CUMULATIVE_OUTPUTS = ("Confirmed", "ConfirmedDeaths")

    # The nine series delivered to the platform. The tracing chains are merged
    # into Legrand's compartments, so the output is his S-E-I-H-F-R(-D) plus the
    # two counters above; E_T / I_T / H_T (followed-up contacts) and E_L / I_L
    # (contacts listed only after onset) stay separate inside the model. Each
    # population key has a matching cumulative ``<key>_total``, which is what
    # the framework reports for the group, so E_total / I_total / H_total count
    # ALL chains.
    COMPARTMENT_DELTA_GROUPING = {
        "S": ["S"],
        "E": ["E", "E_T", "E_L"],
        "I": ["I", "I_T", "I_L"],
        "H": ["H", "H_T"],
        "F": ["F"],
        "R": ["R"],
        "D": ["D"],
        "Confirmed": ["Confirmed"],
        "ConfirmedDeaths": ["ConfirmedDeaths"],
    }

    _TOTAL_COMPARTMENTS = (
        # Labels and descriptions follow the compartment names. "Exposed" is the
        # SEIR sense: infected and incubating, not merely in contact with a case.
        ("E_total", "Exposed Total",
         "Cumulative newly exposed (infected, incubating): entries into E, all chains."),
        ("I_total", "Infectious Total",
         "Cumulative newly infectious (symptom onsets): entries into I, all chains."),
        ("H_total", "Admitted Total",
         "Cumulative newly admitted (admissions): entries into H, all chains."),
        ("E_T_total", "Exposed (traced) Total",
         "Cumulative newly exposed among listed, followed-up contacts: entries into E_T; "
         "part of E_total. Mostly contacts listed while incubating; also the share of "
         "listed-late contacts that is counted as found at onset."),
        ("I_T_total", "Infectious (traced) Total",
         "Cumulative symptom onsets in the traced chain (E_T to I_T); part of I_total. "
         "Contacts found already ill are in FoundIll_total."),
        ("H_T_total", "Admitted (traced) Total",
         "Cumulative newly admitted among traced contacts: entries into H_T; "
         "part of H_total."),
        ("E_L_total", "Exposed (listed late) Total",
         "Cumulative newly exposed among contacts who will be listed only after their "
         "symptoms start and who wait in the community until then: entries into E_L; part "
         "of E_total."),
        ("FoundIll_total", "Contacts Found Ill Total",
         "Cumulative listed contacts found already ill by the tracing team, who are treated "
         "as traced contacts from then on: transfers from I_L to I_T, plus the listed-late "
         "contacts counted as found at onset (counted when infected)."),
        ("Deaths_total", "Deaths Total",
         "Cumulative Ebola deaths in all settings, confirmed or not (= F + D)."),
        # Listed_total: infected people listed as contacts while still incubating.
        # KnownContact_total: confirmed cases who were on a contact list before
        # they were confirmed -- cases found among contacts, not source cases.
        ("KnownContact_total", "Listed Contacts Confirmed Total",
         "Confirmed cases who were on a contact list before they were confirmed: those listed "
         "while incubating, and those found already ill. KnownContact_total / Confirmed is the "
         "situation-report indicator (confirmed cases who were known contacts) that c was "
         "calibrated to."),
        ("Listed_total", "Listed Contacts Infected Total",
         "Cumulative infections in people listed as contacts while still incubating: "
         "infections whose source was detected in time, times c. A share f of them is "
         "followed up and enters E_T."),
        ("F_total", "Traditional Burials Pending Total",
         "Cumulative deaths entering F (bodies given a traditional funeral)."),
        ("R_total", "Recovered Total", "Cumulative recoveries."),
        ("D_total", "Burials Total", "Cumulative burials (safe or traditional) = deaths, lagged."),
        # Scale-up clocks: the share of each intervention's scale-up completed.
        # Used to scale up interventions that are activated by threshold.
        ("community_elapsed_total", "Community Control Scale-up Clock",
         "Share of the scale-up of community transmission control completed, 0 to 1."),
        ("hospital_elapsed_total", "Treatment-Centre Control Scale-up Clock",
         "Share of the scale-up of treatment-centre infection control completed, 0 to 1."),
        ("funeral_elapsed_total", "Safe-Burial Scale-up Clock",
         "Share of the scale-up of safe burial completed, 0 to 1."),
        ("tracing_elapsed_total", "Contact Tracing Scale-up Clock",
         "Share of the scale-up of contact tracing completed, 0 to 1."),
        ("case_finding_elapsed_total", "Case Finding Scale-up Clock",
         "Share of the scale-up of active case finding completed, 0 to 1."),
    )

    @classmethod
    def _add_total_compartments(cls, schema):
        """Append this model's cumulative ``_total`` compartments (assigned in equation)."""
        for cid, label, description in cls._TOTAL_COMPARTMENTS:
            schema.compartments.append(CompartmentDef(id=cid, label=label, description=description))

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    @classmethod
    def define_parameters(cls, schema):
        """Declare compartments, parameters and interventions (defaults: DRC 2026 BVD).

        Args:
            schema (ParameterSchemaBuilder): Builder supplied by the framework.
                This method populates it with the model info and metadata, the
                twelve population compartments, the two cumulative output series
                and the nineteen internal columns, the transmission
                coefficients, the disease parameters (contact tracing and case
                finding among them), the two transmission edges and the five
                interventions: three transmission interventions, and contact
                tracing and case finding, whose entries carry only their timing.

        Returns:
            None: The schema is populated in place.
        """
        schema.set_model_info(
            disease_type="ebola_seihfr_tracing_lai",
            label="Ebola – SEIHFR, contact tracing (Lai, after Legrand et al. 2007)",
            description=(
                "Legrand et al. (2007) SEIHFR Ebola model with community, treatment centres and "
                "traditional-burial transmission, extended with source-based contact "
                "tracing and case finding."
            ),
        )
        schema.set_model_metadata(
            authors=[
                # Legrand et al. are credited in the citations, the label and the
                # description, not as authors of this extension.
                {"name": "Yingsi Lai"},
            ],
            license="Apache-2.0",
            citations=[
                "Legrand J, Grais RF, Boelle PY, Valleron AJ, Flahault A. Understanding the "
                "dynamics of Ebola epidemics. Epidemiol Infect. 2007;135(4):610-621.",
                "Akilimali P, et al. Clinical characteristics of patients infected with "
                "Bundibugyo virus, DRC 2026. N Engl J Med. 2026. doi:10.1056/NEJMc2608070.",
                "Kabasele D, et al. Notes from the field: characteristics and monitoring of "
                "the 2026 outbreak of Ebola disease caused by Bundibugyo virus, DRC, August "
                "2026. MMWR Morb Mortal Wkly Rep. 2026;75(35).",
                "Oraby T, Falay D, Ndeffo-Mbah ML. Impact of detection-isolation-leakage on "
                "the 2026 DRC Bundibugyo ebolavirus outbreak. medRxiv 2026. "
                "doi:10.64898/2026.08.25.26361360.",
                "Verheyden JGL, Nzanzu Mudogo C, Jacquet W. Sub-national heterogeneity in "
                "the time-varying reproduction number, 2026 Bundibugyo virus disease "
                "outbreak, DRC. medRxiv 2026. doi:10.64898/2026.08.19.26360792.",
                "Rosello A, et al. Ebola virus disease in the Democratic Republic of the "
                "Congo, 1976-2014. eLife 2015;4:e09015.",
                "Wanyana MW, et al. Performance and impact of contact tracing in the Sudan "
                "virus outbreak in Uganda, 2022-2023. Int J Infect Dis. 2024;141:106959.",
                "Browne C, Gulbudak H, Webb G. Modeling contact tracing in outbreaks with "
                "application to Ebola. J Theor Biol. 2015;384:33-49.",
                "epiforecasts. BVDOutbreakSize: real-time estimates of the 2026 Bundibugyo "
                "virus outbreak. https://epiforecasts.io/BVDOutbreakSize/",
                "Institut National de Sante Publique (DRC). Situation reports, maladie a "
                "virus Ebola (Bundibugyo), 2026.",
            ],
            model_type=(
                "Compartmental (deterministic SEIHFR with parallel contact-tracing chains)"
            ),
            diseases=["Ebola disease"],
            transmission_routes=[
                "Direct contact in the community (incl. health facilities before diagnosis)",
                "Treatment centre (ETC)",
                "Traditional burial",
            ],
            questions_answered=[
                "How do case finding, contact tracing, infection control and safe burials "
                "combine to change confirmed cases and deaths?",
                "How much can contact tracing add when only the contacts of detected cases "
                "can be listed, and how does that compare with finding cases sooner?",
            ],
            key_assumptions=[
                "Homogeneous mixing within one population (one health zone per run).",
                "Legrand's competing-risk exits with exponential stage durations, so the "
                "time a case leaves I is independent of whether it is admitted, dies or "
                "recovers; the entered onset-to-admission delay is a route rate, not the "
                "realised wait.",
                "The case-fatality ratio depends on the wait for admission: the odds of death "
                "rise by a fixed factor (cfr_or_day) for each day without it. The entered CFR "
                "is that of a case admitted after the entered onset-to-admission delay; cases "
                "admitted sooner (traced cases, case finding) die less often and cases never "
                "admitted die more often.",
                "Only infections caused by detected cases can be traced. A contact listed while "
                "still incubating is followed up from before onset. A contact listed after "
                "symptoms start is an ordinary case until the team finds them, and is treated "
                "as a traced contact from then on.",
                "Contact tracing is home follow-up, not quarantine: listed contacts who are "
                "not infected keep their normal exposure and transmission, so tracing acts "
                "only by finding infected people sooner (DRC 2026 regime).",
                "Each transmission intervention starts on a date or at a prevalence "
                "threshold and scales up linearly over its own scale-up period (0 gives "
                "Legrand's step). Contact tracing and case finding are scheduled the same "
                "way and also scale up linearly.",
            ],
            applicability=(
                "A filovirus outbreak in a single population where transmission runs "
                "through community contact, treatment centres and traditional burial, and the "
                "response is built from case finding, contact tracing, infection control "
                "and safe burial. Defaults describe the 2026 Bundibugyo outbreak in DRC; "
                "the structure is Legrand's and applies to Sudan and Zaire virus outbreaks "
                "once the parameters are changed. Comparing control measures against each "
                "other: which lever reduces cases and deaths, and by how much, including "
                "the ceiling on contact tracing. Reproducing Legrand et al. (2007) exactly, "
                "by setting s_etc = 0, cfr_or_day = 1.0 and the scale-up periods to 0, and "
                "leaving the contact_tracing and case_finding entries out of the scenario. A "
                "single health zone at a time. For several zones, run each with its own "
                "beta scale and community reduction refitted to that zone's incidence."
            ),
            not_for=(
                "Forecasting. The route split of R0 is an assumption, and the community "
                "reduction and contact-listing completeness are calibrated to Ituri's "
                "case and death curve and to the known-contact share, not measured. "
                "A quarantine-based "
                "response. Listed contacts who are not infected are not removed from the "
                "mixing pool, so for a programme that quarantines contacts (Kenya 2026, "
                "92-98.5% quarantined) this model overstates spread. Treatment-centre bed "
                "planning. The treatment-centre stay is the remainder of the course (4.71 days "
                "untraced, 7.05 traced) while real discharge requires two negative PCR "
                "tests, so bed demand is understated. Small introductions and fadeout. The "
                "model is deterministic and has no outbreak-size distribution; use a "
                "stochastic model instead. Precise estimates of deaths averted by earlier "
                "admission. The CFR responds to the wait for admission through one fitted "
                "odds ratio (cfr_or_day), so the mortality benefit of case finding and "
                "tracing is indicative only. Spread between "
                "administrative zones. There is no mobility term; zones run independently."
            ),
            constraints=(
                "One homogeneously mixing population per zone; no age structure, no contact "
                "matrix, no travel between zones. Deterministic ODE; stage durations are "
                "exponential, where the 2026 data imply a shape parameter of about 4-5 for "
                "incubation and onset-to-death. No capacity limits on treatment-centre beds or "
                "tracing teams, although Nord-Kivu treatment centres ran at 90-143% "
                "occupancy in 2026. No escape from treatment centres (no H to I leak), although "
                "absconding is measured and Oraby et al. fit it at 0.034/day. The "
                "population N is fixed and includes the dead, as in Legrand; there are no "
                "births, deaths from other causes or migration. Runs spanning more than "
                "about a year are returned on a coarser time grid, because the framework "
                "caps the number of output points."
            ),
            biases=(
                "The community / treatment centre / burial split of R0 (85 / 1.5 / 13.5 percent) "
                "is a prior, not a measurement: no 2026 study identifies it, because place "
                "of acquisition is not recorded on the case investigation form. It drives "
                "how much safe burial and infection control can achieve; run the burial "
                "share at 8% and 25%. Defaults are a composite of 2026 indicators from "
                "different dates - delays from May-June, the known-contact share from July, "
                "theta, CFR, burials and follow-up from October - not one snapshot. "
                "Contact-listing completeness is calibrated to a known-contact share last "
                "published on 12 July 2026, so that target is almost five months old. "
                "Onset-to-admission rests on onset-to-sampling as a proxy, which "
                "post-mortem swabs inflate, so the delay is if anything an upper bound. "
                "Pre-admission infectiousness of traced cases is left at 100%, which is "
                "deliberately conservative: the benefit of tracing is if anything "
                "understated. The generation interval is 18.8 days here against the 15.3 "
                "days that 2026 analyses borrow from West Africa, no Bundibugyo serial "
                "interval having ever been measured, so growth rates convert to higher R0 "
                "in this model. Contact follow-up of 86% is Ituri's own measured rate "
                "averaged over the fitted period, but it rose through it (78% mid-July, "
                "88% late August, 93% late October) and the model holds it constant; other "
                "provinces ran 73-99% on the same day. The Bayesian fit treats "
                "the intervals between situation reports as independent, so its credible "
                "intervals are probably somewhat narrow."
            ),
            validation=(
                "Reproduces Legrand et al. (2007) Table 4 with his own parameters: Kikwit "
                "R0 = 2.69 (community 0.50, hospital 0.42, burial 1.77) and Gulu R0 = 2.67 "
                "(2.60, 0.007, 0.07), checked in tests against an independently written "
                "implementation of his Table 2 transitions. With the tracing chains included "
                "(18% of confirmed cases), the 2026 severity indicators are matched: "
                "community share of confirmed deaths 0.627 (reported 0.621) and "
                "confirmed-case CFR 0.488 (0.486). The odds of death rise 1.09x per day "
                "without admission (cfr_or_day; prior Rosello et al. 1.11), which gives "
                "traced cases a CFR of 25.1% and never-admitted cases 36.6% against 29% "
                "for a case admitted at Dh. The CFR of admitted cases, 0.281, sits inside "
                "the 0.264-0.331 bracket from the published counts. External checks: "
                "confirmed-ever-admitted 0.647 falls inside the measured 0.556-0.698 "
                "bracket, the no-recorded-outcome share 0.046 stays under its 0.1425 "
                "ceiling, and ascertainment 0.47 sits in the 0.41-0.50 independently "
                "inferred by epiforecasts. R0, the community reduction, listing "
                "completeness, cfr_or_day, the seed and the scale-up period are "
                "calibrated jointly (Bayesian, NUTS) to Ituri's confirmed cases and deaths "
                "between situation reports, 31 May - 25 Oct 2026, and to the known-contact "
                "share: R0 2.16 (95% credible interval 1.92-2.54) and Rc 0.837 "
                "(0.78-0.88), against R = 0.83 read from the 1 Aug - 25 Oct plateau. Out "
                "of sample (data after 25 October set no parameter), cumulative confirmed "
                "cases on 3, 17 and 24 November and 1 December 2026 are within 3.4% of the "
                "reports and confirmed deaths within 1%. The province was chosen over "
                "the national curve "
                "because the national series superimposes eight provinces and inverts to "
                "only 1.56. No single run reproduces the whole 2026 trajectory and the "
                "model is not meant to: it is single-zone, so it cannot produce the "
                "geographic expansion that kept national incidence climbing through July."
            ),
        )

        # --- Compartments (Legrand's six, with R/D split and the tracing chains) ---
        add = schema.add_compartment
        add("S", "Susceptible", "Not yet infected.")
        # E / I / H are delivered with their traced counterparts added in (see
        # COMPARTMENT_DELTA_GROUPING), so their labels describe the merged series.
        add("E", "Exposed", "Incubating. Delivered as untraced plus listed contacts "
            "(E + E_T + E_L).")
        add("I", "Infectious in the community",
            "Symptomatic and not yet admitted — community, households, and general health "
            "facilities before diagnosis. Delivered as I + I_T + I_L.", infective=True)
        add("H", "In treatment centre (ETC)", "In a treatment centre. Delivered as H + H_T.",
            infective=True)
        add("F", "Dead, awaiting traditional burial",
            "Body infectious during a traditional funeral.", infective=True)
        add("R", "Recovered", "Survived; no longer infectious.")
        add("D", "Dead, buried", "Buried (safely, or after a traditional funeral).")
        add("E_T", "Exposed (traced contact)",
            "Incubating listed contact under follow-up. Internal: delivered within E.")
        add("I_T", "Infectious in the community (traced)",
            "Symptomatic traced contact, not yet admitted. Internal: delivered within I.",
            infective=True)
        add("H_T", "In treatment centre, traced",
            "Traced contact in a treatment centre. Internal: delivered within H.", infective=True)
        add("E_L", "Exposed (listed late)",
            "Incubating contact who will be listed only after symptoms start. Internal: "
            "delivered within E.")
        add("I_L", "Infectious in the community (listed late)",
            "Symptomatic contact not yet found by the tracing team. Internal: delivered "
            "within I.", infective=True)

        # --- Cumulative output series (running totals, not population) ------
        add("Confirmed", "Confirmed cases (cumulative)",
            "Cumulative confirmed cases, counted on the day they are confirmed: at admission, "
            "at a notified death in the community, or when a community survivor is detected. "
            "Compare with a reported confirmed-case count.")
        add("ConfirmedDeaths", "Confirmed deaths (cumulative)",
            "Cumulative deaths among confirmed cases, counted on the day of death: deaths in "
            "treatment centres and notified deaths in the community. ConfirmedDeaths / Confirmed is "
            "the confirmed-case CFR.")

        # --- Framework edges (everything else is routed by hand) ------------
        schema.add_transmission_parameter(
            source="E", target="I", variable_name="alpha",
            label="Incubation Period (E->I)",
            description=(
                "Mean incubation period, shared by all chains. It decides whether a contact is "
                "still incubating when listed."
            ),
            default=8.0, default_min=6.3, default_max=12.0,
            min_value=1.0, max_value=30.0, unit="days", value_type=ValueType.DAYS,
        )
        schema.add_transmission_parameter(
            source="F", target="D", variable_name="gamma_f",
            label="Death-to-Burial Period (F->D)",
            description=(
                "Mean time a body stays infectious before a traditional funeral ends. Also the "
                "lag between a death and its burial (F -> D)."
            ),
            default=2.0, default_min=1.0, default_max=4.0,
            min_value=0.5, max_value=14.0, unit="days", value_type=ValueType.DAYS,
        )

        # --- Transmission coefficients --------------------------------------
        schema.add_parameter(
            name="betaI", label="Transmission Rate — Community (βI)",
            description=(
                "Per-day transmission from symptomatic cases not yet admitted: community, households, "
                "and general health facilities, private clinics and traditional healers before "
                "diagnosis."
            ),
            value_type=ValueType.RATE, default=0.176, default_min=0.1563, default_max=0.2068,
            min_value=0.0, max_value=5.0, unit="per day",
        )
        schema.add_parameter(
            name="betaH", label="Transmission Rate — Treatment Centre (βH)",
            description=(
                "Per-day transmission from patients inside a treatment centre, including to staff "
                "and attendants. Can be read as a treatment-centre effectiveness: betaH = (1 - "
                "effectiveness) x betaI. At 0 the Treatment-Centre Infection Control intervention "
                "has no effect."
            ),
            value_type=ValueType.RATE, default=0.0265, default_min=0.0235, default_max=0.0311,
            min_value=0.0, max_value=5.0, unit="per day",
        )
        schema.add_parameter(
            name="betaF", label="Transmission Rate — Traditional Burial (βF)",
            description=(
                "Per-day transmission from a body during a traditional funeral. Enter the value "
                "before any safe burial: safe burial is applied separately, by the Safe Burial "
                "intervention for community deaths and by s_etc for deaths in treatment centres."
            ),
            value_type=ValueType.RATE, default=0.5388, default_min=0.4784, default_max=0.6328,
            min_value=0.0, max_value=5.0, unit="per day",
        )

        # --- Natural history and care (FLOAT = days, used directly) ---------
        schema.add_parameter(
            name="gamma_h", label="Onset to Admission, untraced (days)",
            description=(
                "Mean delay from symptom onset to admission for untraced cases (Dh). The "
                "admitted-arm CFR (delta_target) is the CFR of a case admitted after this delay. "
                "Because admission competes with recovery and death, the average time a case "
                "actually spends in the community is longer than this value."
            ),
            value_type=ValueType.FLOAT, default=7.0, default_min=5.0, default_max=10.0,
            min_value=0.5, max_value=30.0, unit="days",
        )
        schema.add_parameter(
            name="gamma_i", label="Onset to End of Infectiousness, Survivors (days)",
            description=(
                "Mean time from symptom onset to the end of infectiousness in survivors. Shorter "
                "than a treatment-centre stay, so treatment-centre bed demand is understated."
            ),
            value_type=ValueType.FLOAT, default=12.0, default_min=10.0, default_max=17.0,
            min_value=1.0, max_value=40.0, unit="days",
        )
        schema.add_parameter(
            name="gamma_d", label="Onset to Death (days)",
            description=(
                "Mean time from onset to death."
            ),
            value_type=ValueType.FLOAT, default=11.0, default_min=8.0, default_max=14.0,
            min_value=1.0, max_value=40.0, unit="days",
        )
        schema.add_parameter(
            name="theta_target", label="Admitted Share, untraced (θ)",
            description=(
                "Share of untraced symptomatic cases who are ever admitted. The denominator is "
                "all symptomatic cases, detected or not, so it is lower than the share of "
                "confirmed cases who are admitted."
            ),
            value_type=ValueType.PERCENTAGE, default=26.0, default_min=22.0, default_max=29.0,
            min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_parameter(
            name="delta_target", label="Case-Fatality Ratio, admitted arm (δ)",
            description=(
                "Case-fatality ratio of a case admitted Dh days after onset (the Onset to "
                "Admission parameter). Every other CFR is derived from it through cfr_or_day: "
                "lower when admission comes sooner, higher for cases never admitted. Not a "
                "situation report's CFR, which counts confirmed cases only; compare that with "
                "ConfirmedDeaths / Confirmed."
            ),
            value_type=ValueType.PERCENTAGE, default=29.0, default_min=27.0, default_max=33.0,
            min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_parameter(
            name="s_etc", label="Safe Burial of Deaths in Treatment Centres",
            description=(
                "Share of deaths in treatment centres that are buried safely and cause no funeral "
                "transmission; the rest get a traditional funeral (F). Deaths outside treatment centres "
                "always go to F. Set to 0 to reproduce Legrand."
            ),
            value_type=ValueType.PERCENTAGE, default=100.0, default_min=80.0, default_max=100.0,
            min_value=0.0, max_value=100.0, unit="%",
        )

        # --- Contact tracing ------------------------------------------------
        schema.add_parameter(
            name="gamma_h_t", label="Onset to Admission, traced contacts (days)",
            description=(
                "Mean delay from symptom onset to admission for traced contacts. Held at or below "
                "the untraced delay."
            ),
            value_type=ValueType.FLOAT, default=4.7, default_min=3.0, default_max=5.5,
            min_value=0.5, max_value=30.0, unit="days",
        )
        schema.add_parameter(
            name="theta_t_target", label="Admitted Share, traced contacts",
            description=(
                "Share of traced cases who are ever admitted. Held at or above the untraced "
                "share."
            ),
            value_type=ValueType.PERCENTAGE, default=80.0, default_min=60.0, default_max=100.0,
            min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_parameter(
            name="kappa_t", label="Pre-admission Infectiousness, traced contacts",
            description=(
                "Per-day infectiousness of a traced case before admission, relative to an "
                "untraced case. At 100% tracing helps only by speeding admission."
            ),
            value_type=ValueType.PERCENTAGE, default=100.0, default_min=24.0, default_max=100.0,
            min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_parameter(
            name="cfr_or_day", label="Odds Ratio of Death per Day without Admission",
            description=(
                "Odds ratio of death for each additional day a case goes without admission. It sets "
                "every CFR relative to delta_target: lower for traced cases, who are admitted "
                "sooner, and for any case once case finding shortens the delay; higher for cases "
                "never admitted. 1.0 gives every case the same CFR (Legrand)."
            ),
            value_type=ValueType.FLOAT, default=1.09, default_min=1.01, default_max=1.16,
            min_value=1.0, max_value=2.0, unit="odds ratio per day",
        )
        schema.add_parameter(
            name="listing_delay", label="Detection to Contact Listing (days)",
            description=(
                "Delay from detecting a case to listing its contacts. The longer it is, the "
                "more contacts are already ill when listed."
            ),
            value_type=ValueType.FLOAT, default=1.0, default_min=0.5, default_max=3.0,
            min_value=0.0, max_value=21.0, unit="days",
        )
        # A death outside treatment centres is confirmed only if it is alerted AND then
        # swabbed. The product is the notified share (see the p_notify property).
        schema.add_parameter(
            name="p_alert", label="Community Deaths Alerted",
            description=(
                "Share of deaths outside treatment centres that are reported to the response. Applies to "
                "untraced cases; the death of a traced contact is always reported, because the "
                "contact is seen daily."
            ),
            value_type=ValueType.PERCENTAGE, default=85.2, default_min=70.0, default_max=100.0,
            min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_parameter(
            name="p_swab", label="Alerted Deaths Swabbed",
            description=(
                "Share of reported deaths outside treatment centres that are swabbed, so that they count "
                "as confirmed deaths and their contacts can be listed. Shared by all chains."
            ),
            value_type=ValueType.PERCENTAGE, default=66.9, default_min=62.0, default_max=72.0,
            min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_parameter(
            name="p_detect_rec", label="Community Survivors Detected",
            description=(
                "Share of cases who are never admitted and survive but are tested while ill, so "
                "that they count as confirmed cases and their contacts can be listed. Shared by "
                "all chains."
            ),
            value_type=ValueType.PERCENTAGE, default=5.0, default_min=3.0, default_max=12.0,
            min_value=0.0, max_value=100.0, unit="%",
        )

        # --- Contact tracing and case finding --------------------------------
        # WHEN these two run is set in the Interventions panel (an entry
        # "contact_tracing" or "case_finding" with a start/end date or
        # threshold; no entry = off). HOW MUCH they do is set here, so that each
        # quantity carries its own name: the framework's generic intervention
        # fields are labelled "Adherence" and "Transmission Reduction", which is
        # not what listing completeness or follow-up are.
        schema.add_parameter(
            name="tracing_completeness", label="Contact Listing Completeness (c)",
            description=(
                "Share of a detected case's contacts who are put on the contact list. Only "
                "detected cases have their contacts listed."
            ),
            value_type=ValueType.PERCENTAGE, default=26.8, default_min=18.7, default_max=35.5,
            min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_parameter(
            name="tracing_follow_up", label="Contact Follow-up Rate (f)",
            description=(
                "Share of listed contacts the team actually visits: followed up until symptom "
                "onset if still incubating, found if already ill."
            ),
            value_type=ValueType.PERCENTAGE, default=86.0, default_min=78.0, default_max=93.0,
            min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_parameter(
            name="case_finding_theta", label="Admitted Share with Case Finding (θ′)",
            description=(
                "Share of all symptomatic cases ever admitted once active case finding is at full "
                "scale; replaces the Admitted Share (theta). 0 leaves the admitted share unchanged."
            ),
            value_type=ValueType.PERCENTAGE, default=80.0, default_min=0.0, default_max=90.0,
            min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_parameter(
            name="case_finding_delay_cut", label="Onset-to-Admission Delay Reduction",
            description=(
                "Proportional reduction in the onset-to-admission delay from active case finding. "
                "0 means no reduction."
            ),
            value_type=ValueType.PERCENTAGE, default=25.0, default_min=0.0, default_max=50.0,
            min_value=0.0, max_value=90.0, unit="%",
        )
        # --- Scale-up periods: one per measure ------------------------------
        # (id, label, what, default, range low, range high, minimum, maximum)
        for _iid, _label, _what, _dflt, _lo, _hi, _min, _max in (
            ("tracing", "Contact Tracing", "contact tracing", 7.0, 3.0, 21.0, 1.0, 60.0),
            ("case_finding", "Case Finding", "active case finding", 7.0, 3.0, 21.0, 1.0, 60.0),
            ("community", "Community", "community transmission control",
             83.0, 73.0, 96.0, 0.0, 180.0),
            ("hospital", "Treatment-Centre", "treatment-centre infection control",
             83.0, 73.0, 96.0, 0.0, 180.0),
            ("funeral", "Safe-Burial", "safe and dignified burial",
             83.0, 73.0, 96.0, 0.0, 180.0),
        ):
            schema.add_parameter(
                name=f"{_iid}_ramp_days",
                label=f"{_label} Scale-up Period (days)",
                description=(
                    f"Days for {_what} to reach its full effect after it starts (linear)."
                    + (" 0 gives Legrand's step: full effect at once." if _min == 0.0 else "")
                ),
                value_type=ValueType.FLOAT, default=_dflt, default_min=_lo,
                default_max=_hi, min_value=_min, max_value=_max, unit="days",
            )

        # --- Interventions ---------------------------------------------------
        # The three transmission interventions are a scheduled multiplier on a
        # transmission coefficient, entered as coverage x effectiveness in the
        # framework's two generic fields. Contact tracing and case finding are
        # entered here only for their timing; their size is set by the
        # parameters above. Evidence for every default is in model.md and
        # evidence.md, not here.
        schema.add_intervention(
            id="community_intervention", label="Community Transmission Control",
            description=(
                "Everything that reduces contact with cases before they are admitted: "
                "community engagement, risk communication, household precautions, earlier "
                "care-seeking, and infection control in general health facilities before "
                "diagnosis.\n\n"
                "Multiplies betaI by (1 - coverage x effectiveness), ramped in over the "
                "Community Scale-up Period. COVERAGE is the share of the population the "
                "measures reach; EFFECTIVENESS is the share of their community "
                "transmission prevented. Only the product matters."
            ),
            target_rates=[], adherence=100.0, transmission_reduction=60.9,
        )
        schema.add_intervention(
            id="hospital_intervention", label="Treatment-Centre Infection Control",
            description=(
                "Barrier nursing, PPE, patient cohorting and waste management inside "
                "treatment centres.\n\n"
                "Multiplies betaH by (1 - coverage x effectiveness), ramped in over the "
                "Treatment-Centre Scale-up Period. COVERAGE is the share of treatment centres "
                "applying the measures; EFFECTIVENESS is the share of in-unit "
                "transmission they prevent. Only the product matters. The effect is "
                "proportional to betaH, so at betaH = 0 it does nothing."
            ),
            target_rates=[], adherence=100.0, transmission_reduction=40.0,
        )
        schema.add_intervention(
            id="funeral_intervention", label="Safe and Dignified Burials",
            description=(
                "Safe and dignified burial of people who died in the community. Deaths "
                "inside treatment centres are handled by the separate parameter s_etc, not here "
                "(if s_etc is below 100%, the bodies it sends to a traditional funeral are "
                "covered too).\n\n"
                "Multiplies betaF by (1 - completion x effectiveness), ramped in over the "
                "Safe-Burial Scale-up Period. COMPLETION is the share of community deaths "
                "that receive a safe burial; EFFECTIVENESS is the share of that body's "
                "transmission the safe burial prevents. The product is the share of "
                "burial transmission prevented, not burial coverage."
            ),
            target_rates=[], adherence=70.0, transmission_reduction=80.0,
        )
        schema.add_intervention(
            id="contact_tracing", label="Contact Tracing",
            description=(
                "Listing the contacts of detected cases and visiting them daily. Set here only "
                "WHEN it runs: a start date, or a start threshold (share of the population "
                "infectious), and optionally an end. The Adherence and Transmission Reduction "
                "fields, if shown, have NO effect. HOW MUCH tracing does is set in the disease "
                "parameters: Contact Listing Completeness (c), Contact Follow-up Rate (f), "
                "Detection to Contact Listing, and the traced-contact parameters (Onset to "
                "Admission, Admitted Share and Pre-admission Infectiousness, traced contacts). It "
                "scales up over the Contact Tracing Scale-up Period. Remove this entry to run "
                "without contact tracing."
            ),
            target_rates=[],
        )
        schema.add_intervention(
            id="case_finding", label="Active Case Finding",
            description=(
                "Active search for cases in the community. Set here only WHEN it runs: a "
                "start date, or a start threshold (share of the population infectious), and "
                "optionally an end. The Adherence and Transmission Reduction fields, if shown, "
                "have NO effect. HOW MUCH case finding does is set in the disease parameters: "
                "Admitted Share with Case Finding (θ′) replaces the admitted share of untraced "
                "cases, and Onset-to-Admission Delay Reduction shortens their delay, both "
                "scaled up over the Case Finding Scale-up Period. Without this entry there is "
                "no case finding."
            ),
            target_rates=[],
        )
        # All four generic activation fields work: a start/end date, or a
        # start/end prevalence threshold, read by _ramp() below. The two
        # effect-size fields keep their real names (see _FIELD_LABELS), and
        # the two timing-only interventions drop them altogether.
        # add_intervention() offers no way to relabel or drop a field, so this
        # reaches for the builder's private list and is a no-op if that name
        # ever changes.
        for _intv in getattr(schema, "_interventions", ()):
            if _intv.id in _TIMING_ONLY_INTERVENTIONS:
                _intv.parameters = [_p for _p in _intv.parameters if _p.name in _TIMING_FIELDS]
            for _p in _intv.parameters:
                _label = _FIELD_LABELS.get(_intv.id, {}).get(_p.name)
                if _label:
                    _p.label = _label

    # ------------------------------------------------------------------
    # Initial state
    # ------------------------------------------------------------------

    @classmethod
    def get_initial_population(cls, admin_zones, compartment_list, **kwargs):
        """Seed each zone's infected percentage into I.

        Args:
            admin_zones (list[dict]): One entry per administrative zone, each
                carrying ``population`` and ``infected_population`` (a
                percentage of that population, not a case count).
            compartment_list (list[str]): Compartment names in the order used by
                the population matrix.
            **kwargs: Accepted and ignored; the framework may pass demographic
                information this model does not use.

        Returns:
            numpy.ndarray: Zones-by-compartments starting population, with the
            seeded cases in ``I`` and the remainder in ``S``. All other
            compartments, the tracing chains included, start empty.
        """
        col = {c: i for i, c in enumerate(compartment_list)}
        pop = np.zeros((len(admin_zones), len(compartment_list)))
        for z, zone in enumerate(admin_zones):
            N = float(zone["population"])
            infected = N * max(float(zone.get("infected_population", 0.0) or 0.0), 0.0) / 100.0
            pop[z, col["S"]] = max(N - infected, 0.0)
            pop[z, col["I"]] = infected
        return pop

    def __init__(self, config):
        """Build the model from a validated configuration.

        Args:
            config (dict): Cleaned simulation configuration. The base class
                reads the disease parameters, transmission edges, interventions
                and admin zones from it and sets ``self.compartment_list``.
        """
        # Supply the missing coverage rather than let it read as zero. The three
        # transmission interventions take coverage x effectiveness, and the
        # framework turns an absent adherence_min into 0.0, which would silently
        # disable the intervention instead of leaving it at full coverage. A
        # value that IS given is honoured. This has to happen BEFORE
        # super().__init__(), which builds the runtime Intervention objects from
        # intervention_dict and copies the values out of it; changing the dict
        # afterwards would have no effect. The control run passes an empty
        # intervention_dict, which this leaves alone.
        for _iid in _SINGLE_EFFECT_INTERVENTIONS:
            _cfg = (config.get("intervention_dict") or {}).get(_iid)
            if _cfg is not None and _cfg.get("adherence_min") is None:
                _cfg["adherence_min"] = 1.0
        super().__init__(config)

    def prepare_initial_state(self):
        """Seeded cases all start in I; no branch split is needed under Legrand.

        Returns:
            jnp.ndarray: The starting population matrix, zones by compartments,
            as built by ``get_initial_population``. Index cases are untraced by
            definition, so the tracing chains start empty.
        """
        return jnp.asarray(np.array(self.population_matrix, dtype=float))

    # ------------------------------------------------------------------
    # Notified share of deaths outside treatment centres (derived, not entered)
    # ------------------------------------------------------------------

    @property
    def p_notify(self):
        """Untraced deaths outside treatment centres that are notified, %: alerted AND swabbed."""
        return self.p_alert * self.p_swab / 100.0

    @property
    def p_notify_t(self):
        """The same for traced contacts, whose death is always alerted: swabbed (%)."""
        return self.p_swab

    # ------------------------------------------------------------------
    # Interventions with custom (ramped) effects
    # ------------------------------------------------------------------

    def _intervention(self, intervention_id):
        """The runtime intervention with this id if it is configured, else None."""
        return next(
            (i for i in self.interventions
             if i.id == intervention_id and i.id in self.intervention_dict),
            None,
        )

    def _threshold_active(self, intv, prop_inf, elapsed):
        """1.0 while a threshold-activated intervention is switched on, else 0.0.

        Follows the framework's rule
        (``RuntimeIntervention.compute_threshold_status``): on at or above the
        start threshold, then on until prevalence falls to or below the end
        threshold; with no end threshold it never switches off. The framework
        remembers "already on" in a boolean; here the scale-up clock does, since
        it is above zero exactly while the intervention has been running.

        Args:
            intv (RuntimeIntervention): The configured intervention.
            prop_inf: Share of the population currently infective.
            elapsed: The intervention's scale-up clock, 0 to 1.

        Returns:
            1.0 or 0.0 (traced), over the zone axis of ``elapsed``.
        """
        if intv.start_threshold is None:
            # Neither a date nor a start threshold. build_intervention_dict fills
            # in the simulation start date when all four fields are blank, so
            # this is only reached for an end-only configuration, which can never
            # switch on - the same outcome as in the framework.
            return jnp.zeros_like(elapsed)
        started = prop_inf >= intv.start_threshold
        running = elapsed > _CLOCK_ON
        if intv.end_threshold is None:
            still_on = running
        else:
            still_on = jnp.logical_and(running, prop_inf > intv.end_threshold)
        return jnp.where(jnp.logical_or(started, still_on), 1.0, 0.0)

    def _elapsed_deriv(self, active, elapsed, days):
        """d(scale-up clock)/dt, the clock being the share of the scale-up done.

        While the intervention is on, the clock rises from 0 to 1 over the
        scale-up period. Once it is off the clock empties within _STOP_DAYS, so
        that switching on again needs the start threshold and starts from zero.
        """
        rising = jnp.where(elapsed < 1.0, 1.0 / jnp.maximum(days, _CLOCK_MIN_DAYS), 0.0)
        emptying = jnp.where(elapsed > 0.0, -1.0 / _STOP_DAYS, 0.0)
        return jnp.where(active > 0.5, rising, emptying)

    def _ramp(self, intv, t, prop_inf, elapsed, ramp_days):
        """Strength in [0, 1] of one intervention.

        Switching on is gradual: linear from 0 to 1 over ``ramp_days``, because a
        response is declared in a day but built over weeks (0 gives Legrand's
        step). Stopping is quick: the strength is back at 0 within _STOP_DAYS
        (six hours) of the end date, or of prevalence falling to the end
        threshold, whatever the scale-up period.

        A start date wins if one is set, otherwise a prevalence threshold. With
        both, the threshold is ignored; the framework would also switch the
        measure on by threshold outside the date window.

        * **Dated.** The start day is known before the run, so the strength is
          read off the calendar and the scale-up clock is left at zero.
        * **Threshold.** The switch-on day is not known in advance, so a clock
          holds the share of the scale-up completed and the strength is read
          from it. Once the intervention has stopped, switching on again needs
          the start threshold and starts from zero.

        Args:
            intv (RuntimeIntervention): The configured intervention.
            t (float): Time in days since the simulation start date.
            prop_inf: Share of the population currently infective.
            elapsed: The intervention's scale-up clock, 0 to 1.
            ramp_days (float): This intervention's scale-up period, in days.

        Returns:
            tuple: ``(ramp, active)`` with the strength in [0, 1], and ``active``
            either the 0/1 indicator that advances the clock or ``None`` when
            the clock is not in use (the dated branch).
        """
        days = ramp_days
        safe = jnp.maximum(days, 1e-9)
        if intv.start_date_ordinal is not None:
            day = self.start_date_ordinal + t
            ramp = jnp.where(
                days > 0,
                jnp.clip((day - intv.start_date_ordinal) / safe, 0.0, 1.0),
                jnp.where(day >= intv.start_date_ordinal, 1.0, 0.0),
            )
            if intv.end_date_ordinal is not None:      # off _STOP_DAYS after the end date
                ramp = ramp * jnp.clip(
                    (intv.end_date_ordinal + _STOP_DAYS - day) / _STOP_DAYS, 0.0, 1.0)
            return ramp, None
        active = self._threshold_active(intv, prop_inf, elapsed)
        # The clock is the share of the scale-up done, so it is the strength,
        # on the way up and while it empties. A scale-up shorter than
        # _CLOCK_MIN_DAYS (0 is a step) fills the clock more slowly than it
        # scales up, hence the rescaling; a step is at full strength while on.
        done = jnp.clip(elapsed * jnp.maximum(days, _CLOCK_MIN_DAYS) / safe, 0.0, 1.0)
        # A step that stops within its first day (clock not yet full) drops at
        # once to the clock value before emptying; only then is the stop abrupt.
        step = jnp.where(active > 0.5, 1.0, jnp.clip(elapsed, 0.0, 1.0))
        return jnp.where(days > 0, done, step), active

    def _scheduled(self, intervention_id, t, prop_inf, st, ramp_days, clocks):
        """Strength in [0, 1] of one intervention, and its clock derivative.

        Absent from the scenario (or the no-intervention control run, which
        empties ``intervention_dict``) means strength 0 and a still clock.

        Args:
            intervention_id (str): Key in ``intervention_dict``.
            t (float): Time in days since the simulation start date.
            prop_inf: Share of the population currently infective.
            st (dict): Current compartment values by name.
            ramp_days (float): This measure's scale-up period, in days.
            clocks (dict): Receives this intervention's clock derivative.

        Returns:
            The strength, in [0, 1], or None when the intervention is absent.
        """
        cid = _ELAPSED_COMPARTMENT[intervention_id]
        iv = self._intervention(intervention_id)
        if iv is None:
            clocks[cid] = jnp.zeros_like(st[cid])
            return None
        ramp, on = self._ramp(iv, t, prop_inf, st[cid], ramp_days)
        # on is None on the dated branch: the clock is not in use, so it is held
        # at zero and adds nothing for the solver to integrate.
        clocks[cid] = (jnp.zeros_like(st[cid]) if on is None
                       else self._elapsed_deriv(on, st[cid], ramp_days))
        return ramp

    def _tracing_and_case_finding(self, t, prop_inf, st, clocks):
        """Listing completeness c(t), follow-up f, untraced θ(t) and delay(t).

        Each measure runs while its entry is in the Interventions panel, on the
        dates or thresholds given there, scaled up over its own period; its size
        comes from the disease parameters. With no entry (including the
        framework's no-intervention control run, which empties
        ``intervention_dict``) it is off.
        """
        theta = self.theta_target / 100.0
        delay = self.gamma_h
        follow_up = self.tracing_follow_up / 100.0

        ramp_ct = self._scheduled("contact_tracing", t, prop_inf, st,
                                  self.tracing_ramp_days, clocks)
        completeness = 0.0 if ramp_ct is None else ramp_ct * self.tracing_completeness / 100.0

        ramp_cf = self._scheduled("case_finding", t, prop_inf, st,
                                  self.case_finding_ramp_days, clocks)
        if ramp_cf is not None:
            if self.case_finding_theta > 0.0:      # 0 = admitted share left alone
                theta = theta + ramp_cf * (self.case_finding_theta / 100.0 - theta)
            delay = delay * (1.0 - ramp_cf * self.case_finding_delay_cut / 100.0)
        return completeness, follow_up, theta, jnp.maximum(delay, _MIN_DELAY_DAYS)

    # ------------------------------------------------------------------
    # ODE
    # ------------------------------------------------------------------

    def equation(self, y, t, p):
        """Derivatives for Legrand's SEIHFR with the two tracing chains.

        Args:
            y (jnp.ndarray): Current compartment values, ordered by
                ``compartment_list``.
            t (float): Current time in days since the simulation start date.
            p (tuple): Packed parameter tuple, unpacked via ``_unpack_params``.

        Returns:
            jnp.ndarray: The stacked per-compartment derivatives (dy/dt), in the
            same order as ``compartment_list``.
        """
        st = {c: y[i] for i, c in enumerate(self.compartment_list)}
        params = self._unpack_params(p)
        # UNITS. Every duration in this model is *declared* in days. The two
        # framework edges (E->I, F->D) are declared with ValueType.DAYS and the
        # framework inverts them once at load time (Model._to_rate), so what
        # arrives here is a per-day rate; the plain parameters (gamma_h /
        # gamma_i / gamma_d / listing_delay) are never converted and arrive in
        # days. The _rate suffix marks the converted pair so that the two kinds
        # cannot be mixed up in the algebra below.
        alpha_rate, gamma_f_rate = params["alpha"], params["gamma_f"]

        S, E, I, H, F = st["S"], st["E"], st["I"], st["H"], st["F"]
        E_T, I_T, H_T = st["E_T"], st["I_T"], st["H_T"]
        E_L, I_L = st["E_L"], st["I_L"]

        # N is the fixed population incl. the dead, as in Legrand. The cumulative
        # output series are running totals, not people: they carry no _total
        # suffix (so the framework publishes them) and so must be excluded here
        # by name, or they would inflate N and silently dilute transmission.
        N = sum(st[c] for c in self.compartment_list
                if not c.endswith("_total") and c not in self.CUMULATIVE_OUTPUTS)
        H_all = H + H_T
        # Prevalence for threshold activation: everyone who can transmit, as the
        # framework defines it. That includes bodies awaiting burial (F), about
        # 4% of the total.
        prop_inf = (I + I_T + I_L + H_all + F).sum() / (N.sum() + 1e-10)

        bI, bH, bF = self.betaI, self.betaH, self.betaF
        # The three transmission interventions are applied here rather than by the
        # framework's _apply_interventions(), because they scale up gradually: a
        # response is declared in a day but built over weeks. Each one's
        # scale-up clock is advanced here too, which is what lets a prevalence
        # threshold activate it (see _ramp). The model has no travel between
        # zones, so there is no travel matrix to adjust either.
        _clock_derivs = {}
        for _iid, _key, _days in (
            ("community_intervention", "betaI", self.community_ramp_days),
            ("hospital_intervention", "betaH", self.hospital_ramp_days),
            ("funeral_intervention", "betaF", self.funeral_ramp_days),
        ):
            _r = self._scheduled(_iid, t, prop_inf, st, _days, _clock_derivs)
            if _r is None:
                continue
            _iv = self._intervention(_iid)
            # coverage x effectiveness, as in the framework's own
            # rate x (1 - adherence x reduction). The product is the share
            # of that route's transmission prevented.
            _f = 1.0 - _r * _iv.adherence * _iv.transmission_reduction
            if _key == "betaI":
                bI = bI * _f
            elif _key == "betaH":
                bH = bH * _f
            else:
                bF = bF * _f

        pct = lambda v: self._to_rate(v, ValueType.PERCENTAGE)  # noqa: E731
        kappa, s_etc = pct(self.kappa_t), pct(self.s_etc)
        p_n, p_n_t, p_r = pct(self.p_notify), pct(self.p_notify_t), pct(self.p_detect_rec)
        delta, Di, Dd = pct(self.delta_target), self.gamma_i, self.gamma_d

        c, f, theta, Dh = self._tracing_and_case_finding(t, prop_inf, st, _clock_derivs)
        # Traced contacts are admitted at least as often and as fast as untraced
        # cases, also once case finding improves the untraced chain.
        theta_t = jnp.maximum(pct(self.theta_t_target), theta)
        Dh_t = jnp.minimum(jnp.maximum(self.gamma_h_t, _MIN_DELAY_DAYS), Dh)
        # One rule sets every CFR (see _cfr_at_delay). delta_target is the CFR of
        # a case admitted at Dh = gamma_h days; the odds of death rise by
        # cfr_or_day for each day a case waits beyond that, and fall for each
        # day less.
        Dh_ref = jnp.maximum(self.gamma_h, _MIN_DELAY_DAYS)
        cfr = lambda days: _cfr_at_delay(delta, self.cfr_or_day, days, Dh_ref)  # noqa: E731
        delta_u = cfr(Dh)      # untraced, admitted: = delta until case finding shortens Dh
        delta_t = cfr(Dh_t)    # traced, admitted sooner
        delta_c = cfr(jnp.maximum(Dd, Dh_ref))   # never admitted, either chain

        ru = _routing(theta, Dh, Di, Dd, delta_u, delta_c, s_etc=s_etc)
        rt = _routing(theta_t, Dh_t, Di, Dd, delta_t, delta_c, s_etc=s_etc)

        # Framework edges: E -> I (alpha) and F -> D (gamma_f).
        derivs = self._compute_equations(st, params)

        # --- Infection and tracing -----------------------------------------
        # I_L are listed-late contacts not yet found: they transmit like any
        # untraced case.
        lam = (bI * (I + I_L + kappa * I_T) + bH * H_all + bF * F) / (N + 1e-10)
        infections = S * lam

        # A contact is listed once the source case is detected, and a source is
        # detected when it leaves the community: admitted, a notified death, or
        # a survivor tested while ill. q is the chance a source is ever detected.
        q_u = ru["p_IH"] + p_n * ru["p_IF"] + p_r * ru["p_IR"]
        q_t = rt["p_IH"] + p_n_t * rt["p_IF"] + p_r * rt["p_IR"]
        # tau is the chance the contact is listed IN TIME, i.e. while still
        # incubating. Under competing exponential exits the time a source
        # leaves I does not depend on which exit it takes, so
        #   tau = q * exp(-alpha*L) * out_I / (out_I + alpha)      [alpha = rate]
        # Sources already known when they infect (admitted cases, notified
        # bodies) need only the listing delay: tau0 = exp(-alpha*L).
        tau0 = jnp.exp(-alpha_rate * self.listing_delay)
        o_u, o_t = ru["out_I"], rt["out_I"]
        tau_u = q_u * tau0 * o_u / (o_u + alpha_rate)
        tau_t = q_t * tau0 * o_t / (o_t + alpha_rate)
        # A listed-late source (I_L) leaves by an ordinary exit or by being
        # found (rate rho), after which it is a traced case in I_T. rho is the
        # finding rate of a contact of an untraced source, the rate of I_L.
        L = self.listing_delay
        rho = _found_ill_rate(o_u, alpha_rate, L)
        o_l = o_u + rho
        s_l = o_l / (o_l + alpha_rate)
        s_t = o_t / (o_t + alpha_rate)
        # Two ways a listed-late source is detected: at its own exit (a), or,
        # once found, when it leaves I_T as a traced case (b).
        q_la, q_lb = o_u / o_l * q_u, rho / o_l * q_t
        tau_l = tau0 * s_l * (q_la + q_lb * s_t)
        late_la = q_la * (1.0 - tau0 * s_l)
        late_lb = q_lb * (1.0 - tau0 * s_l * s_t)

        # Per-day rates of new infections whose source is, or will be, detected:
        # in time (contact still incubating when listed) and late (already ill).
        # F holds bodies from all chains and cannot distinguish them; the
        # untraced notification share is used, which dominates it. With
        # s_etc < 100% F also holds bodies from treatment centres, whose source
        # is known; they too get p_notify, which understates tracing slightly.
        in_time = (bI * (tau_u * I + tau_l * I_L + kappa * tau_t * I_T)
                   + bH * tau0 * H_all
                   + bF * tau0 * p_n * F)
        late_known = bH * (1.0 - tau0) * H_all + bF * (1.0 - tau0) * p_n * F
        too_late = (bI * ((q_u - tau_u) * I + (late_la + late_lb) * I_L
                          + kappa * (q_t - tau_t) * I_T)
                    + late_known)
        # A late contact is found sooner when its source is detected sooner than
        # an untraced case: a traced source, a listed-late source, or one already
        # known (admitted, notified body). The share x of those contacts enters
        # the traced chain directly; see _found_at_onset_share.
        x = lambda wait: _found_at_onset_share(wait, rho, o_u)  # noqa: E731
        x_t = x(_found_ill_wait(o_t, alpha_rate, L))
        x_la = x(_found_ill_wait(o_l, alpha_rate, L))
        x_lb = x(_found_ill_wait(o_l, alpha_rate, L, then_out_I=o_t))
        x_k = x(_late_onset_wait(alpha_rate, L))
        at_onset = (bI * ((x_la * late_la + x_lb * late_lb) * I_L
                          + kappa * x_t * (q_t - tau_t) * I_T)
                    + x_k * late_known)
        listed = S * c * in_time / (N + 1e-10)      # listed while incubating
        in_time_traced = f * listed                 # ... and followed up
        found_at_onset = S * c * f * at_onset / (N + 1e-10)   # listed late, counted as found at onset
        traced = in_time_traced + found_at_onset    # everyone entering the traced chain
        late = S * c * f * (too_late - at_onset) / (N + 1e-10)   # listed late, wait in I_L
        self._apply_flow(derivs, "S", "E_T", traced)
        self._apply_flow(derivs, "S", "E_L", late)
        self._apply_flow(derivs, "S", "E", infections - traced - late)

        # --- Onset (E -> I is a framework edge; the tracing chains by hand) --
        onset_t = alpha_rate * E_T
        onset_l = alpha_rate * E_L
        self._apply_flow(derivs, "E_T", "I_T", onset_t)
        self._apply_flow(derivs, "E_L", "I_L", onset_l)

        # --- Legrand's competing exits --------------------------------------
        def course(r, I_k, H_k, Ix, Hx):
            to_H, to_F, to_R = r["to_H"] * Ix, r["to_F"] * Ix, r["to_R"] * Ix
            self._apply_flow(derivs, I_k, H_k, to_H)
            self._apply_flow(derivs, I_k, "F", to_F)
            self._apply_flow(derivs, I_k, "R", to_R)
            h_D, h_F, h_R = r["h_to_D"] * Hx, r["h_to_F"] * Hx, r["h_to_R"] * Hx
            self._apply_flow(derivs, H_k, "D", h_D)   # safe burial
            self._apply_flow(derivs, H_k, "F", h_F)   # traditional funeral
            self._apply_flow(derivs, H_k, "R", h_R)
            # [3] = all deaths in H, [5] = the safely buried share of them
            return to_H, to_F, to_R, h_D + h_F, h_R, h_D

        u = course(ru, "I", "H", I, H)
        tr = course(rt, "I_T", "H_T", I_T, H_T)
        # A listed-late contact is an untraced case until found: the same three
        # exits from I (admission is into the untraced H, whose own exits are
        # already counted above), plus being found, which makes them a traced
        # contact in I_T.
        lt = course(ru, "I_L", "H", I_L, jnp.zeros_like(H))
        found = rho * I_L
        self._apply_flow(derivs, "I_L", "I_T", found)

        # --- Cumulative trackers (assigned; overwrite implicit bookkeeping) --
        deaths = u[1] + tr[1] + lt[1] + u[3] + tr[3]
        safe = u[5] + tr[5]
        # X_total counts all chains; X_T_total / E_L_total are parts of it
        derivs["E_total"] = infections
        derivs["E_T_total"] = traced
        derivs["E_L_total"] = late
        derivs["I_total"] = alpha_rate * E + onset_t + onset_l
        derivs["I_T_total"] = onset_t
        derivs["FoundIll_total"] = found + found_at_onset
        derivs["H_total"] = u[0] + tr[0] + lt[0]
        derivs["H_T_total"] = tr[0]
        derivs["F_total"] = deaths - safe
        derivs["R_total"] = u[2] + tr[2] + lt[2] + u[4] + tr[4]
        derivs["D_total"] = gamma_f_rate * F + safe
        derivs["Deaths_total"] = deaths
        derivs["Listed_total"] = listed
        # Confirmed and ConfirmedDeaths are counted on the day of the event that
        # confirms the case, so they line up with reported counts without a
        # shift. Every admitted case is confirmed (on admission); a case who
        # dies in the community is confirmed if the death is notified and
        # swabbed (p_n, or p_n_t for a traced contact; a listed-late case not yet
        # found is untraced); a community survivor if detected (p_r).
        notified_deaths = p_n * (u[1] + lt[1]) + p_n_t * tr[1]
        derivs["Confirmed"] = (u[0] + tr[0] + lt[0] + notified_deaths
                               + p_r * (u[2] + tr[2] + lt[2]))
        # A confirmed death: a death in treatment centres (lt[3] is zero: admitted
        # listed-late cases are in H, counted in u[3]), or a notified community death.
        derivs["ConfirmedDeaths"] = u[3] + tr[3] + notified_deaths
        # Confirmed cases who were on a contact list before they were confirmed:
        # those listed in time (followed up or not), and those found ill. Still
        # counted at infection: contacts listed but not visited join the
        # untraced E and I, where they cannot be told apart at confirmation.
        derivs["KnownContact_total"] = (q_t * in_time_traced + q_u * (listed - in_time_traced)
                                        + q_t * found_at_onset + rho / o_l * q_t * late)
        derivs.update(_clock_derivs)

        return jnp.stack([derivs[c] for c in self.compartment_list])

    # ------------------------------------------------------------------
    # Reproduction numbers (analysis helper; not used by the solver)
    # ------------------------------------------------------------------

    def reproduction_numbers(self, betaI=None, betaH=None, betaF=None, completeness=0.0,
                             follow_up=0.0, theta=None, delay=None):
        """Next-generation reproduction numbers in a fully susceptible population.

        Three case types: untraced (U), traced in time (T) and listed late (L).
        U and T each have Legrand's routing, and R by route for one case is

            R_I = betaI * kappa * (mean time in I)      [kappa = 1 untraced]
            R_H = betaH * p_IH * (mean time in H)
            R_F = betaF * Df * (p_IF + p_IH * p_HF)   [p_HF: died in H, buried traditionally]

        An L case is an untraced case until it is found (rate rho), and a traced
        case from then on, so its R is a mix of the two. A share of the
        offspring of a detected source is listed in time (completeness x tau)
        and traced (x follow-up), and a further share is listed only after
        onset, exactly as in ``equation``. Of those, the share that is found
        sooner because its source is detected sooner enters the traced chain
        directly (``_found_at_onset_share``). ``theta`` and ``delay`` override the
        untraced admitted share and delay (e.g. case finding); the traced chain
        is then admitted at least as often and as fast.

        NOTE ON ``Rc``: this helper applies no intervention of its own. Called
        with no arguments it returns the UNMITIGATED number in the ``Rc`` key -
        2.16 at the defaults, i.e. R0, not the post-intervention 0.84. To get
        the controlled number, pass the reduced coefficients and the two tracing
        fields explicitly::

            iv = {i.id: i for i in model.interventions}
            z = lambda k: iv[k].adherence * iv[k].transmission_reduction
            model.reproduction_numbers(
                betaI=model.betaI * (1 - z("community_intervention")),
                betaH=model.betaH * (1 - z("hospital_intervention")),
                betaF=model.betaF * (1 - z("funeral_intervention")),
                completeness=model.tracing_completeness / 100,
                follow_up=model.tracing_follow_up / 100)

        Every Rc quoted in model.md is computed that way (see ``_post`` in the
        test module), and the ramps are deliberately ignored: these are the
        fully scaled-up values.

        Args:
            betaI (float): Community transmission coefficient per day. Defaults
                to the instance value, i.e. before interventions.
            betaH (float): Treatment-centre transmission coefficient per day.
                Defaults to the instance value.
            betaF (float): Burial transmission coefficient per day. Defaults to
                the instance value.
            completeness (float): Contact listing completeness c, as a fraction
                in [0, 1]. The default of 0 means no tracing.
            follow_up (float): Contact follow-up rate f, as a fraction in
                [0, 1]. The default of 0 means no tracing.
            theta (float): Admitted share of untraced cases, as a fraction in
                [0, 1], overriding ``theta_target`` for a case-finding scenario.
                Note the unit: ``theta_target`` is a percentage, this is not.
                Defaults to the instance value.
            delay (float): Onset-to-admission delay for untraced cases in days,
                overriding ``gamma_h``. Defaults to the instance value.

        Returns:
            dict: ``R_untraced``, ``R_traced``, ``R_late`` and ``Rc``; shares of
            new infections at the dominant eigenvector: ``listed_share`` (listed
            while incubating), ``traced_share`` (entering E_T), ``late_share``
            (entering E_L), ``listed_late_share`` (listed only after onset,
            wherever they enter) and ``found_ill_share``; ``found_ill_rate``
            (contact of an untraced source), ``found_ill_rates`` and
            ``found_at_onset_shares`` by kind of source;
            the confirmed share of each chain; ``delta_traced``; the
            known-contact share among new confirmed cases;
            ``by_route_untraced``, R split into ``community``, ``treatment_centre``
            and ``burial`` for one untraced case; and ``chains``, the
            per-chain outcome shares behind the reported indicators.
        """
        # self.alpha / self.gamma_f are the two framework edges: declared in days,
        # inverted to rates at load time. Everything else stays in days.
        a = float(self.alpha)  # per-day incubation RATE, not days
        Df = 1.0 / float(self.gamma_f)
        bI = float(self.betaI if betaI is None else betaI)
        bH = float(self.betaH if betaH is None else betaH)
        bF = float(self.betaF if betaF is None else betaF)
        de = self.delta_target / 100.0
        s_etc, p_n, p_n_t = self.s_etc / 100.0, self.p_notify / 100.0, self.p_notify_t / 100.0
        p_r, kap = self.p_detect_rec / 100.0, self.kappa_t / 100.0
        Di, Dd = float(self.gamma_i), float(self.gamma_d)
        th_u = self.theta_target / 100.0 if theta is None else theta
        Dh_u = max(float(self.gamma_h) if delay is None else float(delay), _MIN_DELAY_DAYS)
        th_t = max(self.theta_t_target / 100.0, th_u)
        Dh_t = min(max(float(self.gamma_h_t), _MIN_DELAY_DAYS), Dh_u)
        # the same CFR rule as equation(): odds x cfr_or_day per day without admission
        Dh_ref = max(float(self.gamma_h), _MIN_DELAY_DAYS)
        cfr = lambda days: float(_cfr_at_delay(de, float(self.cfr_or_day), days, Dh_ref))  # noqa: E731
        de_u, de_t, de_c = cfr(Dh_u), cfr(Dh_t), cfr(max(Dd, Dh_ref))
        tau0 = math.exp(-a * float(self.listing_delay))

        def chain(th, Dh, delta, kappa, notify):
            r = {k: float(v)
                 for k, v in _routing(th, Dh, Di, Dd, delta, de_c, s_etc=s_etc).items()}
            R_I = bI * kappa / r["out_I"]
            R_H = bH * r["p_IH"] / r["out_H"]
            R_F = bF * Df * (r["p_IF"] + r["p_IH"] * r["p_HF"])
            q = r["p_IH"] + notify * r["p_IF"] + p_r * r["p_IR"]
            tau = q * tau0 * r["out_I"] / (r["out_I"] + a)
            # offspring whose source is detected: listed in time / only after onset
            in_time = R_I * tau + R_H * tau0 + R_F * (p_n * tau0)
            late_home = R_I * (q - tau)                 # infected by the case at home
            late_known = R_H * (1.0 - tau0) + R_F * p_n * (1.0 - tau0)   # source already known
            return dict(
                R_I=R_I, R_H=R_H, R_F=R_F, R=R_I + R_H + R_F, q=q, out_I=r["out_I"],
                in_time=in_time, too_late=late_home + late_known,
                late_home=late_home, late_known=late_known,
                # outcome shares per case, for the reported indicators
                admitted=r["p_IH"], deaths_admitted=r["p_IH"] * r["p_H_die"],
                deaths_community_confirmed=notify * r["p_IF"],
                survivors_community_confirmed=p_r * r["p_IR"], cfr=r["cfr_overall"])

        cu = chain(th_u, Dh_u, de_u, 1.0, p_n)
        ct = chain(th_t, Dh_t, de_t, kap, p_n_t)
        # A listed-late case: untraced until found (rate rho), traced afterwards.
        o_u, o_t = cu["out_I"], ct["out_I"]
        L = float(self.listing_delay)
        rho = float(_found_ill_rate(o_u, a, L))
        o_l = o_u + rho
        stay, found = o_u / o_l, rho / o_l          # leaves by an ordinary exit / is found
        mix = lambda key: stay * cu[key] + found * ct[key]  # noqa: E731
        R_I_l = bI / o_l + found * ct["R_I"]        # before being found, then as traced
        s_l, s_t = o_l / (o_l + a), o_t / (o_t + a)
        # detected at its own exit (a), or once found, on leaving I_T (b)
        q_la, q_lb = stay * cu["q"], found * ct["q"]
        q_l = q_la + q_lb
        tau_l = tau0 * s_l * (q_la + q_lb * s_t)
        late_la = q_la * (1.0 - tau0 * s_l)
        late_lb = q_lb * (1.0 - tau0 * s_l * s_t)
        # Share of each source's listed-late contacts that enters the traced
        # chain directly, exactly as in ``equation`` (0 for an untraced source).
        x = lambda wait: float(_found_at_onset_share(wait, rho, o_u))  # noqa: E731
        x_t = x(_found_ill_wait(o_t, a, L))
        x_la = x(_found_ill_wait(o_l, a, L))
        x_lb = x(_found_ill_wait(o_l, a, L, then_out_I=o_t))
        x_k = x(_late_onset_wait(a, L))
        cu["at_onset"] = x_k * cu["late_known"]
        ct["at_onset"] = x_t * ct["late_home"] + x_k * ct["late_known"]
        cl = dict(
            R_I=R_I_l, R_H=mix("R_H"), R_F=mix("R_F"), q=q_l, out_I=o_l,
            in_time=((bI / o_l) * tau_l + found * ct["in_time"]
                     + stay * (cu["R_H"] * tau0 + cu["R_F"] * p_n * tau0)),
            too_late=((bI / o_l) * (late_la + late_lb) + found * ct["too_late"]
                      + stay * cu["late_known"]),
            at_onset=((bI / o_l) * (x_la * late_la + x_lb * late_lb) + found * ct["at_onset"]
                      + stay * x_k * cu["late_known"]),
            admitted=mix("admitted"), deaths_admitted=mix("deaths_admitted"),
            deaths_community_confirmed=mix("deaths_community_confirmed"),
            survivors_community_confirmed=mix("survivors_community_confirmed"),
            cfr=mix("cfr"))
        cl["R"] = cl["R_I"] + cl["R_H"] + cl["R_F"]

        # Next-generation matrix over (U, T, L): column = type of the source.
        cf = completeness * follow_up
        K = np.zeros((3, 3))
        for j, src in enumerate((cu, ct, cl)):
            to_T = cf * (src["in_time"] + src["at_onset"])
            to_L = cf * (src["too_late"] - src["at_onset"])
            K[:, j] = (src["R"] - to_T - to_L, to_T, to_L)
        ev, vec = np.linalg.eig(K)
        i = int(np.argmax(ev.real))
        v = np.abs(vec[:, i].real)
        v = v / v.sum() if v.sum() > 0 else np.array([1.0, 0.0, 0.0])
        srcs = (cu, ct, cl)
        new = sum(v[j] * srcs[j]["R"] for j in range(3))
        listed = completeness * sum(v[j] * srcs[j]["in_time"] for j in range(3))
        in_time_traced = follow_up * listed
        listed_late = cf * sum(v[j] * srcs[j]["too_late"] for j in range(3))
        at_onset = cf * sum(v[j] * srcs[j]["at_onset"] for j in range(3))
        traced = in_time_traced + at_onset          # enter the traced chain (E_T)
        late = listed_late - at_onset               # wait in the community (E_L)
        untraced = new - traced - late
        confirmed = ct["q"] * traced + cl["q"] * late + cu["q"] * untraced
        known = (ct["q"] * in_time_traced + cu["q"] * (listed - in_time_traced)
                 + ct["q"] * at_onset + found * ct["q"] * late)
        share = lambda x: float(x / new) if new > 0 else 0.0  # noqa: E731
        return {
            "R_untraced": cu["R"], "R_traced": ct["R"], "R_late": cl["R"],
            "Rc": float(ev[i].real),
            "listed_share": share(listed), "traced_share": share(traced),
            "late_share": share(late), "listed_late_share": share(listed_late),
            "found_ill_share": share(at_onset + found * late),
            "found_ill_rate": rho,
            "found_ill_rates": {"untraced": rho, "traced": 1.0 / float(_found_ill_wait(o_t, a, L)),
                                "late_own_exit": 1.0 / float(_found_ill_wait(o_l, a, L)),
                                "late_found_first": 1.0 / float(
                                    _found_ill_wait(o_l, a, L, then_out_I=o_t))},
            "found_at_onset_shares": {"traced": x_t, "late_own_exit": x_la,
                                      "late_found_first": x_lb, "known": x_k},
            "known_contact_share_confirmed": float(known / confirmed) if confirmed > 0 else 0.0,
            "confirmed_share_untraced": cu["q"], "confirmed_share_traced": ct["q"],
            "confirmed_share_late": cl["q"],
            "delta_traced": de_t, "delta_untraced": de_u, "delta_never_admitted": de_c,
            "chains": {"untraced": cu, "traced": ct, "late": cl,
                       "weights": {"untraced": share(untraced), "traced": share(traced),
                                   "late": share(late)}},
            "by_route_untraced": {
                "community": cu["R_I"], "treatment_centre": cu["R_H"], "burial": cu["R_F"],
            },
        }
