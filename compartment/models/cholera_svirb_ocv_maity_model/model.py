import logging

import jax
import jax.numpy as jnp
import numpy as np

from compartment.model import Model, ValueType

logger = logging.getLogger(__name__)

# Interventions that multiply a transmission rate by (1 - coverage x effectiveness):
# safe water scales beta_e, hygiene & contact scales beta_h. The website shows their
# two fields as "Adherence" (coverage) and "Transmission Reduction" (effectiveness).
_SINGLE_EFFECT_INTERVENTIONS = ("water_measures", "contact_measures")

# Interventions that change no transmission rate: they only switch on a measure whose
# size is a model parameter (time to treatment; bacteria removal rate nu). Their entries
# keep the four timing fields only; the website may still show "Adherence" and
# "Transmission Reduction", which have no effect.
_TIMING_ONLY_INTERVENTIONS = ("treatment", "bacteria_removal")
_TIMING_FIELDS = frozenset({"start_date", "end_date", "start_threshold", "end_threshold"})
# The OCV campaign takes its coverage from the Adherence field (doses as a share of the
# population), the vaccine efficacy from Transmission Reduction, and its length from its
# dates (started by threshold: from the parameter ocv_days).
_OCV_FIELDS = _TIMING_FIELDS | {"adherence_min", "transmission_percentage"}
_OCV_DEFAULT_COVERAGE = 65.65101          # % : 1,319,276 doses / 2,009,529 (preset)
_OCV_DEFAULT_EFFICACY = 67.0              # % : Maity et al. 2023, Table 1; used without a campaign too
_FIELD_LABELS = {
    "water_measures": {"adherence_min": "Coverage", "transmission_percentage": "Effectiveness"},
    "contact_measures": {"adherence_min": "Coverage", "transmission_percentage": "Effectiveness"},
    "ocv_campaign": {"adherence_min": "Coverage", "transmission_percentage": "Vaccine efficacy"},
}
# Uncertainty range of the effectiveness (the fitted sanitation reduction rho, 95% CrI).
_EFFECTIVENESS_RANGE = (21.0, 40.9)

# Each intervention has a switch: a hidden compartment between 0 and 1 giving the
# strength of a threshold-activated intervention. A second hidden compartment, the latch,
# remembers whether it is on, for the framework's hysteresis (on at or above the start
# threshold, then on until prevalence falls to or below the end threshold; then off until
# prevalence reaches the start threshold again). The _total suffix keeps these out of the
# delivered series and out of the population sum N.
_SWITCH_COMPARTMENT = {
    "treatment": "treatment_on_total",
    "water_measures": "water_on_total",
    "contact_measures": "contact_on_total",
    "bacteria_removal": "removal_on_total",
    "ocv_campaign": "ocv_on_total",
}
_LATCH_COMPARTMENT = {
    "treatment": "treatment_latch_total",
    "water_measures": "water_latch_total",
    "contact_measures": "contact_latch_total",
    "bacteria_removal": "removal_latch_total",
    "ocv_campaign": "ocv_latch_total",
}
# A threshold-activated OCV campaign also needs its own calendar: days since it started
# (ocv_clock_total), days on which doses were given (ocv_dosed_total) and days of doses
# that have taken effect (ocv_protected_total), so that each dose protects after the time
# to protection, and not before the campaign starts.
_OCV_CLOCKS = ("ocv_clock_total", "ocv_dosed_total", "ocv_protected_total")
# The strength of a switch relaxes towards on/off with a time constant of a quarter of a
# day (about 98% of the change within a day), like the date windows, which have logistic
# edges with a 0.5-day scale. The original model has no gradual scale-up. The latch is
# faster (0.05 days), so the on/off decision is taken before the strength has moved much.
_SWITCH_DAYS = 0.5
_LATCH_DAYS = 0.05
# Width (days) of the linear ramps that stop OCV dosing and protection exactly.
_RAMP_DAYS = 0.02


class CholeraSvirbOcvMaityModel(Model):
    """SVIRB cholera model built on Maity et al. (2023), Bull Math Biol 85:55, Eq. 1.

    Lusaka, Zambia, 2017-18. Maity et al. extend Posny et al. (2015) with waning natural
    and vaccine-induced immunity; their only vaccination is a constant rate phi. Added
    here, not in the paper: a reactive OCV campaign, with two extra compartments that keep
    track of vaccinated people after infection (VI) and recovery (VR); the paper's
    constant controls as interventions switched on by date or by threshold, with
    sanitation split into a water route (rho_e) and a contact route (rho_h); and a
    Bayesian calibration of beta_e, beta_h (with the paper's split between the two routes
    as a prior), the sanitation effect and the starting cases to Lusaka's first wave
    (calibration/README.md). Contact transmission and shedding
    are written per share of the population infectious, (I + VI) / N, so the same values
    give the same epidemic in any population; at the paper's population this is exactly
    the paper's density-dependent form (beta_h = paper's beta_h x N, xi = paper's xi x N).
    u(t) = doses taking effect on day t (given time_to_protection earlier). Per admin zone::

        lambda = (1 - rho_e) beta_e B / (k + B) + (1 - rho_h) beta_h (I + VI) / N
        dS/dt  = mu N - lambda S - phi S - u(t) S / (S + R) + alpha V + omega (R + VR) - mu S
        dV/dt  = phi S + u(t) S / (S + R) - sigma lambda V - (alpha + mu) V
        dI/dt  = lambda S - (r + mu) I
        dVI/dt = sigma lambda V - (r + mu) VI
        dR/dt  = r I - u(t) R / (S + R) - (omega + mu) R
        dVR/dt = r VI + u(t) R / (S + R) - (omega + mu) VR
        dB/dt  = xi (I + VI) / N - (delta + nu) B

    r = gamma while Treatment is off. While it is on, a share p of cases is treated after
    1/tau days on average and the rest recover after 1/gamma days, with the exits weighted
    as in Legrand et al. (2007): r = tau theta1 + gamma (1 - theta1), theta1 = p gamma /
    (p gamma + (1 - p) tau), so that exactly p of cases end through treatment.

    I + VI is the paper's I and R + VR the paper's R, so with phi = 0.05, no OCV
    campaign, rho_e = rho_h and the paper's other controls over the whole run, but
    Treatment off, this is exactly Eq. 1 with tau = 0. (The paper's treatment is an extra
    exit rate tau for every case; the weighted split replaces it.)

    Interventions (each switched on by a start date or a start threshold; unchecked = off,
    which is also the framework's no-intervention comparison run):

    * **Safe water & sanitation** and **hygiene & contact**: beta_e and beta_h are
      multiplied by (1 - coverage x effectiveness), shown on the website as Adherence and
      Transmission Reduction. A missing coverage counts as 100%.
    * **Treatment** and **bacteria removal** are switches only: their size is a model
      parameter (time to treatment; removal rate nu), which has no effect while the switch
      is off. Adherence and Transmission Reduction have no effect on them.
    * **Reactive OCV campaign**: coverage = Adherence (doses as a share of the
      population), given evenly from the start to the end date, both included; started by
      threshold, over 'OCV campaign: duration if started by threshold' days. Transmission
      Reduction = vaccine efficacy (leaky); without a campaign in the run, 67%.
    * Thresholds follow the framework's hysteresis (on at or above the start threshold,
      off at or below the end threshold, prevalence = share of the whole population
      infective; once off, on again only at the start threshold). Per intervention a
      hidden latch compartment holds on/off and a hidden switch compartment the
      strength; a threshold-started OCV campaign also keeps its own calendar
      (ocv_clock_total, ocv_dosed_total, ocv_protected_total). Switching takes about a
      day, like the logistic edges of date windows; there is no gradual scale-up, as in
      the original model.

    Cumulative totals (``<X>_total``) count everything that enters compartment X:
    I_total + VI_total are all new cases, VI_total the breakthrough cases among them.
    S_total is the exception: a copy of S, so that the results card for S shows the
    people remaining. B has no total; its card shows the final concentration.
    The switch and calendar compartments end in _total so that the framework does not
    deliver them; they are not people.

    No mobility: with several admin zones each zone is simulated on its own (own
    population, water and OCV doses); zones share the parameters and intervention dates
    but never infect each other. ``build_travel_matrix()`` is not overridden and the
    travel matrix is not used.
    """

    # One series per compartment. Listing them keeps the hand-declared S_total, V_total,
    # VI_total and VR_total out of the results view. Each results card then shows <X>_total
    # at the end of the run: the cumulative inflow for V, I, VI, R and VR; for S the people
    # still susceptible (S_total is a copy of S; the website labels the S card "Remaining");
    # for B, which has no _total, its final concentration.
    COMPARTMENT_DELTA_GROUPING = {c: [c] for c in ("S", "V", "I", "VI", "R", "VR", "B")}

    @classmethod
    def define_parameters(cls, schema):
        """Declare compartments, Table 1-2 parameters and the five interventions.

        Args:
            schema (ParameterSchemaBuilder): Builder that collects the model's info, metadata,
                compartments, parameters, admin-zone fields and interventions.
        """
        schema.set_model_info(
            disease_type="cholera_svirb_ocv_maity",
            label="Cholera – SVIRB, reactive OCV (extends Maity et al. 2023)",
            description=(
                "SVIRB cholera model for comparing reactive OCV campaigns, safe water, hygiene, "
                "bacteria removal and treatment. Built on Maity et al. (2023, Bull Math Biol): their "
                "two-route transmission structure and Table 1 values, with contact and shedding written "
                "per share of the population infectious, so the same values suit any population. "
                "beta_e, beta_h, sanitation effect and starting cases are calibrated (Bayesian, with "
                "the paper's split between the routes as a prior) to Lusaka's first wave, 2017-18. "
                "The reactive OCV campaign is not in the paper (which has only a constant vaccination "
                "rate) and was added for this model."
            ),
        )
        schema.set_model_metadata(
            authors=[
                {
                    "name": "Biplab Maity, Bapi Saha, Indrajit Ghosh, Joydev Chattopadhyay (source model)",
                    "affiliation": (
                        "Indian Statistical Institute, Kolkata; Government College of Engineering and "
                        "Textile Technology; University of Georgia"
                    ),
                },
                {"name": "Yingsi Lai (implementation; reactive OCV campaign extension)"},
            ],
            license="Apache-2.0",
            model_type=(
                "Compartmental – SVIRB with a water reservoir (B), deterministic ODE; two transmission "
                "routes; leaky vaccine with breakthrough (VI) and vaccinated-recovered (VR) compartments"
            ),
            diseases=["Cholera"],
            transmission_routes=["Waterborne", "Fecal-oral"],
            questions_answered=[
                "How do reactive OCV campaigns of different timing, coverage and duration compare, "
                "started on a date or when prevalence reaches a threshold?",
                "How much do safe water, hygiene, bacteria removal and treatment contribute?",
                "How many cases occur among vaccinated people (breakthrough infections)?",
            ],
            key_assumptions=[
                "Constant population; births equal natural deaths; no cholera deaths.",
                "Two transmission routes (water and person to person), both fitted; the case data "
                "hardly separate them, so their split has a prior from Maity 2023, Table 2 (water "
                "about 60% of R0).",
                "Contact transmission and shedding scale with the share of the population "
                "infectious (frequency-dependent), so the same values give the same epidemic in "
                "proportion in a population of any size; at Lusaka district's population this "
                "equals the paper's density-dependent form.",
                "Safe water and hygiene & contact act from 28 Dec 2017 in the preset (Statutory "
                "Instrument No. 79 of 2017 in force that day; street-vending ban and market closures "
                "from 29 Dec; higher chlorination from late December), with one fitted effectiveness "
                "on both routes; before that, no sanitation effect. The date is documented, the size "
                "is fitted.",
                "Treatment and bacteria removal act from day 0 in the preset, at the paper's Table 1 "
                "time to treatment and Table 2 removal rate (read per week), as in the paper.",
                "Treatment reaches a share of cases (90%, an assumption: reported cases were nearly all "
                "treated); the rest recover naturally. The exits from I are weighted as in the Ebola "
                "SEIHFR model (Legrand et al. 2007), so exactly that share ends through treatment.",
                "Population at risk = Lusaka district, 2,009,529 on 22 Oct 2017, interpolated "
                "between the 2010 and 2022 censuses; one homogeneous population.",
                "OCV doses go to people without symptoms (S and R) in proportion to their size; the "
                "vaccine is leaky (efficacy 67%, Maity 2023 Table 1, entered as the OCV campaign's "
                "Transmission Reduction) and protects after 7 days (Pasetto 2018).",
                "Reported cases are compared with all new infections (no reporting fraction), as in "
                "the paper.",
                "Data dates: the 15 weekly counts are Sunday-Saturday weeks ending 28 Oct 2017 ... 3 Feb "
                "2018 (checked against WHO AFRO situation reports), so day 0 is 22 Oct 2017.",
            ],
            applicability=(
                "Urban cholera outbreaks with both waterborne and person-to-person spread, in one "
                "well-mixed population (or several independent zones), over one epidemic wave. "
                "Defaults are calibrated to Lusaka 2017-18 and should be re-examined elsewhere."
            ),
            constraints=(
                "Calibrated to one wave in one city (15 weekly counts), nothing held out. One OCV "
                "campaign per run (the framework keeps one intervention per type). No movement between "
                "zones. Uncertainty runs over the parameter ranges sample them independently and are a "
                "sensitivity check, not the joint uncertainty of the fit."
            ),
            biases=(
                "The decline is late: the model plateaus from the week ending 30 Dec to 20 Jan, while "
                "reported cases peaked in the week ending 6 Jan and halved by 14-20 Jan. Round 1 of "
                "OCV targeted four sub-districts; spreading it over the whole district dilutes it. "
                "Cases averted by the campaign depend on the assumed timing of the sanitation step "
                "and are not identified by the data. The share of cases treated is an assumption, "
                "not fitted."
            ),
            citations=[
                "Maity B, Saha B, Ghosh I, Chattopadhyay J (2023) Model-based estimation of expected "
                "time to cholera extinction in Lusaka, Zambia. Bull Math Biol 85:55. "
                "doi:10.1007/s11538-023-01149-0",
                "Posny D, Wang J, Mukandavire Z, Modnak C (2015) Analyzing transmission dynamics of "
                "cholera with public health interventions. Math Biosci 264:38-53.",
                "Miller Neilan RL, Schaefer E, Gaff H, Fister KR, Lenhart S (2010) Modeling optimal "
                "intervention strategies for cholera. Bull Math Biol 72(8):2004-2018.",
                "Legrand J, Grais RF, Boelle PY, Valleron AJ, Flahault A (2007) Understanding the "
                "dynamics of Ebola epidemics. Epidemiol Infect 135(4):610-621.",
                "Hartley DM, Morris JG Jr, Smith DL (2006) Hyperinfectivity: a critical element in the "
                "ability of V. cholerae to cause epidemics? PLoS Med 3(1):e7.",
                "Mukandavire Z, Liao S, Wang J, Gaff H, Smith DL, Morris JG Jr (2011) Estimating the "
                "reproductive numbers for the 2008-2009 cholera outbreaks in Zimbabwe. PNAS "
                "108(21):8767-8772.",
                "Sardar T, Mukhopadhyay S, Bhowmick AR, Chattopadhyay J (2013) An optimal cost "
                "effectiveness study on Zimbabwe cholera seasonal data from 2008-2011. PLoS ONE "
                "8(12):e81231.",
                "Pasetto D, Finger F, Camacho A, et al. (2018) Near real-time forecasting for cholera "
                "decision making in Haiti after Hurricane Matthew. PLoS Comput Biol 14(5):e1006127.",
                "Ferreras E, et al. (2020) Alternative observational designs to estimate the "
                "effectiveness of one dose of oral cholera vaccine in Lusaka, Zambia. Epidemiol Infect "
                "148:e78. doi:10.1017/S095026882000062X",
                "WHO AFRO (2018) Zambia cholera situation report No. 114, 2 February 2018 (OCV round 1 "
                "closed 20 Jan after 10 days: 1,319,276 people in Chawama, Kanyama, Matero, Chipata and "
                "Lusaka Central Prison; weekly cases 14-20 and 21-27 Jan).",
                "WHO AFRO (2018) WHO supports the immunization of 1 million people against cholera in "
                "Zambia, news release, 10 January 2018 (campaign launched 10 Jan).",
                "WHO AFRO (2018) Zambia cholera situation report No. 115, 3 February 2018.",
                "Sinyange N, Brunkard JM, Kapata N, et al. (2018) Cholera epidemic - Lusaka, Zambia, "
                "October 2017-May 2018. MMWR Morb Mortal Wkly Rep 67(19):556-559.",
                "Kapata N, Sinyange N, Mazaba ML, et al. (2018) A multisectoral emergency response "
                "approach to a cholera outbreak in Zambia: October 2017-February 2018. J Infect Dis "
                "218(Suppl 3):S181-S183. doi:10.1093/infdis/jiy490",
                "Republic of Zambia (2017) Public Health (Infected Areas) (Cholera) Regulations, 2017. "
                "Statutory Instrument No. 79 of 2017 (commenced 28 December 2017).",
                "Central Statistical Office / Zambia Statistics Agency: Lusaka district census "
                "populations 1,747,152 (16 Oct 2010) and 2,212,301 (18 Aug 2022), via citypopulation.de.",
                "Tembo D, Musonda NC, Simwaka M, Nkwemu C, Shumba S (2025) Rapid progression and "
                "short-term mortality during the January 2023 to July 2024 cholera outbreaks in Zambia: "
                "a retrospective facility-based study. PLoS One 20(12):e0330969.",
                "Hethcote HW (2000) The mathematics of infectious diseases. SIAM Rev 42(4):599-653.",
                "Tien JH, Earn DJD (2010) Multiple transmission pathways and disease dynamics in a "
                "waterborne pathogen model. Bull Math Biol 72(6):1506-1533.",
                "Eisenberg MC, Robertson SL, Tien JH (2013) Identifiability and estimation of multiple "
                "transmission pathways in cholera and waterborne disease. J Theor Biol 324:84-102.",
                "Havumaki J, Meza R, Phares CR, Date K, Eisenberg MC (2019) Comparing alternative cholera "
                "vaccination strategies in Maela refugee camp: using a transmission model in public health "
                "practice. BMC Infect Dis 19:1075.",
                "Leung T, Eaton J, Matrajt L (2022) Optimizing one-dose and two-dose cholera vaccine "
                "allocation in outbreak settings: a modeling study. PLoS Negl Trop Dis 16(4):e0010358.",
            ],
            validation=(
                "Equations verified against an independent SciPy solution and the paper's Eq. 1. "
                "Calibration (NumPyro NUTS, 2 chains x 1,000 draws, R-hat <= 1.001, no divergences) "
                "to the 15 weekly counts, Sunday-Saturday weeks ending 28 Oct 2017 ... 3 Feb 2018: "
                "defaults = posterior medians; RMSE 87.4 cases/week (paper's own fit: 65.8, with N "
                "and initial state not reported); 3,895 cases vs 3,664 reported; 14 of 15 weeks within "
                "the 95% predictive interval. R0 1.41 (95% CrI 1.33-1.49) before sanitation, 0.97 "
                "(0.86-1.07) after 28 Dec."
            ),
            not_for=(
                "Estimating the cases averted by the 2018 Lusaka campaign (depends on the assumed "
                "sanitation timing); the 2018 second wave (flooding from mid-February per Maity 2023, "
                "mid-March per MMWR 2018); long-term endemic projections; settings where spread "
                "between zones matters (use a mobility model)."
            ),
        )

        # --- Compartments ---
        schema.add_compartment("S", "Susceptible", "Unvaccinated susceptible people")
        schema.add_compartment("V", "Vaccinated", "Vaccinated and protected people, not infected (leaky protection)")
        schema.add_compartment("I", "Infected", "Infected unvaccinated people (cases)", infective=True)
        schema.add_compartment("VI", "Infected (vaccinated)", "Infected vaccinated people (breakthrough cases)", infective=True)
        schema.add_compartment("R", "Recovered (unvaccinated)", "Recovered unvaccinated people (temporarily immune)")
        schema.add_compartment("VR", "Recovered (vaccinated)", "Recovered or immune vaccinated people")
        schema.add_compartment("B", "Bacteria", "V. cholerae concentration in water (cells/mL)")
        # Cumulative inflows for the three compartments that are not edge targets (the
        # framework adds I_total and R_total itself). Flows are written by hand in
        # equation(), so these are declared by hand. S_total is declared here too, but as a
        # copy of S, not a cumulative inflow: the results card for S shows <S>_total and the
        # website labels that card "Remaining", so it must hold the people still susceptible.
        schema.add_compartment("S_total", "Susceptible (remaining)", "Copy of S, so the results card shows the susceptible people remaining")
        schema.add_compartment("V_total", "Vaccinated total", "Cumulative entries to V (OCV doses to S and routine vaccination)")
        schema.add_compartment("VI_total", "Breakthrough cases total", "Cumulative new infections of vaccinated people (V -> VI)")
        schema.add_compartment("VR_total", "Recovered (vaccinated) total", "Cumulative entries to VR (recoveries of VI and doses to R)")
        # Hidden switches and the OCV campaign calendar (see _SWITCH_COMPARTMENT, _OCV_CLOCKS).
        for _iid, _cid in _SWITCH_COMPARTMENT.items():
            schema.add_compartment(_cid, f"{_iid} switch", "Internal: strength of a threshold-activated intervention")
        for _iid, _cid in _LATCH_COMPARTMENT.items():
            schema.add_compartment(_cid, f"{_iid} latch", "Internal: 1 while a threshold-activated intervention is on")
        schema.add_compartment("ocv_clock_total", "OCV campaign clock", "Internal: days since a threshold-activated campaign started")
        schema.add_compartment("ocv_dosed_total", "OCV dosing days", "Internal: days on which a threshold-activated campaign gave doses")
        schema.add_compartment("ocv_protected_total", "OCV protected days", "Internal: days of a threshold-activated campaign's doses that have taken effect")

        # --- Transmission edges (website arrows) ---
        schema.add_transmission_parameter(
            source="susceptible", target="infected", variable_name="beta_h",
            label="Human-to-human transmission rate (beta_h)",
            description=(
                "Infection rate of a susceptible person per day if everyone were infectious; "
                "multiplied by the share infectious (I + VI) / N."
            ),
            default=0.1772, default_min=0.152, default_max=0.204, min_value=0.0, max_value=100.0,
            unit="per day",
        )
        schema.add_transmission_parameter(
            source="vaccinated", target="susceptible", variable_name="alpha",
            label="OCV vaccine: duration of protection (1/alpha)",
            description="Average time until vaccinated people lose protection (V -> S).",
            default=912.5, value_type=ValueType.DAYS, unit="days", min_value=30.0, max_value=7300.0,
        )
        schema.add_transmission_parameter(
            source="infected", target="R", variable_name="gamma",
            label="Natural recovery period (1/gamma)",
            description="Average infectious period without treatment (I -> R and VI -> VR).",
            default=5.0, value_type=ValueType.DAYS, unit="days", min_value=1.0, max_value=30.0,
        )
        schema.add_transmission_parameter(
            source="R", target="susceptible", variable_name="omega",
            label="Duration of natural immunity (1/omega)",
            description="Average time until recovered people become susceptible again (R and VR -> S).",
            default=730.0, value_type=ValueType.DAYS, unit="days", min_value=30.0, max_value=7300.0,
        )

        # --- Transmission and water ---
        schema.add_parameter(
            name="beta_e", label="Environment-to-human transmission rate (beta_e)",
            description="Maximum infection rate from water per susceptible person per day (reached when B is much larger than k).",
            value_type=ValueType.FLOAT, default=0.0038086, default_min=0.00332, default_max=0.0043,
            min_value=0.0, max_value=10.0, unit="per day",
        )
        schema.add_parameter(
            name="xi", label="Shedding of V. cholerae if everyone were infectious (xi)",
            description="Bacteria added to the water per day if everyone were infectious; multiplied by the share infectious.",
            value_type=ValueType.FLOAT, default=2.009529e7, min_value=0.0, max_value=1e12, unit="cells/mL/day",
        )
        schema.add_parameter(
            name="bacteria_lifetime", label="Natural lifetime of V. cholerae in water (1/delta)",
            description="Average survival of bacteria in water without removal.",
            value_type=ValueType.FLOAT, default=30.0, min_value=0.1, max_value=365.0, unit="days",
        )
        schema.add_parameter(
            name="half_saturation", label="Half-saturation constant (k)",
            description="Concentration at which the infection risk from water is half its maximum.",
            value_type=ValueType.FLOAT, default=1e6, min_value=1.0, max_value=1e10, unit="cells/mL",
        )
        # Routine vaccination is a model setting, not a path of the disease: a disease parameter,
        # so the website does not show it as the only way from S to V (the OCV campaign and the
        # zone field 'Initially vaccinated' also vaccinate).
        schema.add_parameter(
            name="phi", label="Routine vaccination rate (phi)",
            description=(
                "Routine vaccination only, per day, all run. Other ways from S to V: the OCV campaign "
                "intervention and the zone field 'Initially vaccinated'."
            ),
            value_type=ValueType.FLOAT, default=0.0, min_value=0.0, max_value=1.0, unit="per day",
        )
        schema.add_parameter(
            name="life_expectancy", label="Life expectancy (1/mu)",
            description="Sets the birth and natural death rate (the population size is constant).",
            value_type=ValueType.FLOAT, default=43.5, min_value=1.0, max_value=120.0, unit="years",
        )

        # --- Sizes of the timing-only interventions (used only while that intervention is on) ---
        schema.add_parameter(
            name="treatment_days", label="Treatment: time to treatment (1/tau)",
            description=(
                "Average days from onset until a treated case is treated and stops being infectious. "
                "Used only while the Treatment intervention is on."
            ),
            value_type=ValueType.FLOAT, default=3.0, default_min=2.5, default_max=3.75,
            min_value=0.1, max_value=60.0, unit="days",
        )
        schema.add_parameter(
            name="treatment_share", label="Treatment: share of cases treated (p)",
            description=(
                "Share of cases treated while Treatment is on; the rest recover naturally. "
                "Exits from I are weighted so that this share ends through treatment."
            ),
            value_type=ValueType.PERCENTAGE, default=90.0, default_min=80.0, default_max=99.0,
            min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_parameter(
            name="nu", label="Bacteria removal: removal rate (nu)",
            description=(
                "Extra removal of bacteria from water, on top of natural death. Used only while the "
                "Bacteria removal intervention is on."
            ),
            value_type=ValueType.FLOAT, default=0.257143, default_min=0.23, default_max=0.3,
            min_value=0.0, max_value=50.0, unit="per day",
        )
        schema.add_parameter(
            name="ocv_days", label="OCV campaign: duration if started by threshold",
            description=(
                "Campaign length when it starts by threshold (or has no end date); set it to the "
                "planned length. With start and end dates, the dates set the length."
            ),
            value_type=ValueType.FLOAT, default=10.0, min_value=1.0, max_value=365.0, unit="days",
        )
        schema.add_parameter(
            name="time_to_protection", label="OCV vaccine: time to protection",
            description="Days from a dose until protection starts; until then the person is fully susceptible.",
            value_type=ValueType.FLOAT, default=7.0, min_value=0.0, max_value=30.0, unit="days",
        )

        # --- Initial state per zone ---
        schema.add_admin_zone_field(
            name="vaccinated_population", label="Initially vaccinated",
            description="Share of the non-infected population protected by earlier vaccination at the start.",
            value_type=ValueType.PERCENTAGE, default=0.0, min_value=0.0, max_value=100.0, unit="%",
        )
        schema.add_admin_zone_field(
            name="initial_bacteria_level", label="Initial V. cholerae in water (multiplier)",
            description=(
                "Bacteria in the water at the start, as a multiplier: 1 = the amount the zone's starting "
                "cases would keep in the water; 0 = clean water; 2 = twice that amount."
            ),
            value_type=ValueType.FLOAT, default=1.0, min_value=0.0, max_value=100.0, unit="x",
        )
        schema.add_admin_zone_field(
            name="initial_bacteria_cells", label="Initial V. cholerae in water (cells/mL)",
            description=(
                "Measured or assumed V. cholerae in the water at the start, in cells per mL. "
                "Used instead of the multiplier when above zero."
            ),
            value_type=ValueType.FLOAT, default=0.0, min_value=0.0, max_value=1e9, unit="cells/mL",
        )

        # --- Interventions ---
        schema.add_intervention(
            id="treatment", label="Treatment (case management)",
            description=(
                "Switch only. Adherence and Transmission Reduction have no effect. While on, the share "
                "'Treatment: share of cases treated' stops being infectious after 'Treatment: time to "
                "treatment' (model parameters); the rest recover naturally. "
                "Turn on by date, or by threshold (on at the start threshold, off at the end "
                "threshold). If both a start date and thresholds are filled in, the start date is "
                "used and the thresholds are ignored. Unchecked = no treatment."
            ),
            target_rates=[],
        )
        schema.add_intervention(
            id="water_measures", label="Safe water & sanitation (environment-to-human)",
            description=(
                "Adherence = coverage (share of people reached), Transmission Reduction = effectiveness. "
                "While on, beta_e is multiplied by (1 - coverage x effectiveness). Chlorination, "
                "water tanks, household water treatment. Turn on by date, or by threshold (on at the "
                "start threshold, off at the end threshold). If both a start date and thresholds are "
                "filled in, the start date is used and the thresholds are ignored."
            ),
            target_rates=[], adherence=100.0, transmission_reduction=31.5,   # applied in equation()
        )
        schema.add_intervention(
            id="contact_measures", label="Hygiene & contact measures (human-to-human)",
            description=(
                "Adherence = coverage (share of people complying), Transmission Reduction = "
                "effectiveness. While on, beta_h is multiplied by (1 - coverage x effectiveness). Hand "
                "hygiene, food safety, bans on gatherings and street vending. Turn on by date, or by "
                "threshold (on at the start threshold, off at the end threshold). If both a start "
                "date and thresholds are filled in, the start date is used and the thresholds are "
                "ignored."
            ),
            target_rates=[], adherence=100.0, transmission_reduction=31.5,   # applied in equation()
        )
        schema.add_intervention(
            id="bacteria_removal", label="Bacteria removal from water (sanitation, nu)",
            description=(
                "Switch only. Adherence and Transmission Reduction have no effect. While on, bacteria "
                "are removed from water at 'Bacteria removal: removal rate' (a model parameter). Turn on "
                "by date, or by threshold (on at the start threshold, off at the end threshold). "
                "If both a start date and thresholds are filled in, the start date is used and the "
                "thresholds are ignored. Unchecked = no removal."
            ),
            target_rates=[],
        )
        schema.add_intervention(
            id="ocv_campaign", label="Reactive OCV campaign",
            description=(
                "Adherence = coverage: doses as a share of the population. Transmission Reduction = "
                "vaccine efficacy: how much a dose lowers the infection rate of a vaccinated person "
                "(leaky vaccine). The website pre-fills both with other values, so type them. "
                "By Date: doses are spread evenly from the start date to the end date, both "
                "included; set the end date to the campaign's last day (the website pre-fills the "
                "simulation's last day). By Threshold: the campaign starts when prevalence (the "
                "share of the whole population infected) reaches the start threshold, and its doses "
                "are spread over 'OCV campaign: duration if started by threshold' days, a model "
                "parameter you can change. Reaching the end threshold stops it: doses not yet given "
                "are dropped, doses already given still protect. It runs once per simulation. The "
                "pre-filled thresholds are far above cholera prevalence, so set them. If both a start "
                "date and thresholds are filled in, the start date is used and the thresholds are "
                "ignored. Doses "
                "go to people without symptoms (S and R) and protect after 'OCV vaccine: time to "
                "protection'. Unchecked = no campaign."
            ),
            target_rates=[], adherence=_OCV_DEFAULT_COVERAGE, transmission_reduction=_OCV_DEFAULT_EFFICACY,
        )

        # Timing-only entries keep the four timing fields; the two coverage x effectiveness
        # entries get their real names. add_intervention() cannot relabel or drop fields, so
        # this edits the builder's private list and does nothing if that name changes. The
        # website shows its generic fields whatever this does, so the descriptions above
        # also say which fields work.
        for _intv in getattr(schema, "_interventions", ()):
            if _intv.id in _TIMING_ONLY_INTERVENTIONS:
                _intv.parameters = [_p for _p in _intv.parameters if _p.name in _TIMING_FIELDS]
            if _intv.id == "ocv_campaign":
                _intv.parameters = [_p for _p in _intv.parameters if _p.name in _OCV_FIELDS]
            for _p in _intv.parameters:
                _label = _FIELD_LABELS.get(_intv.id, {}).get(_p.name)
                if _label:
                    _p.label = _label
                if _intv.id in _SINGLE_EFFECT_INTERVENTIONS and _p.name == "transmission_percentage":
                    _p.default_min, _p.default_max = _EFFECTIVENESS_RANGE

    # ------------------------------------------------------------------
    # Initial state
    # ------------------------------------------------------------------
    @classmethod
    def get_initial_population(cls, admin_zones, compartment_list, **kwargs):
        """Seed S, V and I from the admin-zone fields; everything else starts at 0.

        B is set in prepare_initial_state(), which has the model parameters the
        balanced level needs.

        Args:
            admin_zones (list[dict]): Zones with population, infected_population (%) and
                vaccinated_population (%).
            compartment_list (list[str]): Compartment ids in state order.
            **kwargs: Passed by the framework; not used.

        Returns:
            np.ndarray: Initial population, shape (zones, compartments).
        """
        col = {c: i for i, c in enumerate(compartment_list)}
        out = np.zeros((len(admin_zones), len(compartment_list)))
        for z, zone in enumerate(admin_zones):
            n = float(zone["population"])
            infected = float(zone.get("infected_population", 0.0) or 0.0) / 100.0 * n
            vaccinated = float(zone.get("vaccinated_population", 0.0) or 0.0) / 100.0 * (n - infected)
            out[z, col["I"]] = infected
            out[z, col["V"]] = vaccinated
            out[z, col["S"]] = n - infected - vaccinated
            out[z, col["S_total"]] = out[z, col["S"]]    # copy of S (see define_parameters)
        return out

    def __init__(self, config):
        """Build the model; a missing coverage counts as 100% (sanitation) or the preset (OCV).

        The framework turns an absent adherence_min into 0, which would switch the two
        coverage x effectiveness interventions off and give the OCV campaign no doses.
        This must happen before super().__init__(), which copies the values into the
        runtime interventions. The control run passes an empty intervention_dict, which
        this leaves alone.

        A configuration saved before phi became a disease parameter (phi as the
        susceptible -> vaccinated transmission parameter) still works: that value is used.

        Args:
            config (dict): Cleaned simulation configuration.
        """
        fill = {**{_iid: 1.0 for _iid in _SINGLE_EFFECT_INTERVENTIONS},
                "ocv_campaign": _OCV_DEFAULT_COVERAGE / 100.0}
        for _iid, _value in fill.items():
            _cfg = (config.get("intervention_dict") or {}).get(_iid)
            if _cfg is not None and _cfg.get("adherence_min") is None:
                _cfg["adherence_min"] = _value
        super().__init__(config)
        # Configurations saved before phi became a disease parameter carry it as the
        # susceptible -> vaccinated transmission parameter. The framework keeps that value in
        # transmission_dict and fills Disease.phi with its default, so the old value is used.
        _legacy_phi = (config.get("transmission_dict") or {}).get("phi")
        if _legacy_phi is not None:
            self.phi = float(_legacy_phi)
        self._warn_old_scale(config)

    def _warn_old_scale(self, config):
        """Warn about values saved before xi and beta_h were rescaled (December 2026).

        Earlier versions used the paper's per-person xi and beta_h; they now mean the paper's
        value x N (rates if everyone were infectious). An old value runs without error but
        gives almost no cases, so it is flagged rather than silently accepted. Values are
        not converted, because N differs between zones.
        """
        if float(self.xi) < 1e4:
            logger.warning("xi = %g looks like the old per-person scale; xi is now the paper's "
                           "xi x N (default 2.0e7). Re-enter it, or almost no bacteria are shed.",
                           float(self.xi))
        if float(getattr(self, "beta_h", 1.0)) < 1e-3:
            logger.warning("beta_h = %g looks like the old per-person scale; beta_h is now the "
                           "paper's beta_h x N (default 0.1772).", float(self.beta_h))

    def prepare_initial_state(self):
        """Return the (compartments x zones) initial state, with B(0) per zone.

        B(0) = level x xi (I(0) + VI(0)) / N / (delta + nu0), where level is the zone field
        'Initial V. cholerae in water (multiplier)' (default 1): at level 1 shedding by the
        starting cases equals natural death plus removal. If the zone field 'Initial V.
        cholerae in water (cells/mL)' is above 0, B(0) is that value instead. nu0 is the removal rate nu if
        Bacteria removal is checked and on at the start of the run (dated from day 0 or
        earlier, or by a start threshold already reached at day 0), otherwise 0: like
        every timing-only size parameter, nu has no effect while its intervention is off
        (so the control run, or removal starting on day 1, starts with about 8.7 times
        as many bacteria). Threshold-activated interventions on at day 0 start switched
        on.

        Returns:
            jnp.ndarray: Population matrix used as the solver's initial state.
        """
        pm = jnp.asarray(self.population_matrix)
        config = getattr(self, "config", None)
        case_file = config.get("case_file") if hasattr(config, "get") else None
        zones = (case_file or {}).get("admin_zones") or []
        levels, cells = [], []
        for zone in zones:
            raw_c = zone.get("initial_bacteria_cells") if hasattr(zone, "get") else getattr(zone, "initial_bacteria_cells", None)
            try:
                cells.append(0.0 if raw_c is None or raw_c == "" else max(float(raw_c), 0.0))
            except (TypeError, ValueError):
                logger.warning("Initial V. cholerae concentration %r is not a number; using the multiplier.", raw_c)
                cells.append(0.0)
            raw = zone.get("initial_bacteria_level") if hasattr(zone, "get") else getattr(zone, "initial_bacteria_level", None)
            try:
                level = 1.0 if raw is None or raw == "" else max(float(raw), 0.0)
            except (TypeError, ValueError):
                logger.warning("Initial V. cholerae level %r is not a number; using 1.", raw)
                level = 1.0
            levels.append(level)
        if len(levels) != pm.shape[-1]:
            levels, cells = [1.0] * pm.shape[-1], [0.0] * pm.shape[-1]
        idx = {c: i for i, c in enumerate(self.compartment_list)}
        people = sum(pm[idx[c]] for c in ("S", "V", "I", "VI", "R", "VR"))
        prop0 = float((pm[idx["I"]] + pm[idx["VI"]]).sum() / (people.sum() + 1e-10))
        # A threshold-activated intervention already on at day 0 starts switched on.
        for iid in _SWITCH_COMPARTMENT:
            intv = self._intervention(iid)
            if intv is not None and intv.start_date_ordinal is None and self._on_at_start(iid, prop0):
                pm = pm.at[idx[_SWITCH_COMPARTMENT[iid]]].set(1.0).at[idx[_LATCH_COMPARTMENT[iid]]].set(1.0)
        nu0 = self.nu if self._on_at_start("bacteria_removal", prop0) else 0.0
        share = (pm[idx["I"]] + pm[idx["VI"]]) / jnp.maximum(people, 1e-9)
        balanced = self.xi * share / (1.0 / self.bacteria_lifetime + nu0)
        cells = jnp.asarray(cells)
        b0 = jnp.where(cells > 0, cells, jnp.asarray(levels) * balanced)  # a concentration, if given, wins
        return pm.at[idx["B"]].set(b0)

    # ------------------------------------------------------------------
    # Interventions
    # ------------------------------------------------------------------
    def _intervention(self, intervention_id):
        """The configured intervention, or None (unchecked, or the control run)."""
        if intervention_id not in self.intervention_dict:
            return None
        return next((i for i in self.interventions if i.id == intervention_id), None)

    def _reversed(self, intv, intervention_id):
        """True (with a warning, once) if the end date is before the start date."""
        if (intv.start_date_ordinal is not None and intv.end_date_ordinal is not None
                and intv.end_date_ordinal < intv.start_date_ordinal):
            warned = self.__dict__.setdefault("_reversed_warned", set())
            if intervention_id not in warned:
                warned.add(intervention_id)
                logger.warning("%s: end date before start date; the intervention is never active.",
                               intervention_id)
            return True
        return False

    def _date_window(self, intv, t):
        """1 between the start and end dates (end inclusive), 0 outside.

        Edges are logistic with a 0.5-day scale so the adaptive solver does not stall;
        a start on or before day 0, or an end date that is missing or after the last day
        of the run, leaves that side open.
        """
        start = intv.start_date_ordinal - self.start_date_ordinal
        end = None if intv.end_date_ordinal is None else intv.end_date_ordinal - self.start_date_ordinal + 1
        on = 1.0 if start <= 0 else jax.nn.sigmoid((t - start) / _SWITCH_DAYS)
        off = 0.0 if end is None or end > self.n_timesteps else jax.nn.sigmoid((t - end) / _SWITCH_DAYS)
        return on - off

    def _threshold_target(self, intv, prop_inf, latch):
        """1.0 if a threshold-activated intervention should be on now, else 0.0.

        The framework's rule (``jax_prop_intervention``): while off, it switches on when
        prevalence is at or above the start threshold; while on, it switches off when
        prevalence is at or below the end threshold (never, with no end threshold). The
        latch compartment holds the current on/off state.
        """
        if intv.start_threshold is None:
            # No start date and no start threshold (only an end): never switches on,
            # as in the framework.
            return jnp.zeros_like(latch)
        is_on = latch > 0.5
        turn_on = prop_inf >= intv.start_threshold
        turn_off = False if intv.end_threshold is None else prop_inf <= intv.end_threshold
        return jnp.where(is_on, jnp.where(turn_off, 0.0, 1.0), jnp.where(turn_on, 1.0, 0.0))

    def _on_at_start(self, intervention_id, prop0):
        """True if the intervention is checked and on at day 0 (dated or by threshold)."""
        intv = self._intervention(intervention_id)
        if intv is None or self._reversed(intv, intervention_id):
            return False
        if intv.start_date_ordinal is not None:
            return (intv.start_date_ordinal <= self.start_date_ordinal
                    and (intv.end_date_ordinal is None or intv.end_date_ordinal >= self.start_date_ordinal))
        return intv.start_threshold is not None and prop0 >= intv.start_threshold

    def _activity(self, intervention_id, t, prop_inf, st, dclock):
        """Strength in [0, 1] of one intervention, and its on/off target.

        Unchecked (or the control run) = 0. A start date takes precedence: the strength
        is the date window and the switch stays as it is. Otherwise a start threshold
        switches it on and off: the latch takes the on/off decision within about a tenth
        of a day, and the strength follows within about a day (about 98%).

        Returns:
            tuple: (strength, active), ``active`` being the 0/1 threshold target, or
            None on the dated branch and when the intervention is absent.
        """
        cid, lid = _SWITCH_COMPARTMENT[intervention_id], _LATCH_COMPARTMENT[intervention_id]
        dclock[cid] = jnp.zeros_like(st[cid])
        dclock[lid] = jnp.zeros_like(st[lid])
        intv = self._intervention(intervention_id)
        if intv is None or self._reversed(intv, intervention_id):
            return 0.0, None
        if intv.start_date_ordinal is not None:
            return self._date_window(intv, t), None
        x, q = st[cid], st[lid]
        active = self._threshold_target(intv, prop_inf, q)
        # Both relax towards the target. A smooth approach keeps the adaptive solver from
        # stalling at the corners a constant-speed switch would have.
        dclock[lid] = (active - q) / _LATCH_DAYS
        dclock[cid] = (active - x) / (_SWITCH_DAYS / 2.0)
        return jnp.clip(x, 0.0, 1.0), active

    def _ocv_protection(self, t, N, prop_inf, st, dclock):
        """Doses taking effect per day in each zone: those given time_to_protection earlier.

        The campaign gives coverage x N doses (coverage = the intervention's Adherence),
        evenly from its start date to its end date, both included (no end date: over
        ocv_days days). Dated: computed from the calendar. Threshold: over ocv_days days;
        an end threshold stops it early. The start day is not known in advance, so ocv_clock_total
        counts days since the start, ocv_dosed_total the days on which doses were given
        (one continuous stretch; once stopped the campaign does not resume) and
        ocv_protected_total the dosing days that have taken effect. Doses taking effect
        per day = doses per day x the rate of ocv_protected_total, so the total equals
        the doses given, and nothing takes effect before the start plus the time to
        protection.
        """
        for c in _OCV_CLOCKS:
            dclock[c] = jnp.zeros_like(st[c])
        strength, active = self._activity("ocv_campaign", t, prop_inf, st, dclock)
        intv = self._intervention("ocv_campaign")
        if intv is None or self._reversed(intv, "ocv_campaign"):
            return 0.0
        days = max(float(self.ocv_days), 1.0)
        if active is None and intv.end_date_ordinal is not None:   # dated: start to end, inclusive
            days = float(intv.end_date_ordinal - intv.start_date_ordinal + 1)
        coverage = min(max(float(intv.adherence), 0.0), 0.99)
        per_day = coverage / days * N
        tp = max(float(self.time_to_protection), 0.0)
        if active is None:                                   # dated campaign
            start = intv.start_date_ordinal - self.start_date_ordinal
            given = days
            s0 = start + tp
            window = jax.nn.sigmoid((t - s0) / _SWITCH_DAYS) - jax.nn.sigmoid((t - s0 - given) / _SWITCH_DAYS)
            return per_day * window
        clock, dosed, prot = (st[c] for c in _OCV_CLOCKS)
        started = jnp.logical_or(clock > 0.0, active > 0.5)
        dclock["ocv_clock_total"] = jnp.where(started, 1.0, 0.0)

        def ramp(z):
            return jnp.clip(z / _RAMP_DAYS, 0.0, 1.0)

        # Doses are given at the switch's strength until ocv_days dosing days are done,
        # and only in one stretch: once dosing has lagged the clock by a day (the
        # campaign was stopped) it does not resume.
        dclock["ocv_dosed_total"] = (strength * ramp(days - dosed)
                                     * jax.nn.sigmoid((1.0 - (clock - dosed)) / 0.1))
        # Dosing days take effect in order, time_to_protection after they were given:
        # protection runs while fewer days have taken effect than were dosed and than
        # the clock minus the time to protection.
        rate = ramp(dosed - prot) * ramp(clock - tp - prot)
        dclock["ocv_protected_total"] = rate
        return per_day * rate

    # ------------------------------------------------------------------
    # Dynamics
    # ------------------------------------------------------------------
    def equation(self, y, t, p):
        """Compute the derivatives for every zone.

        Args:
            y (jnp.ndarray): Compartment values ordered by ``compartment_list``, zones last.
            t (float): Days since the simulation start date.
            p (tuple): Packed transmission-edge parameters.

        Returns:
            jnp.ndarray: Stacked per-compartment derivatives (dy/dt).
        """
        params = self._unpack_params(p)
        st = {c: y[i] for i, c in enumerate(self.compartment_list)}
        S, V, I, VI, R, VR, B = (st[k] for k in ("S", "V", "I", "VI", "R", "VR", "B"))
        N = S + V + I + VI + R + VR
        # Thresholds are shares of the whole population infective, as in the framework.
        prop_inf = (I + VI).sum() / (N.sum() + 1e-10)
        dclock = {}

        def coverage_x_effectiveness(iid):
            strength, _ = self._activity(iid, t, prop_inf, st, dclock)
            intv = self._intervention(iid)
            return 0.0 if intv is None else intv.adherence * intv.transmission_reduction * strength

        alpha, gamma, omega = params["alpha"], params["gamma"], params["omega"]
        mu = 1.0 / (self.life_expectancy * 365.0)
        # Vaccine efficacy = the OCV campaign's Transmission Reduction (a fraction here). Without
        # a campaign in the run, people vaccinated at the start (or by phi) keep the default.
        ocv = self._intervention("ocv_campaign")
        efficacy = _OCV_DEFAULT_EFFICACY / 100.0 if ocv is None else float(ocv.transmission_reduction)
        sigma = 1.0 - min(max(efficacy, 0.0), 1.0)
        xi, delta, k = self.xi, 1.0 / self.bacteria_lifetime, self.half_saturation

        beta_e = self.beta_e * (1.0 - coverage_x_effectiveness("water_measures"))
        beta_h = params["beta_h"] * (1.0 - coverage_x_effectiveness("contact_measures"))
        nu = self.nu * self._activity("bacteria_removal", t, prop_inf, st, dclock)[0]
        treated = self._activity("treatment", t, prop_inf, st, dclock)[0]
        phi = self.phi

        # OCV doses taking effect, shared between S and R; per-capita rate capped at 5/day.
        eligible = jnp.maximum(S + R, 1e-9)
        per_capita = jnp.minimum(self._ocv_protection(t, N, prop_inf, st, dclock) / eligible, 5.0)
        vac_s, vac_r = per_capita * S, per_capita * R

        # No mobility: each admin zone has its own population and water, and zones do not
        # mix (the travel matrix is not used). Every array below holds one value per zone.
        # Contact and shedding per share of the zone's population infectious, so the same
        # values give the same epidemic in any population (frequency-dependent).
        shed = (I + VI) / jnp.maximum(N, 1e-9)
        lam = beta_e * B / (k + B) + beta_h * shed
        inf_s, inf_v = lam * S, sigma * lam * V
        # Exit from I and VI (Legrand et al. 2007 weighting): r = gamma while Treatment is off;
        # while it is on, tau theta1 + gamma (1 - theta1), so a share p ends through treatment.
        tau = 1.0 / self.treatment_days
        p = self._to_rate(self.treatment_share, ValueType.PERCENTAGE)
        theta1 = p * gamma / jnp.maximum(p * gamma + (1.0 - p) * tau, 1e-12)
        recover = gamma + treated * theta1 * (tau - gamma)

        derivs = {c: jnp.zeros_like(S) for c in self.compartment_list}
        derivs["S"] = mu * N - inf_s - phi * S - vac_s + alpha * V + omega * (R + VR) - mu * S
        derivs["V"] = phi * S + vac_s - inf_v - (alpha + mu) * V
        derivs["I"] = inf_s - (recover + mu) * I
        derivs["VI"] = inf_v - (recover + mu) * VI
        derivs["R"] = recover * I - vac_r - (omega + mu) * R
        derivs["VR"] = recover * VI + vac_r - (omega + mu) * VR
        derivs["B"] = xi * shed - (delta + nu) * B
        # Cumulative inflows; all new cases = I_total + VI_total.
        totals = {
            "I_total": inf_s,                              # new unvaccinated cases
            "VI_total": inf_v,                             # new breakthrough cases
            "V_total": phi * S + vac_s,                    # vaccinations of susceptibles
            "R_total": recover * I,                        # recoveries of I
            "VR_total": recover * VI + vac_r,              # recoveries of VI + doses to R
            "S_total": derivs["S"],                        # copy of S: the card shows remaining S
        }
        totals.update(dclock)
        for name, value in totals.items():
            if name in derivs:
                derivs[name] = value + jnp.zeros_like(S)
        return jnp.stack([derivs[c] for c in self.compartment_list])
