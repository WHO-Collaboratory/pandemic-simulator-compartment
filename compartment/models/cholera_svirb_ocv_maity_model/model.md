# Cholera – SVIRB, reactive OCV (extends Maity et al. 2023)

## Model overview
This model is built on the SVIRB cholera model of **Maity, Saha, Ghosh & Chattopadhyay
(2023), Bull Math Biol 85:55** (Eq. 1), which was fitted to Lusaka's 2017–18 outbreak.
Infected people shed *V. cholerae* into the water (B). Susceptibles are infected in two
ways: from contaminated water (environment-to-human, saturating in B) and from other
infected people (human-to-human).

### Compartment structure

Two parallel chains, unvaccinated (S → I → R) and vaccinated (V → VI → VR), plus the
bacteria in the water (B). Both infective compartments shed into B, and infection of S
and V comes from the water and from infected people. The OCV campaign moves people from
S to V and from R to VR.

```
               infection λ
             ┌──────────────────────────► ┌───────┐    recovery r     ┌───────┐
             │               ▲            │  I *  │ ────────────────► │   R   │
             │               ╎ contact    └┬──────┘                   └───────┘
             │               ├╌╌╌╌╌╌╌╌╌╌╌╌╌┘  │ sheds ξ                   │
         ┌───────┐           ╎                ▼                           │ OCV doses
 μN ──►  │   S   │           ╎ water     ┌─────────┐                      │ u·R/(S+R)
         └───────┘           ├╌╌╌╌╌╌╌╌╌╌╌│    B    │ ──► decay δ,         │
   OCV     │   ▲             ╎           └─────────┘    removal ν         │
   doses   │   │ waning α    ╎                ▲                           │
 u·S/(S+R) │   │             ╎ contact        │ sheds ξ                   │
  + φS     ▼   │             ├╌╌╌╌╌╌╌╌╌╌╌╌╌┐  │                           ▼
         ┌───────┐           ▼            ┌┴──────┐    recovery r     ┌───────┐
         │   V   │ ─────────────────────► │  VI * │ ────────────────► │   VR  │
         └───────┘  infection σλ          └───────┘                   └───────┘

 ╌╌ what drives infection (both arrows): the water route, β_e·B/(k + B), and contact with
    the infective, β_h·(I + VI)/N; vaccinated people are infected at σ times the rate
 * infective: sheds V. cholerae into the water (B) and infects by contact
 λ = (1 − ρ_e)·β_e·B/(k + B) + (1 − ρ_h)·β_h·(I + VI)/N;   σ = 1 − vaccine efficacy
 Not drawn: waning immunity R ──► S and VR ──► S (rate ω); natural deaths (rate μ)
 from every human compartment, balanced by births μN into S
```

**What comes from the paper:** the SVIRB-with-water structure (Eq. 1); the Table 1 values;
the bacteria removal rate ν (Table 2, read per week); the split of transmission between
the two routes (Table 2's R_e and R_h, used as a prior in the calibration); and its controls: treatment, sanitation and
bacteria removal.

**What was added here (not in the paper):**
- **The reactive OCV campaign** (target coverage over a number of days, doses shared
  between S and R, 7-day time to protection) and the VI and VR compartments it needs. The
  paper models vaccination only as a constant rate φ = 0.05/day from day 0.
- Each control as a separate intervention, switched on by date or by threshold, with
  sanitation split into a water route and a contact route.
- **Contact and shedding written per share of the population** (β_h and ξ multiply the
  share infectious, (I + VI)/N), so the same values give the same epidemic in proportion in
  any population. At Lusaka district's N this is exactly the paper's form.
- **A Bayesian calibration** of β_e, β_h, the sanitation effectiveness and the starting
  cases to Lusaka's first wave, with the population fixed at Lusaka district's
  (`evidence.md`).

With φ = 0.05, no OCV campaign, equal sanitation on both routes and the paper's controls
over the whole run, the model is exactly the paper's Eq. 1.

**What it is for:** comparing reactive OCV campaigns (earlier, wider, faster, or started
when prevalence reaches a threshold) against a background of water, hygiene, bacteria
removal and treatment, in a single well-mixed urban population. Deterministic ODEs; one or
several independent admin zones. **Not for estimating the cases averted by the 2018
campaign**, which depends on the assumed timing of the sanitation step.

Preset: **Lusaka district, first wave**, 22 Oct 2017 – 4 Feb 2018 (day 0 = Sunday
22 Oct 2017), compared with 15 weekly counts (Sunday–Saturday weeks ending 28 Oct 2017 …
3 Feb 2018).

## Compartments
| Compartment | Meaning | Unit |
|---|---|---|
| S | Unvaccinated susceptible | people |
| V | Vaccinated, not infected (partly protected, leaky) | people |
| I | Unvaccinated infected (cases); infective | people |
| VI | Vaccinated infected (breakthrough cases); infective | people |
| R | Unvaccinated recovered (immune for a while) | people |
| VR | Vaccinated recovered or immune | people |
| B | *V. cholerae* in water | cells/mL |

N = S + V + I + VI + R + VR is constant (births = natural deaths; no cholera deaths).
I + VI is the paper's I, and R + VR is the paper's R. All flows are written by hand in
`equation()`. Thirteen internal compartments hold the threshold switches (a latch and a
strength for each of the five interventions) and the calendar of a threshold-started OCV
campaign (see [Interventions](#interventions)). They end in `_total`, so the framework
does not deliver them as series or count them in N, but they do appear in the model
artifact's list of compartments. They are not people.

## Equations
λ = (1 − ρ_e)·β_e·B/(k + B) + (1 − ρ_h)·β_h·(I + VI)/N

- dS/dt = μN − λS − φS − u(t)·S/(S+R) + αV + ω(R + VR) − μS
- dV/dt = φS + u(t)·S/(S+R) − σλV − (α + μ)V
- dI/dt = λS − (r + μ)I
- dVI/dt = σλV − (r + μ)VI
- dR/dt = r·I − u(t)·R/(S+R) − (ω + μ)R
- dVR/dt = r·VI + u(t)·R/(S+R) − (ω + μ)VR
- dB/dt = ξ(I + VI)/N − (δ + ν)B

σ = 1 − vaccine efficacy. u(t) is the number of OCV doses taking effect on day t (given
"time to protection" days earlier); the S/R split uses S and R at that time. ρ_e, ρ_h, ν
and u are 0 while their interventions are off.

**Treatment: a share of cases (weighted exits).** r is the rate of leaving I (or VI). While
Treatment is off, r = γ. While it is on, a share p of cases is treated after 1/τ days on
average and the rest recover naturally after 1/γ days. The exits are weighted as in the
Ebola SEIHFR model (Legrand et al. 2007): r = τ·θ₁ + γ·(1 − θ₁), with θ₁ = p·γ / (p·γ +
(1 − p)·τ), so that exactly p of cases end through treatment and a case is infectious for
p/τ + (1 − p)/γ days on average (3.2 days at the defaults, p = 90%, 3 and 5 days). The paper
instead adds τ to every case's exit rate (τ + γ), which treats everyone, after 1.9 days on
average.

**Per share of the population.** β_h and ξ multiply the share infectious, (I + VI)/N,
not the number. β_e and β_h keep their meaning: β_e is the maximum infection rate from the
water (per day), β_h the infection rate of a susceptible if everyone were infectious (per
day), ξ the shedding if everyone were infectious. In the paper's form β_h·(I + VI) and
ξ·(I + VI), so here β_h = the paper's β_h × N and ξ = the paper's ξ × N; at Lusaka
district's N (2,009,529) the two forms are identical. This is the usual frequency-dependent
(standard incidence) form, in which β_h is the effective contacts per person per day
(Hethcote 2000; Keeling & Rohani 2008), as in cholera models fitted to outbreaks (Tien &
Earn 2010; Eisenberg et al. 2013); the paper's mass-action form is also used in cholera fits
(Mukandavire et al. 2011).

**Configurations saved before December 2026.** Earlier versions (on main up to commit
ec21081) used the paper's per-person ξ and β_h and set the vaccine efficacy as a disease
parameter. Such a configuration runs, but gives almost no cases, and its vaccine efficacy is
ignored (the framework drops the unknown field before the model sees it, so this cannot be
flagged). The model logs a warning when ξ < 10⁴ or β_h < 10⁻³; it does not convert the
values, because N differs between zones. Re-enter ξ and
β_h on the new scale and the efficacy as the OCV campaign's Transmission Reduction. A φ
saved on the old susceptible → vaccinated arrow is used only if that arrow kept its
`PHI` field configuration (the framework maps it to `transmission_dict` through it).

**R0 (an output, not an input).** Without sanitation and with the run's treatment and
removal, R0 = R_e + R_h, with R_h = β_h/(r + μ) and R_e = β_e·ξ/(k·(δ + ν)·(r + μ)). At
the defaults (treatment on: 90% of cases after 3 days; removal ν) R0 = 1.41 (R_e 0.84,
R_h 0.57); with treatment or removal off or slower it is higher.

## Parameters
Defaults are the values of `define_parameters()` and of the preset. Range = the
uncertainty range used in uncertainty runs (`default_min`–`default_max`); "—" = not
varied. "Calibrated" = posterior median, range = 95% credible interval (`evidence.md`).

| Parameter | Symbol | Default | Range | Meaning | Source |
|---|---|---|---|---|---|
| `beta_e` | β_e | 0.0038086 per day | 0.00332–0.0043 | Maximum infection rate from contaminated water | Fitted by Bayesian MCMC (NUTS) to the 15 weekly counts, with the split between the routes from Maity Table 2 as a prior; posterior median, range = 95% CrI |
| `beta_h` (S → I arrow) | β_h | 0.1772 per day | 0.152–0.204 | Infection rate of a susceptible if everyone were infectious; multiplied by (I + VI)/N | Fitted with β_e (same calibration) |
| `treatment_days` | 1/τ | 3 days | 2.5–3.75 | Treatment: time from onset to treatment for treated cases, while Treatment is on | Maity Table 1 (Miller Neilan 2010); range τ ± 20% |
| `treatment_share` | p | 90 % | 80–99 % | Treatment: share of cases treated, while Treatment is on; the rest recover naturally (weighted exits, see [Equations](#equations)) | No direct estimate for Lusaka. Reported cases were nearly all treated: 58 of 5,414 suspected cases died in the community (MMWR 2018;67:556); in Zambia 2023–24, 99% of cases reaching care were admitted (Tembo et al. 2025, PLoS One). Assumption: 90% (80–99%) |
| `nu` | ν | 0.257143 per day | 0.23–0.3 | Bacteria removal: removal rate, while Bacteria removal is on | Maity Table 2: 1.8 (95% CI 1.6–2.1) read per week, ÷ 7 |
| `ocv_days` | — | 10 days | — | OCV campaign: duration if started by threshold (or with no end date); set it to the planned length | WHO AFRO sitrep No. 114 (10 days, closed 20 Jan) |
| OCV campaign's Transmission Reduction | 1 − σ | 67 % | — | OCV vaccine: efficacy (leaky); entered in the OCV campaign's Transmission Reduction field, 67% when no campaign is in the run | Maity Table 1, as in the original model. An alternative can be 88.9% (95% CI 42.7–97.8, one dose, Lusaka 2016) from Ferreras 2020. |
| `time_to_protection` | — | 7 days | — | OCV vaccine: days from a dose to protection | Pasetto 2018 |
| `alpha` (V → S arrow) | 1/α | 912.5 days | — | OCV vaccine: duration of protection | Maity Table 1 |
| `gamma` (I → R arrow) | 1/γ | 5 days | — | Natural recovery period (also VI → VR) | Maity Table 1 |
| `omega` (R → S arrow) | 1/ω | 730 days | — | Duration of natural immunity | Maity Table 1 |
| `phi` | φ | 0 per day | — | Routine (ongoing) vaccination only, 0 = none; a disease parameter, not an S → V arrow (paper 0.05; replaced by the campaign). Not the only way from S to V: the OCV campaign intervention and the zone field "Initially vaccinated" also vaccinate | Maity Table 1 |
| `xi` | ξ | 2.009529×10⁷ cells/mL/day | — | Shedding if everyone were infectious; multiplied by (I + VI)/N | Maity Table 1 (10 per person) × N |
| `bacteria_lifetime` | 1/δ | 30 days | — | Natural lifetime of *V. cholerae* in water | Maity Table 1 |
| `half_saturation` | k | 10⁶ cells/mL | — | Concentration giving half the maximum risk | Maity Table 1 |
| `life_expectancy` | 1/μ | 43.5 years | — | Sets births = deaths | Maity Table 1 |
| `infected_population` (zone) | I(0) | Preset 0.00009934 % (2.0 people) | — | Starting cases | Calibrated |
| `vaccinated_population` (zone) | V(0) | 0 % | — | Share of the non-infected protected at the start | Assumption |
| `initial_bacteria_level` (zone) | — | 1 | — | B(0) as a multiplier: 1 = the amount the starting cases would keep in the water, 0 = clean water | See [Initial conditions](#initial-conditions) |
| `initial_bacteria_cells` (zone) | — | 0 (not used) | cells/mL | B(0) as a concentration, if known; above 0 it is used instead of the multiplier | Users' own value (e.g. water testing) |
| Zone population | N | Preset 2,009,529 | — | Population at risk | Lusaka district, 22 Oct 2017, interpolated between the 2010 and 2022 censuses |

The schema's parameter descriptions are kept short and carry no values; the values and
their sources are here and in `evidence.md`.

**Units.** All rates are per day. ν is the paper's 1.8 read per week (÷ 7): with the
paper's β_e and β_h, only that reading reproduces the ratio R_e/R_h of the paper's Table 2
(1.43 against 1.48; read per day, 0.23).

**Why the split has a prior.** The weekly counts fix how fast the epidemic grows, but hardly
which route carries it: the water route differs only by a lag of about 3 days. Fitted from
the counts alone, any water share from 2% to 98% fits about as well (`evidence.md`).
The calibration therefore fits β_e and β_h with a prior on their split from Maity Table 2
(R_e 0.6155, R_h 0.4154: water 60%); the posterior keeps it (60%, 95% CrI 54–66%). The paper
estimated that split from the same Lusaka counts, so it is not fully independent
information; because the counts hardly inform the split, the double use is small.

## Interventions
The website shows every intervention with the framework's two generic fields,
"Adherence" and "Transmission Reduction Rate", and a "By Date / By Threshold" choice; it
ignores the labels a model sets. The model therefore uses those two fields only where
they mean what they say, and each description says which fields work.

**What to type on the website.** The website does not take the intervention defaults
from the model: a newly ticked intervention gets Adherence 20 and Transmission Reduction
Rate 25, and switching on a range gives its own range (from the value to at least 10
points more), not the model's. For the preset, type **Adherence 100** and **Transmission
Reduction Rate 31.5** for safe water & sanitation and for hygiene & contact (range
21.0–40.9 for an uncertainty run), and **Adherence 65.65** (the coverage) and **Transmission Reduction
Rate 67** (the vaccine efficacy) for the OCV campaign, with **End date 19 Jan 2018**: By Date pre-fills the end date with the last day
of the simulation, which would spread the doses over the rest of the run. By Threshold
pre-fills the thresholds with 5% and 0%, far above cholera prevalence (the preset peaks
at about 0.015%); set them. For treatment and bacteria removal, whatever the two fields hold
has no effect. The descriptions are not shown on the intervention
card (only in the model preview), so this is stated here. Whether the model's labels
(Coverage, Effectiveness, Vaccine efficacy) appear is to be checked in UAT. If Transmission
Reduction is left empty in a configuration, the framework uses 5%, also as the OCV vaccine's
efficacy.

| Intervention | Adherence | Transmission Reduction | Size set by | Preset |
|---|---|---|---|---|
| **Safe water & sanitation** | Coverage (default 100%) | Effectiveness: β_e × (1 − coverage × effectiveness) | These two fields | 100% × 31.5%, from 28 Dec 2017 |
| **Hygiene & contact measures** | Coverage (default 100%) | Effectiveness: β_h × (1 − coverage × effectiveness) | These two fields | 100% × 31.5%, from 28 Dec 2017 |
| **Treatment** | No effect | No effect | `treatment_days`, `treatment_share` | From 22 Oct 2017 |
| **Bacteria removal** | No effect | No effect | `nu` | From 22 Oct 2017 |
| **Reactive OCV campaign** | Coverage: doses as % of the population (default 65.65101%) | Vaccine efficacy (default 67%) | Coverage; efficacy; length from the dates (by threshold: `ocv_days`); OCV vaccine parameters (time to protection, duration of protection) | 65.65% × 67%, 10–19 Jan 2018 |

- **Unchecked = off.** An intervention not in the run does nothing, and the parameters
  that set its size then have no effect. The framework's no-intervention comparison run
  empties the intervention list, so everything is off there, treatment included.
- **Coverage × effectiveness.** Only the product matters (50% × 40% = 100% × 20%). A
  coverage missing from a configuration counts as 100%, because the framework would
  otherwise read it as 0 and switch the measure off.
- **By date.** On from the start date to the end date (inclusive), with logistic edges
  (scale half a day: from 10% to 90% in about 2.2 days, centred on the date); no end date,
  or an end date on or after the last day of the run, means to the end of the run. An end
  date before the start date: never on (with a warning).
- **By threshold.** Prevalence = (I + VI) ÷ N over all zones, as in the framework. While
  off, the intervention switches on when prevalence is at or above the start threshold;
  while on, it switches off when prevalence is at or below the end threshold (never, with
  no end threshold); once off, it switches on again only at the start threshold. So with
  strong measures prevalence cycles between the two thresholds (tested). If an
  intervention has both a start date and thresholds, the start date is used and both
  thresholds are ignored (tested); each intervention's description on the website says so. A hidden latch compartment holds on/off (it takes the
  decision within about a tenth of a day) and a hidden switch compartment the strength,
  which relaxes towards on or off with a 0.25-day time constant (about 98% within a day).
  A threshold already reached at day 0 starts the intervention on. There is no gradual
  scale-up, as in the original model. The website's intervention timeline is drawn from
  the dates entered, so it cannot show when a threshold-started intervention was on; the
  switch compartments hold that, but they are not delivered.

### Sanitation from 28 December (preset)
In the paper, ρ acts from day 0. In the preset, safe water & sanitation and hygiene &
contact start on **28 Dec 2017**, and their effectiveness (31.5%, 95% CrI 21.0–40.9%) is
calibrated. With the data on their true dates, sanitation from day 0 leaves nothing to
start the decline before the vaccine protects (from 17 Jan). The date is documented; the
size is fitted:
- Statutory Instrument No. 79 of 2017, the Public Health (Infected Areas) (Cholera)
  Regulations, commenced on 28 Dec 2017 (ZambiaLII). In infected areas it bans public
  ceremonies and gatherings of more than five people (other than families) without
  written permission (reg. 8), and lets officers prohibit food trading in unsanitary
  conditions and close premises without adequate sanitation (regs. 9, 10, 12). Under it
  markets were closed, mass gatherings and street vending of food were prohibited, school
  opening was delayed and premises inspections enhanced (Kapata 2018).
- The ban on street vending and the closure of Soweto and other affected markets were
  announced on 29 Dec (Daily Nation, 30 Dec 2017).
- Chlorine in the municipal water system was raised from late December, and 282
  chlorinated emergency water tanks were placed from December (MMWR 2018).
- An 18:00–06:00 curfew in Kanyama from Sunday 7 Jan (Reuters, January 2018).

The two interventions carry these measures (water: chlorination, tanks; contact:
gatherings, vending, markets) with one effectiveness, as the paper has one ρ.

### OCV campaign
- **Doses.** The campaign gives c × N doses, c = the intervention's Adherence (coverage,
  at most 99%). By Date they are spread evenly from the start date to the end date, both
  included; By Threshold (no end date) over `ocv_days` days from the day it starts. The
  preset gives 65.65101% × 2,009,529 = 1,319,276 doses from 10 to 19 Jan 2018 (WHO AFRO:
  launched 10 Jan, 10 days, closed 20 Jan). A missing coverage in a configuration counts
  as the preset's 65.65101%.
- **End date.** By Date, the end date sets the campaign's length, so the same coverage
  over fewer days is given faster (tested). The website pre-fills it with the last day of
  the simulation: set it to the last day of the campaign.
- **Stopping early.** By Threshold, an end threshold stops it; the doses not yet given are
  not given, and the doses given still protect. Once stopped it does not resume, even if
  prevalence reaches the start threshold again (one round per run).
- **Vaccine efficacy.** The campaign's Transmission Reduction is the efficacy of a leaky
  vaccine: vaccinated people are infected at (1 − efficacy) times the unvaccinated rate,
  for as long as they stay in V, also after the campaign ends. With no OCV campaign in the
  run, people vaccinated at the start (zone field) or by φ are protected at 67% (Maity
  Table 1).
- **Who is vaccinated:** unvaccinated people without symptoms, S and R, in proportion to
  their size (Pasetto 2018). Doses to S move people to V, doses to R to VR. V, I, VI and VR
  are not vaccinated. A mass campaign does not test for past infection, so some doses reach
  people who have already recovered; cholera vaccination models share doses between
  susceptible and recovered people in the same way (Havumaki et al. 2019; Leung et al.
  2022). VR loses immunity at the same rate ω as R, so a dose to a recovered person changes
  only the bookkeeping: it is a dose that does not protect a susceptible person.
- **Delay.** A dose protects after `time_to_protection` days (7, Pasetto 2018); until then
  the person is infected at the unvaccinated rate. The S/R split is taken when the dose
  takes effect.
- **By threshold, in short.** The campaign starts when prevalence reaches the start
  threshold; its doses are spread over `ocv_days` days (default 10, a parameter users can
  change); each dose protects after the time to protection; reaching the end threshold
  stops it (doses not yet given are dropped, doses given still protect); it runs once. With
  a start date as well, the dates are used and the thresholds ignored. The website
  description of the OCV campaign states all of this.
- **Started by threshold.** The start day is not known in advance, so three internal
  compartments count the days since the start (`ocv_clock_total`), the days on which doses
  were given (`ocv_dosed_total`) and the dosing days that have taken effect
  (`ocv_protected_total`). Doses take effect at the daily dose rate while fewer days have
  taken effect than were dosed and than the days since the start minus the time to
  protection. So the total doses equal the target (tested within 0.2%), and nothing takes
  effect before the start plus the time to protection, also with a time to protection of
  0 or half a day (tested). Dosing starts at the switch's strength, so the first day gives
  slightly fewer doses and the campaign ends about a quarter of a day later than a dated
  one.
- If S + R falls below the doses, only the people there are vaccinated (per-capita rate
  capped at 5 per day).

## Initial conditions
Per admin zone (`get_initial_population()` and `prepare_initial_state()`):
- I(0) = `infected_population` % × N; V(0) = `vaccinated_population` % × (N − I(0));
  S(0) = N − I(0) − V(0); VI, R, VR and the internal compartments start at 0, except that
  the latch and switch of a threshold-started intervention already on at day 0 start at 1.
- **B(0) = level × ξ·I(0)/(δ + ν₀)**, with level = the zone field "Initial *V. cholerae*
  in water (multiplier)" (default 1). Level 1 is the amount the starting cases would keep
  in the water: their shedding equals natural death plus removal, so B(0) follows the
  starting cases and ξ, δ, ν without being typed in; 0 means clean water, 2 twice that amount. ν₀ = ν if Bacteria removal is checked and
  on at the start of the run (a start date on or before day 0, or a start threshold already
  reached at day 0), otherwise 0, so ν has no effect while removal is off. B(0) therefore
  jumps by (δ + ν)/δ = 8.7 times between removal from day 0 and removal from day 1 (or
  unchecked, or a threshold not yet reached), and the comparison run starts with 8.7 times
  more bacteria.
- **A known concentration.** If the zone field "Initial *V. cholerae* in water (cells/mL)"
  is above 0, B(0) is that value and the multiplier is ignored; at 0 (the default) the
  multiplier applies. Use it when water testing, or another study, gives the starting
  concentration; it has the same units as k (half-saturation, 10⁶ cells/mL). The value is
  used as given, also with bacteria removal on or off. The website draws model zone
  fields as number boxes filled with the default (`AdminUnitsTable.tsx`), which is why
  this is a number and not a dropdown.

Preset: B(0) = 68.7 cells/mL for 2.0 starting cases.

## Several admin zones (no mobility)
The model has **no mobility component**: `build_travel_matrix()` is not overridden, the
travel matrix is not used in the equations, and there are no travel parameters or
movement-restriction interventions. With two or more admin zones, each zone is simulated
on its own; the result for a zone is the same as running that zone alone (tested). Points
to watch:
- **No spread between zones.** A zone that starts with no cases and clean water stays
  free of cholera, however large the epidemic next to it. Importations, travel and shared
  water sources are not represented; for those, a model with mobility is needed.
- **Set the zone fields for every zone.** Each zone takes its own population, starting
  cases, initially vaccinated share and initial *V. cholerae* multiplier (default 1 =
  the amount that zone's own starting cases would keep in the water), or its own
  concentration in cells/mL.
- **Parameters and interventions are shared.** All zones use the same transmission
  rates and vaccine, and every intervention has the same dates and values in every zone.
  A threshold is judged on the share infective in all zones together, as in the
  framework. The OCV campaign vaccinates the same coverage in each zone (coverage × that
  zone's population), so campaigns targeted at some zones only cannot be set.
- **The fitted values are Lusaka's.** The transmission rates and the sanitation
  effectiveness were calibrated to one city's first wave; zones elsewhere may need other
  values.
- **The same rates in a zone of any size.** Contact and shedding act through the share
  infectious, so the same values give the same epidemic in proportion whatever the zone's
  population (tested).
- **Starting cases.** Each zone needs its own starting cases. The preset's 0.00009934%
  is 2.0 people in Lusaka; a review of the website code found that a new zone otherwise
  starts at 0.05%, about 500 times more, which gives a very different epidemic.
- **Totals** for a parent area are the sums over its zones. This is meaningful for the
  people compartments, but not for B, which is a concentration.

## Outputs
- The seven compartments over time, per zone.
- Cumulative totals, each counting everything that enters the compartment:
  `I_total` new unvaccinated cases; `VI_total` new breakthrough cases (**all new cases =
  I_total + VI_total**, the series compared with reported cases); `V_total` doses to S;
  `R_total` recoveries of I; `VR_total` recoveries of VI plus doses to R.
- `S_total` is not cumulative: it is a copy of S (the people still susceptible).
- The platform's per-compartment summary ("deltas") shows each compartment's `_total` on
  the last day: the cumulative count for V, I, VI, R and VR; the people still susceptible
  for S (the website labels this card "Remaining"); and the final concentration for B,
  which has no total. The website labels the B card "Cumulative", but the number is the
  concentration remaining in the water on the last day; that label is set by the website,
  not by the model (see Limits).
- The internal switch and calendar compartments are not delivered.

## Data
The 15 weekly counts (5, 7, 10, 50, 113, 128, 203, 230, 338, 525, 717, 642, 340, 178, 178;
3,664 cases) are digitised from the paper's Fig. 2a and kept as the paper shows them. They
are **Sunday–Saturday weeks ending 28 Oct 2017 … 3 Feb 2018**: the labels of the figure's
time axis (28/10/17, 16/12/17, 03/02/18, 24/03/18, 12/05/18) are Saturdays, the last day
of Zambia's epidemiological weeks, and the paper's data end on 12 May 2018 (also a
Saturday). Official weekly counts confirm this alignment; read as week starts, the
differences reach 305 cases:

| Week (Sun–Sat) | Official | Digitised | Source |
|---|---|---|---|
| 26 Nov–2 Dec 2017 | 136 | 128 | WHO Disease Outbreak News, 11 Dec 2017 |
| 31 Dec 2017–6 Jan 2018 | 709 | 717 | Mazaba 2018 (Health Press Zambia editorial; see below) |
| 7–13 Jan | 636 | 642 | WHO, quoted on ReliefWeb, 26 Jan 2018 |
| 14–20 Jan | 337 | 340 | WHO AFRO situation report No. 114, 2 Feb 2018 |
| 21–27 Jan | 173 | 178 | WHO AFRO situation report No. 114, 2 Feb 2018 |
| 28 Jan–3 Feb | 140 | 178 | WHO AFRO situation report No. 115, 3 Feb 2018 |

Caveats: the digitised counts differ from the official ones by more than a few cases in
some weeks (last week 178 against 140; weeks 1 and 2 are read as 5 and 7, while WHO
reported fewer than 5 cases a week from 21 Oct to 4 Nov). The official 709 is printed in the editorial as
"709 cases/100,000 population", evidently a misprint for cases; WHO gave "more than 650"
and IFRC "over 700" for that week. The paper describes the data as Lusaka province, while
the situation reports give Lusaka district, so the scope may differ slightly. The
digitised counts are kept, so that the model is compared with the data the paper used.

One statement in the paper points the other way: its Table 2 gives wave 1 as 28 Oct 2017 –
10 Feb 2018 and wave 2 from 11 Feb, which fits reading the labels as week starts. The
official counts above support the week-ending reading for six weeks across the wave (read
as week starts, they differ by up to 305 cases), so they are taken as decisive here.

The digitised figure has 15 weekly counts in the first wave, the last for the week ending
3 Feb 2018; the week 4–10 Feb, which the paper's Table 2 still counts in wave 1, is not in
the data, and the run ends on 4 Feb.

So day 0 is Sunday 22 Oct 2017 and model week k covers days 7k to 7k + 6. An earlier
version of this model read the labels as week starts, which placed every count one week
too late (and the OCV campaign one week too early relative to the cases).

## Calibration
Method and results are in `evidence.md`; the code is in the separate `calibration/`
folder, kept with the documentation (data in `fitting data/`, results in `fitting results/`).
In short:
- **Fitted:** β_e and β_h (with a prior on their split from Maity Table 2, because the counts
  hardly separate the two routes), the sanitation effectiveness from 28 Dec, the starting
  cases, and a negative-binomial dispersion.
- **Fixed:** N = Lusaka district (2,009,529); the OCV round; ν, ξ, k, δ, γ, τ, α, ω, μ and
  the vaccine at the paper's or the cited values; the share of cases treated p = 90%.
- **Likelihood:** negative binomial on the 15 weekly counts; the whole first wave fitted,
  nothing held out, as in the original model.
- **Method:** posterior mode (L-BFGS-B on exact gradients through the model's own
  `equation()`), then NumPyro NUTS (2 chains × 1,000 draws, dense mass matrix; R-hat ≤
  1.001, no divergences; the two chains started apart); weakly informative priors except
  for the split.
- **Defaults:** posterior medians; ranges: 95% credible intervals. The median set fits as
  well as the posterior mode (log-likelihood −78.45 against −78.46).

| | Median | 95% CrI |
|---|---|---|
| β_e (per day) | 0.0038086 | 0.0033–0.0043 |
| β_h (per day) | 0.1772 | 0.152–0.204 |
| Water share of R0 | 60% | 54–66% |
| Sanitation effectiveness from 28 Dec | 31.5% | 21.0–40.9% |
| Starting cases (22 Oct 2017) | 2.0 | 1.06–3.73 |
| R0 before sanitation (output) | 1.41 | 1.33–1.49 |
| Rc from 28 Dec (output) | 0.97 | 0.86–1.07 |

## Example scenario (example-config.json)
Lusaka district, 22 Oct 2017 – 4 Feb 2018, the calibrated defaults, and the five
interventions as in the Interventions table. The OCV campaign runs from 10 to 19 Jan 2018
at 65.65101% coverage. Every other value equals the default in the parameter table.

## Validation
- **Implementation:** matches an independent SciPy solution of the same equations, also
  with each timing-only intervention unchecked and in the comparison run; reduces to the
  paper's Eq. 1 with Treatment off (τ = 0 in the paper's form); threshold switching follows the framework's rule, and a threshold-started
  OCV campaign gives the target doses and protects only after its start plus the time to
  protection (`tests/test_cholera_svirb_ocv_maity_model.py`).
- **Fit (through the framework):** RMSE 87.4 cases/week; 3,895 cases against 3,664
  reported; 123 breakthrough cases. 14 of the 15 weekly counts lie within the 95% predictive
  interval, which is wide because the fitted dispersion absorbs the misfit. The paper's own
  fit has RMSE 65.8 with an N and initial state it does not report.

| Week ending | 23 Dec | 30 Dec | 6 Jan | 13 Jan | 20 Jan | 27 Jan | 3 Feb |
|---|---|---|---|---|---|---|---|
| Reported | 338 | 525 | 717 | 642 | 340 | 178 | 178 |
| Model | 493 | 667 | 577 | 549 | 488 | 275 | 129 |

## Scenarios (cases by 4 Feb 2018)
| Scenario | Cases |
|---|---|
| All interventions (preset) | 3,895 |
| Without the OCV campaign | 4,482 |
| Without hygiene & contact | 6,174 |
| Without safe water & sanitation | 7,429 |
| Without bacteria removal | 468,637 |
| Without treatment | 236,340 |
| Comparison run (no interventions) | 994,400 |

The campaign averts about 590 cases by 4 Feb in this setting; other plausible timings of
the sanitation step gave 560–1,440 before this calibration, so this is not an estimate of
what the 2018 campaign achieved. Without bacteria removal or treatment the epidemic is
very large, because the paper's transmission rates were fitted with both present.

## Key assumptions
- One homogeneous, well-mixed population per zone; constant size; no cholera deaths.
- The split between the water and contact routes from the paper (a prior; the data hardly
  inform it).
- Sanitation as one step on 28 Dec 2017 on both routes, with one effectiveness.
- Treatment: a share p of cases (90%, an assumption) stops being infectious after 1/τ
  days (3 days, Miller Neilan 2010); the rest recover naturally. Reported cases were nearly
  all treated, but p has no direct estimate for Lusaka, and τ is not refitted.
- A leaky vaccine that protects after the time to protection; doses evenly over the
  campaign's days.
- Reported cases = all new infections (no reporting fraction), as in the paper.

## Limits
- **The decline is late.** The model rises too early, plateaus from the week ending 30 Dec
  to 20 Jan, and is still at 488 in 14–20 Jan when reports had halved (340).
- **Cases averted by the campaign are not identified**: they depend on the assumed timing
  and size of the sanitation step.
- Round 1 targeted four sub-districts (Chawama, Kanyama, Matero, Chipata) and Lusaka
  Central Prison (WHO AFRO, 2 Feb 2018); the model spreads it over the whole district.
- One wave in one city, 15 digitised counts, nothing held out.
- The **second wave** (flooding from mid-February per Maity 2023, mid-March per MMWR 2018)
  is not modelled. The paper fitted it separately, from the first wave's end state, with
  β_e 48% higher and sanitation effectiveness 45% lower (Table 2); one parameter set
  without a flooding term cannot reproduce both waves.
- **Simulator website: the results summary labels are fixed.** The website labels the S
  card "Remaining" and every other card "Cumulative", whatever the model computes. The B
  card shows the concentration remaining in the water on the last day, so its
  "Cumulative" label is wrong. This is outside the model; in future development each model
  should set its card labels from what it computes (a cumulative total, a remaining number
  or a concentration).

## Uncertainty runs
The ranges are sampled independently by the framework, so an uncertainty run is a
sensitivity check, not the joint uncertainty of the calibration. With 100 Latin hypercube
samples over the six ranges (β_e, β_h, ν, time to treatment, share treated, sanitation
effectiveness) the median is about 5,000 cases and the 95% interval about 350–79,000. Much
of that spread comes from sampling β_e and β_h independently: the calibration moves them in
opposite directions (correlation −0.68), so the framework's runs combine values the data
exclude. Rc ≈ 0.97 sits near the threshold, so every range matters (one at a time: β_e
0.00332 / 0.0043 gives about 1,100 / 12,700 cases; β_h 0.152 / 0.204, 1,300 / 12,700; ν
0.23 / 0.3, 8,300 / 1,300; time to treatment 2.5 / 3.75 days, 530 / 41,000; share treated
80 / 99%, 8,700 / 1,800; effectiveness 21.0 / 40.9%, 5,500 / 3,000). The ν and
time-to-treatment ranges are the paper's, the share-treated range an assumption; none is
refitted. The script that gives these numbers moves the water and contact effectiveness
together; the framework samples the two interventions' Transmission Reduction ranges
separately, so a website uncertainty run has seven ranges and a somewhat different spread.

## Known edge cases
- An intervention whose end date is before its start date is never active (with a
  warning).
- An entry with only an end date or only an end threshold (no start) never switches on,
  as in the framework. With all four timing fields empty the framework supplies the run's
  start date, so the intervention is on from day 0.
- A threshold below the starting prevalence switches the intervention on at day 0 (for
  bacteria removal, ν then counts in B(0)).
- An end threshold above the start threshold switches the intervention off as soon as it
  is on (the framework's rule), so a threshold-started OCV campaign then gives less than a
  day of doses.
- An OCV campaign By Date with the website's pre-filled end date (the simulation's last
  day) spreads its doses to the end of the run.
- Transmission Reduction left empty in a configuration: the framework uses 5% (for the OCV
  campaign, as the vaccine efficacy).
- Adding the same intervention twice keeps only the last one, so a second OCV round cannot
  be added in the same run.
- An OCV campaign By Date that ends before the run starts gives no doses, without a
  warning (a campaign that straddles the start date works).
- `treatment_days` above the natural infectious period (5 days) makes "treatment" lengthen
  infectiousness instead of shortening it; keep it below 5 days.
- The starting cases are small (2.0 people = 0.00009934%) and results are sensitive to
  them (1 person: 1,979 cases; 2 people: 3,902). The website's percentage spinner steps
  by 0.0001%: check in UAT that the full value is kept.

## Differences from the source paper
| Paper (Maity et al. 2023) | This model | Why |
|---|---|---|
| Constant vaccination φ = 0.05/day from day 0 | φ = 0 and a reactive OCV campaign | Lusaka's 2018 vaccination was a campaign |
| Compartments S, V, I, R, B | Adds VI and VR | Vaccinated people are not vaccinated again while in VI or VR |
| One sanitation efficacy ρ, from day 0 | Water and contact interventions, from 28 Dec 2017, effectiveness calibrated | Documented strengthening of the response |
| Treatment and ν constant from day 0 | Interventions, switched on by date or threshold | Unchecked = off |
| Treatment τ added to every case's exit rate (τ + γ) | A share p of cases treated after 1/τ days, the rest recover after 1/γ (weighted exits, as in the Ebola SEIHFR model) | Antibiotics and admission reach most, not all, cases; p is set directly |
| β_e, β_h fitted with N not reported; contact and shedding per infectious person | β_e and β_h fitted (Bayesian) at Lusaka district's N, with the paper's split as a prior; β_h and ξ per share infectious (× N) | Identical at Lusaka's N; the same values work for any population |
| Least squares, parametric bootstrap | Negative-binomial likelihood, NUTS | Full posterior; defaults = medians |

## Related models
No other cholera model is on the repository's main branch. Two are being developed
alongside this one: `cholera_siwr_ocv_model` (two-route SEIWR with reactive OCV, Lusaka
2023–24) and `cholera_mobility_finger_model` (spatial SIRB with human mobility and mass
gatherings, Finger et al. 2016), which is the one to use when spread between zones matters.

## Development notes
This model was developed with the support of an AI assistant (Claude, Anthropic), working
with the modeller in conversation. The assistant extracted the equations and parameter
values from the paper, searched the literature, wrote `model.py`, the tests, this file,
`evidence.md` and the calibration code, and ran the calibration. Independent AI reviews
checked the code, documentation and references; their findings were fixed or documented.
The modeller (Yingsi Lai) set the design choices (interventions, data, which parameters to
fit, how to set the defaults) and reviewed the work.

## Change history
- October 2026: created by Yingsi Lai as
  `cholera_svirb_maity_model` (disease_type `cholera_svirb_maity`).
- November 2026 (Yingsi Lai): VI and VR compartments added; OCV campaign changed to doses
  per day with two modes (by dates or by daily speed); sanitation split into water and
  contact interventions; bacteria removal made an intervention; travel matrix removed from
  the equations (zones are independent); metadata and documentation completed against the
  model checklist.
- November 2026 (Yingsi Lai): renamed from `cholera_svirb_maity_model` (disease_type
  `cholera_svirb_maity`, class `CholeraSvirbMaityModel`) to
  `cholera_svirb_ocv_maity_model` (disease_type `cholera_svirb_ocv_maity`, class
  `CholeraSvirbOcvMaityModel`), to add the feature part of the name (checklist A1).
- November 2026 (Yingsi Lai), after an independent review: vaccine efficacy and time to
  protection moved from the OCV form to model parameters (the platform timeline read them
  as thresholds); cumulative totals redefined as inflows, with VI_total and VR_total added,
  so the summary reports breakthrough cases; OCV coverage set to the reported 1,319,276
  doses (87.3026%, superseded); bounds added to the arrows' durations; sanitation fields made
  required; tests added for the dose split, platform outputs and scenario table.
- November 2026 (Yingsi Lai), after a second independent review: documented that the fit
  cannot confirm the 7-day time to protection (kept: a zero delay is not plausible), the
  implied R0, the site-level campaign dates and how B(0) follows from I(0); an OCV end date
  not after the start date is now ignored with a warning.
- November 2026 (Yingsi Lai): zone field `initial_water_mode` added (dropdown, next to
  the starting cases); by default B(0) is computed from the starting cases, so it follows
  I(0) when users change it.
- November 2026 (Yingsi Lai): label changed to "Cholera – SVIRB, reactive OCV (extends Maity
  et al. 2023)", and the overview, metadata and docstring now state that the reactive OCV
  campaign is an addition, not part of the paper.
- November 2026 (Yingsi Lai), after a third independent review: the per-week reading and
  the treatment choice are stated as this model's, with their reasons; the equations show
  the protection delay (u(t − T_p)); the zero-delay refit is reported under both
  conventions; the treatment uncertainty range is τ ± 20% (2.5–3.75 days).
- November 2026 (Yingsi Lai): the unit switch `rate_unit` removed; β_e, β_h and ν are
  entered per day (Table 2 values ÷ 7), so all rates are per day. Results unchanged.
- November 2026 (Yingsi Lai), after a fourth independent review: the reason for reading
  β_e and β_h per week corrected (the case data cannot decide; the per-day reading needs N
  ≈ 217,000 at the time, since superseded, fewer than the people vaccinated); the R0
  comparison and the φ = 0.05 fit
  stated with their conditions; treatment in the control run stated as this model's
  choice.
- November 2026 (Yingsi Lai), after a fifth independent review: the 15 weekly counts moved
  to their true dates (Sunday–Saturday weeks ending 28 Oct 2017 … 3 Feb 2018, checked
  against WHO AFRO situation reports); day 0 = 22 Oct 2017; N and I(0) refitted (1,448,291
  and 15.6); the documentation states that the preset does not reproduce the January
  decline and should not be used to estimate cases averted.
- November 2026 (Yingsi Lai): in the preset, safe water and hygiene & contact start on
  28 Dec 2017 (the documented strengthening of the response) instead of day 0; N and I(0)
  refitted (1,339,513 and 3.4; RMSE 81.3); sensitivity to the timing of sanitation added
  (cases averted by OCV about 560 to 1,440); after a sixth independent review, sources for
  the response measures corrected (MMWR only for chlorination and tanks; Kapata 2018,
  ZambiaLII, Daily Nation and Reuters added), the title of SI No. 79 corrected, data
  caveats added.
- November 2026 (Yingsi Lai), after a seventh independent review: the uncertainty range of
  ν set to 0.23–0.3 (the paper's interval, rounded) and uncertainty runs documented as a
  near-threshold sensitivity check; interventions with an end date before the start date
  are never active (they made rates negative); the per-day β argument corrected (as good
  a fit at 98.5% coverage, N ≈ 193,000) and the paper's R0 stated as pointing against the
  per-week reading of β; the paper's own wave dates, the gatherings ban in SI No. 79 and the
  remaining misfit stated; related models listed.
- November 2026 (Yingsi Lai): UAT showed that the Simulator form uses its generic field
  names (Adherence, Transmission Reduction Rate, By Threshold) instead of this model's
  labels; each intervention's description now starts with what to enter in each field.
- December 2026 (Yingsi Lai): interventions reworked after the Ebola tracing model's
  pattern, because the website shows every intervention with its generic Adherence and
  Transmission Reduction fields. Treatment, bacteria removal and the OCV campaign are now
  switches whose size is a model parameter (time to treatment; ν; new "OCV campaign:
  target coverage" and "OCV campaign: duration"); unchecked means off, also in the
  comparison run (treatment used to stay on). All five can be switched on by a start/end
  threshold as well as by dates. The two zone fields for B(0) replaced by one number field,
  "Initial V. cholerae in water (multiplier)", because the website cannot show a dropdown.
  Population at risk fixed at Lusaka district (2,009,529); transmission scale, sanitation
  effectiveness and starting cases calibrated with NumPyro NUTS to the 15 weekly counts
  (defaults = posterior medians, ranges = 95% credible intervals; `evidence.md`).
  Parameter descriptions shortened, without default-specific numbers.
- December 2026 (Yingsi Lai), after an independent review of that rework: the threshold
  hysteresis corrected (the switch's own decay kept it on, pinning prevalence at the end
  threshold; a latch compartment now holds on/off); a threshold-started OCV campaign no
  longer protects before its start plus the time to protection (a protected-days
  compartment; total doses now exact); a threshold already reached at day 0 starts on, and
  then counts in B(0) for bacteria removal; an end date on or after the last day keeps the
  window open. Calibration made reproducible (reference β fixed in the code, chains started
  apart) and re-run; defaults updated (β_e 0.0058404, β_h 1.41×10⁻⁷, starting cases
  0.00006427%). Website inputs, R0's dependence on the zone population and the B(0) jump
  documented; tests strengthened.
- December 2026 (Yingsi Lai), after reviewing this document: β_e and β_h kept as inputs
  with their original meanings, with contact and shedding written per share of the
  population (β_h and ξ multiply (I + VI)/N; β_h = the paper's β_h × N, ξ = 10 × N), so the
  same values give the same epidemic in proportion in any population and equal the paper's
  form at Lusaka's N; β_e and β_h fitted directly, with the paper's split between the routes
  as a prior (β_e 0.0059901, β_h 0.2743, R0 1.29 as an output). The
  OCV campaign takes its coverage from the Adherence field and its length from its dates
  (start to end, both included; the parameter "OCV campaign: target coverage" removed;
  "duration" kept for threshold starts only). The vaccine efficacy moved from the parameter
  "OCV vaccine: efficacy" to the OCV campaign's Transmission Reduction field (default 67%;
  results unchanged). Compartment diagram, vaccine efficacy source and the website warnings
  (pre-filled end date and thresholds) added. The zone field for B(0) relabelled
  "Initial V. cholerae in water (multiplier)", with a plainer description; the φ
  (S → V) description now says it is routine vaccination only and names the other ways
  into V. φ moved from the transmission parameters (the website's "susceptible →
  vaccinated" arrow) to the disease parameters ("Routine vaccination rate (phi)"), so it
  is not shown as the only way from S to V; in a configuration, "phi" now sits under
  Disease, and V_total is declared by the model (results unchanged). A configuration saved
  before this change, with φ as the S → V transmission parameter, still works: the model
  uses that value.
- December 2026 (Yingsi Lai): treatment changed from the paper's extra exit rate for every
  case (τ + γ) to a share of cases treated, with the exits weighted as in the Ebola SEIHFR
  model (Legrand et al. 2007): new parameter "Treatment: share of cases treated" (p, 90%,
  range 80–99%, an assumption; reported cases were nearly all treated). A case now stays
  infectious longer on average (3.2 against 1.9 days), so the model was calibrated again
  (β_e 0.0038086, β_h 0.1772, sanitation effectiveness 31.5%, starting cases 2.0; R0 1.41 as
  an output; RMSE 87.4). The model reduces to the paper's Eq. 1 with Treatment off.
- December 2026 (Yingsi Lai): the results summary for S showed the people returning to S
  as immunity wanes, while the website labels that card "Remaining". S_total is now a copy
  of S, so the card shows the people still susceptible on the last day. The B card already
  showed the concentration remaining on the last day, but the website labels it
  "Cumulative"; this is listed under Limits as a change needed in the simulator. Results
  otherwise unchanged.
- December 2026 (Yingsi Lai), after an independent review: warnings for configurations saved
  on the earlier per-person scale of ξ and β_h (not converted), and a note on the old
  `vaccine_efficacy` field;
  the diagram's recovery label changed to r; the water-share profile range corrected to
  2–98%; edge cases (an OCV campaign ending before the run; time to treatment above 5 days)
  and the seven-range website uncertainty run documented; references completed (Posny,
  Hartley, Mukandavire, the contact-form sources and the news and WHO sources cited in the
  text). Results unchanged.
- December 2026 (Yingsi Lai): the website label of R changed from "Recovered" to "Recovered
  (unvaccinated)", next to "Recovered (vaccinated)", because OCV doses also move recovered
  people from R to VR (doses are shared between S and R in proportion to their size, as in
  campaigns that do not screen for past infection). The two arrows from and to R are
  now named by the compartment's id ("infected → R", "R → susceptible"), because the
  framework matches arrow ends by label or id. Saved configurations still find the
  recovery and waning values through their field configurations (GAMMA, OMEGA). Results
  unchanged.
- December 2026 (Yingsi Lai): references added for sharing OCV doses between S and R
  (Havumaki et al. 2019; Leung et al. 2022).
- December 2026 (Yingsi Lai): new zone field "Initial V. cholerae in water (cells/mL)",
  so users can enter their own starting concentration; above 0 it is used instead of the
  multiplier, at 0 (the default) the multiplier applies as before. Results unchanged.

## References
1. Maity B, Saha B, Ghosh I, Chattopadhyay J (2023) Model-based estimation of expected time to cholera extinction in Lusaka, Zambia. Bull Math Biol 85:55. doi:10.1007/s11538-023-01149-0
2. Miller Neilan RL, Schaefer E, Gaff H, Fister KR, Lenhart S (2010) Modeling optimal intervention strategies for cholera. Bull Math Biol 72(8):2004–2018.
3. Pasetto D, Finger F, Camacho A, Grandesso F, Cohuet S, Lemaitre JC, et al. (2018) Near real-time forecasting for cholera decision making in Haiti after Hurricane Matthew. PLoS Comput Biol 14(5):e1006127.
4. Ferreras E, et al. (2020) Alternative observational designs to estimate the effectiveness of one dose of oral cholera vaccine in Lusaka, Zambia. Epidemiol Infect 148:e78. doi:10.1017/S095026882000062X
5. WHO Regional Office for Africa (2018) Zambia cholera situation report No. 114, 2 February 2018.
6. WHO Regional Office for Africa (2018) WHO supports the immunization of 1 million people against cholera in Zambia. News release, 10 January 2018.
7. Republic of Zambia (2017) Public Health (Infected Areas) (Cholera) Regulations, 2017. Statutory Instrument No. 79 of 2017, commenced 28 December 2017 (ZambiaLII).
8. Kapata N, Sinyange N, Mazaba ML, et al. (2018) A multisectoral emergency response approach to a cholera outbreak in Zambia: October 2017–February 2018. J Infect Dis 218(Suppl 3):S181–S183. doi:10.1093/infdis/jiy490
9. Sinyange N, Brunkard JM, Kapata N, et al. (2018) Cholera epidemic — Lusaka, Zambia, October 2017–May 2018. MMWR Morb Mortal Wkly Rep 67(19):556–559.
10. Central Statistical Office (2012) and Zambia Statistics Agency (2022): census populations of Lusaka district, 1,747,152 (16 Oct 2010) and 2,212,301 (18 Aug 2022). Via citypopulation.de, "Lusaka (District, Zambia)".
11. Legrand J, Grais RF, Boelle PY, Valleron AJ, Flahault A (2007) Understanding the dynamics of Ebola epidemics. Epidemiol Infect 135(4):610–621.
12. Tembo D, Musonda NC, Simwaka M, Nkwemu C, Shumba S (2025) Rapid progression and short-term mortality during the January 2023 to July 2024 cholera outbreaks in Zambia: a retrospective facility-based study. PLoS One 20(12):e0330969.
13. Posny D, Wang J, Mukandavire Z, Modnak C (2015) Analyzing transmission dynamics of cholera with public health interventions. Math Biosci 264:38–53.
14. Hartley DM, Morris JG Jr, Smith DL (2006) Hyperinfectivity: a critical element in the ability of V. cholerae to cause epidemics? PLoS Med 3(1):e7.
15. Mukandavire Z, Liao S, Wang J, Gaff H, Smith DL, Morris JG Jr (2011) Estimating the reproductive numbers for the 2008–2009 cholera outbreaks in Zimbabwe. PNAS 108(21):8767–8772.
16. Hethcote HW (2000) The mathematics of infectious diseases. SIAM Rev 42(4):599–653.
17. Keeling MJ, Rohani P (2008) Modeling Infectious Diseases in Humans and Animals. Princeton University Press.
18. Tien JH, Earn DJD (2010) Multiple transmission pathways and disease dynamics in a waterborne pathogen model. Bull Math Biol 72(6):1506–1533.
19. Eisenberg MC, Robertson SL, Tien JH (2013) Identifiability and estimation of multiple transmission pathways in cholera and waterborne disease. J Theor Biol 324:84–102.
20. WHO AFRO (2018) Zambia cholera situation report No. 115, 3 February 2018.
21. WHO (2017) Disease Outbreak News on cholera in Zambia, 11 December 2017.
22. Mazaba (2018) Editorial, Health Press Zambia (weekly cases to 6 January 2018).
23. ReliefWeb (2018) WHO figures on cholera in Zambia, 26 January 2018.
24. Daily Nation (Zambia), 30 December 2017 (street vending ban and market closures announced 29 December).
25. Reuters, January 2018 (curfew in Kanyama from 7 January).
26. Havumaki J, Meza R, Phares CR, Date K, Eisenberg MC (2019) Comparing alternative cholera vaccination strategies in Maela refugee camp: using a transmission model in public health practice. BMC Infect Dis 19:1075.
27. Leung T, Eaton J, Matrajt L (2022) Optimizing one-dose and two-dose cholera vaccine allocation in outbreak settings: a modeling study. PLoS Negl Trop Dis 16(4):e0010358.
