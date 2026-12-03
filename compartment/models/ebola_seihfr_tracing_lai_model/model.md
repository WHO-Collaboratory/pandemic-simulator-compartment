# Ebola – SEIHFR, contact tracing (Lai, after Legrand et al. 2007)

A deterministic compartmental model of Ebola disease, with transmission in the
community (I), in treatment centres (H) and at traditional burials (F). **The untraced
chain is Legrand et al. (2007) as published**: the same competing exits from I
and H and the same derived routing weights θ₁, δ₁, δ₂. Defaults describe the
**2026 Bundibugyo virus disease outbreak in Ituri, DRC**.

Four additions to Legrand:

1. **R and D are separate.** Recoveries go to R, burials to D (Legrand has one
   "removed" compartment). Pure bookkeeping.
2. **Safe burial of deaths in treatment centres.** A share `s_etc` of deaths in H goes
   straight to D instead of F. Set it to 0 to reproduce Legrand.
3. **Contact tracing and case finding.** Contacts of detected cases are
   followed up in parallel chains; case finding admits more untraced cases,
   sooner. Legrand only suggests tracing in his Discussion.
4. **The CFR depends on the wait for admission.** The odds of death rise by
   `cfr_or_day` for each day without admission, so traced cases die less often
   and cases never admitted more often. Set it to 1.0 to reproduce Legrand.

Legrand J, Grais RF, Boelle PY, Valleron AJ, Flahault A. *Understanding the
dynamics of Ebola epidemics.* Epidemiol Infect. 2007;135(4):610-621.
doi:10.1017/S0950268806007217

> This page is the summary. Derivations, the evidence for every parameter and
> the full validation are in [`evidence.md`](./evidence.md).

## Structure

Three chains run from infection to outcome. They share S, R, F and D, and every
ill or admitted compartment infects the same S.

```
                      Incubating          Ill, not admitted          In treatment centre
                    ┌─────────────┐      ┌─────────────────┐      ┌──────────────┐
             ┌────► │ E           │ ───► │ I *             │ ───► │ H *          │
             │      │ untraced    │      │ untraced        │      │ untraced     │
             │      └─────────────┘      └─────────────────┘      └──────────────┘
             │                                                           ▲
             │      ┌─────────────┐      ┌─────────────────┐  not found  │
   S ────────┼────► │ E_L         │ ───► │ I_L *           │ ────────────┘
             │      │ listed late │      │ not yet found   │
             │      └─────────────┘      └─────────────────┘
             │                                    │ found
             │                                    ▼
             │      ┌─────────────┐      ┌─────────────────┐      ┌──────────────┐
             └────► │ E_T         │ ───► │ I_T *           │ ───► │ H_T *        │
                    │ traced      │      │ traced          │      │ traced       │
                    └─────────────┘      └─────────────────┘      └──────────────┘

   New infections are split between the three chains by tracing.
   Exits shared by all chains:
     ill, not admitted (I, I_L, I_T):  recovers ──► R      dies ──► F * ──(2 d)──► D
     admitted (H, H_T):                recovers ──► R      dies ──► D (safe burial, share s_etc)
                                                                or F * (traditional funeral)
   * transmits: βI in the community, βH in treatment centres, βF at funerals
```

Flows:

- **Untraced:** S → E → I → H → R, D or F.
- **Traced in time** (listed while incubating): S → E_T → I_T → H_T → R, D or F.
- **Listed late** (listed after onset): S → E_L → I_L, then I_T if the tracing
  team finds them, or the untraced exits if not (an admitted I_L case goes to H).
  Late contacts of sources detected sooner partly enter E_T directly.
- **From I, I_L and I_T:** F (dies in the community), then D; or R (recovers in
  the community).

| Compartment | Meaning |
|---|---|
| S | Susceptible |
| E / E_T | Incubating: untraced / listed contact under follow-up |
| I / I_T | Symptomatic, not yet admitted (community, households, general health facilities before diagnosis) |
| E_L / I_L | Contact listed only after symptoms start: incubating / ill and not yet found |
| H / H_T | In a treatment centre (ETC or transit centre) |
| F | Dead, awaiting traditional burial (infectious) |
| R | Recovered |
| D | Buried (safely, or after a traditional funeral) |

- **Competing exits.** A case leaves I by admission, recovery or death, at
  Legrand's rates `γ_h·θ₁`, `γ_d·δ₁·(1−θ₁)` and `γ_i·(1−θ₁)(1−δ₁)`. The weights
  are solved so that a share θ is admitted, admitted cases die at δ, and cases
  never admitted die at the higher CFR that `cfr_or_day` implies.
- **Who can be traced.** Only infections caused by a detected source can be
  listed. About half of the contacts listed after onset are found before they
  are admitted, recover or die on their own.
- **How fast contacts are found** is not an input. It follows from how long the
  source stays undetected and the listing delay, so contacts of traced or
  already-known sources are found sooner. I_L has one rate; the share of
  faster-found contacts it would miss enters E_T directly (after Browne,
  Gulbudak and Webb 2015).
- **H is split** because a traced case is admitted earlier, so its remaining
  stay in a treatment centre is longer (7.04 days against 4.71).

## Initial conditions

The seed is `infected_population`, a **percentage of the zone population**,
placed in I. Everything else starts empty, the tracing chains included (index
cases are not traced). N includes the dead and is fixed, as in Legrand.

**Starting mid-epidemic.** With the whole seed in I and E, H and F empty, a run
opens with a transient of about three weeks, and the seed that reproduces an
observed incidence is about 2.6× the current prevalence in I. Choose the seed so
that the model's confirmed incidence matches the observed one at about day 30;
do not enter a prevalence estimate directly.

### The shipped example: Ituri

`example-config.json` runs Ituri province (5.7 million people, 69% of the
outbreak's cases) from 14 May 2026, when INRB confirmed the first eight cases,
to 14 May 2027.

- **Seed:** 345 people, fitted.
- **Interventions:** all four (community control, treatment-centre infection control,
  safe burial, contact tracing) start on 15 May 2026, the day the outbreak was
  declared, and build up over their scale-up periods. The record fits this:
  field hospitals on 17 May, a ban on funeral wakes on 22 May, the first
  treatment centre on 1 June, tracing under way by 2 June. Moving the tracing
  start anywhere between 15 May and 1 July changes the fit by less than 0.005
  in log-RMSE.
- **Fitted to the curve:** only the seed and the community scale-up period. R0
  and the community reduction come from Ituri's two growth regimes (see
  *Validation*).

| Confirmed cases per day | Model | Ituri reported |
|---|---|---|
| 20 June | 34 | 32 |
| 25 July | 63 | 115 |
| 15 August | 65 | 68 |
| 15 September | 50 | 43 |
| 20 October | 35 | 35 |

The model column is the daily increment of `Confirmed`, with no time shift.
Log-RMSE over these five points is 0.277; the one clear miss is the late-July
peak. Against the full daily Ituri series (18 June – 22 October, digitised from
the INSP situation reports and not redistributed), the 19 November defaults
scored 0.178.

**Not for bed planning.** The treatment-centre stay is the rest of the course, while
real discharge needs two negative PCR tests, so H understates patients in
treatment centres several-fold.

**To start from current conditions,** set the start date to the latest data
cut-off, start every intervention on it with short scale-up periods, and seed as
described above.

## Outputs

Nine series are delivered:

| Series | What it is |
|---|---|
| `S` | Susceptible |
| `E` | Incubating (E + E_T + E_L) |
| `I` | Symptomatic, not yet admitted (I + I_T + I_L) |
| `H` | In a treatment centre (H + H_T) |
| `F` | Dead, awaiting a traditional funeral |
| `R` | Recovered |
| `D` | Buried: all Ebola deaths, about 1.4 days after they occur |
| **`Confirmed`** | Cumulative confirmed cases |
| **`ConfirmedDeaths`** | Cumulative deaths among confirmed cases |

**How to compare with a situation report:**

- **Cases: use `Confirmed`, not `I_total`.** An untraced case is detected with
  probability 0.43, a traced case 0.85 and a contact listed after onset 0.64,
  so in the shipped run only 46% of people who fall ill are confirmed.
- **Deaths: use `ConfirmedDeaths`, not `D`.** `D` is all Ebola deaths; 43% of
  community deaths are never alerted and swabbed, so all deaths run about 1.46×
  `ConfirmedDeaths`.
- **CFR: use `ConfirmedDeaths / Confirmed`** (0.485 in the shipped run, 0.486
  reported nationally). It is higher than the input δ (29%) because a
  community death is swabbed far more often than a community survivor is found.
- **No time shift is needed.** Both series are counted on the day a case is
  confirmed (admission, a notified death in the community or a detected
  survivor), on average 14 days after infection. The 345 seed cases are
  counted too.
- **Confirmed only.** The model has no probable cases, so a report's headline
  total (confirmed plus probable) is larger by construction.

`Confirmed` and `ConfirmedDeaths` are running totals, not people: they are left
out of N (`CUMULATIVE_OUTPUTS` names them) and carry no `_total` suffix so that
the framework publishes them.

**Hidden columns.** Everything else carries the `_total` suffix, which keeps it
out of the delivered series; it is in the raw output when the model is run from
code. Values are for the shipped run.

| Quantity | Column |
|---|---|
| Cumulative infections, onsets, admissions (all chains) | `E_total`, `I_total`, `H_total` |
| Their traced parts | `E_T_total`, `I_T_total`, `H_T_total` |
| Infections entering the traced chain | `E_T_total / E_total` = 0.05 |
| Contacts listed after onset who wait in the community | `E_L_total` = 0.05 of infections |
| Listed contacts found already ill | `FoundIll_total` = 0.026 of infections |
| All deaths | `Deaths_total` (= F + D) |
| Confirmed cases who were known contacts | `KnownContact_total / Confirmed` = 0.15, the indicator `c` is calibrated to |
| Infections in contacts listed while incubating | `Listed_total` (a share `f` is followed up) |
| Traditional funerals, recoveries, burials | `F_total`, `R_total`, `D_total` |
| Scale-up clocks (0 to 1, used only for threshold activation) | `community_elapsed_total`, `hospital_elapsed_total`, `funeral_elapsed_total`, `tracing_elapsed_total`, `case_finding_elapsed_total` |

**Reproduction numbers.** `reproduction_numbers()` returns R by route, R0 and
Rc from the three-type next-generation matrix, plus the traced, listed-late and
found-ill shares and the confirmed share of each chain. Called with no arguments
it returns the **unmitigated** value (2.03) in `Rc`; pass the reduced
coefficients and the tracing fields for the controlled value (0.83), as its
docstring shows.

## Interventions

Five interventions are declared.

**Three transmission interventions** each multiply one transmission coefficient
by `1 − coverage × effectiveness` (the framework's `1 − adherence ×
transmission_reduction`, relabelled):

| Intervention | Fields | Effect |
|---|---|---|
| Community Transmission Control | Coverage, Effectiveness | βI × (1 − coverage × effectiveness) |
| Treatment-Centre Infection Control | Coverage, Effectiveness | βH × (1 − coverage × effectiveness); nothing if βH = 0 |
| Safe and Dignified Burials | Safe-Burial Completion, Effectiveness | βF × (1 − completion × effectiveness); community deaths only, deaths in treatment centres use `s_etc` |

Only the product matters. Safe burial carries both measured factors (70% ×
80% = 56%); the other two put the whole effect in effectiveness at 100%
coverage. A coverage left out of the config is read as 100%, not 0.

**Contact tracing and case finding** change who is traced and how fast cases are
admitted, not a coefficient. Their entries in the Interventions panel,
`contact_tracing` and `case_finding`, carry only the four timing fields. **The
measure runs while its entry is in the scenario**; how much it does is set by
disease parameters, whose names say what they are (the framework's generic
fields would read "Adherence" and "Transmission Reduction"):

| Measure | Set by | Effect |
|---|---|---|
| Contact tracing | `tracing_completeness` (c), `tracing_follow_up` (f) and the traced-case parameters | Splits new infections into E_T, E_L and E |
| Case finding | `case_finding_theta` (θ′), `case_finding_delay_cut` (cut) | θ → θ′ and delay → delay × (1 − cut); admitted cases also die less often |

If the Interventions form shows Adherence and Transmission Reduction fields for
these two entries, they have no effect; set the size in the disease parameters
above. The shipped scenario has a `contact_tracing` entry and no `case_finding`
entry.
The framework's comparison run without interventions empties the list, which
switches both off with the rest.

- **Contact tracing has a ceiling.** Only infections caused by detected sources
  can be listed, so even c = f = 100% reaches about half of infections (35%
  followed up from before onset, 18% found already ill).
- **Case finding reaches what tracing cannot**, because it does not need the
  source to be detected. θ′ replaces θ.
- **Setting the case-finding values.** These are "what if" levels: the share of
  cases admitted (θ is 26% in Ituri, counted over all symptomatic cases, so it
  sits below the reported share of confirmed cases admitted) and the cut in the
  onset-to-admission delay (7 days). The defaults, 80% and 25%, are Rivers et
  al.'s (2014) scenario with Legrand's model. Observed changes of that size:
  28% → 81% admitted with rapid-response teams in Liberia (Kateh et al. 2015),
  5.3 → 4.3 days to hospitalisation in West Africa (WHO Ebola Response Team
  2015). The share matters far more (Rc 0.831 → 0.620) than the delay (0.808);
  both give 0.555.

### Timing

- **Start: a date or a threshold.** As in the framework, a start date wins if
  set, otherwise a start threshold (the infectious share of the population, in
  %). An intervention with only an end date or end threshold never starts.
- **Scale-up is gradual.** Each measure reaches full strength linearly over its
  own period: `community_ramp_days`, `hospital_ramp_days`, `funeral_ramp_days`
  (95 days: treatment centres and burial teams take weeks to build) and
  `tracing_ramp_days`, `case_finding_ramp_days` (7 days: teams can be fielded
  within days; at least 1 day, since a hard step stalls the solver). Set the
  first three to 0 for Legrand's steps.
- **Stopping is quick.** At an end date, or when prevalence falls to the end
  threshold, the measure is at zero six hours later, whatever its scale-up.
- **Thresholds follow the framework's hysteresis.** On at or above the start
  threshold, off at or below the end threshold, and a restart needs the start
  threshold again and scales up from zero. With both set, the usual result is a
  cycle of stopping and rebuilding. Each intervention carries a scale-up clock
  (a hidden compartment) for this; on a dated run it stays at zero.

`add_intervention()` cannot declare a subset of fields or rename one, so the
model does both after declaring them: it relabels the two generic fields of the
three transmission interventions and drops them from `contact_tracing` and
`case_finding`.

## Parameters and defaults

Evidence grades: **A** direct 2026 measurement · **B** derived from 2026 data ·
**C** earlier Bundibugyo outbreak · **D** other Ebola outbreaks · **E**
assumption. The indicators come from different dates (delays May–June,
known-contact share July, θ, CFR, burials and follow-up October), so the
defaults are a composite. Full derivations are in [`evidence.md`](./evidence.md).

| Parameter | Default | Range | Meaning | Grade | Source |
|---|---|---|---|---|---|
| R0 (sets the βs) | 2.03 | 1.8–3.7 | Basic reproduction number | B | Inverted from Ituri's climb, 15 Jun – 25 Jul 2026 (R = 1.81 with early measures running; bounded 1.81–2.03). Published 2026 estimates (1.83–3.67) are case-based and inflated by the testing scale-up |
| `betaI` | 0.1651 /day | 0.1465–0.3012 | Community transmission | B level, E split | R0 at a community share of 85%; the split is a prior, unmeasured in 2026 |
| `betaH` | 0.0249 /day | 0–0.0498 | Treatment-centre transmission | B level, E split | (1 − 0.85) × βI, a treatment-centre share of 1.5% |
| `betaF` | 0.5307 /day | 0.4710–0.9681 | Traditional-burial transmission | B level, E split | R0 at a burial share of 13.5%; historical anchors only, so run 8% and 25% |
| `alpha` (edge) | 8.0 d | 6.3–12 | Incubation period | C | Uganda 2007 median 7 d (Wamala et al. 2010); pooled BDBV 7.65 d |
| `gamma_h` | 7.0 d | 5–10 | Onset to admission, untraced (a route rate, not the realised wait) | B | DRC onset-to-sampling mean 7.4 d, an upper bound (Akilimali et al. 2026) |
| `gamma_i` | 12 d | 10–17 | Onset to end of infectiousness, survivors | C | Uganda 2007 median 10 d; Isiro 2012 onset-to-discharge 11.85 d |
| `gamma_d` | 11 d | 8–14 | Onset to death | C | Isiro 2012 mean 11.37 d (Rosello et al. 2015) |
| `gamma_f` (edge) | 2 d | 1–4 | Death to traditional burial | D | Legrand et al. 2007; West Africa 2.0–4.5 d |
| `theta_target` | 26% | 22–29 | Share of untraced symptomatic cases ever admitted (θ) | B | From the community share of confirmed deaths, 62.1% (CDC MMWR 75(35), INSP), jointly with the notified share |
| `delta_target` | 29% | 27–33 | CFR of a case admitted after Dh (δ), the model's CFR input | B | Identity (intra-CTE deaths / confirmed) ÷ (confirmed ever admitted) = 0.1843 / 0.636, INSP sitrep 167. Not the crude confirmed CFR (48.6%), which is an output |
| `cfr_or_day` | 1.07 | 1.00–1.21 | Odds ratio of death per day without admission | B calibrated | Fitted to the community share of confirmed deaths and the confirmed-case CFR; inside Rosello et al. 2015 (1.11). Gives 25.9% for a traced case, 34.9% for a case never admitted. 1.0 = Legrand |
| `p_alert` | 85.2% | 70–100 | Deaths outside treatment centres reported (untraced cases) | E | Unmeasurable; set so the notified share `p_alert` × `p_swab` is 57%. Traced contacts' deaths are always reported |
| `p_swab` | 66.9% | 62–72 | Reported deaths outside treatment centres swabbed | B | Death-weighted swab coverage, Oct 2026 (Ituri 69.2%); CDC 72% |
| `p_detect_rec` | 5% | 3–12 | Community survivors ever detected | B | Capped by the 14.25% of confirmed cases with no recorded outcome (INSP sitrep 167) |
| `s_etc` | 100% | 80–100 | Deaths in treatment centres given a safe burial | E | Standard practice, never reported. 0 = Legrand |
| `gamma_h_t` | 4.7 d | 3.0–5.5 | Onset to admission, traced | D | Uganda 2022 ratio scaled to 7.0 d (Wanyana et al. 2024); Keita et al. 2023: 4.8 d |
| `theta_t_target` | 80% | 60–100 | Share of traced cases ever admitted (θ_T) | E | Floor 62.6% (INSP sitreps 164–167); 100% moves Rc only to 0.823 |
| `kappa_t` | 100% | 24–100 | Infectiousness of a traced case before admission (κ_T) | E | No per-day estimate; 100% is conservative |
| `listing_delay` | 1 d | 0.5–3 | Detection of a case to listing of its contacts | E | Never reported in 2026 |
| `tracing_completeness` | 24.1% | 16–32 | Share of a detected case's contacts listed (c) | B calibrated | With the community reduction, so Rc = 0.83 and 15% of new confirmed cases are known contacts (CDC MMWR 75(35)); that indicator was last published on 12 July 2026 |
| `tracing_follow_up` | 86% | 78–93 | Share of listed contacts visited (f) | A | Ituri: 78.1% (15 Jul), 88% (late Aug), 92.8% (20–23 Oct), WHO DON613/DON622, AFRO sitrep 15 |
| `tracing_ramp_days`, `case_finding_ramp_days` | 7 d | 3–21 | Scale-up periods of tracing and case finding | E | Assumption |
| Community control: coverage × effectiveness | 100% × 58.4% | — | Reduction in community transmission | B calibrated | A residual, calibrated so Rc = 0.83 (Ituri plateau, 1 Aug – 25 Oct 2026) |
| Treatment-Centre Infection Control | 95% × 40% | — | Reduction in in-unit transmission | E | Facility IPC scorecards 17.6–53.3% of target, Aug–Oct 2026 |
| Safe burial: completion × effectiveness | 70% × 80% = 56% | 40–75 (product) | Reduction in burial transmission | B × E | Completion from INSP alert-completion ratios (66–102%, about 55% in late October); effectiveness assumed |
| `community_ramp_days` | 95 d | 70–120 | Scale-up of community control | B fitted | Ituri curve; 90–100 days fit about equally well |
| `hospital_ramp_days`, `funeral_ramp_days` | 95 d | 70–120 | Scale-up of the other two | E | Not identified by the curve; set to the community value |
| `case_finding_theta` | 80% | — | Share of all symptomatic cases admitted with case finding (θ′); 0 leaves θ | scenario | Rivers et al. 2014 |
| `case_finding_delay_cut` | 25% | — | Cut in the onset-to-admission delay with case finding | scenario | Rivers et al. 2014 |

### What the defaults imply

- **R0 = 2.03** (mean generation interval 18.8 days); **Rc = 0.831** with the
  default interventions. One untraced case causes 0.856 infections, a traced
  case 0.535 and a contact listed after onset 0.696.
- **Detection:** 43% of untraced cases are ever detected, 85% of traced cases
  and 64% of contacts listed after onset.
- **Tracing:** of new infections, 5.0% are followed up from before onset and
  5.0% are listed after onset, of whom 53% are found before leaving the
  community. 15% of new confirmed cases are known contacts.
- **CFR:** 29% for a case admitted at 7 days, 25.9% for a traced case, 34.9%
  for a case never admitted.
- **Ceilings:** full listing and follow-up takes Rc to 0.69; case finding
  (θ′ 80%, delay −25%) to 0.56, and deaths per case from 32.7% to 28.4%.

| Built up in the order deployed | Rc | Removed from the default set | Rc |
|---|---|---|---|
| no interventions | 2.028 | community control | 1.810 |
| + community control | 1.022 | safe burial | 0.973 |
| + treatment-centre infection control | 1.009 | contact tracing | 0.856 |
| + safe burial | 0.856 | treatment-centre infection control | 0.846 |
| + contact tracing | **0.831** | | |
| + case finding | 0.555 | | |

Perfect version of each, others at default: community at 80% → 0.469, tracing
at c = f = 100% → 0.686, safe burial at 100% → 0.719, treatment-centre infection
control at 100% → 0.809. Community control carries about 84% of the achieved
reduction, which restates the route split. Tracing looks small at its default
because listing completeness is low; at full listing it is worth as much as
perfect safe burial.

**Safe burial is the most uncertain lever**, because the burial share of R0 is
assumed. Refitted to the same targets, Rc at 100% safe burial is 0.765 at an 8%
burial share, 0.719 at 13.5% and 0.623 at 25%. Current dynamics barely change,
but what safe burial can achieve does: **run 8% and 25%.**

## Validation

**Against Legrand.** `reproduction_numbers()` reproduces his Table 4 (Kikwit
R0 = 2.69: community 0.50, hospital 0.42, burial 1.77; Gulu R0 = 2.67: 2.60,
0.007, 0.07), and a test checks the model against an independent
implementation of his Table 2 transitions.

**Ituri: two growth regimes.** The defaults are fitted to Ituri, the single
focus with 69% of cases, not to the national curve, which superimposes eight
provinces and inverts to a lower R0 (1.56).

| Regime | r (/day) | Implied R | Model |
|---|---|---|---|
| Climb, 15 Jun – 25 Jul 2026 | +0.0366 | 1.81 | sets R0 = 2.03 |
| Plateau, 1 Aug – 25 Oct 2026 | −0.0093 | 0.83 | Rc = 0.831, r = −0.0095 |

Fitting the whole curve instead agreed (R0 2.02 with a 90–100 day scale-up, at
the 19 November defaults). The model cannot reproduce the sharp late-July peak
(63 confirmed cases per day against 115): one homogeneous population cannot
make a peak that sharp.

**Ituri: out of sample.** Data after 25 October set no parameter. Cumulative
confirmed cases in the reports that followed (WHO DON625 and DON630, ECDC 26
November, INSP sitrep 201) are within 1%:

| Date | Model | Reported |
|---|---|---|
| 3 November | 7,557 | 7,485 |
| 17 November | 7,964 | 7,946 |
| 24 November | 8,148 | 8,140 |
| 1 December | 8,320 | 8,320 |

Confirmed cases per day are within 12%. The decline since late September may be
slower than in the model (0.5–0.85% per day reported, depending on the start
date, against 0.97%), which would mean Rc ≈ 0.85–0.91. The last two reports do
not show it, so the defaults are kept; if later reports do, the default
projection (8,939 confirmed cases by 31 December) is too optimistic.

**Severity indicators.** One fitted number, `cfr_or_day`, matches two national
2026 indicators with the full model (chains weighted as in the shipped run):

| Indicator | Model | Reported | Status |
|---|---|---|---|
| Community share of confirmed deaths | 0.620 | 0.621 | fitted |
| Confirmed-case CFR | 0.486 | 0.486 | fitted |
| CFR of admitted cases | 0.284 | 0.264–0.331 | not independent: δ was set from these counts |
| Confirmed cases ever admitted | 0.650 | 0.556–0.698 | independent; wide bracket |
| No recorded outcome | 0.049 | ≤ 0.1425 | independent, one-sided |
| Ascertainment | 0.46 | 0.41–0.50 (epiforecasts) | independent |
| Notified share of community deaths | 0.57 | ≤ 0.669 (`p_swab`) | independent, one-sided |

The run's own series give 0.621 and 0.485 for the first two rows. θ and
`p_detect_rec` were set from the same two indicators, so their match is a
consistency check, not validation; the growth regimes and the out-of-sample
check carry the validation.

**Other provinces (examples, not shipped).** Fitted from the public INSP
situation reports (no. 017–201), with WorldPop populations; every other input
keeps its Ituri default.

| | Nord-Kivu | Haut-Uélé |
|---|---|---|
| Population | 8,750,157 | 3,261,414 |
| Start; interventions from | 14 May; 15 May 2026 | 15 June; 12 July 2026 |
| Seed | 36 people | 30 people |
| Community control effectiveness; `community_ramp_days` | 44.6%; 121 d | 54.7%; 29 d |
| `tracing_follow_up` (INSP mean) | 77% | 85% |
| `delta_target` (reported confirmed CFR) | 35.4% (55.6%) | 24.1% (42.5%) |
| Data used for the fit | to 25 October | to 1 December |
| Rc | 1.08 | 0.88 |
| November confirmed cases, model / reported | 870 / 853 | 90 / 116 |

Nord-Kivu is reproduced out of sample and is still growing. Haut-Uélé is not:
its cases have stayed flat at 21–35 per week since September (Rc ≈ 1), which one
population with one scale-up cannot do after its August peak. The fit to 25
October predicted 66 November cases against 116, so its values come from a fit
to all data, which is still 22% too low.

## Assumptions and limitations

- **One population:** homogeneous mixing, one zone at a time, no mobility.
- **Exponential stages** with competing exits, as in Legrand. The entered
  onset-to-admission delay is a route rate, not the realised wait: 7.0 entered
  gives 10.44 days in the community, because 74% are never admitted. The 2026
  data suggest Erlang stages (shape 4–5) would be more faithful.
- **Tracing is home follow-up, not quarantine.** Listed contacts who are not
  infected keep their exposure. Right for DRC 2026; **wrong for a
  quarantine-based response** (Kenya 2026 quarantined 92–98.5% of contacts),
  where the model overstates spread.
- **Tracing is simplified:** the listing delay is fixed; follow-up is applied
  once at listing, so the 14% of listed contacts never seen do not leak back
  later; the wait to find an ill contact is exponential, and a contact found
  ill is treated as if at the start of the illness, which flatters the gain.
- **Mortality:** every CFR other than δ comes from one fitted odds ratio.
  δ is the CFR at the entered Dh, so a shorter Dh does not lower it; to make
  admission faster use case finding's delay cut. Case finding's mortality gain
  rests on that odds ratio (none at 1.0).
- **Treatment centres:** stays are the remainder of the course (4.71 / 7.04 days), so
  bed demand is understated; no escape from treatment centres, although absconding is
  measured (Oraby et al. fit 0.034/day); no capacity limits on beds or teams.
- **Generation interval** is 18.8 days, against the 15.3 days 2026 analyses
  borrow from West Africa, so growth rates convert to higher R0 here.
- **Deterministic:** no fadeout or outbreak-size distribution.
- **Not a forecast:** the route split is assumed, and the community reduction
  and listing completeness are calibrated rather than measured. For another
  zone, refit the β scale and the community reduction to its incidence.

## Known edge cases

- **Onset-to-admission at or beyond the onset-to-outcome time** is accepted, with
  the treatment-centre stay floored at 1 day; θ and δ are then no longer met exactly.
- **βH = 0** makes Treatment-Centre Infection Control inert.
- **Tracing can raise Rc** when treatment centres transmit more per day than the
  community after interventions (βH_eff ≳ 1.2 × βI_eff, as in Kikwit before
  barrier nursing). A test checks that it never does when βH_eff ≤ βI_eff.
- **Runs longer than about a year** come back at two- or three-day steps (the
  framework caps the number of output points).
- **Hidden counters `KnownContact_total` and `Listed_total` are dated at
  infection,** so their ratio to `Confirmed` is exact only for end-of-run totals.
- **Thresholds use true prevalence** ((I + I_T + I_L + H + H_T + F) / N over
  the whole population), not reported cases, so a threshold taken from a
  situation report fires earlier here than in the field.
- **Within six hours of a threshold stop,** prevalence rising back above the end
  threshold restarts the measure at its remaining strength, where the framework
  would wait for the start threshold. This needs prevalence almost flat at the
  end threshold.
- **An intervention with only an end date or end threshold never starts,**
  silently, as in the framework. If community control had only an end date,
  the shipped run would give 1.91 million confirmed cases instead of 10,273.

## Differences from the source model

Separate R and D; transmission interventions scaled up over their own periods
(0 for Legrand's steps); safe burial of deaths in treatment centres (`s_etc`, 0 for
Legrand); the traced chain (own θ_T, Dh_T, δ_T, κ_T, deaths always alerted) and
the listed-late chain; every CFR other than δ from one odds ratio (1.0 for
Legrand's single CFR); and case finding's delay as a percentage cut where
Legrand sweeps absolute days (25% of 7.0 d gives 5.25 d, just outside his 1–5 d
range). Everything else is his.

## Related models

- `ebola_seihfr_burial_legrand_model`: Legrand without tracing.
- `ebola_seihfr_stochastic_lai_v1_model`: stochastic, for small introductions
  where fadeout matters.
- `ebola_importation_model`: cross-border introduction risk.

## Version history

| Date | Change |
|---|---|
| 2026-10-20 | First version: Legrand's SEIHFR with a parallel contact-tracing chain, defaults for DRC 2026. |
| 2026-11-19 | Recalibrated to Ituri instead of the national curve (R0 2.5 → 2.02, Rc 0.950 → 0.831; follow-up 82% → Ituri's 86%). Transmission interventions scale up over their own periods. Cumulative counters published as output series. |
| 2026-11-20 | Tracing and case finding sizes moved to disease parameters; transmission interventions take coverage × effectiveness; all interventions accept prevalence thresholds. Descriptions shortened. |
| 2026-11-24 | New series `ConfirmedDeaths`. It showed the full model's CFR ran low (0.455 against 0.486), fixed by putting every CFR on one odds ratio per day without admission (`cfr_or_day` 1.07, replacing `cfr_ratio_comm`); βs re-inverted. |
| 2026-11-25 | Delivered output cut from 15 series to 9; tracing chains merged into E, I and H for display. |
| 2026-11-30 | Notified share split into `p_alert` × `p_swab`; tracing and case finding get their own scale-up periods; stopping takes six hours. No default result changed. |
| 2026-12-01 | Contacts listed after onset get their own chain (E_L, I_L) and join the traced chain when found. Recalibrated: c 36.2% → 24.6%, R0 2.03; Rc unchanged at 0.831. |
| 2026-12-02 | On/off switches for tracing and case finding (replaced the next day). |
| 2026-12-03 | Finding rate depends on the kind of source (c → 24.1%). Tracing and case finding scheduled by their own entries in the Interventions panel (switches and day fields removed; thresholds work; deleting the transmission interventions no longer switches tracing off). `Confirmed` and `ConfirmedDeaths` counted on the day of confirmation (no time shift; confirmed deaths can no longer exceed deaths). Review before integration: out-of-sample check, Nord-Kivu and Haut-Uélé, documentation restructured and corrected. "Isolation" renamed "treatment centre (ETC)" / "admission" throughout, and the parameter `s_iso` renamed `s_etc` (update existing configs). No change to the shipped results. |

First version: there is no earlier folder name or `disease_type`, and the model
has not yet been published on the platform. Before first submission (20 October
– 17 November 2026) the traced chain was reverted to Legrand's competing-risk
routing, the traced-chain and detection defaults were re-derived from 2026
sources, and the example config moved from Legrand's Gulu 2000 scenario (kept
as a test preset) to DRC 2026. Claims that did not survive re-examination are
listed in `evidence.md`.

## AI support

The model code, parameter search, documentation and validation analysis were
supported by Claude (Anthropic), through Claude Code. Yingsi Lai directed the
work, reviewed every change, and is responsible for the model and this
submission.

## Key references

- Legrand J, et al. Understanding the dynamics of Ebola epidemics. Epidemiol Infect. 2007;135:610–621.
- Akilimali A, et al. Clinical characteristics of patients infected with Bundibugyo virus, DRC 2026. N Engl J Med. 2026. doi:10.1056/NEJMc2608070.
- Kabasele K, et al. Bundibugyo virus disease outbreak response, DRC, 2026. MMWR Morb Mortal Wkly Rep. 2026;75(35).
- Oraby T, Falay D, Ndeffo-Mbah ML. Detection, isolation and leakage in the 2026 Bundibugyo virus outbreak, Ituri. medRxiv 2026.08.25.26361360.
- Rosello A, et al. Ebola virus disease in the Democratic Republic of the Congo, 1976–2014. eLife 2015;4:e09015.
- Rivers CM, et al. Modeling the impact of interventions on an epidemic of Ebola in Sierra Leone and Liberia. PLoS Curr. 2014.
- Browne C, Gulbudak H, Webb G. Modeling contact tracing in outbreaks with application to Ebola. J Theor Biol. 2015;384:33–49.
- Institut National de Santé Publique (DRC). Situation reports, maladie à virus Ebola (Bundibugyo), 2026.

The full reference list is in [`evidence.md`](./evidence.md).
