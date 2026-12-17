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
  stay in a treatment centre is longer (7.05 days against 4.71).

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

`example-config.json` runs Ituri province (6,322,732 people, WorldPop; 69% of the
outbreak's cases) from 14 May 2026, when INRB confirmed the first eight cases,
to 14 May 2027.

- **Seed:** 329 people, fitted.
- **Interventions:** all four (community control, treatment-centre infection control,
  safe burial, contact tracing) start on 15 May 2026, the day the outbreak was
  declared, and build up over their scale-up periods. The record fits this:
  field hospitals on 17 May, a ban on funeral wakes on 22 May, the first
  treatment centre on 1 June, tracing under way by 2 June.
- **Calibrated (Bayesian, 4 December 2026):** R0 (the β scale, route split
  kept), the community reduction, listing completeness `c`, `cfr_or_day`, the
  seed and the scale-up period, jointly, to Ituri's confirmed cases and deaths
  between consecutive INSP situation reports (31 May – 25 October 2026) and to
  the known-contact share (15% by 12 July). Negative-binomial likelihood, NUTS
  sampling; `cfr_or_day` has Rosello et al.'s estimate as its prior. The
  defaults are the posterior draw nearest the marginal medians, and each range
  is the 95% credible interval (see *Bayesian fitting* in `evidence.md`).

| Confirmed cases per day | Model | Ituri reported |
|---|---|---|
| 20 June | 36 | 32 |
| 25 July | 65 | 115 |
| 15 August | 60 | 68 |
| 15 September | 45 | 43 |
| 20 October | 33 | 35 |

The model column is the daily increment of `Confirmed`, with no time shift.
Log-RMSE over these five points is 0.270; the one clear miss is the late-July
peak. The fit itself uses every interval between reports, not these points
(INSP series digitised from the public situation reports, not redistributed).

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
| `D` | Buried: all Ebola deaths, about 1.5 days after they occur |
| **`Confirmed`** | Cumulative confirmed cases |
| **`ConfirmedDeaths`** | Cumulative deaths among confirmed cases |

**How to compare with a situation report:**

- **Cases: use `Confirmed`, not `I_total`.** An untraced case is detected with
  probability 0.44, a traced case 0.86 and a contact listed after onset 0.65,
  so in the shipped run only 47% of people who fall ill are confirmed.
- **Deaths: use `ConfirmedDeaths`, not `D`.** `D` is all Ebola deaths; 43% of
  community deaths are never alerted and swabbed, so all deaths run about 1.47×
  `ConfirmedDeaths`.
- **CFR: use `ConfirmedDeaths / Confirmed`** (0.488 in the shipped run, 0.486
  reported nationally, 0.473 in Ituri). It is higher than the input δ (29%) because a
  community death is swabbed far more often than a community survivor is found.
- **No time shift is needed.** Both series are counted on the day a case is
  confirmed (admission, a notified death in the community or a detected
  survivor): about 18 days after infection for an untraced case (8 days
  incubating, 10.4 days ill) and 14 for a traced case. The 329 seed cases are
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
| Infections entering the traced chain | `E_T_total / E_total` = 0.06 |
| Contacts listed after onset who wait in the community | `E_L_total` = 0.05 of infections |
| Listed contacts found already ill | `FoundIll_total` = 0.030 of infections |
| All deaths | `Deaths_total` (= F + D) |
| Confirmed cases who were known contacts | `KnownContact_total / Confirmed` = 0.16 over the run; by 12 July 0.16 when known contacts are counted to 29 June (the counter is dated at infection), 0.24 without that shift; `c` is calibrated to the 15% reported by then |
| Infections in contacts listed while incubating | `Listed_total` (a share `f` is followed up) |
| Traditional funerals, recoveries, burials | `F_total`, `R_total`, `D_total` |
| Scale-up clocks (0 to 1, used only for threshold activation) | `community_elapsed_total`, `hospital_elapsed_total`, `funeral_elapsed_total`, `tracing_elapsed_total`, `case_finding_elapsed_total` |

**Reproduction numbers.** `reproduction_numbers()` returns R by route, R0 and
Rc from the three-type next-generation matrix, plus the traced, listed-late and
found-ill shares and the confirmed share of each chain. Called with no arguments
it returns the **unmitigated** value (2.16) in `Rc`; pass the reduced
coefficients and the tracing fields for the controlled value (0.84), as its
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
| Safe and Dignified Burials | Safe-Burial Completion, Effectiveness | βF × (1 − completion × effectiveness); community deaths, deaths in treatment centres use `s_etc` (if `s_etc` < 100%, the bodies it sends to F are covered too) |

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
  can be listed, so even c = f = 100% reaches about half of infections (36%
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
  2015). The share matters far more (Rc 0.837 → 0.625) than the delay (0.815);
  both give 0.563.

### Timing

- **Start: a date or a threshold.** A start date wins if set, otherwise a
  start threshold (the infectious share of the population, in %). Give one or
  the other: with both, the threshold is ignored (see *Known edge cases*). An intervention with only an end date or end threshold never starts.
- **Scale-up is gradual.** Each measure reaches full strength linearly over its
  own period: `community_ramp_days`, `hospital_ramp_days`, `funeral_ramp_days`
  (83 days: treatment centres and burial teams take weeks to build) and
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
defaults are a composite. Rows marked **Bayesian** are calibrated jointly
(4 December 2026): the default is the posterior draw nearest the marginal
medians and the range is the 95% credible interval. Full derivations are in
[`evidence.md`](./evidence.md).

| Parameter | Default | Range | Meaning | Grade | Source |
|---|---|---|---|---|---|
| R0 (sets the βs) | 2.16 | 1.92–2.54 | Basic reproduction number | B Bayesian | Ituri cases and deaths, 31 May – 25 Oct 2026 (posterior median 2.20). Published 2026 estimates (1.83–3.67) are case-based and inflated by the testing scale-up |
| `betaI` | 0.1760 /day | 0.1563–0.2068 | Community transmission | B Bayesian level, E split | R0 at a community share of 85%; the split is a prior, unmeasured in 2026. Range from the R0 interval |
| `betaH` | 0.0265 /day | 0.0235–0.0311 | Treatment-centre transmission | B Bayesian level, E split | (1 − 0.85) × βI, a treatment-centre share of 1.5% |
| `betaF` | 0.5388 /day | 0.4784–0.6328 | Traditional-burial transmission | B Bayesian level, E split | R0 at a burial share of 13.5%; historical anchors only, so run 8% and 25% |
| `alpha` (edge) | 8.0 d | 6.3–12 | Incubation period | C | Uganda 2007 median 7 d (Wamala et al. 2010); pooled BDBV 7.65 d |
| `gamma_h` | 7.0 d | 5–10 | Onset to admission, untraced (a route rate, not the realised wait) | B | DRC onset-to-sampling mean 7.4 d, an upper bound (Akilimali et al. 2026) |
| `gamma_i` | 12 d | 10–17 | Onset to end of infectiousness, survivors | C | Uganda 2007 median 10 d; Isiro 2012 onset-to-discharge 11.85 d |
| `gamma_d` | 11 d | 8–14 | Onset to death | C | Isiro 2012 mean 11.37 d (Rosello et al. 2015) |
| `gamma_f` (edge) | 2 d | 1–4 | Death to traditional burial | D | Legrand et al. 2007; West Africa 2.0–4.5 d |
| `theta_target` | 26% | 22–29 | Share of untraced symptomatic cases ever admitted (θ) | B | From the community share of confirmed deaths, 62.1% (CDC MMWR 75(35), INSP), jointly with the notified share |
| `delta_target` | 29% | 27–33 | CFR of a case admitted after Dh (δ), the model's CFR input | B | Identity (intra-CTE deaths / confirmed) ÷ (confirmed ever admitted) = 0.1843 / 0.636, INSP sitrep 167. Not the crude confirmed CFR (48.6%), which is an output |
| `cfr_or_day` | 1.09 | 1.01–1.16 | Odds ratio of death per day without admission | B Bayesian | Prior: Rosello et al. 2015, 1.11 (1.02–1.21); updated by Ituri's confirmed deaths (posterior median 1.08). Gives 25.1% for a traced case, 36.6% for a case never admitted. 1.0 = Legrand |
| `p_alert` | 85.2% | 70–100 | Deaths outside treatment centres reported (untraced cases) | E | Unmeasurable; set so the notified share `p_alert` × `p_swab` is 57%. Traced contacts' deaths are always reported |
| `p_swab` | 66.9% | 62–72 | Reported deaths outside treatment centres swabbed | B | Death-weighted swab coverage, Oct 2026 (Ituri 69.2%); CDC 72% |
| `p_detect_rec` | 5% | 3–12 | Community survivors ever detected | B | Capped by the 14.25% of confirmed cases with no recorded outcome (INSP sitrep 167) |
| `s_etc` | 100% | 80–100 | Deaths in treatment centres given a safe burial | E | Standard practice, never reported. 0 = Legrand |
| `gamma_h_t` | 4.7 d | 3.0–5.5 | Onset to admission, traced | D | Uganda 2022 ratio scaled to 7.0 d (Wanyana et al. 2024); Keita et al. 2023: 4.8 d |
| `theta_t_target` | 80% | 60–100 | Share of traced cases ever admitted (θ_T) | E | Floor 62.6% (INSP sitreps 164–167); 100% moves Rc only to 0.827 |
| `kappa_t` | 100% | 24–100 | Infectiousness of a traced case before admission (κ_T) | E | No per-day estimate; 100% is conservative |
| `listing_delay` | 1 d | 0.5–3 | Detection of a case to listing of its contacts | E | Never reported in 2026 |
| `tracing_completeness` | 26.8% | 18.7–35.5 | Share of a detected case's contacts listed (c) | B Bayesian | Fitted with the rest to the share of confirmed cases who were known contacts, 15% by 12 July 2026 (CDC MMWR 75(35)), the last time it was published (posterior median 26.3%) |
| `tracing_follow_up` | 86% | 78–93 | Share of listed contacts visited (f) | A | Ituri: 78.1% (15 Jul), 88% (late Aug), 92.8% (20–23 Oct), WHO DON613/DON622, AFRO sitrep 15 |
| `tracing_ramp_days`, `case_finding_ramp_days` | 7 d | 3–21 | Scale-up periods of tracing and case finding | E | Assumption |
| Community control: coverage × effectiveness | 100% × 60.9% | 54.6–68.4% | Reduction in community transmission | B Bayesian | A residual that absorbs everything not modelled explicitly (posterior median 62.1%). Gives Rc = 0.84; Ituri's plateau, 1 Aug – 25 Oct 2026, gives 0.83 |
| Treatment-Centre Infection Control | 100% × 40% | — | Reduction in in-unit transmission | E | Facility IPC scorecards 17.6–53.3% of target, Aug–Oct 2026 |
| Safe burial: completion × effectiveness | 70% × 80% = 56% | 40–75 (product) | Reduction in burial transmission | B × E | Completion from INSP alert-completion ratios (66–102%, about 55% in late October); effectiveness assumed |
| `community_ramp_days` | 83 d | 73–96 | Scale-up of community control | B Bayesian | Ituri curve (posterior median 84 d) |
| `hospital_ramp_days`, `funeral_ramp_days` | 83 d | 73–96 | Scale-up of the other two | E | Not identified separately; tied to the community value in the fit |
| `case_finding_theta` | 80% | — | Share of all symptomatic cases admitted with case finding (θ′); 0 leaves θ | scenario | Rivers et al. 2014 |
| `case_finding_delay_cut` | 25% | — | Cut in the onset-to-admission delay with case finding | scenario | Rivers et al. 2014 |

### What the defaults imply

- **R0 = 2.16** (mean generation interval 18.8 days); **Rc = 0.837** with the
  default interventions (posterior 0.78–0.88). One untraced case causes 0.866
  infections, a traced case 0.543 and a contact listed after onset 0.705.
- **Detection:** 44% of untraced cases are ever detected, 86% of traced cases
  and 65% of contacts listed after onset.
- **Tracing:** of new infections, 5.8% are followed up from before onset and
  5.7% are listed after onset, of whom 53% are found before leaving the
  community. 16% of confirmed cases are known contacts.
- **CFR:** 29% for a case admitted at 7 days, 25.1% for a traced case, 36.6%
  for a case never admitted.
- **Ceilings:** full listing and follow-up takes Rc to 0.69; case finding
  (θ′ 80%, delay −25%) to 0.56, and deaths per case from 33.8% to 28.2%.

| Built up in the order deployed | Rc | Removed from the default set | Rc |
|---|---|---|---|
| no interventions | 2.160 | community control | 1.920 |
| + community control | 1.042 | safe burial | 0.987 |
| + treatment-centre infection control | 1.029 | contact tracing | 0.866 |
| + safe burial | 0.866 | treatment-centre infection control | 0.853 |
| + contact tracing | **0.837** | | |
| + case finding | 0.563 | | |

Perfect version of each, others at default: community at 80% → 0.498, tracing
at c = f = 100% → 0.692, safe burial at 100% → 0.719, treatment-centre infection
control at 100% → 0.813. Community control carries about 85% of the achieved
reduction, which restates the route split. Tracing looks small at its default
because listing completeness is low; at full listing it is worth as much as
perfect safe burial.

**Safe burial is the most uncertain lever**, because the burial share of R0 is
assumed. Refitted to the same data (maximum likelihood), Rc at 100% safe burial
is 0.757 at an 8% burial share, 0.704 at 13.5% and 0.591 at 25%; the data
cannot tell these shares apart (log-likelihoods within 0.11). Current dynamics
barely change, but what safe burial can achieve does: **run 8% and 25%.**

## Validation

**Against Legrand.** `reproduction_numbers()` reproduces his Table 4 (Kikwit
R0 = 2.69: community 0.50, hospital 0.42, burial 1.77; Gulu R0 = 2.67: 2.60,
0.007, 0.07), and a test checks the model against an independent
implementation of his Table 2 transitions.

**Ituri: the Bayesian fit.** The defaults are fitted to Ituri, the single
focus with 69% of cases, not to the national curve, which superimposes eight
provinces and inverts to a lower R0 (1.56). Two chains of 1,000 draws converge
(R-hat ≤ 1.008, effective sample size ≥ 653, no divergences). Posterior
medians and 95% intervals, with log-uniform priors on the seed and the
scale-up (7 December): R0 2.20 (1.92–2.54), Rc 0.832 (0.781–0.875),
community reduction 62.1% (54.6–68.4%), `c` 26.3% (18.7–35.5%), `cfr_or_day`
1.08 (1.01–1.16), scale-up 84 d (73–96), seed 312 (215–445). The defaults
come from the 4 December run, whose priors on the seed and scale-up were
centred on the 3 December calibration; no median differs by more than 0.2 SD.
Since 9 December the ranges are the 95% intervals of the 7 December run. R0, the community
reduction and the seed are correlated (|r| ≈ 0.9): the data pin Rc well and R0
less well. Maximum likelihood agrees (R0 2.23, Rc 0.831).

The earlier calibration read the two growth regimes directly. They still hold:

| Regime | r (/day) | Implied R | Model |
|---|---|---|---|
| Climb, 15 Jun – 25 Jul 2026 | +0.0366 | 1.81 | R0 = 2.16, with the early measures already scaling up |
| Plateau, 1 Aug – 25 Oct 2026 | −0.0093 | 0.83 | Rc = 0.837; the run declines at −0.0091/day |

The model cannot reproduce the sharp late-July peak (65 confirmed cases per day
against 115): one homogeneous population cannot make a peak that sharp.

**Ituri: out of sample.** Data after 25 October set no parameter. Cumulative
confirmed cases in the reports that followed (WHO DON625 and DON630, ECDC 26
November, INSP sitrep 201) are within 3.4%, and confirmed deaths within 1%:

| Date | Cases, model | Cases, reported | Deaths, model | Deaths, reported |
|---|---|---|---|---|
| 3 November | 7,335 | 7,485 | 3,559 | 3,532 |
| 17 November | 7,711 | 7,946 | 3,746 | 3,751 |
| 24 November | 7,881 | 8,140 | 3,831 | 3,843 |
| 1 December | 8,040 | 8,320 | 3,910 | 3,932 |

The reported counts lie inside the 95% posterior band on all four dates.
Confirmed cases per day run 2–19% below the reports in November: the decline
since late September is slower than in the model (0.5–0.85% per day reported,
depending on the start date, against 0.93%), which would mean Rc ≈ 0.85–0.91.
If later reports confirm it, the default projection (8,617 confirmed cases by
31 December) is too optimistic.

**Severity indicators.** National 2026 indicators against the full model
(chains weighted as in the shipped run). `cfr_or_day` is now fitted to Ituri's
confirmed deaths, not to the first two rows:

| Indicator | Model | Reported | Status |
|---|---|---|---|
| Community share of confirmed deaths | 0.627 | 0.621 | θ set from it |
| Confirmed-case CFR | 0.488 | 0.486 (Ituri 0.473) | `p_detect_rec` set from it |
| CFR of admitted cases | 0.281 | 0.264–0.331 | not independent: δ was set from these counts |
| Confirmed cases ever admitted | 0.647 | 0.556–0.698 | independent; wide bracket |
| No recorded outcome | 0.046 | ≤ 0.1425 | independent, one-sided |
| Ascertainment | 0.47 | 0.41–0.50 (epiforecasts) | independent |
| Notified share of community deaths | 0.57 | ≤ 0.669 (`p_swab`) | independent, one-sided |

The run's own series give a confirmed-case CFR of 0.488. θ and `p_detect_rec`
were set from the first two rows, so their match is a consistency check, not
validation; the Bayesian fit and the out-of-sample check carry the validation.

**Other provinces (examples, not shipped).** Fitted on 7 December 2026 with the
Bayesian method above, to the public INSP situation reports (no. 017–201), with
WorldPop populations. R0, `cfr_or_day` and `tracing_completeness` stay at the
Ituri defaults; community control, the scale-up (all three transmission
interventions) and the seed are fitted, with the same priors and likelihood,
without the known-contact term (no provincial value is published).

| | Nord-Kivu | Haut-Uélé |
|---|---|---|
| Population | 8,750,157 | 3,261,414 |
| Start; interventions from | 14 May; 15 May 2026 | 15 June; 12 July 2026 |
| Seed | 29 people | 27 people |
| Community control effectiveness; `community_ramp_days` | 49.7% (44.3–56.5); 113 d (95–132) | 54.7% (52.3–57.4); 24 d (15–38) |
| `tracing_follow_up` (INSP mean) | 77% | 85% |
| `delta_target` (reported confirmed CFR) | 36.3% (55.6%) | 23.6% (42.5%) |
| Data used for the fit | to 25 October | to 1 December |
| Rc (95% CrI) | 1.06 (0.94–1.16) | 0.93 (0.89–0.97) |
| Confirmed cases 1–29 November, model / reported | 793 / 853 | 98 / 116 |

Nord-Kivu is reproduced out of sample (1 December within 2%) and is probably
still growing (Rc > 1 in 88% of draws). Haut-Uélé only in part: its cases have
stayed flat at 21–35 per week since September (Rc ≈ 1), which one population
with one scale-up cannot do after its August peak. The fit to 25 October gets
1 December within 1% but November at 83 cases against 116, so its values come
from a fit to all data, still 16% low in November; its scale-up interval
reaches the prior's lower bound of 14 days.

## Assumptions and limitations

- **One population:** homogeneous mixing, one zone at a time, no mobility.
- **Exponential stages** with competing exits, as in Legrand. The entered
  onset-to-admission delay is a route rate, not the realised wait: 7.0 entered
  gives 10.43 days in the community, because 74% are never admitted. The 2026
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
- **Treatment centres:** stays are the remainder of the course (4.71 / 7.05 days), so
  bed demand is understated; no escape from treatment centres, although absconding is
  measured (Oraby et al. fit 0.034/day); no capacity limits on beds or teams.
- **Generation interval** is 18.8 days, against the 15.3 days 2026 analyses
  borrow from West Africa, so growth rates convert to higher R0 here.
- **Deterministic:** no fadeout or outbreak-size distribution.
- **Not a forecast:** the route split is assumed, and the community reduction
  and listing completeness are calibrated rather than measured. The fit
  treats the intervals between reports as independent, so its intervals are
  probably somewhat narrow. For another zone, refit the β scale and the
  community reduction to its incidence (the fitting code is kept with the
  model documentation).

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
- **The framework's auto-generated example configuration** lists all five
  measures with no timing, so all five start on the first day, case finding
  included. The shipped `example-config.json` leaves case finding out.
- **A start date and a start threshold together:** the model uses the date and
  ignores the threshold. The framework would also switch the measure on by
  threshold outside the date window.
- **An intervention with only an end date or end threshold never starts,**
  silently, as in the framework. If community control had only an end date,
  the shipped run would give 2.30 million confirmed cases instead of 9,894.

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
| 2026-12-04 | Bayesian recalibration to Ituri (negative-binomial likelihood on confirmed cases and deaths between reports, 31 May – 25 Oct 2026, and the known-contact share; NUTS). Defaults are the posterior draw nearest the marginal medians, and every calibrated range is now the 95% credible interval: R0 2.03 → 2.16, community reduction 58.4% → 60.9%, `c` 24.1% → 26.8%, `cfr_or_day` 1.07 → 1.09, scale-up 95 → 83 d, seed 345 → 329. Rc 0.831 → 0.837. |
| 2026-12-09 | Ituri population 5.7 million → 6,322,732 (WorldPop, as for the other provinces); the seed share is recomputed so the seed stays 329 people. The fit does not change: at the defaults the log-likelihood is identical and confirmed cases on 1 December differ by 4 (0.05%), because infections stay about 0.1% of N. |
| 2026-12-09 | Parameter ranges updated to the 95% intervals of the 7 December run over all 2,000 draws: R0 1.88–2.55 → 1.92–2.54 (betas with it), `tracing_completeness` 18.6–36.0 → 18.7–35.5, scale-up 74–95 → 73–96 d, community control 54.6–67.8 → 54.6–68.4%. Defaults unchanged. Shipped-run outputs at the new population: 1 December 8,040 confirmed cases (was 8,036), 31 December 8,617 (8,612), 14 May 2027 9,894 (9,884). |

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
- Akilimali P, et al. Clinical characteristics of patients infected with Bundibugyo virus, DRC 2026. N Engl J Med. 2026. doi:10.1056/NEJMc2608070.
- Kabasele D, et al. Notes from the field: characteristics and monitoring of the 2026 outbreak of Ebola disease caused by Bundibugyo virus, DRC, August 2026. MMWR Morb Mortal Wkly Rep. 2026;75(35).
- Oraby T, Falay D, Ndeffo-Mbah ML. Impact of detection-isolation-leakage on the 2026 DRC Bundibugyo ebolavirus outbreak. medRxiv 2026. doi:10.64898/2026.08.25.26361360.
- Rosello A, et al. Ebola virus disease in the Democratic Republic of the Congo, 1976–2014. eLife 2015;4:e09015.
- Rivers CM, et al. Modeling the impact of interventions on an epidemic of Ebola in Sierra Leone and Liberia. PLoS Curr. 2014.
- Browne C, Gulbudak H, Webb G. Modeling contact tracing in outbreaks with application to Ebola. J Theor Biol. 2015;384:33–49.
- Institut National de Santé Publique (DRC). Situation reports, maladie à virus Ebola (Bundibugyo), 2026.

The full reference list is in [`evidence.md`](./evidence.md).
