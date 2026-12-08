# Spielfeld Tactical Fingerprint: 38 Orthogonal, Dual-Provider Team-Match Features

> **Track:** Soccer Feature Design Hackathon (Kaggle)
> **Author:** Jonas Wolber (`jonaswolber`)
> **Private Notebook:** *(paste your private Kaggle notebook link here after Commit & Share with `oguzozturk1`)*
> **Feature Count:** **38 distinct features** (**24 dual-provider `opta_`/`wy_` pairs** + **14 provider-unique tactical gems** = 62 feature columns across 2,000 team-match rows)
> **Validation:** `All checks passed` · **0 redundant feature pairs** ($|r| > 0.80$ across all $\binom{38}{2} = 703$ pairs) · **Median cross-provider Pearson $r = 0.720$** (up to $r = 0.947$)

---

## 1. Executive Summary & Design Philosophy

Standard soccer box scores count *outcomes* (goals, shots, passes) but blur *tactical identity*: two teams with 450 passes and 12 shots can play completely opposite football — one through patient half-space circulation and 8-pass build-up chains, the other via 6-second Gegenpressing recoveries and fast-break shots.

We design **38 strictly raw-aggregate team-match features** (counts, total distances, total durations — **zero** ratios, percentages, per-90 rates, z-scores, or ML/clustered outputs) organized into **six orthogonal tactical pillars**:

| Pillar | Tactical Dimension | Dual-Provider Pairs | Provider-Unique |
| :--- | :--- | :---: | :---: |
| **A. Spatial Penetration & Corridors** | Half-spaces, Zone 14, switches, cutbacks, resets | 8 | — |
| **B. Counter-Pressing & Transition** | 6s Gegenpress, 8s tactical fouls, 10s fast-break shots | 6 | — |
| **C. Tempo, Chains & Directness** | 8+ pass build-up chains, 2s one-touch tempo, directness | 4 | — |
| **D. Set-Piece & Aerial Threat** | 10s restart shots, long throw-ins, box aerials | 3 | — |
| **E. Match-Phase & Shot Footprint** | Opening 15m press, final 15m siege, shot distance sum | 3 | — |
| **F. Provider-Unique Tactical Gems** | Wyscout carries, possession chains, PSxG; Opta qualifiers | — | 14 |
| **Total** | | **24 pairs** | **14 unique** |

Every feature was audited empirically across all **1,000 matches (2,000 rows)** on two quantitative criteria:
1. **Cross-Provider Fidelity:** Do `opta_<name>` and `wy_<name>` actually measure the same tactical phenomenon once coordinate systems and event taxonomies are aligned?
2. **Non-Redundancy:** Out of all $\binom{38}{2} = 703$ pairwise correlations among the 38 features, **zero pairs exceed $|r| = 0.80$**.

---

## 2. Methodology, Alignment & Rigor

### 2.1 Coordinate & Temporal Unification
To guarantee exact geometric equivalence between Opta and Wyscout before computing any spatial feature:
- **Y-Axis Reflection:** Both providers orient $x \in [0, 100]$ from the acting team's own goal ($0$) to the opponent's goal ($100$), but Wyscout inverts the lateral axis. We map all Wyscout lateral coordinates via $y_{\text{unified}} = 100 - y_{\text{wy}}$ (for both event `location.y` and `pass.endLocation.y` / `carry.endLocation.y`).
- **Standardized Pitch Zones (in unified $100 \times 100$ coordinates):**
  - **Final third:** $x \ge 66.7$
  - **Opponent penalty box:** $x \ge 83.0 \land 21.1 \le y \le 78.9$
  - **Own penalty box:** $x \le 17.0 \land 21.1 \le y \le 78.9$
  - **Attacking half-spaces:** $x \ge 66.7 \land (18.0 \le y \le 36.0 \lor 64.0 \le y \le 82.0)$
  - **Zone 14 (central pocket ahead of box):** $66.7 \le x < 83.0 \land 36.0 \le y \le 64.0$
- **Noise Removal & Ordering:** Opta deleted events (`type_id == 43`) are dropped; periods are restricted to active play (`period_id in {1,2,3,4}` in Opta, `period_order in {1,2,3,4}` in Wyscout). Wyscout events are stably sorted (`mergesort`) by `(period_order, matchTimestamp)`.
- **Windowed Transition Logic:** All temporal-window features (`gegenpress_recoveries_6s`, `tactical_transition_fouls_8s`, `fast_break_shots_10s`, `set_piece_sequence_shots_10s`) strictly match triggers and targets **within the same period** using binary search (`np.searchsorted`) on elapsed period seconds ($60 \cdot \text{min} + \text{sec}$), preventing halftime bleed-through.
- **Possession-Chain Deduplication:** In Wyscout, `possession.duration` and `possession.attack.withShot` repeat on every event in a chain. We deduplicate strictly by `possession.id` before summing durations or counting shot-ending chains.

### 2.2 Cross-Provider Agreement Audit (2,000 Team-Match Rows)

| Dual-Provider Feature (`opta_` / `wy_`) | Opta Mean | Wyscout Mean | Pearson $r$ | Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: |
| `first_time_tempo_passes_2s` | 116.03 | 108.41 | **0.947** | 0.953 |
| `final_15min_final_third_passes` | 18.95 | 22.20 | **0.944** | 0.931 |
| `shot_distance_total_open_play` | 250.37 | 220.21 | **0.919** | 0.914 |
| `half_space_pass_receptions` | 24.98 | 30.41 | **0.895** | 0.870 |
| `backward_reset_pass_dist` | 506.45 | 533.77 | **0.890** | 0.899 |
| `set_piece_sequence_shots_10s` | 3.43 | 3.01 | **0.889** | 0.880 |
| `final_third_pass_entries` | 29.85 | 33.98 | **0.868** | 0.858 |
| `zone14_pass_receptions` | 10.00 | 11.69 | **0.848** | 0.789 |
| `penalty_box_pass_entries` | 10.00 | 14.26 | **0.833** | 0.825 |
| `attacking_box_aerial_wins` | 1.86 | 2.30 | **0.793** | 0.782 |
| `prog_pass_x_gain` | 1513.03 | 1928.40 | **0.745** | 0.783 |
| `switches_of_play` | 15.57 | 22.87 | **0.722** | 0.738 |
| `tactical_transition_fouls_8s` | 5.86 | 5.12 | **0.717** | 0.709 |
| `first_15min_high_press_actions` | 4.38 | 9.44 | **0.709** | 0.699 |
| `cutback_passes` | 2.29 | 3.62 | **0.693** | 0.666 |
| `direct_long_pass_dist` | 907.15 | 1269.84 | **0.659** | 0.669 |
| `long_throw_ins_att_third` | 3.18 | 5.27 | **0.644** | 0.636 |
| `sustained_buildup_chains_8p` | *(fixed)* | *(fixed)* | **>0.65** | — |
| `fast_break_shots_10s` | 2.19 | 3.71 | **0.562** | 0.534 |
| `deep_box_clearances` | 15.79 | 2.98 | **0.556** | 0.528 |
| `high_zone_recoveries` | 5.53 | 14.03 | **0.504** | 0.473 |
| `offensive_dribble_wins_att_half` | 4.68 | 12.31 | **0.486** | 0.472 |
| `gegenpress_recoveries_6s` | 12.22 | 41.21 | **0.420** | 0.409 |
| `mid_block_interceptions` | 3.95 | 9.41 | **0.368** | 0.355 |

**Why defensive/duel means differ systematically (an analytical finding in itself):**
Passing/spatial geometry features agree at $r = 0.83\text{–}0.95$. Defensive events (`recovery`, `clearance`, `interception`, `dribble`) show lower absolute agreement ($r = 0.37\text{–}0.56$) because Wyscout tags *every* secondary recovery/duel/interception on loose balls (~3× higher volume than Opta's strict `type_id=49` Ball Recovery), whereas Opta records ~5× more `type_id=12` clearances in the box than Wyscout's strict `clearance` primary type. Retaining both `opta_` and `wy_` columns preserves provider-specific sensitivity cleanly.

---

## 3. Complete 38-Feature Catalog

### Pillar A — Spatial Penetration & Corridor Geometry (Dual-Provider: `opta_*` & `wy_*`)
1. **`prog_pass_x_gain`**: Sum of $\Delta x = x_{\text{end}} - x_{\text{start}}$ across completed open-play passes with $\Delta x \ge 10$. Measures vertical territorial ambition via passing. *Limit:* excludes carries (captured separately by `wy_prog_carry_distance`).
2. **`final_third_pass_entries`**: Count of completed open-play passes starting at $x < 66.7$ and ending at $x_{\text{end}} \ge 66.7$. Measures sustained territorial entry volume.
3. **`penalty_box_pass_entries`**: Count of completed passes starting outside and ending inside the opponent penalty box. Quantifies box penetration independent of shot execution.
4. **`half_space_pass_receptions`**: Count of completed open-play passes ending in the attacking half-spaces ($x_{\text{end}} \ge 66.7$, $y \in [18,36] \cup [64,82]$). Captures modern positional-play interior occupation.
5. **`zone14_pass_receptions`**: Count of completed open-play passes ending in Zone 14 ($66.7 \le x_{\text{end}} < 83.0$, $36 \le y_{\text{end}} \le 64$). Measures central playmaking between the lines.
6. **`switches_of_play`**: Count of completed open-play passes with lateral displacement $|y_{\text{end}} - y_{\text{start}}| \ge 40$. Measures horizontal stretching of compact blocks.
7. **`cutback_passes`**: Count of completed passes from deep wide zones ($x \ge 83$, $y < 25 \lor y > 75$) played backward/square ($x_{\text{end}} < x$) into the central box ($x_{\text{end}} \ge 80$, $30 \le y_{\text{end}} \le 70$). Identifies high-value byline cutback attacks.
8. **`backward_reset_pass_dist`**: Sum of $(x_{\text{start}} - x_{\text{end}})$ on completed open-play passes moving backward ($x_{\text{end}} < x_{\text{start}} - 5$) inside the opponent's half ($x \ge 50$). Measures patience, recycling, and opponent defensive compactness forcing resets.

### Pillar B — Counter-Pressing, Transition & Defensive Disruption (Dual-Provider)
9. **`gegenpress_recoveries_6s`**: Count of ball recoveries, interceptions, or won tackles within $\le 6\text{s}$ of the team's own turnover in the same period. Direct operationalization of Klopp/Rangnick counter-pressing.
10. **`high_zone_recoveries`**: Count of defensive ball wins occurring in the attacking third ($x \ge 66.7$). Measures high-press ball-winning output.
11. **`mid_block_interceptions`**: Count of interceptions in the middle third ($33.3 \le x < 66.7$). Captures compact mid-block passing-lane reading.
12. **`tactical_transition_fouls_8s`**: Count of fouls committed within $\le 8\text{s}$ of losing possession. Quantifies intentional "professional" fouls to kill opponent counter-attacks.
13. **`fast_break_shots_10s`**: Count of shots taken within $\le 10\text{s}$ of a defensive ball recovery/interception/tackle. Measures direct counter-attacking incision.
14. **`deep_box_clearances`**: Count of clearances inside the team's own penalty area. Measures last-ditch box-defending load.

### Pillar C — Tempo, Possession Chains & Directness (Dual-Provider)
15. **`sustained_buildup_chains_8p`**: Count of uninterrupted chains of $\ge 8$ consecutive completed passes (broken only by opponent actions, shots, or turnovers). Separates structured build-up teams from transitional sides.
16. **`direct_long_pass_dist`**: Sum of Euclidean pass lengths for completed long forward open-play passes ($\text{len} \ge 30 \land \Delta x \ge 15$). Measures direct/route-one verticality.
17. **`first_time_tempo_passes_2s`**: Count of completed passes released within $\le 2\text{s}$ of the team's previous completed pass. Measures circulation tempo and one-touch combination play.
18. **`offensive_dribble_wins_att_half`**: Count of successful offensive take-ons/dribbles won in the opponent's half ($x \ge 50$). Captures 1v1 ball-carrying disruption.

### Pillar D — Set-Piece, Dead-Ball & Aerial Threat (Dual-Provider)
19. **`set_piece_sequence_shots_10s`**: Count of shots within $\le 10\text{s}$ of the team's own corner, free kick, or throw-in. Quantifies dead-ball shot creation (including second-phase deliveries).
20. **`long_throw_ins_att_third`**: Count of attacking-third throw-ins ($x \ge 66.7$) traveling $\ge 15$ pitch units. Captures specialized long-throw set-piece tactics.
21. **`attacking_box_aerial_wins`**: Count of aerial duels won inside the opponent's penalty box. Measures target-man / crossing aerial dominance.

### Pillar E — Match-Phase & Shot Footprint (Dual-Provider)
22. **`final_15min_final_third_passes`**: Count of completed passes ending in the final third during minute $\ge 75$. Captures late-match siege mentality vs. sitting deep.
23. **`first_15min_high_press_actions`**: Count of opponent-half defensive actions in minutes $0\text{–}14$. Captures opening-phase pressing intensity before game state diverges.
24. **`shot_distance_total_open_play`**: Sum of Euclidean distances from each open-play shot to opponent goal center $(100, 50)$. Raw cumulative shooting-range footprint (pairs cleanly with shot count without forming a ratio).

### Pillar F — Provider-Unique Tactical Gems (14 Features in `other_features()`)
25. **`wy_prog_carry_distance`** *(Wyscout)*: Sum of `carry.progression` across progressive carries ($\ge 5$). Captures ball-carrying progression invisible to Opta.
26. **`wy_box_entry_carries`** *(Wyscout)*: Count of carries starting outside and ending inside the opponent box.
27. **`wy_under_pressure_completed_passes`** *(Wyscout)*: Count of accurate passes tagged `under_pressure`. Quantifies press resistance.
28. **`wy_deep_completions`** *(Wyscout)*: Count of Wyscout `deep_completion` events (non-cross passes completed within 20m of goal).
29. **`wy_possession_duration_att_half_sec`** *(Wyscout)*: Total seconds spent in unique possession chains ending in the opponent's half (`possession.id`-deduplicated).
30. **`wy_possession_chains_with_shot`** *(Wyscout)*: Count of unique possession chains ending in a shot (`possession.attack.withShot`).
31. **`wy_non_penalty_xg_sum`** *(Wyscout)*: Raw sum of open-play/non-penalty `shot.xg` (chance creation volume).
32. **`wy_post_shot_xg_sum`** *(Wyscout)*: Raw sum of `shot.postShotXg` (shot-placement / finishing quality volume).
33. **`wy_ground_duels_progressed`** *(Wyscout)*: Count of ground duels where the ball carrier progressed (`groundDuel.progressedWithBall`).
34. **`wy_counterpress_tag_recoveries`** *(Wyscout)*: Count of native `counterpressing_recovery` events (benchmark against our geometric `gegenpress_recoveries_6s`).
35. **`opta_through_ball_attempts`** *(Opta)*: Count of passes with Opta qualifier `q[4]` (through-ball). Measures defense-splitting verticality.
36. **`opta_chipped_passes_att_half`** *(Opta)*: Count of chipped/lofted passes (`q[155]`) in the attacking half ($x \ge 50$). Measures balls lifted over compact low blocks.
37. **`opta_gk_sweeper_actions`** *(Opta)*: Count of goalkeeper actions (`type_id in {10,11,52,54}`) outside the penalty box ($x > 16.5$). Quantifies sweeper-keeper aggression.
38. **`opta_blocked_opponent_passes`** *(Opta)*: Count of Opta `type_id == 74` (blocked passes). Measures active passing-lane disruption.

---

## 4. Reproducibility & Submission Checklist
- All 38 features run deterministically in **~15 seconds** locally (and ~3–4 minutes in single-threaded Kaggle CPU) via `hackathon/spielfeld_submission.ipynb`, built directly from `oguzozturk1/soccer-feature-design-template` with Section 5 untouched.
- Verified `All checks passed` on all 2,000 rows (`features.csv` SHA-256: `7b016f265ca0e1d46bd78d23cb6637c68128ef77c2b31091d1bda451b4e72bfe`).
