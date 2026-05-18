---
name: "Sparta European Context — Editorial Report"
description: "A long-form analytical report design system — warm paper, EB Garamond, restrained accent."
colors:
  cream-paper: "#faf6ec"
  warm-paper: "#f4ecdc"
  ink: "#2a221a"
  ink-soft: "#564a3e"
  muted: "#6b6055"
  faint: "#beb4a3"
  rule: "#dfd3bd"
  accent: "#a8323c"
  accent-deep: "#7d2329"
  accent-soft: "#f4dad6"
  cluster-dust-blue: "#6b8aa3"
  cluster-sage: "#7d9466"
  cluster-ochre: "#b3893c"
  cluster-mauve: "#8a5a7c"
  cluster-terracotta: "#a8543a"
  cluster-eucalyptus: "#5c7d7a"
  cluster-walnut: "#94704a"
  cluster-warm-grey: "#88817a"
typography:
  display:
    fontFamily: "\"EB Garamond\", \"Adobe Garamond Pro\", Garamond, Charter, serif"
    fontSize: "clamp(2rem, 5vw, 2.85rem)"
    fontWeight: 500
    lineHeight: 1.15
    letterSpacing: "-0.018em"
  headline:
    fontFamily: "\"EB Garamond\", Charter, serif"
    fontSize: "clamp(1.45rem, 3vw, 1.85rem)"
    fontWeight: 500
    lineHeight: 1.2
    letterSpacing: "-0.005em"
  title:
    fontFamily: "\"EB Garamond\", Charter, serif"
    fontSize: "1.3rem"
    fontWeight: 500
    lineHeight: 1.25
    fontStyle: "italic"
  body:
    fontFamily: "\"EB Garamond\", Charter, serif"
    fontSize: "18px"
    fontWeight: 400
    lineHeight: 1.65
    fontFeature: "\"kern\" 1, \"liga\" 1, \"onum\" 1"
  body-sans:
    fontFamily: "\"Public Sans\", -apple-system, BlinkMacSystemFont, \"Segoe UI\", Helvetica, sans-serif"
    fontSize: "0.92rem"
    fontWeight: 400
    lineHeight: 1.55
  label:
    fontFamily: "\"Public Sans\", sans-serif"
    fontSize: "0.75rem"
    fontWeight: 600
    letterSpacing: "0.14em"
    textTransform: "uppercase"
  mono:
    fontFamily: "\"JetBrains Mono\", ui-monospace, \"SF Mono\", Menlo, monospace"
    fontSize: "0.82em"
    fontWeight: 400
rounded:
  sm: "2px"
  md: "3px"
spacing:
  step-1: "0.5rem"
  step-2: "1rem"
  step-3: "1.75rem"
  step-4: "2.75rem"
  step-5: "4.5rem"
components:
  director-tldr:
    backgroundColor: "{colors.cream-paper}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    padding: "0 0 0 1.5rem"
  director-stamp:
    textColor: "{colors.accent}"
    typography: "{typography.label}"
  table-cell:
    backgroundColor: "{colors.cream-paper}"
    textColor: "{colors.ink}"
    typography: "{typography.body-sans}"
    padding: "0.55rem 0.7rem"
  table-cell-focus:
    backgroundColor: "{colors.accent-soft}"
    textColor: "{colors.accent-deep}"
    typography: "{typography.body-sans}"
    padding: "0.55rem 0.7rem"
  chart-wrap:
    backgroundColor: "{colors.warm-paper}"
    rounded: "{rounded.sm}"
    padding: "1.25rem"
  code-inline:
    backgroundColor: "{colors.warm-paper}"
    textColor: "{colors.ink-soft}"
    typography: "{typography.mono}"
    rounded: "{rounded.sm}"
    padding: "0.05rem 0.3rem"
  byline-link:
    textColor: "{colors.accent}"
    typography: "{typography.body-sans}"
---

## Overview

**The Late-Afternoon Letter.** A thoughtful colleague writing to another colleague at the close of a long week — measured, warm, opinionated where the evidence warrants and quiet where it doesn't. The reader is invited to read at any of three depths (30 seconds, 3 minutes, 30 minutes) without ever feeling shouted at or sold to. Personal-essay-with-data, not marketing landing, not academic paper, not corporate deliverable.

The system's tonal anchor is the **cream paper background**: every other choice descends from "this is paper, not a screen". Type is set in EB Garamond at a generous 18 px / 1.65 leading. Numerals run in old-style (lowercase) figures in prose so they sit inside the line like words, switching to lining tabular figures inside tables where alignment matters more than warmth. The accent — a desaturated Sparta-red shifted ~6° warmer than the literal club hue — never carries more than ~10% of any single surface; it earns each appearance.

**Anti-references:** LinkedIn corporate (gradient hero buttons, emoji bullets, "Excited to share"), tech-cool dark-mode (neon-on-charcoal, sharp corners, Inter), academic LaTeX (justified Times, dense bibliographies, abstract upfront), generic data dashboard (Plotly defaults, sidebar filters, treemap chart-junk), fan blog (club colours pushed to costume, conjecture in place of evidence). The system passes the AI slop test only if a reader cannot guess "AI made that" — the warmth and the typographic restraint are doing that work together.

## Colors

### The Warm Paper Palette

The system commits to **Restrained** strategy (per impeccable shared design law): one accent, two cream paper tones, three text inks, two rule colors. The cluster palette of eight desaturated warm tones serves data-viz only.

| Token | Hex | OKLCH (canonical) | Role |
|---|---|---|---|
| `cream-paper` | `#faf6ec` | `oklch(98% 0.012 70)` | Primary page background — paper, not screen-white |
| `warm-paper` | `#f4ecdc` | `oklch(96% 0.018 65)` | Secondary surface (chart wraps, inline code, table hover) |
| `ink` | `#2a221a` | `oklch(22% 0.018 50)` | Primary body text — warm dark ink, never pure black |
| `ink-soft` | `#564a3e` | `oklch(35% 0.015 50)` | Secondary text emphasis (h3, strong-context) |
| `muted` | `#6b6055` | `oklch(48% 0.012 55)` | Asides, meta text, labels, table head |
| `faint` | `#beb4a3` | `oklch(72% 0.014 60)` | Hairline borders inside tables |
| `rule` | `#dfd3bd` | `oklch(85% 0.013 65)` | Visible rules under h2, header bottom, footer top |
| `accent` | `#a8323c` | `oklch(50% 0.155 28)` | Sparta-adjacent red, restrained ≤10% surface use |
| `accent-deep` | `#7d2329` | `oklch(38% 0.150 25)` | Emphasis text inside accent context |
| `accent-soft` | `#f4dad6` | `oklch(94% 0.045 30)` | Highlight wash for focus rows in tables |

The hex values in the frontmatter are pre-converted from the OKLCH canon so Stitch's linter doesn't warn. **OKLCH is the source of truth** — when adjusting, work in OKLCH (chroma low at lightness extremes, hue ~50–70° for paper neutrals, ~25–30° for accent) and re-convert.

### Cluster Palette (data viz only)

Eight tones in the warm-desaturated family — dust blue, sage, ochre, mauve, terracotta, eucalyptus, walnut, warm grey. No high-saturation primaries (rejects Tableau-default dashboards). Use cyclically by `cluster_id % 8`. The accent red is reserved for Sparta and never enters the cluster cycle.

## Typography

### The Font Pair

- **EB Garamond** — display + body. Garalde with personality; italic carries genuine weight (used for h3, subtitle, asides). Picked specifically because it is **not** on impeccable's reflex-reject list (Fraunces, Newsreader, Lora, Cormorant) and ships with the Czech diacritic coverage we need. Old-style figures are the default for prose so numbers sit inside the line.
- **Public Sans** — body sans. USWDS-commissioned humanist sans. Used for byline, tables, navigation, captions, labels — anywhere lining-tabular figures or low-emotion structure dominates. Picked because Inter (reflex-reject) was the first reach.
- **JetBrains Mono** — code identifiers, metric keys (`xg_per90`, `cards_per90`), API-shape names. Not used decoratively as a "this is technical" signal.

Loaded via Google Fonts CSS with `font-display: swap` so the cream background appears immediately and type fades in; no FOIT.

### Scale

Modular, ratio ≥1.25 between adjacent steps. Headings use `clamp()` for fluid responsiveness:

| Role | Size | Weight | Style | Line-height |
|---|---|---|---|---|
| `display` (h1) | `clamp(2rem, 5vw, 2.85rem)` | 500 | upright | 1.15 |
| `headline` (h2) | `clamp(1.45rem, 3vw, 1.85rem)` | 500 | upright | 1.2 |
| `title` (h3) | 1.3rem | 500 | **italic** | 1.25 |
| `label` (h4) | 1rem | 600 | uppercase 0.06em | inherit |
| `body` (p, li) | 18px | 400 | upright, oldstyle nums | 1.65 |
| `body-sans` (tables, byline) | 0.92rem | 400 | upright, lining tabular nums | 1.55 |
| `mono` | 0.82em (relative) | 400 | upright | inherit |

Body line length capped at ~65 ch via `article { max-width: 38rem }`; charts and tables get `.wide` (48rem) where they need horizontal room.

## Elevation

**Flat.** No drop shadows anywhere. Tonal layering via the cream → warm-paper → faint-border ladder does the same job in 1/3 the visual weight.

- Chart wraps and inline code chips: `warm-paper` background sat inside `cream-paper` page — the 2% lightness delta is enough to delineate without a card metaphor.
- Tables: hairline `faint` rules between rows, 1.5 px `ink` rule under `thead`. No outer box.
- Director TLDR: 2 px solid `accent` left rule, no background fill. The accent line is the elevation.

This is intentional. Shadows in a paper system read as Material-design transplant.

## Components

Token references use `{path}` syntax — see frontmatter.

### `director-tldr`
The opening salvo, written for the non-technical reader. Visual treatment: 2 px `accent` left border, no fill (paper-on-paper). Body type bumped to 1.08 rem (vs the default 18 px) and italic h2 in `accent-deep`. First paragraph receives a subtle drop cap (1.15 × `font-size`, weight 600) — *one* typographic flourish, never repeated elsewhere.

### `director-stamp`
The small uppercase label at the very top of director-tldr ("30 sekund · pro pana ředitele"). Public Sans, 0.7 rem, weight 600, letter-spacing 0.14 em, color `accent`.

### `table-cell` and `table-cell-focus`
Tables use Public Sans (body-sans typography), 0.88 rem, tabular lining figures. Default cell: hairline `faint` bottom border, hover background `warm-paper`. **Focus row** (Sparta's row in cluster tables, the recommended-spec row in multi-spec tables): `accent-soft` background, `accent-deep` text, weight 600. Hover override holds the focus styling.

### `chart-wrap`
Container for every inline SVG chart. `warm-paper` background, 1 px `faint` border, rounded `sm`, padding `clamp(0.5rem, 1.5vw, 1.25rem)`. The SVG inside is centered and constrained to `max-width: 100%`.

### `code-inline`
For metric keys (`xg_per90`), API shape names, and technical literals embedded in prose. JetBrains Mono at 0.82 em, `warm-paper` background, `ink-soft` color, 0.3 rem horizontal padding, 2 px rounding. Inline only — block code is not part of this system (no syntax highlighting needed).

### `byline-link`
Links in the byline row and footer use `accent` color with `accent-soft` 1 px underline. Hover lifts underline to full `accent`. Never wrapped in buttons; this is editorial linking, not a CTA.

### `tldr-bullets`
Lists drop `disc` markers in favor of a 0.5 rem horizontal `accent` rule rendered via `::before` pseudo-element. Honors impeccable's ban on side-stripe borders by being a *content marker*, not a *container accent*.

## Do's and Don'ts

### Do

- **Use cream as the base everywhere.** Sub-surfaces are warm-paper, never white. White only inside generated SVGs that have their own backdrop set.
- **Use accent sparingly.** Director left rule, focus rows in tables, Sparta highlight in charts, byline links, that's the budget. If you find yourself reaching for `accent` more than three times in a section, the section is over-decorated.
- **Italic for quieter hierarchy.** h3 is italic on purpose — it sits softer than upright h2 and invites reading. Asides and the director-tldr h2 also italic. Italic Garamond carries authority without shouting.
- **Old-style figures in prose, lining tabular in tables.** This is the warmth-vs-precision tradeoff in microtypography. Don't switch unilaterally.
- **Respect the prose column.** `article { max-width: 38rem }` is the reader-friendly default. Tables and charts may extend to `--maxw-wide` (48 rem); nothing extends beyond that.
- **Print stylesheet.** The director might print this. Strip the TOC, hide non-essential decoration, set hard-break inside sections.

### Don't

- **Don't introduce em dashes.** Impeccable shared ban. Czech equivalents are commas, colons, semicolons, or periods. The codebase passes a `grep -c '—' templates/report.html.j2` audit at 0.
- **Don't use `#fff` or `#000`.** Cream and ink, always.
- **Don't add shadows.** Tonal layering only.
- **Don't introduce a second display serif.** EB Garamond is the only one. A second adds noise without earning hierarchy.
- **Don't centre body text or stack centred cards.** Left-aligned, asymmetric, prose-shaped. Cards are reserved for chart wraps; no card grid anywhere.
- **Don't reach for Inter, Fraunces, Newsreader, Lora, Cormorant, Crimson, Playfair, IBM Plex, DM Sans, Outfit, Plus Jakarta, Instrument** — all reflex-reject. The pair (EB Garamond + Public Sans) is committed.
- **Don't recolor charts away from the cluster palette.** New chart? Reuse the eight tones cyclically.
- **Don't add CTAs.** This is a report, not a landing page. Links in the footer suffice. No "Get in touch" buttons, no testimonials, no email capture.
- **Don't use emoji in body copy.** None. Period.
