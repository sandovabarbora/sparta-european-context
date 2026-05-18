# Product

## Register

brand

## Users

**Primární čtenář:** Tomáš Rosický — sportovní ředitel Sparty Praha, kariérní fotbalista (16 let v Arsenalu a Borussii Dortmund). Čte lidi, ne p-values. Otevírá email mezi tréninkem a zápasem; má 30 sekund na rozhodnutí, jestli pokračovat. Není data person, ale je decisive a respektuje hloubku, pokud mu ji někdo umí předestřít srozumitelně.

**Sekundární čtenář:** Klubový datový analytik — technický peer autorky. Otevře dokument po Rosického přeposlání ("podívej se na to"). Má hloubku v sportovní analytice, nepřekvapí ho AUC ani Bayesian credible intervals. Bude oceňovat poctivost o omezeních metody, podezíravost k overconfident claimům, a explicitnost o tom, kde data nestačí.

**Tertiární čtenář (externí):** Náhodný návštěvník GitHub repa nebo přes Twitter/LinkedIn link — sport-analytics komunita, journalisti, ostatní kluby, recruiteri. Pro ně to musí fungovat jako standalone portfolio piece — bez kontextu konzultačního pitche.

## Product Purpose

Jednostránkový analytický report, který:

1. **Pozicuje Spartu Praha** mezi ~45 evropskými kluby na základě veřejných stylových metrik (Atlas)
2. **Identifikuje konkrétní gap** vůči postupujícím klubům v CL ligové fázi (discriminator + predictor)
3. **Demonstruje rigorous econometric methodology** (bootstrap CI, permutační test, multi-spec s fixed effects)
4. **Vyúsťuje v profilové scout návrhy** vázané přímo na identifikovaný gap

**Co tento produkt NENÍ:** strategické doporučení, taktický audit, scouting shortlist k akci. Je to **metodologická demonstrace s konkrétní Spartou jako case study** — replikovatelná metoda na veřejných datech, otevřená MIT licencí.

**Výsledek úspěchu:** Rosický za 30 sekund pochopí hlavní claim, za 3 minuty kontext. Analytik za 30 minut má dost na to, aby buď akceptoval, nebo argumentoval s metodologií. Buď z toho vznikne další konverzace, nebo report zůstává poctivým portfolio piece.

## Brand Personality

**Sport-modern · institutional · decisive.** (Aktualizováno 2026-05-18 po explicitní volbě replikovat AC Sparta Praha brand identity.)

Hlas autora zůstává osobní, ale vizuální register je posunut: report má **vypadat jako klubový analytický materiál**, ne jako esej kolegy kolegovi. Tisková vrstva, kde decisive sports register potkává methodologickou poctivost. Sparta brand referencuje `sparta.cz`: bold display sans, sytá Sparta-red `#c0202b`, white background, charcoal text, modulární uppercase nadpisy.

Tento výběr vědomě překračuje původní anti-referenci "fan blog / sports media". Ospravedlnění: cílový čtenář (Rosický) sídlí uvnitř té vizuální kultury každý den. Klubový vizuál mu signalizuje "tohle bylo postaveno s respektem k vašemu prostředí", zatímco editorial-warm by mohlo působit jako vnější komentář.

Typografická volba: **Oswald** pro display nadpisy (kondenzovaný sport sans, NOT na impeccable reflex-reject), **Source Sans 3** pro body. Drop EB Garamond (předchozí editorial pivot). Mono zůstává JetBrains.

Color: **white background, near-black ink, syté Sparta-red akcentní pole** (button-level, ne pouze underline). Commited color strategy per impeccable: red carries ~25-40% surface coverage v hero blocích (director, focus rows, h2 underlines, sectional dividers).

Layout: **sport-card modular** s ostrými hranami (border-radius minimální), bold-uppercase labels, jersey-stripe accents na hero blocích. Reader column max-w 40rem (slightly wider for sans body).

Whitespace: pevně rytmovaný spacing scale (1 → 2 → 1.75 → 2.75 → 4.5 rem). Méně "breathing room", víc "tight typography rhythm".

## Anti-references

**Nejdůležitější ANTI:** LinkedIn motivational / corporate.

Co se musí vyhnout:
- Gradient backgrounds (žádné purple-to-blue corporate hero)
- Emoji bullets ("🎯 Key insight", "📊 Findings"), ŽÁDNÉ emoji v textu
- "Excited to share..." style openings
- "Trusted by..." / testimonials carousel
- Hero metric blok s velkým číslem a "growth!" tagem
- Stock photos smějících se lidí
- "Get in touch!" CTAs s gradient button
- LinkedIn-style "I'm pleased to announce" jazyk

**Také vyhnout:**
- Academic paper feeling (Times New Roman, justify text, abstract upfront, dense bibliography), máme rigor, ale ne akademický register
- Generic data dashboard (Plotly default modrýžlutý palette, hover popups, sidebar filtry, treemap chart-junk)
- ~~Fan blog~~ (klubové barvy zůstávají, viz pivot 2026-05-18; emocionální claims místo evidence se ale stále vyhýbáme)
- Tech-cool dark mode kompletně (jen director hero block je dark, zbytek light)
- SaaS-feature-grid layout (3 identické cards "Atlas / Scout / Methodology" s ikonkami)

**Per impeccable shared design law: ABSOLUTNÍ ZÁKAZ:**
- Side-stripe borders > 1px (`border-left: 3px ...` jako accent na card / note / callout — vyřešeno full top-borders, leading markers, background fills)
- Gradient text (`background-clip: text` na gradient)
- Glassmorphism default
- Hero-metric template (big number + small label + supporting stats)
- Identical card grids
- Modal as first thought
- Em dashes v copy (žádné `—`; používáme čárky, dvojtečky, středníky, tečky, závorky)

## Design Principles

1. **Čte to člověk, ne stroj.** Jazyk je první-osobní kde má smysl, žádný "the analysis demonstrates". Personality má cit pro to, kdy říct "to nás překvapilo" a kdy říct "AUC = 0,48". Obojí v tomtéž dokumentu, oddělené registry pro různé čtenáře.

2. **Tipografie nese váhu.** Toto není deck s charty — je to esej se vsazenými daty. Typografická hierarchie + rytmus whitespace dělají 70 % vizuální práce. Charty jsou důkazy, ne hero element.

3. **Pokora jako přidaná hodnota.** Každý overconfident claim oslabuje credibility. Honest CI [0.26, 0.96] silnější než vytuněný point estimate. Brief §2.1: "phrase 'opportunity' replaces 'problem' throughout" — platí.

4. **Nic generické.** Žádný section template ("Findings → Key Insights → Methodology → Limitations"). Sekce vyplývají z obsahu, ne ze šablony. Sparta-specific finding (cards +33%) je v textu uveden jako překvapení, ne jako bullet point.

5. **Single file, no JS.** Report je static HTML s inline SVG. Žádné framework dependencies, žádné CDN linky, žádné fonty z Google Fonts blokující render. Jeden file → GitHub Pages → live URL. Self-contained.

## Accessibility & Inclusion

- **WCAG AA contrast.** Akcent `#a8323c` proti krémovému background musí dosáhnout 4.5:1 pro text. Charcoal text na cream background totéž.
- **Reading order.** Tří-vrstvá struktura (30s / 3min / 30min) musí fungovat sériově od shora — ne side-by-side columns co matou screen readery.
- **Print-friendly.** Někdo si to může vytisknout do diskuse. Žádné absolute-positioned dekorace co se rozbijou v print CSS.
- **Czech diacritics správně.** Font stack musí pokrývat čs. znaky (ř, č, š, ť, ž, ý, á, í, é, ú, ů) bez fallbacku na divný stejnopis.
- **Mobile read.** Rosický to může otevřít na iPhonu. Single-column layout od narrow viewport. Charty musí být readable i v 360px width — ideálně horizontal scroll než nečitelný shrunk SVG.
