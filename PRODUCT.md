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

**Warm · personal · trustworthy.**

Hlas autora je přítomný, ne neutrální. Text říká "naše analýza" a "doporučujeme", ne "the analysis suggests" — ale s sebevědomou pokorou, ne fanouškovským nadšením. Je to **dopis kolegy kolegovi**, ne deliverable z agentury. První osoba se použije tam, kde má smysl ("Pokud byste chtěl o metodice diskutovat, rád se sejdeme"), ale nezneužije se na ego show.

Typografická volba: **friendly serif pro nadpisy** (Source Serif, Lora, Newsreader — NE Times, NE Georgia "neutrální default"). Body sans-serif nebo humanistický sans (Inter, Source Sans). Tato kombinace nese editorial váhu bez akademického chladu.

Color: **teplé neutrály**, ne stark white/charcoal. Background krémový/sepia. Akcent zůstává sparta-červená `#a8323c`, ale použitá restraintně. Inkousty mírně teplé (nenulová chroma směrem k oranžové).

Whitespace: **velkorysý**. Reader-friendly column width (max 65ch). Sekce mají dostatek pauzy.

## Anti-references

**Nejdůležitější ANTI:** LinkedIn motivational / corporate.

Co se musí vyhnout:
- Gradient backgrounds (žádné purple-to-blue corporate hero)
- Emoji bullets ("🎯 Key insight", "📊 Findings") — ŽÁDNÉ emoji v textu
- "Excited to share..." style openings
- "Trusted by..." / testimonials carousel
- Hero metric blok s velkým číslem a "growth!" tagem
- Cards-everywhere syndrom
- Stock photos smějících se lidí
- "Get in touch!" CTAs s gradient button
- LinkedIn-style "I'm pleased to announce" jazyk

**Také vyhnout:**
- Academic paper feeling (Times New Roman, justify text, abstract upfront, dense bibliography) — máme rigor, ale ne akademický register
- Generic data dashboard (Plotly default modrýžlutý palette, hover popups, sidebar filtry, treemap chart-junk)
- Fan blog (klubové barvy do fáze fanouškovského kostýmu, emocionální claims místo evidence)
- Tech-cool dark mode (žádné #0a0a0a backgrounds s neon green hover states)
- SaaS-feature-grid layout (3 identické cards "Atlas / Scout / Methodology" s ikonkami)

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
