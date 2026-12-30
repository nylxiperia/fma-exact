// ============================================================================
// Academic Paper & Preprint Template (IBM Plex Quartet + Classic Academic Blue)
// Part of Tools/Design/paper — pairs with Tools/Design/paper/paper.mplstyle.
// Restored directly from the original PDT-Curve-Descent preprint design.
// Zero external @preview dependencies; copy alongside main.typ for self-contained
// arXiv / Zenodo builds.
//
// Visual Grammar:
//   - Palette: #1f4e79 accent, #1f2328 body ink, #424a53 secondary, #57606a muted,
//              #f6f8fa wash, #fcfdfe algorithm tint, #d0d7de hairline, #8c959f rule
//   - Title Block: centered Title / Author / Affiliation / Email · ORCID · Date
//   - Abstract:    rounded #f6f8fa wash + 0.5pt border, run-in bold blue "Abstract."
//   - Claims:      #f6f8fa wash + 2.4pt blue left bar + 0.5pt border, run-in header + italic body
//   - Algorithms:  #fcfdfe tint + 1.2pt/1.0pt blue top/bottom rules + 0.5pt side border
//   - Remarks:     unfilled block + 1.5pt gray left bar, run-in semibold slate title
//   - Proofs:      minimal left inset + italic "Proof." + right-aligned hollow QED square
//   - Tables:      8.4pt Sans, 0.9pt blue top, 0.5pt gray midrule, 0.45pt row hairlines
//   - Footer:      8pt muted Sans grid (short title on left, "Page X of Y" on right)
// ============================================================================

#let _palettes = (
  classic: (
    accent: rgb("#1f4e79"),        // Classic deep academic blue
    ink: rgb("#1f2328"),           // Primary dark charcoal ink
    ink-secondary: rgb("#424a53"), // Affiliations, remark titles, H3
    ink-muted: rgb("#57606a"),     // Footer, email/ORCID/date metadata, keywords
    surface: rgb("#f6f8fa"),       // Soft neutral wash for Abstract, Claims, Code
    alg-surface: rgb("#fcfdfe"),   // Near-white subtle tint for Algorithms
    border: rgb("#d0d7de"),        // Hairline box borders & table row bottom rules
    rule-mid: rgb("#8c959f"),      // Table header midrule & remark left bar
  ),
  monochrome: (
    accent: rgb("#1f2328"),
    ink: rgb("#1f2328"),
    ink-secondary: rgb("#424a53"),
    ink-muted: rgb("#57606a"),
    surface: rgb("#f6f6f7"),
    alg-surface: rgb("#fcfcfd"),
    border: rgb("#d4d4d8"),
    rule-mid: rgb("#8c959f"),
  ),
)

#let _paper-theme = state("paper-theme", "classic")
#let _paper-lang = state("paper-lang", "en")
#let _paper-sec-numbering = state("paper-sec-numbering", false)

#let _get-palette(theme) = _palettes.at(theme, default: _palettes.classic)

#let _sans-fonts(lang) = if lang == "zh" {
  ("IBM Plex Sans", "Sarasa Gothic SC", "Noto Sans SC", "Arial")
} else {
  ("IBM Plex Sans", "Arial")
}

#let _serif-fonts(lang) = if lang == "zh" {
  ("IBM Plex Serif", "Noto Serif SC", "Libertinus Serif", "Times New Roman", "SimSun")
} else {
  ("IBM Plex Serif", "Libertinus Serif", "Times New Roman")
}

#let _mono-fonts = ("IBM Plex Mono", "DejaVu Sans Mono", "Consolas")

#let _labels(lang) = if lang == "zh" {
  (
    abstract: "摘要",
    keywords: "关键词",
    theorem: "定理",
    lemma: "引理",
    proposition: "命题",
    corollary: "推论",
    definition: "定义",
    assumption: "假设",
    algorithm: "算法",
    remark: "注",
    example: "例",
    callout: "注",
    proof: "证明",
    input: "输入",
    output: "输出",
    figure: "图",
    table: "表",
  )
} else {
  (
    abstract: "Abstract",
    keywords: "Keywords",
    theorem: "Theorem",
    lemma: "Lemma",
    proposition: "Proposition",
    corollary: "Corollary",
    definition: "Definition",
    assumption: "Assumption",
    algorithm: "Algorithm",
    remark: "Remark",
    example: "Example",
    callout: "Note",
    proof: "Proof",
    input: "Input",
    output: "Output",
    figure: "Figure",
    table: "Table",
  )
}

#let _format-date(date, lang) = {
  if date == none {
    none
  } else if type(date) == datetime {
    if lang == "zh" {
      date.display("[year]年[month padding:none]月[day padding:none]日")
    } else {
      date.display("[month repr:long] [day padding:none], [year]")
    }
  } else {
    date
  }
}

// ----------------------------------------------------------------------------
// Theorem-like Environments
// ----------------------------------------------------------------------------

#let _thm-counter-num(sec-num) = (n) => {
  if sec-num {
    let h = counter(heading).get()
    if h.len() > 0 { str(h.first()) + "." + str(n) } else { str(n) }
  } else {
    str(n)
  }
}

#let _render-thmbox(p, sans, lang, head, title, italic-body, breakable, body, above: 0.85em, below: 0.75em) = {
  let header-content = if title != none {
    if lang == "zh" {
      [#head（#title）。]
    } else {
      [#head (#title).]
    }
  } else {
    if lang == "zh" {
      [#head。]
    } else {
      [#head.]
    }
  }
  block(
    width: 100%,
    above: above,
    below: below,
    inset: (x: 10pt, y: 7pt),
    radius: 2pt,
    fill: p.surface,
    stroke: (left: 2.4pt + p.accent, rest: 0.5pt + p.border),
    breakable: breakable,
  )[
    #text(font: sans, weight: "bold", fill: p.accent)[#header-content]#if lang != "zh" [ ]#if italic-body and lang != "zh" { emph(body) } else { body }
  ]
}

#let _render-env(
  kind,
  label-key,
  title: none,
  number: auto,
  breakable: false,
  italic-body: true,
  body,
) = {
  let num-fn = if number == none {
    none
  } else if number == auto {
    (n) => {
      if _paper-sec-numbering.get() {
        let h = counter(heading).get()
        if h.len() > 0 { str(h.first()) + "." + str(n) } else { str(n) }
      } else {
        str(n)
      }
    }
  } else {
    (_) => str(number)
  }

  figure(
    kind: kind,
    numbering: num-fn,
    outlined: false,
    caption: none,
    context {
      let p = _get-palette(_paper-theme.get())
      let lang = _paper-lang.get()
      let sans = _sans-fonts(lang)
      let lbl = _labels(lang)
      let supplement = lbl.at(label-key)
      let num-str = if number == none {
        none
      } else if number == auto {
        let n = counter(figure.where(kind: kind)).get().first()
        _thm-counter-num(_paper-sec-numbering.get())(n)
      } else {
        str(number)
      }
      let head-label = if num-str != none { supplement + " " + num-str } else { supplement }
      set align(left)
      _render-thmbox(p, sans, lang, head-label, title, italic-body, breakable, body, above: 0pt, below: 0pt)
    },
  )
}

// Auto-numbered theorem-like environments
#let theorem(title: none, number: auto, breakable: false, body) = _render-env(
  "paper-theorem", "theorem", title: title, number: number, breakable: breakable, italic-body: true, body,
)

#let lemma(title: none, number: auto, breakable: false, body) = _render-env(
  "paper-lemma", "lemma", title: title, number: number, breakable: breakable, italic-body: true, body,
)

#let proposition(title: none, number: auto, breakable: false, body) = _render-env(
  "paper-proposition", "proposition", title: title, number: number, breakable: breakable, italic-body: true, body,
)

#let corollary(title: none, number: auto, breakable: false, body) = _render-env(
  "paper-corollary", "corollary", title: title, number: number, breakable: breakable, italic-body: true, body,
)

#let definition(title: none, number: auto, breakable: false, body) = _render-env(
  "paper-definition", "definition", title: title, number: number, breakable: breakable, italic-body: false, body,
)

#let assumption(title: none, number: auto, breakable: false, body) = _render-env(
  "paper-assumption", "assumption", title: title, number: number, breakable: breakable, italic-body: false, body,
)

/// Direct free-form theorem box matching the original signature:
///   #thmbox("Theorem 1", "Title", breakable: false)[...]
/// Also supports omitting title (`#thmbox("Theorem 1")[...]`) or named `title: ...`.
#let thmbox(kind, ..args) = {
  let pos = args.pos()
  let named = args.named()
  let breakable = named.at("breakable", default: false)
  let italic-body = named.at("italic", default: true)
  let title = if pos.len() >= 2 { pos.at(0) } else { named.at("title", default: none) }
  let body = if pos.len() >= 2 { pos.at(1) } else { pos.at(0) }
  context {
    let p = _get-palette(_paper-theme.get())
    let lang = _paper-lang.get()
    let sans = _sans-fonts(lang)
    _render-thmbox(p, sans, lang, kind, title, italic-body, breakable, body)
  }
}

// ----------------------------------------------------------------------------
// Algorithm Box & Auto-Numbered Algorithm
// ----------------------------------------------------------------------------

/// Direct algorithm box matching the original signature:
///   #algbox("Algorithm 1: Title", breakable: false)[...]
#let algbox(title, breakable: false, body) = context {
  let p = _get-palette(_paper-theme.get())
  let lang = _paper-lang.get()
  let sans = _sans-fonts(lang)
  block(
    width: 100%,
    above: 0.85em,
    below: 0.85em,
    inset: (x: 10pt, y: 7.5pt),
    radius: 2pt,
    fill: p.alg-surface,
    stroke: (top: 1.2pt + p.accent, bottom: 1.0pt + p.accent, rest: 0.5pt + p.border),
    breakable: breakable,
  )[
    #block(above: 0pt, below: 0.65em, sticky: true)[
      #set par(justify: false)
      #text(font: sans, weight: "bold", size: 9.4pt, fill: p.accent)[#title]
    ]
    #set text(size: 9.2pt)
    #body
  ]
}

/// Auto-numbered algorithm using the exact `algbox` visual style.
#let algorithm(
  title,
  input: none,
  output: none,
  number: auto,
  breakable: false,
  body,
) = {
  let num-fn = if number == none {
    none
  } else if number == auto {
    (n) => str(n)
  } else {
    (_) => str(number)
  }

  figure(
    kind: "paper-algorithm",
    numbering: num-fn,
    outlined: false,
    caption: none,
    context {
      let p = _get-palette(_paper-theme.get())
      let lang = _paper-lang.get()
      let sans = _sans-fonts(lang)
      let lbl = _labels(lang)
      let num-str = if number == none {
        none
      } else if number == auto {
        str(counter(figure.where(kind: "paper-algorithm")).get().first())
      } else {
        str(number)
      }
      let head-label = if num-str != none { lbl.algorithm + " " + num-str } else { lbl.algorithm }
      let full-title = if lang == "zh" {
        [#head-label：#title]
      } else {
        [#head-label: #title]
      }
      let colon = if lang == "zh" [：] else [:]

      set align(left)
      block(
        width: 100%,
        above: 0pt,
        below: 0pt,
        inset: (x: 10pt, y: 7.5pt),
        radius: 2pt,
        fill: p.alg-surface,
        stroke: (top: 1.2pt + p.accent, bottom: 1.0pt + p.accent, rest: 0.5pt + p.border),
        breakable: breakable,
      )[
        #block(above: 0pt, below: if input != none or output != none { 0.45em } else { 0.65em }, sticky: true)[
          #set par(justify: false)
          #block(above: 0pt, below: if input != none or output != none { 0.45em } else { 0pt })[
            #text(font: sans, weight: "bold", size: 9.4pt, fill: p.accent)[#full-title]
          ]
          #if input != none or output != none [
            #set text(size: 9.2pt)
            #if input != none [*#lbl.input#colon* #input#if output != none [ \ ]]#if output != none [*#lbl.output#colon* #output]
          ]
        ]
        #set text(size: 9.2pt)
        #body
      ]
    },
  )
}

// ----------------------------------------------------------------------------
// Proof, Remark, Example, Callout
// ----------------------------------------------------------------------------

/// Manual QED square for proofs ending in a display equation (`proof(qed: false)`).
#let qed = { h(1fr); box($square.stroked$) }

#let proof(title: auto, qed: true, body) = context {
  let lang = _paper-lang.get()
  let lbl = _labels(lang)
  let resolved-title = if title == auto {
    if lang == "zh" [#lbl.proof。] else [#lbl.proof.]
  } else {
    title
  }
  block(
    width: 100%,
    above: 0.35em,
    below: 0.85em,
    inset: (left: 2pt),
    breakable: true,
  )[
    #if lang == "zh" and title == auto {
      text(weight: "semibold")[#resolved-title]
    } else {
      emph(resolved-title)
    }#if lang != "zh" [ ]#body#if qed { [ #h(1fr) $square.stroked$ ] }
  ]
}

#let _render-note(default-key, args) = {
  let pos = args.pos()
  let named = args.named()
  let breakable = named.at("breakable", default: true)
  let title = if pos.len() >= 2 { pos.at(0) } else { named.at("title", default: auto) }
  let body = if pos.len() >= 2 { pos.at(1) } else { pos.at(0) }
  context {
    let p = _get-palette(_paper-theme.get())
    let lang = _paper-lang.get()
    let sans = _sans-fonts(lang)
    let lbl = _labels(lang)
    let heading-text = if title == auto { lbl.at(default-key) } else { title }
    block(
      width: 100%,
      above: 0.5em,
      below: 0.75em,
      inset: (left: 8pt, y: 2pt),
      stroke: (left: 1.5pt + p.rule-mid),
      breakable: breakable,
    )[
      #if heading-text != none {
        text(font: sans, weight: "semibold", fill: p.ink-secondary)[#heading-text#if lang == "zh" [。] else [.]]
        if lang != "zh" [ ]
      }#body
    ]
  }
}

/// Remark with gray left bar — matches original `#remark("Title")[...]` and `#remark[...]`.
#let remark(..args) = _render-note("remark", args)

/// Example with the same restrained left-bar note style.
#let example(..args) = _render-note("example", args)

/// Callout alias using the same restrained left-bar note style.
#let callout(..args) = _render-note("callout", args)

// ----------------------------------------------------------------------------
// Main Paper Show-Rule Wrapper
// ----------------------------------------------------------------------------

#let paper(
  title: none,
  short-title: none,
  doc-title: auto,
  authors: (),
  date: none,
  abstract: none,
  keywords: (),
  theme: "classic",
  lang: "en",
  paper-size: "a4",
  margin: auto,
  section-numbered-theorems: false,
  body,
) = {
  let p = _get-palette(theme)
  let sans = _sans-fonts(lang)
  let serif = _serif-fonts(lang)
  let lbl = _labels(lang)
  let resolved-margin = if margin == auto {
    if paper-size == "us-letter" {
      (x: 0.87in, y: 0.83in)
    } else {
      (x: 22mm, y: 21mm)
    }
  } else {
    margin
  }

  _paper-theme.update(theme)
  _paper-lang.update(lang)
  _paper-sec-numbering.update(section-numbered-theorems)

  let meta-title = if doc-title != auto {
    doc-title
  } else if title != none {
    title
  } else {
    ""
  }
  let meta-authors = authors
    .map(a => if type(a) == dictionary { a.at("name", default: "") } else if type(a) == str { a } else { "" })
    .filter(s => s != "")
  let meta-date = if type(date) == datetime { date } else { auto }

  set document(
    title: meta-title,
    author: meta-authors,
    date: meta-date,
  )

  let running-left = if short-title != none { short-title } else { [] }

  set page(
    paper: paper-size,
    margin: resolved-margin,
    numbering: "1",
    footer: context [
      #set text(font: sans, size: 8pt, fill: p.ink-muted)
      #grid(
        columns: (1fr, auto),
        [#running-left],
        if lang == "zh" [
          第 #counter(page).display() 页 / 共 #counter(page).final().first() 页
        ] else [
          Page #counter(page).display() of #counter(page).final().first()
        ],
      )
    ],
  )

  // IBM Plex Quartet (Serif body, Math equations, Sans headings/tables, Mono code)
  set text(
    font: serif,
    size: 10pt,
    fill: p.ink,
    lang: lang,
  )
  show math.equation: set text(font: ("IBM Plex Math", "New Computer Modern Math"))
  show raw: set text(font: _mono-fonts, size: 8.5pt)
  show raw.where(block: true): it => block(
    width: 100%,
    fill: p.surface,
    radius: 2pt,
    stroke: 0.5pt + p.border,
    inset: (x: 10pt, y: 7pt),
  )[
    #set par(justify: false)
    #it
  ]
  set par(justify: true, leading: 0.58em)
  set heading(numbering: "1.1")
  set math.equation(numbering: "(1)")

  // Headings (exact PDT-Curve-Descent sizing, color, and spacing + sticky orphan guard)
  show heading.where(level: 1): it => {
    if section-numbered-theorems {
      for k in ("paper-theorem", "paper-lemma", "paper-proposition", "paper-corollary", "paper-definition", "paper-assumption") {
        counter(figure.where(kind: k)).update(0)
      }
    }
    block(above: 1.0em, below: 0.35em, sticky: true)[
      #set par(justify: false)
      #text(font: sans, size: 11.8pt, weight: "bold", fill: p.accent, it)
    ]
  }
  show heading.where(level: 2): it => {
    block(above: 0.75em, below: 0.25em, sticky: true)[
      #set par(justify: false)
      #text(font: sans, size: 10.2pt, weight: "semibold", fill: p.ink, it)
    ]
  }
  show heading.where(level: 3): it => {
    block(above: 0.55em, below: 0.2em, sticky: true)[
      #set par(justify: false)
      #text(font: sans, size: 9.6pt, weight: "semibold", fill: p.ink-secondary, it)
    ]
  }

  // Tables (exact PDT-Curve-Descent horizontal rules and Sans 8.4pt styling)
  show table: set text(font: sans, size: 8.4pt)
  show table: set par(justify: false)
  set table(
    stroke: (_, y) => (
      top: if y == 0 { 0.9pt + p.accent } else if y == 1 { 0.5pt + p.rule-mid } else { 0pt },
      bottom: 0.45pt + p.border,
    ),
    inset: (x: 6pt, y: 4.5pt),
  )

  // Links and cross-references
  show link: set text(fill: p.accent)
  show ref: set text(fill: p.accent)

  // Localized figure supplements (for zh; en uses Typst defaults / matching labels)
  show figure.where(kind: image): set figure(supplement: lbl.figure)
  show figure.where(kind: table): set figure(supplement: lbl.table)
  show figure.where(kind: "paper-theorem"): set figure(supplement: lbl.theorem)
  show figure.where(kind: "paper-lemma"): set figure(supplement: lbl.lemma)
  show figure.where(kind: "paper-proposition"): set figure(supplement: lbl.proposition)
  show figure.where(kind: "paper-corollary"): set figure(supplement: lbl.corollary)
  show figure.where(kind: "paper-definition"): set figure(supplement: lbl.definition)
  show figure.where(kind: "paper-assumption"): set figure(supplement: lbl.assumption)
  show figure.where(kind: "paper-algorithm"): set figure(supplement: lbl.algorithm)

  // Unwrap custom theorem/algorithm figures with exact block margins & breakability
  // (Must be top-level show rules, never inside a `for` block whose scope would discard them.)
  let _unwrap-claim(it) = block(width: 100%, above: 0.85em, below: 0.75em, breakable: true, it.body)
  show figure.where(kind: "paper-theorem"): _unwrap-claim
  show figure.where(kind: "paper-lemma"): _unwrap-claim
  show figure.where(kind: "paper-proposition"): _unwrap-claim
  show figure.where(kind: "paper-corollary"): _unwrap-claim
  show figure.where(kind: "paper-definition"): _unwrap-claim
  show figure.where(kind: "paper-assumption"): _unwrap-claim
  show figure.where(kind: "paper-algorithm"): it => block(
    width: 100%,
    above: 0.85em,
    below: 0.85em,
    breakable: true,
    it.body,
  )

  // ---- Title Block (exact PDT-Curve-Descent centered layout) ----
  if title != none {
    let affils = authors
      .filter(a => type(a) == dictionary and a.at("affiliation", default: none) != none)
      .map(a => a.affiliation)
      .dedup()
    let multi-affil = affils.len() > 1

    let contact-lines = ()
    for a in authors {
      if type(a) == dictionary {
        let email = a.at("email", default: none)
        let orcid = a.at("orcid", default: none)
        let parts = ()
        if email != none {
          parts.push(raw(email))
        }
        if orcid != none {
          parts.push([ORCID: #link("https://orcid.org/" + orcid)[#orcid]])
        }
        if parts.len() > 0 {
          contact-lines.push((name: a.at("name", default: none), parts: parts))
        }
      }
    }
    let formatted-date = _format-date(date, lang)

    align(center)[
      #set text(font: sans, hyphenate: false)
      #set par(justify: false)
      #text(size: 12.6pt, weight: "bold", fill: p.ink)[#title]
      #if authors.len() > 0 {
        v(0.7em)
        let author-items = authors.map(a => {
          if type(a) == dictionary {
            let name = a.at("name", default: "")
            let affil = a.at("affiliation", default: none)
            if multi-affil and affil != none {
              let idx = affils.position(x => x == affil)
              [#name#super[#(idx + 1)]]
            } else {
              [#name]
            }
          } else {
            [#a]
          }
        })
        text(size: 10.6pt, weight: "medium", fill: p.ink)[#author-items.join([, ])]

        if affils.len() > 0 {
          v(0.2em)
          let affil-items = if multi-affil {
            affils.enumerate().map(((i, af)) => [#super[#(i + 1)]#af])
          } else {
            affils.map(af => [#af])
          }
          text(size: 9.0pt, fill: p.ink-secondary)[#affil-items.join([#h(0.9em)])]
        }
      }
      #if contact-lines.len() <= 1 {
        let meta-items = if contact-lines.len() == 1 { contact-lines.first().parts } else { () }
        if formatted-date != none {
          meta-items.push(formatted-date)
        }
        if meta-items.len() > 0 {
          v(0.15em)
          text(size: 8.6pt, fill: p.ink-muted)[#meta-items.join([#h(0.8em) · #h(0.8em)])]
        }
      } else {
        v(0.2em)
        text(size: 8.6pt, fill: p.ink-muted)[
          #for c in contact-lines [
            #if c.name != none [#c.name: ]#c.parts.join([#h(0.8em) · #h(0.8em)]) \
          ]
          #if formatted-date != none [#formatted-date]
        ]
      }
    ]
  }

  // ---- Abstract Box (exact PDT-Curve-Descent rounded wash + run-in header) ----
  if abstract != none {
    v(0.65em)
    block(
      width: 100%,
      inset: (x: 11pt, y: 8.5pt),
      radius: 2pt,
      fill: p.surface,
      stroke: 0.5pt + p.border,
    )[
      #text(font: sans, weight: "bold", size: 9.2pt, fill: p.accent)[#lbl.abstract#if lang == "zh" [。] else [.]]#if lang != "zh" [ ]#text(size: 9.2pt, abstract)
    ]
    if keywords.len() > 0 {
      block(width: 100%, above: 0.45em, below: 0.6em, inset: (x: 2pt))[
        #set par(justify: false)
        #set text(font: sans, size: 8.2pt, fill: p.ink-muted)
        #text(weight: "semibold", fill: p.ink-secondary)[#lbl.keywords#if lang == "zh" [：] else [:]]#if lang != "zh" [ ]#keywords.join([ · ])
      ]
    }
  }

  body
}
