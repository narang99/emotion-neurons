#set page(paper: "a4", margin: (x: 1.25cm, top: 1.1cm, bottom: 1.0cm))
#set text(font: ("Avenir LT Std", "Nimbus Sans"), size: 8.7pt, fill: black, lang: "en")
#set par(justify: false, leading: 0.5em, spacing: 0.6em)
#set heading(numbering: none)
#show heading: set block(above: 0.85em, below: 0.5em)
#show heading.where(level: 2): it => block(width: 100%, stroke: (bottom: 0.8pt + rgb("#1F4E8C")), inset: (bottom: 2.5pt))[
  #text(size: 11pt, weight: "bold", it.body)
]
#show link: it => underline(it)
#show raw: set text(size: 0.92em)
#set list(indent: 0.1em, body-indent: 0.45em, spacing: 0.5em, marker: text(fill: rgb("#1F4E8C"))[•])
#set enum(indent: 0.1em, body-indent: 0.45em, spacing: 0.55em)
#set figure(gap: 0.3em)
#show figure: set block(above: 0.5em, below: 0.5em)
#show figure.caption: set text(size: 8pt, fill: black)
#set image(width: 100%)
#let horizontalrule = line(length: 100%, stroke: 0.4pt)

#text(size: 23pt, weight: "bold")[$title$]
#h(1fr)
#text(size: 8pt, fill: black)[TARA fellowship final project · model: Qwen3-8B]
#v(-0.35em)
#block(width: 100%, fill: rgb("#E6EDF4"), inset: 7pt, radius: 3pt)[
  #text(size: 11.2pt, weight: "bold")[$subtitle$]
]
#v(-0.2em)
#columns(2, gutter: 0.7cm)[
$body$
]
