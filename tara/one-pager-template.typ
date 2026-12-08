#let accent = black
#set page(paper: "a4", margin: (x: 1.7cm, top: 1.35cm, bottom: 1.2cm))
#set text(font: ("Avenir LT Std", "Nimbus Sans"), size: 10.1pt, fill: black, lang: "en")
#set par(justify: false, leading: 0.6em, spacing: 0.7em)
#set heading(numbering: none)
#show heading.where(level: 2): it => block(above: 1.15em, below: 0.6em)[
  #text(size: 11.2pt, weight: "bold", fill: accent, it.body)
]
#set list(indent: 0.2em, body-indent: 0.5em, spacing: 0.6em, marker: ([•], [◦]))
#show link: set text(fill: accent)
#set figure(gap: 0.3em, numbering: none)
#show figure.caption: set text(size: 8.4pt)
#let horizontalrule = line(length: 100%, stroke: 0.5pt + accent)

#text(size: 16pt, weight: "bold")[$title$]
#v(-0.35em)
#line(length: 100%, stroke: 1pt + accent)
#v(-0.3em)
$body$

