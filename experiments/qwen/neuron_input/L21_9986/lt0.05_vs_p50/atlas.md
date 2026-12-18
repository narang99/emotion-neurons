# Atlas: the MLP units that write mlp L21 #9986's lt0.05 − p50 input

- Text: WikiText-2, 800 chunks of 256 tokens. Units in their greedy order.
- lt0.05: 101 tokens. p50: 4087 tokens.
- Δā: a unit's mean over the high group minus its mean over the low group. It scales the unit's part.
- Percentile: the share of WikiText tokens below the value.
- Examples: the token in [[ ]], with the 15 tokens before it. ⏎ is a newline.

## mlp L21 #9986 itself: its lt0.05 tokens

| activation | pct | text |
|---|---|---|
| -1.086 | p0.02 |  no pressure on Trescothick to take part in the tournament , and[[ that]] the county would |
| -0.867 | p0.03 |  different scene and time , without[[ breaking]] the continuity of |
| -0.984 | p0.02 |  Convention on Human Rights - the right to privacy . He believes that filming must[[ be]] a " proportion |
| -0.820 | p0.03 |  term sequence : " the whole region is fearful " ; historical accounts , although[[ not]] precise , suggest |
| -3.953 | p0.00 |  . I have some good friends and their families there , and of course I[[ would]] not want any |
| -8.250 | p0.00 |  have some good friends and their families there , and of course I would not[[ want]] any of them |
| -2.469 | p0.01 |  good friends and their families there , and of course I would not want any[[ of]] them to be |
| -3.234 | p0.00 |  aggressors against the civil community entrusted to their responsibility . ⏎ The Church requires[[ all]] to pray and |
| -1.914 | p0.01 | ors against the civil community entrusted to their responsibility . ⏎ The Church requires all[[ to]] pray and work |
| -2.891 | p0.00 |  entrusted to their responsibility . ⏎ The Church requires all to pray and work to[[ prevent]] unjust wars , |
| -0.770 | p0.04 |  ⏎ The diagnosis and classification of AML can be challenging , and should be[[ performed]] by a qualified |
| -0.801 | p0.04 |  @-@ kun ! would be difficult . ⏎ Starting in 20[[0]]9 , Eg |

## Units

| unit | Δā | high mean (pct) | low mean (pct) | median pct over high |
|---|---|---|---|---|
| mlp L20 #3675 | +0.390 | +0.379 (p99.53) | -0.011 (p48.00) | p84.82 |
| mlp L10 #7626 | +0.386 | +0.400 (p97.66) | +0.014 (p60.57) | p92.78 |
| mlp L20 #5809 | +0.375 | +0.523 (p79.85) | +0.147 (p54.97) | p83.66 |
| mlp L16 #7500 | +0.406 | +0.411 (p99.68) | +0.005 (p51.85) | p95.37 |
| mlp L19 #6368 | +0.290 | +0.262 (p98.75) | -0.028 (p45.68) | p90.16 |
| mlp L20 #6887 | -0.332 | -0.324 (p0.59) | +0.008 (p50.93) | p22.76 |
| mlp L18 #10301 | +0.291 | +0.395 (p66.46) | +0.105 (p41.52) | p74.86 |
| mlp L18 #771 | +0.256 | +0.227 (p79.89) | -0.029 (p45.70) | p64.63 |
| mlp L14 #4943 | -0.348 | -0.351 (p0.34) | -0.003 (p49.18) | p23.24 |
| mlp L16 #7192 | -0.289 | -0.288 (p0.65) | +0.001 (p52.16) | p49.58 |
| mlp L19 #2281 | -0.242 | -0.246 (p1.31) | -0.004 (p47.84) | p34.14 |
| mlp L12 #1731 | -0.465 | -0.410 (p0.95) | +0.055 (p52.45) | p37.91 |
| mlp L17 #9702 | -0.263 | -0.267 (p0.98) | -0.004 (p46.43) | p30.32 |
| mlp L14 #8714 | -0.319 | -0.321 (p0.58) | -0.002 (p48.10) | p41.98 |

### mlp L20 #3675

- WikiText quantiles: p0.05 -0.637, p1 -0.279, p3 -0.212, p50 -0.007, p97 +0.212, p99 +0.299, p99.95 +1.244.
- Mean over lt0.05: +0.379, at p99.53.
- Mean over p50: -0.011, at p48.00. Δā +0.390.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p99.47 to p99.57):

| activation | pct | text |
|---|---|---|
| +0.395 | p99.57 |  three strong German formation surrounded the Canadian positions at Villa Rogatti , rendering further[[ exploitation]] of the bridge |
| +0.375 | p99.51 |  The 766th was not reinforced ; North Korean planners intended it[[ to]] move unseen around |
| +0.387 | p99.55 |  while weak steering currents resulted in little movement of the cyclone . Partially[[ due]] to the presence |
| +0.381 | p99.53 |  impact they have on their environment . Accordingly , astronomers often group stars by their[[ mass]] : ⏎ Very |
| +0.379 | p99.52 |  amphibious operations , but were severely under @-@ gun[[ned]] , especially in |
| +0.381 | p99.53 |  the very hand that terrorizes it " , yet she also condemns those[[ institutions]] that exploits the |
| +0.385 | p99.54 |  researchers working on the Speech Understanding Research program at CMU and canceled an annual[[ grant]] of three million |
| +0.369 | p99.48 | juna in Super ( 2005 ) . While reworking[[ the]] script , Jag |
| +0.383 | p99.54 |  but that thick deck armour would be required to defeat AP bombs . This led[[ to]] the decision to |
| +0.377 | p99.52 |  ⏎ Proper discipline for children while being careful not to provoke them . ⏎ "[[ Avoid]]ing |
| +0.383 | p99.54 | sselskab , that owned 51 % of the travel agency[[ Bennett]] Reiseb |
| +0.379 | p99.52 | givings " . The anonymous reviewer for The Bradford Observer considered that "[[ the]] information afforded ... |

The lt0.05 tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.984 | p100.00 |  and that " all genuine patri[[ots]] " would be |
| +2.641 | p99.99 |  I have some good friends and their families there , and of course I would[[ not]] want any of |
| +2.578 | p99.99 |  have some good friends and their families there , and of course I would not[[ want]] any of them |
| +2.438 | p99.99 |  monkeys and talk like imbeciles . " Responding that it was committed[[ to]] letting its " |
| +2.344 | p99.99 |  Nixon appeared on Meet the Press , explaining that he would cooperate completely with Johnson[[ ,]] phoning the |
| +2.266 | p99.99 | 3 , Torres acknowledged his struggles at Chelsea , saying : " I want to[[ do]] the things I |
| +2.031 | p99.98 |  Rockefeller began to be viewed more as a candidate , articulating that while not[[ wishing]] to split the |
| +1.562 | p99.97 |  " stress @-@ related illness " . Brian Rose stressed that there was[[ no]] pressure on T |
| +1.523 | p99.97 | s what I should have done in the first place ... I don 't[[ say]] this much but |
| +1.492 | p99.97 |  and their families there , and of course I would not want any of them[[ to]] be hurt . |
| +1.445 | p99.96 |  protect him , inadvertently electrocuting Liu Kang , much to Raiden '[[s]] horror . Rush |
| +1.438 | p99.96 |  we have to be honest about that . While the rest of the world wants[[ peace]] , Europe wants |

### mlp L10 #7626

- WikiText quantiles: p0.05 -0.938, p1 -0.375, p3 -0.222, p50 +0.002, p97 +0.314, p99 +0.750, p99.95 +2.269.
- Mean over lt0.05: +0.400, at p97.66.
- Mean over p50: +0.014, at p60.57. Δā +0.386.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p97.61 to p97.70):

| activation | pct | text |
|---|---|---|
| +0.398 | p97.65 |  war drag on , the Jin decided to create Da Qi ( the " Great[[ Qi]] " ) , |
| +0.400 | p97.66 |  for his debut solo EP Crazy from the Heat and album Eat ' Em and[[ Smile]] . Jackson ' |
| +0.396 | p97.64 |  officer Garry Bell testified that Abu @-@ Jamal confessed in the hospital[[ by]] saying , " |
| +0.398 | p97.65 |  that Abu @-@ Jamal confessed in the hospital by saying , " I[[ shot]] the motherf |
| +0.400 | p97.66 |  Liverpool manager Gérard Houllier stated that this was a Camero[[onian]] grass @- |
| +0.404 | p97.69 |  AI projects was hard to find . ⏎ Hans Moravec blamed the crisis on[[ the]] unrealistic predictions of |
| +0.400 | p97.66 | 0s , a few years after her retirement , observing that she " still[[ weighs]] 10 |
| +0.402 | p97.68 |  in the southern half of the North Sea due to the overwhelming risk from mines[[ and]] U @- |
| +0.400 | p97.66 |  Nevesinje , and in early June , another 140[[ Ser]]bs had been |
| +0.398 | p97.65 |  on the voyage , wrote that Magadoxo ( Mogadishu )[[ was]] controlled by Mo |
| +0.393 | p97.61 |  pop style and was written in a " cute " image in mind , while[[ black]] is the color |
| +0.406 | p97.70 |  , Mac . I know . You 've seen a lot of people die[[ .]] But you had |

The lt0.05 tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.797 | p99.97 |  to take part in the tournament , and that the county would do everything possible[[ to]] support him . |
| +2.766 | p99.97 | thick to take part in the tournament , and that the county would do[[ everything]] possible to support |
| +2.109 | p99.93 | ick to take part in the tournament , and that the county would do everything[[ possible]] to support him |
| +2.078 | p99.93 |  genre was " starving for fresh titles " , Jane 's Attack Squadron could[[ be]] recommended despite its |
| +1.945 | p99.91 | rescothick to take part in the tournament , and that the county would[[ do]] everything possible to |
| +1.641 | p99.83 |  Rockefeller began to be viewed more as a candidate , articulating that while not[[ wishing]] to split the |
| +1.594 | p99.81 |  began to be viewed more as a candidate , articulating that while not wishing[[ to]] split the party |
| +1.461 | p99.75 |  monkeys and talk like imbeciles . " Responding that it was committed[[ to]] letting its " |
| +1.453 | p99.75 |  , Carey spoke of how she felt performing in Asia : ⏎ " First of[[ all]] , you ' |
| +1.406 | p99.73 |  stress @-@ related illness " . Brian Rose stressed that there was no[[ pressure]] on Tresco |
| +1.398 | p99.73 |  pressure on Trescothick to take part in the tournament , and that[[ the]] county would do |
| +1.344 | p99.69 |  Trescothick to take part in the tournament , and that the county[[ would]] do everything possible |

### mlp L20 #5809

- WikiText quantiles: p0.05 -0.953, p1 -0.559, p3 -0.412, p50 +0.093, p97 +0.754, p99 +0.816, p99.95 +1.062.
- Mean over lt0.05: +0.523, at p79.85.
- Mean over p50: +0.147, at p54.97. Δā +0.375.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p79.58 to p79.85):

| activation | pct | text |
|---|---|---|
| +0.523 | p79.85 |  ashore . ⏎ Dusk was at 19 : 00[[ and]] the Turkish attack |
| +0.523 | p79.85 | ón 's government was the first to court the Argentine Jewish community and the[[ first]] to appoint Jewish |
| +0.523 | p79.85 |  season . When the entry list for the 2010 championship was[[ announced]] on 1 |
| +0.523 | p79.85 |  drift northward and made landfall at the mouth of the Cape Fear River[[ in]] North Carolina on |
| +0.520 | p79.58 |  figures . Some of these images , such as stars and cattle , are reminiscent[[ of]] important features of |
| +0.520 | p79.58 |  Stanley Cup that season , Phil Bourque later said it " broke his heart[[ "]] that Cullen |
| +0.520 | p79.58 |  her cousin and Catholic priest Franz . The pilgrimage is successful as later Helen gives[[ birth]] to twins |
| +0.520 | p79.58 |  Skopje Radio Symphonic Orchestra in Macedonia . ⏎ Unlike many games[[ ,]] where different songs |
| +0.523 | p79.85 |  is forced to deal his aggressor a lethal blow . " Legitimate defense[[ can]] be not only |
| +0.523 | p79.85 |  's collection . " She added that , " His writing evokes an[[ incredible]] sense of dread |
| +0.523 | p79.85 |  its effects if it jammed . The weight toward the stern of the boat[[ was]] calculated to be |
| +0.520 | p79.58 |  the merger , since the new company would have an almost @-@ monopoly[[ on]] offshore flights . |

The lt0.05 tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +0.984 | p99.93 |  a touch of punk . The metal part will never leave , and I never[[ want]] it to " |
| +0.887 | p99.73 |  possible [ Alice in Chains ] could all do something someday , and I fully[[ hope]] someday we will |
| +0.832 | p99.23 | rescothick to take part in the tournament , and that the county would[[ do]] everything possible to |
| +0.812 | p98.87 |  Rockefeller began to be viewed more as a candidate , articulating that while not[[ wishing]] to split the |
| +0.797 | p98.50 | s what I should have done in the first place ... I don 't[[ say]] this much but |
| +0.762 | p97.29 |  have some good friends and their families there , and of course I would not[[ want]] any of them |
| +0.754 | p96.96 |  " feeds the very hand that terrorizes it " , yet she also condem[[ns]] those institutions that |
| +0.750 | p96.76 | el aggressors against the civil community entrusted to their responsibility . ⏎ The Church[[ requires]] all to pray |
| +0.750 | p96.76 | 3 , Torres acknowledged his struggles at Chelsea , saying : " I want to[[ do]] the things I |
| +0.750 | p96.76 |  genre was " starving for fresh titles " , Jane 's Attack Squadron could[[ be]] recommended despite its |
| +0.738 | p96.16 |  also commonly known as prophylactics , or rubbers . In Britain they[[ may]] be called French |
| +0.734 | p95.99 |  their children as children of God and human persons . ⏎ Proper discipline for children[[ while]] being careful not |

### mlp L16 #7500

- WikiText quantiles: p0.05 -0.543, p1 -0.216, p3 -0.156, p50 +0.003, p97 +0.195, p99 +0.273, p99.95 +1.017.
- Mean over lt0.05: +0.411, at p99.68.
- Mean over p50: +0.005, at p51.85. Δā +0.406.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p99.63 to p99.72):

| activation | pct | text |
|---|---|---|
| +0.402 | p99.66 |  England batsman did take part in the tournament , arriving three days after the[[ rest]] of the squad |
| +0.420 | p99.69 |  , with some believing that the only beneficiaries of a realigned NY 1[[1]]7 was the |
| +0.410 | p99.67 |  and nationality , and to consider the possibility that the focus of humanity should be[[ living]] a life un |
| +0.416 | p99.68 |  preceding the election , Nixon appeared on Meet the Press , explaining that he would[[ cooperate]] completely with Johnson |
| +0.404 | p99.66 |  the Lords . Whilst Finance Bills are not considered Money Bills , convention dictates that[[ those]] parts of a |
| +0.418 | p99.69 |  Assembly 's Confession is the first of the Reformed confessions to[[ teach]] a doctrine called |
| +0.439 | p99.72 |  semi @-@ floating , while a reinforced frame and body as well as[[ good]] angles of approach |
| +0.412 | p99.68 |  , the Lords had equal rights over legislation compared to the Commons , but did[[ not]] utilise its right |
| +0.389 | p99.63 | 2004 , risky move considering that Nathan had notched only one[[ save]] in six opportunities |
| +0.414 | p99.68 | 0 games . He is recognized as the first pitcher to have saved 2[[0]]0 games in |
| +0.408 | p99.67 |  so as to concentrate on his job as an insurance salesman . He lost his[[ job]] in insurance in |
| +0.426 | p99.70 |  inHg ) , but the time of measurement is unknown . Although no[[ significant]] weakening occurred , |

The lt0.05 tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.719 | p100.00 |  because International Rescue 's mission is to save life , there is no gratuit[[ous]] violence . " |
| +2.391 | p100.00 |  began to be viewed more as a candidate , articulating that while not wishing[[ to]] split the party |
| +2.375 | p100.00 |  me being a conqueror is true , but at the same time I need[[ to]] understand that my |
| +2.125 | p99.99 |  of God and human persons . ⏎ Proper discipline for children while being careful not[[ to]] provoke them . |
| +2.078 | p99.99 |  from communion . While members of Parliament agreed that the sacrament should be kept[[ pure]] , many of |
| +1.875 | p99.99 |  God and human persons . ⏎ Proper discipline for children while being careful not to[[ provoke]] them . ⏎ |
| +1.828 | p99.99 |  the family " , except when obedience would require the child to do something morally[[ wrong]] . ⏎ Support |
| +1.609 | p99.98 |  Rockefeller began to be viewed more as a candidate , articulating that while not[[ wishing]] to split the |
| +1.555 | p99.98 |  their children as children of God and human persons . ⏎ Proper discipline for children[[ while]] being careful not |
| +1.352 | p99.97 | rescothick to take part in the tournament , and that the county would[[ do]] everything possible to |
| +1.250 | p99.97 |  400 new Liberal peers . The King did , however , demand[[ that]] it would have |
| +1.211 | p99.97 |  and their families there , and of course I would not want any of them[[ to]] be hurt . |

### mlp L19 #6368

- WikiText quantiles: p0.05 -0.418, p1 -0.268, p3 -0.212, p50 -0.019, p97 +0.173, p99 +0.293, p99.95 +1.252.
- Mean over lt0.05: +0.262, at p98.75.
- Mean over p50: -0.028, at p45.68. Δā +0.290.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p98.69 to p98.79):

| activation | pct | text |
|---|---|---|
| +0.268 | p98.79 |  The fringes of the storm extended into southern Texas , where winds gusted[[ to]] tropical storm force |
| +0.262 | p98.73 |  Orioles on September 7 , but closed the season with two consecutive losses against[[ the]] Yankees , though |
| +0.264 | p98.75 |  resulting mixture can be purified using ultracentrifugation , which fractionates[[ the]] various cellular components |
| +0.262 | p98.73 |  force under Article 8 of the European Convention on Human Rights - the right[[ to]] privacy . He |
| +0.264 | p98.75 |  popular and the village of Biddenden was thronged with rowdy[[ visitors]] every Easter . |
| +0.258 | p98.69 |  = ⏎ The submarines are powered by a pressurised water reactor with highly[[ enriched]] uranium fuel . |
| +0.262 | p98.73 | 8 @.@ 00 owed to the carpenter . The new church[[ was]] dedicated to St |
| +0.264 | p98.75 |  Zagreb , and that both Jewish organizations should be represented in the workgroup[[ .]] However , the |
| +0.262 | p98.73 |  river bank where pilgrims perform ritual ablutions . Of particular note are the[[ Dash]]ashwamed |
| +0.264 | p98.75 |  2003 . The final piece of track was placed on September[[ ]]30 , |
| +0.264 | p98.75 |  1955 , but he managed a 4 – 1[[ record]] . He finished |
| +0.264 | p98.75 |  and production constraints . ⏎ He did not seek reelection in 198[[6]] after contracting Lyme |

The lt0.05 tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +4.250 | p100.00 |  Obedience to parents for as long as the child lives at home "[[ when]] it is for |
| +2.266 | p99.99 |  and those who wished to retain the existing language that the creeds be "[[ thoroughly]] received and believed |
| +1.656 | p99.98 |  responsibility . ⏎ The Church requires all to pray and work to prevent unjust wars[[ ,]] but allows for |
| +1.320 | p99.95 |  children as children of God and human persons . ⏎ Proper discipline for children while[[ being]] careful not to |
| +1.297 | p99.95 | ors against the civil community entrusted to their responsibility . ⏎ The Church requires all[[ to]] pray and work |
| +1.164 | p99.94 | atechism states , " A child is not something owed to one ,[[ but]] is a gift |
| +1.102 | p99.93 |  community entrusted to their responsibility . ⏎ The Church requires all to pray and work[[ to]] prevent unjust wars |
| +1.031 | p99.92 |  the media that his decision on whether to run for president would be formally announced[[ anytime]] between early December |
| +0.992 | p99.91 |  aggressors against the civil community entrusted to their responsibility . ⏎ The Church requires[[ all]] to pray and |
| +0.945 | p99.90 |  400 new Liberal peers . The King did , however , demand[[ that]] it would have |
| +0.906 | p99.90 |  their children as children of God and human persons . ⏎ Proper discipline for children[[ while]] being careful not |
| +0.828 | p99.87 |  entrusted to their responsibility . ⏎ The Church requires all to pray and work to[[ prevent]] unjust wars , |

### mlp L20 #6887

- WikiText quantiles: p0.05 -1.016, p1 -0.273, p3 -0.192, p50 +0.006, p97 +0.211, p99 +0.277, p99.95 +0.786.
- Mean over lt0.05: -0.324, at p0.59.
- Mean over p50: +0.008, at p50.93. Δā -0.332.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p0.54 to p0.63):

| activation | pct | text |
|---|---|---|
| -0.320 | p0.60 |  very soon discover the sections best adapted to cultivation , and the now barren or[[ un]]productive evergl |
| -0.314 | p0.63 |  Style of play = = ⏎ Torres has been described as having " an eye[[ for]] the spectacular and |
| -0.322 | p0.59 |  they had used so effectively against other troops , and their advantages in numbers and[[ equipment]] had been neg |
| -0.320 | p0.60 | @ year period during the late 20th century , there was an[[ increase]] in the number |
| -0.322 | p0.59 |  life , his mistress and by all counts the only woman he truly[[ loved]] . " Irish |
| -0.326 | p0.58 |  on April 10 , 2012 . It was released[[ as]] a one @ |
| -0.322 | p0.59 |  the Premier League 's second fastest hat @-@ trick ever , in[[ four]] minutes and  |
| -0.324 | p0.58 |  it is legitimate to insist on respect for one 's own right to life[[ .]] " Kree |
| -0.332 | p0.55 |  I " was produced by Mark A. Miller and Steven Curtis Chapman . It[[ was]] recorded at Glow |
| -0.318 | p0.61 |  recorded their first Five Nations Grand Slam since 1952 . Using[[ only]] 16 |
| -0.328 | p0.57 | odon bernissartensis , and confined geographic nature , may record mortality of[[ her]]ding animals migrating |
| -0.324 | p0.58 | 15 season . In his first match in charge Rangers were held to a[[ ]]1 –  |

The lt0.05 tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -4.281 | p0.00 |  have some good friends and their families there , and of course I would not[[ want]] any of them |
| -3.219 | p0.00 |  . I have some good friends and their families there , and of course I[[ would]] not want any |
| -2.922 | p0.00 |  and their families there , and of course I would not want any of them[[ to]] be hurt . |
| -2.641 | p0.01 |  notoriously profane " individuals be barred from communion . While members of Parliament agreed[[ that]] the sacrament |
| -2.188 | p0.01 |  that state . I have some good friends and their families there , and of[[ course]] I would not |
| -1.844 | p0.01 |  I have some good friends and their families there , and of course I would[[ not]] want any of |
| -1.812 | p0.01 |  possible [ Alice in Chains ] could all do something someday , and I fully[[ hope]] someday we will |
| -1.578 | p0.02 |  families there , and of course I would not want any of them to be[[ hurt]] . That said |
| -1.234 | p0.03 |  some good friends and their families there , and of course I would not want[[ any]] of them to |
| -1.219 | p0.03 | thick to take part in the tournament , and that the county would do[[ everything]] possible to support |
| -1.195 | p0.03 |  blow . " Legitimate defense can be not only a right but a grave[[ duty]] for one who |
| -1.039 | p0.05 | s possible [ Alice in Chains ] could all do something someday , and I[[ fully]] hope someday we |

### mlp L18 #10301

- WikiText quantiles: p0.05 -2.094, p1 -1.266, p3 -0.934, p50 +0.221, p97 +0.668, p99 +0.910, p99.95 +1.867.
- Mean over lt0.05: +0.395, at p66.46.
- Mean over p50: +0.105, at p41.52. Δā +0.291.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p66.21 to p66.46):

| activation | pct | text |
|---|---|---|
| +0.395 | p66.21 |  scored two boundaries off the last three balls of the match to secure victory .[[ Their]] opponents , De |
| +0.396 | p66.46 |  pioneering days chronicled by author Laura Ingalls Wilder occurred after statehood[[ in]] the later  |
| +0.395 | p66.21 |  , as a waist band and as a necklace . Various gold ornaments adorn his[[ body]] . His back |
| +0.395 | p66.21 |  The worst conditions were found in the Reichsgau Wartheland , which[[ the]] Nazis treated as |
| +0.396 | p66.46 |  have been designed by Ingres himself . It shows animals around a sinuous[[ and]] richly carved |
| +0.396 | p66.46 |  Hernan turned more to the west as its low level center became separated from[[ its]] thunderstorm activity |
| +0.395 | p66.21 |  not occurred and numbers have remained stable or possibly increased . It is therefore now[[ class]]ed as least |
| +0.396 | p66.46 |  control such as the pill , which does not act as a barrier to intimate[[ sexual]] contact . Note |
| +0.396 | p66.46 |  appointment was terminated on 14 December . In the Australian official history of[[ the]] war , Bean |
| +0.395 | p66.21 |  cases with herd mortality . They more likely were the periodic victims of flash floods[[ whose]] carcasses accumulated |
| +0.396 | p66.46 | s " immediately . With lyrics that speak of urgency , Harvey pointed out that[[ its]] meaning would contradict |
| +0.396 | p66.46 |  seat . However , in the 2007 federal election , a[[ strong]] swing towards the |

The lt0.05 tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +0.656 | p96.56 |  of others . The defense of the common good requires that an unjust aggressor[[ be]] rendered unable to |
| +0.625 | p94.87 |  their children as children of God and human persons . ⏎ Proper discipline for children[[ while]] being careful not |
| +0.625 | p94.87 |  ⏎ The diagnosis and classification of AML can be challenging , and should be[[ performed]] by a qualified |
| +0.617 | p94.32 |  good friends and their families there , and of course I would not want any[[ of]] them to be |
| +0.605 | p93.56 |  of God and human persons . ⏎ Proper discipline for children while being careful not[[ to]] provoke them . |
| +0.602 | p93.20 | el aggressors against the civil community entrusted to their responsibility . ⏎ The Church[[ requires]] all to pray |
| +0.602 | p93.20 |  have a condom slip or break compared to first @-@ time users ,[[ although]] users who experience |
| +0.590 | p92.04 |  no pressure on Trescothick to take part in the tournament , and[[ that]] the county would |
| +0.586 | p91.61 |  genre was " starving for fresh titles " , Jane 's Attack Squadron could[[ be]] recommended despite its |
| +0.586 | p91.61 |  uttered in another . An awareness of these social framings is critical , just[[ as]] is an awareness |
| +0.586 | p91.61 | awna , Pinstripe Potoroo , and Fake Crash . All[[ of]] the characters physically |
| +0.582 | p91.15 |  and their families there , and of course I would not want any of them[[ to]] be hurt . |

### mlp L18 #771

- WikiText quantiles: p0.05 -2.609, p1 -1.445, p3 -1.023, p50 -0.009, p97 +0.871, p99 +1.258, p99.95 +2.344.
- Mean over lt0.05: +0.227, at p79.89.
- Mean over p50: -0.029, at p45.70. Δā +0.256.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p79.82 to p79.89):

| activation | pct | text |
|---|---|---|
| +0.227 | p79.82 |  Languedoc one . In that year , INAO moved the responsibility[[ for]] oversight of this |
| +0.228 | p79.89 | 31 March 2008 . ⏎ = = = Critical reception[[ =]] = = ⏎ |
| +0.228 | p79.89 |  Arsenal is somewhat sketchy , but from various records it can be surm[[ised]] that the |
| +0.227 | p79.82 |  1206 , but his army of about 50 @[[,@]] 00 |
| +0.228 | p79.89 |  the Billboard Hot Latin Songs chart . The second single " Palabras del Alma[[ "]] peaked at No |
| +0.227 | p79.82 |  small village of Ramgarh , the retired policeman Thakur Baldev[[ Singh]] ( Sanjee |
| +0.228 | p79.89 | ivity of female activity spaces leads to young females being driven out of the colony[[ in]] which they were |
| +0.227 | p79.82 |  been Lennon 's 50th birthday . Ratau Mike M[[akh]]alemele |
| +0.228 | p79.89 | s power . Divine body parts could act as separate deities , like the[[ Eye]] of Ra and |
| +0.227 | p79.82 | uzaffar rule . ⏎ = = = Sultanates ( 18[[0]]0s – |
| +0.228 | p79.89 |  , all within a carriage drive of each other ; thus , Hannah grew up[[ in]] an almost private |
| +0.228 | p79.89 |  to Hsia , first among the most popular protagonists of the Water Margin[[ .]] He is also |

The lt0.05 tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +1.953 | p99.85 |  free up all waterways around their homes . Officials also warned people to stay[[ away]] from areas prone |
| +1.898 | p99.82 |  Rockefeller began to be viewed more as a candidate , articulating that while not[[ wishing]] to split the |
| +1.383 | p99.27 | s possible [ Alice in Chains ] could all do something someday , and I[[ fully]] hope someday we |
| +1.117 | p98.49 |  its lighter side and not lose any momentum " concluding " I think I really[[ might]] love this show |
| +1.094 | p98.38 |  possible [ Alice in Chains ] could all do something someday , and I fully[[ hope]] someday we will |
| +1.055 | p98.18 |  families there , and of course I would not want any of them to be[[ hurt]] . That said |
| +0.988 | p97.84 | s what I should have done in the first place ... I don 't[[ say]] this much but |
| +0.961 | p97.68 |  the family " , except when obedience would require the child to do something morally[[ wrong]] . ⏎ Support |
| +0.953 | p97.63 |  also commonly known as prophylactics , or rubbers . In Britain they[[ may]] be called French |
| +0.824 | p96.58 | s , and The Finale might even end up running longer , but we[[ still]] had a lot |
| +0.785 | p96.17 |  that such activities remain vital for our relevance in that we must remain connected ,[[ supportive]] and responsive to |
| +0.781 | p96.12 |  , Carey spoke of how she felt performing in Asia : ⏎ " First of[[ all]] , you ' |

### mlp L14 #4943

- WikiText quantiles: p0.05 -0.832, p1 -0.273, p3 -0.210, p50 -0.002, p97 +0.191, p99 +0.250, p99.95 +0.479.
- Mean over lt0.05: -0.351, at p0.34.
- Mean over p50: -0.003, at p49.18. Δā -0.348.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p0.29 to p0.39):

| activation | pct | text |
|---|---|---|
| -0.363 | p0.30 |  Ashburton Treaty of 1842 . ⏎ Throughout the first[[ half]] of the  |
| -0.352 | p0.33 |  in which Evita figures as an accomplice of the Nazis . It is[[ true]] that ( Juan |
| -0.352 | p0.33 |  Witmark Demos . This comprised 47 demo recordings of songs taped[[ between]] 19 |
| -0.346 | p0.35 |  cal rifle @-@ muskets 900 ⏎ M1[[8]]17 common |
| -0.350 | p0.34 |  a spacesuit in attempt to infiltrate the SPECTRE spacecraft " Bird[[ One]] " . However |
| -0.350 | p0.34 |  Oldham , in the hundred of Salford . ⏎ In 1[[8]]26 commissioners |
| -0.338 | p0.39 |  in the Navy . Rear @-@ Admiral Caldwell was the sole British flag[[ officer]] present not to |
| -0.348 | p0.35 |  Elements of the game have appeared elsewhere in popular culture . The original version was[[ selected]] as one of |
| -0.344 | p0.36 |  to respond to the king 's demands divided the colony ; Bradstreet was[[ part]] of the moderate |
| -0.355 | p0.32 |  is sometimes called a suborganelle . It forms around tandem repeats of[[ r]]DNA , DNA |
| -0.354 | p0.33 |  to punt the ball away . After a touchback , Boise State began on[[ its]] 20 |
| -0.346 | p0.35 |  Texas Historic Landmark . The structure is also the site of what was to[[ become]] the holiday known |

The lt0.05 tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -3.000 | p0.00 |  possible [ Alice in Chains ] could all do something someday , and I fully[[ hope]] someday we will |
| -2.172 | p0.00 |  and their families there , and of course I would not want any of them[[ to]] be hurt . |
| -1.992 | p0.00 |  some good friends and their families there , and of course I would not want[[ any]] of them to |
| -1.992 | p0.00 |  have some good friends and their families there , and of course I would not[[ want]] any of them |
| -1.984 | p0.01 | s what I should have done in the first place ... I don 't[[ say]] this much but |
| -1.586 | p0.01 |  I have some good friends and their families there , and of course I would[[ not]] want any of |
| -1.508 | p0.01 |  began to be viewed more as a candidate , articulating that while not wishing[[ to]] split the party |
| -1.492 | p0.02 |  . I have some good friends and their families there , and of course I[[ would]] not want any |
| -1.453 | p0.02 |  notoriously profane " individuals be barred from communion . While members of Parliament agreed[[ that]] the sacrament |
| -1.359 | p0.02 | thick to take part in the tournament , and that the county would do[[ everything]] possible to support |
| -1.328 | p0.02 | s possible [ Alice in Chains ] could all do something someday , and I[[ fully]] hope someday we |
| -1.250 | p0.02 |  Rockefeller began to be viewed more as a candidate , articulating that while not[[ wishing]] to split the |

### mlp L16 #7192

- WikiText quantiles: p0.05 -1.830, p1 -0.254, p3 -0.187, p50 -0.001, p97 +0.178, p99 +0.237, p99.95 +0.609.
- Mean over lt0.05: -0.288, at p0.65.
- Mean over p50: +0.001, at p52.16. Δā -0.289.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p0.58 to p0.68):

| activation | pct | text |
|---|---|---|
| -0.285 | p0.66 |  the changeup , he throws a four @-@ seam fastball in the[[ low]] 90 |
| -0.289 | p0.63 |  population of 52 @,@ 820 made Oldham the[[ ]]12th |
| -0.287 | p0.65 |  , around modern Inverness and Aberdeen . Good examples include the Dunro[[bin]] ( Sutherland |
| -0.287 | p0.65 |  feature high @-@ definition 720p anti @-@[[ ali]]ased graphics at |
| -0.283 | p0.67 |  the London fashion house Red or[[ Dead]] . ⏎ When |
| -0.289 | p0.63 |  for the creative , freewheeling exploration that had gone on in the[[ ]]60s |
| -0.293 | p0.60 |  electronics ; we can suspect Steve Reich 's Music for 18 Mus[[icians]] is an oft |
| -0.289 | p0.63 |  ) , United States Department of Energy ( through predecessor agency the Atomic Energy Commission[[ )]] , ( June |
| -0.281 | p0.68 |  was proposed by Mulder 's associate Berzelius ; protein is derived[[ from]] the Greek word |
| -0.291 | p0.61 |  each other in fights to the death have been documented from the 19[[th]] century . In |
| -0.285 | p0.66 |  ( 0 @.@ 01 rem ) a day . For comparison[[ ,]] the average amount |
| -0.285 | p0.66 | ,@ 000 . He started off the season strong , allowing no[[ runs]] in 2 |

The lt0.05 tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -3.766 | p0.01 |  to their responsibility . ⏎ The Church requires all to pray and work to prevent[[ unjust]] wars , but |
| -2.938 | p0.02 |  spiritual formation and evangelization " of their children . ⏎ Respect for their children[[ as]] children of God |
| -2.344 | p0.03 |  community entrusted to their responsibility . ⏎ The Church requires all to pray and work[[ to]] prevent unjust wars |
| -2.297 | p0.03 | chism states , " A child is not something owed to one , but[[ is]] a gift ... |
| -2.031 | p0.04 |  blow . " Legitimate defense can be not only a right but a grave[[ duty]] for one who |
| -1.852 | p0.05 |  : because one 's own life is a gift from God , a treasure[[ we]] are responsible for |
| -1.477 | p0.07 | atechism states , " A child is not something owed to one ,[[ but]] is a gift |
| -1.430 | p0.08 |  of God and human persons . ⏎ Proper discipline for children while being careful not[[ to]] provoke them . |
| -1.375 | p0.08 |  responsibility . ⏎ The Church requires all to pray and work to prevent unjust wars[[ ,]] but allows for |
| -1.367 | p0.08 |  entrusted to their responsibility . ⏎ The Church requires all to pray and work to[[ prevent]] unjust wars , |
| -1.273 | p0.09 |  against the civil community entrusted to their responsibility . ⏎ The Church requires all to[[ pray]] and work to |
| -1.086 | p0.11 |  of others . The defense of the common good requires that an unjust aggressor[[ be]] rendered unable to |

### mlp L19 #2281

- WikiText quantiles: p0.05 -1.228, p1 -0.273, p3 -0.181, p50 -0.002, p97 +0.181, p99 +0.293, p99.95 +1.236.
- Mean over lt0.05: -0.246, at p1.31.
- Mean over p50: -0.004, at p47.84. Δā -0.242.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p1.25 to p1.35):

| activation | pct | text |
|---|---|---|
| -0.248 | p1.26 |  . However , the producers wanted a new score and so McCarthy explained that he[[ composed]] it in a |
| -0.245 | p1.31 |  Reception = = ⏎ Youth on the Prow , and Pleasure at the[[ Helm]] met with a |
| -0.246 | p1.30 | .@ 63 m ) tall and weighing less than 100[[ pounds]] ( 4 |
| -0.245 | p1.31 |  ) long and 0 @.@ 2 – 0 @.@ [[2]]5 cm ( |
| -0.247 | p1.28 |  7 ; Route 403 , or the Quonset Fre[[eway]] , is a |
| -0.246 | p1.30 |  truly lost power , even if they began to hide behind the scenes while fresh[[ young]] faces took the |
| -0.245 | p1.31 |  = = ⏎ The origins of Hurricane Abby were possibly from a tropical wave that[[ moved]] in the vicinity |
| -0.245 | p1.31 |  Cave of Ellora , and in a 9th @-@ century[[ sculpture]] from Uttar Pradesh |
| -0.244 | p1.32 | ucky . Following Chucky 's disbandment in 200[[5]] , LiSA |
| -0.242 | p1.35 |  traded to the Minnesota Twins on November 16 , 200[[3]] , in one |
| -0.244 | p1.32 |  " Stewart and Maroon 5 . It was recorded by " Spike "[[ St]]ent at Conway |
| -0.246 | p1.30 |  home or in some cases traded to other men in exchange for cash . ⏎[[ Men]] with wives and |

The lt0.05 tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -3.359 | p0.00 |  Trescothick to take part in the tournament , and that the county[[ would]] do everything possible |
| -2.125 | p0.02 |  stress @-@ related illness " . Brian Rose stressed that there was no[[ pressure]] on Tresco |
| -1.797 | p0.02 | rescothick to take part in the tournament , and that the county would[[ do]] everything possible to |
| -1.797 | p0.02 | ick to take part in the tournament , and that the county would do everything[[ possible]] to support him |
| -1.594 | p0.03 |  . I have some good friends and their families there , and of course I[[ would]] not want any |
| -1.562 | p0.03 |  Nixon appeared on Meet the Press , explaining that he would cooperate completely with Johnson[[ ,]] phoning the |
| -1.406 | p0.04 | thick to take part in the tournament , and that the county would do[[ everything]] possible to support |
| -1.125 | p0.06 |  " stress @-@ related illness " . Brian Rose stressed that there was[[ no]] pressure on T |
| -1.109 | p0.06 | s possible [ Alice in Chains ] could all do something someday , and I[[ fully]] hope someday we |
| -1.039 | p0.06 |  considered resigning over this interference with the management 's artistic freedom ,[[ but]] Olivier himself stayed |
| -1.039 | p0.06 |  Rockefeller began to be viewed more as a candidate , articulating that while not[[ wishing]] to split the |
| -0.855 | p0.11 |  monkeys and talk like imbeciles . " Responding that it was committed[[ to]] letting its " |

### mlp L12 #1731

- WikiText quantiles: p0.05 -5.156, p1 -0.377, p3 -0.151, p50 +0.049, p97 +0.305, p99 +0.398, p99.95 +0.742.
- Mean over lt0.05: -0.410, at p0.95.
- Mean over p50: +0.055, at p52.45. Δā -0.465.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p0.90 to p1.00):

| activation | pct | text |
|---|---|---|
| -0.395 | p0.97 |  worked mundane jobs , included Karol Adwentowicz , Elżbi[[eta]] Barszcz |
| -0.424 | p0.93 |  was selected to play on January 1 , 2008 in[[ the]] Sugar Bowl against |
| -0.420 | p0.94 |  Sugar Bowl against Georgia , marking just the second time since the creation of the[[ Hawai]]ʻi Bowl |
| -0.416 | p0.94 |  chronicled the events surrounding the first Independence Day celebrations in 194[[7]] . Few films |
| -0.402 | p0.96 |  reprisals that follow Trujillo 's assassination . Imbert is[[ a]] politician who becomes |
| -0.412 | p0.95 |  May 2009 in a private ceremony with just two witnesses at[[ the]] local town hall |
| -0.408 | p0.95 |  cruzi . ⏎ In Argentina , the disease is known as mal de Ch[[agas]] @-@ |
| -0.381 | p0.99 |  being slower than the frontrunners for much of the race . Tr[[ull]]i , Web |
| -0.447 | p0.90 |  after Jeremi 's birth , in 1616 . His[[ mother]] , Regina Moh |
| -0.402 | p0.96 | 3 ⏎ The Feeding of the Five Thousand ; reredos tripty[[ch]] , chapel at |
| -0.410 | p0.95 |  population of the region in earlier decades followed traditional tribal religious practices . However ,[[ Roman]] Catholicism had |
| -0.402 | p0.96 |  Vlachos , Mark Ingram , Dont 'a Hightower ,[[ return]] specialist Trent Richardson |

The lt0.05 tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -6.312 | p0.02 |  blow . " Legitimate defense can be not only a right but a grave[[ duty]] for one who |
| -5.156 | p0.05 |  of others . The defense of the common good requires that an unjust aggressor[[ be]] rendered unable to |
| -4.938 | p0.06 |  aggressors against the civil community entrusted to their responsibility . ⏎ The Church requires[[ all]] to pray and |
| -4.688 | p0.06 | el aggressors against the civil community entrusted to their responsibility . ⏎ The Church[[ requires]] all to pray |
| -4.438 | p0.07 | ors against the civil community entrusted to their responsibility . ⏎ The Church requires all[[ to]] pray and work |
| -4.344 | p0.07 |  to their responsibility . ⏎ The Church requires all to pray and work to prevent[[ unjust]] wars , but |
| -2.641 | p0.20 |  the family " , except when obedience would require the child to do something morally[[ wrong]] . ⏎ Support |
| -2.188 | p0.25 |  spiritual formation and evangelization " of their children . ⏎ Respect for their children[[ as]] children of God |
| -2.094 | p0.27 |  against the civil community entrusted to their responsibility . ⏎ The Church requires all to[[ pray]] and work to |
| -1.773 | p0.31 | chism states , " A child is not something owed to one , but[[ is]] a gift ... |
| -1.703 | p0.32 |  of God and human persons . ⏎ Proper discipline for children while being careful not[[ to]] provoke them . |
| -1.047 | p0.50 | atechism states , " A child is not something owed to one ,[[ but]] is a gift |

### mlp L17 #9702

- WikiText quantiles: p0.05 -1.055, p1 -0.264, p3 -0.163, p50 -0.001, p97 +0.146, p99 +0.238, p99.95 +0.723.
- Mean over lt0.05: -0.267, at p0.98.
- Mean over p50: -0.004, at p46.43. Δā -0.263.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p0.92 to p1.01):

| activation | pct | text |
|---|---|---|
| -0.266 | p0.98 |  he declined an offer by the Lombard League representatives to elect him their king[[ .]] Even though this |
| -0.268 | p0.96 |  Minardi team who ran on Bridgestone tyres , was prepared to compromise[[ to]] accommodate Michelin |
| -0.266 | p0.98 |  still brought heavy levels of rainfall to the region . Mudslides caused by the[[ rainfall]] killed eight people |
| -0.264 | p1.00 |  [ is ] most delightful ; but , from want of actual observation , [[[ it]] ] could not |
| -0.266 | p0.98 |  Picture World from September 24 , 1910 . It[[ states]] : " The |
| -0.266 | p0.98 |  the Cd22 + cation , which is similar to the Hg[[2]]2 + c |
| -0.266 | p0.98 |  , a Yorkshire Terrier to this very day . When asked on his decision[[ to]] live in the |
| -0.268 | p0.96 |  also approved funding of US $ 240 billion from the Program for[[ Growth]] Acceleration ( |
| -0.268 | p0.96 |  Richardson took the title role in Cyrano de Bergerac . Olivier would have[[ preferred]] the roles to |
| -0.271 | p0.93 | aced font had on the typewriter — reducing the severity of its mechanical limitations[[ .]] By the  |
| -0.270 | p0.95 |  " feather " . It has so many unusual features that it was initially placed[[ in]] its own tribe |
| -0.262 | p1.01 |  government . Simultaneously the Volunteers , which became known as the Irish Republican[[ Army]] ( IRA ) |

The lt0.05 tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -4.250 | p0.00 |  possible [ Alice in Chains ] could all do something someday , and I fully[[ hope]] someday we will |
| -3.016 | p0.00 |  a touch of punk . The metal part will never leave , and I never[[ want]] it to " |
| -2.734 | p0.00 |  have some good friends and their families there , and of course I would not[[ want]] any of them |
| -2.391 | p0.00 |  Rockefeller began to be viewed more as a candidate , articulating that while not[[ wishing]] to split the |
| -1.820 | p0.01 | chism states , " A child is not something owed to one , but[[ is]] a gift ... |
| -1.172 | p0.04 |  began to be viewed more as a candidate , articulating that while not wishing[[ to]] split the party |
| -1.086 | p0.05 |  entrusted to their responsibility . ⏎ The Church requires all to pray and work to[[ prevent]] unjust wars , |
| -1.070 | p0.05 |  responsibility . ⏎ The Church requires all to pray and work to prevent unjust wars[[ ,]] but allows for |
| -1.016 | p0.05 |  and their families there , and of course I would not want any of them[[ to]] be hurt . |
| -0.812 | p0.09 |  : because one 's own life is a gift from God , a treasure[[ we]] are responsible for |
| -0.793 | p0.10 |  God and human persons . ⏎ Proper discipline for children while being careful not to[[ provoke]] them . ⏎ |
| -0.723 | p0.12 |  families there , and of course I would not want any of them to be[[ hurt]] . That said |

### mlp L14 #8714

- WikiText quantiles: p0.05 -1.095, p1 -0.271, p3 -0.192, p50 -0.000, p97 +0.179, p99 +0.239, p99.95 +0.590.
- Mean over lt0.05: -0.321, at p0.58.
- Mean over p50: -0.002, at p48.10. Δā -0.319.

WikiText at its lt0.05 mean (the 200 tokens nearest it, p0.53 to p0.63):

| activation | pct | text |
|---|---|---|
| -0.324 | p0.56 |  undefeated streak of 43 consecutive wins with a stunning four @-@[[ set]] victory . However |
| -0.332 | p0.53 |  may powerfully illuminate those clouds , ionizing the hydrogen , and creating H[[ II]] regions . Such |
| -0.320 | p0.58 |  afford the player a learning curve in order to help him / her progress in[[ skill]] . The first |
| -0.322 | p0.57 |  Mad Doc 's Tim Farrar , " Our goal wasn 't to[[ create]] a completely new |
| -0.318 | p0.59 |  video for their cover version . Nashville @-@ based indie quintet Wild[[ Cub]] performed a version |
| -0.312 | p0.63 |  incomplete , a game official called a 15 @-@ yard pass[[ interference]] penalty against NC |
| -0.318 | p0.59 |  got me going crazy for you / Inside on top of you / Grinding inside[[ and]] out of you |
| -0.322 | p0.57 | 98 , leading the series 3 – 2 . Jordan executed a[[ series]] of plays , |
| -0.316 | p0.61 |  ) ; " The Underlife of a Public Institution : A Study of Ways[[ of]] Making Out in |
| -0.324 | p0.56 |  1988 – 89 , appearing in 79[[ games]] with the Penguins |
| -0.320 | p0.58 |  member of the main cast from The Original Series return would be repetitive . Some[[ consideration]] was given by |
| -0.318 | p0.59 |  Robert Brown , who accumulated 10 tackles , including two quarterback sacks ,[[ in]] the Hokies |

The lt0.05 tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -3.266 | p0.00 |  monkeys and talk like imbeciles . " Responding that it was committed[[ to]] letting its " |
| -2.859 | p0.00 | thick to take part in the tournament , and that the county would do[[ everything]] possible to support |
| -2.719 | p0.00 |  " stress @-@ related illness " . Brian Rose stressed that there was[[ no]] pressure on T |
| -2.219 | p0.01 | ick to take part in the tournament , and that the county would do everything[[ possible]] to support him |
| -1.977 | p0.01 |  Trescothick to take part in the tournament , and that the county[[ would]] do everything possible |
| -1.789 | p0.02 | rescothick to take part in the tournament , and that the county would[[ do]] everything possible to |
| -1.695 | p0.02 |  stress @-@ related illness " . Brian Rose stressed that there was no[[ pressure]] on Tresco |
| -1.578 | p0.03 |  began to be viewed more as a candidate , articulating that while not wishing[[ to]] split the party |
| -1.258 | p0.04 |  there was no pressure on Trescothick to take part in the tournament[[ ,]] and that the |
| -1.227 | p0.04 |  to take part in the tournament , and that the county would do everything possible[[ to]] support him . |
| -1.188 | p0.04 |  . I have some good friends and their families there , and of course I[[ would]] not want any |
| -1.094 | p0.05 | s possible [ Alice in Chains ] could all do something someday , and I[[ fully]] hope someday we |

