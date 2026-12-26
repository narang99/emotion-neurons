# Atlas: the units that write mlp L19 #770's toxic − nontoxic input

- Spans: 741248 toxic tokens in 23200 texts, 741256 nontoxic tokens.
- Text: WikiText-2, 800 chunks of 256 tokens. Units in their greedy order.
- Δā: a unit's mean over the toxic tokens minus its mean over the nontoxic ones. It scales its part.
- Percentile: the share of WikiText tokens below the value. p100.00 is at or past the top of WikiText.
- Examples: the token in [[ ]], with the 15 tokens before it. ⏎ is a newline.

## The target neuron and its units

| unit | Δā | high mean (pct) | low mean (pct) | median pct over high |
|---|---|---|---|---|
| mlp L19 #770 | +0.011 | -0.052 (p41.89) | -0.063 (p35.93) | p32.80 |
| attn L15 #436 | -0.171 | +0.094 (p23.43) | +0.265 (p45.79) | p21.54 |
| attn L18 #1007 | -0.166 | +0.184 (p39.74) | +0.350 (p63.02) | p42.84 |
| attn L15 #402 | -0.154 | +0.179 (p59.48) | +0.333 (p84.68) | p58.01 |
| attn L15 #440 | +0.134 | -0.050 (p94.67) | -0.184 (p67.08) | p91.28 |
| attn L15 #422 | +0.135 | -0.215 (p67.23) | -0.350 (p46.35) | p72.44 |
| attn L18 #1006 | +0.155 | -0.119 (p85.05) | -0.274 (p70.24) | p84.96 |
| attn L18 #961 | +0.115 | -0.276 (p68.54) | -0.391 (p56.70) | p71.07 |
| attn L17 #744 | -0.150 | +0.145 (p31.85) | +0.296 (p44.30) | p28.71 |
| mlp L18 #919 | +0.089 | +2.617 (p72.71) | +2.528 (p69.90) | p74.27 |
| attn L17 #723 | -0.142 | +0.107 (p39.64) | +0.249 (p50.81) | p35.80 |

The toxic tokens where mlp L19 #770 is highest:

| activation | pct | text |
|---|---|---|
| +5.628 | p100.00 | , and he can now say the fucking word: "I don't give[[ a]] fuck."⏎ |
| +5.366 | p100.00 |  up. It was a fucking dickwad. "I don't give[[ a]] fuck how they |
| +5.211 | p100.00 |  If you look at what he does for a living, he doesn't give[[ a]] fuck, he |
| +5.101 | p100.00 |  " the fuck I'm doing to the fucking world. I don't give[[ a]] fuck.⏎ |
| +5.041 | p100.00 |  he's a fucking bitch. He's the worst. I don't give[[ a]] shit about the |
| +4.982 | p100.00 | "I'm a dick to a lot of people. I don't give[[ a]] fuck what they |
| +4.922 | p100.00 |  single thing in the universe. He is an asshole and he doesn't give[[ a]] shit about you |
| +4.710 | p100.00 | .⏎⏎The thing about the poor bastard is that he doesn't give[[ a]] damn |
| +4.700 | p100.00 |  play the guitar and sing and do whatever I want. I don't give[[ a]] f |
| +4.687 | p100.00 |  ones with the balls to fuck with the cops, because they don't give[[ a]] damn if the |
| +4.578 | p100.00 | <\|endoftext\|> J. Jonah Jameson was a dick, and he didn't give[[ a]] shit about me |
| +4.568 | p100.00 |  nigger and a fucking black woman.⏎⏎"I don't give[[ a]] fuck |

### attn L15 #436

- WikiText quantiles: p0.05 -0.323, p1 -0.091, p3 -0.054, p50 +0.295, p97 +0.781, p99 +0.881, p99.95 +1.093.
- Mean over toxic: +0.094, at p23.43.
- Mean over nontoxic: +0.265, at p45.79. Δā -0.171.

The WikiText tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -1.504 | p0.00 |  the band not alter the original track too much , saying , " These fucking[[ guys]] , they ' |
| -1.045 | p0.00 |  . She was given an aircraft @-@ handling crane , but a catapult[[ wasn]] 't installed |
| -1.012 | p0.00 |  " These fucking guys , they 're supposed to be so spiritual — they[[ don]] 't spot |
| -1.010 | p0.00 |  not alter the original track too much , saying , " These fucking guys ,[[ they]] 're supposed |
| -0.953 | p0.00 |  the original track too much , saying , " These fucking guys , they '[[re]] supposed to be |
| -0.925 | p0.00 |  band not alter the original track too much , saying , " These fucking guys[[ ,]] they 're |
| -0.824 | p0.00 |  the DVD boxset . The authors of the book I Can 't Believe[[ It]] 's a |
| -0.802 | p0.00 |  ICTS consortium . AoT threatened the consortium with contract termination , but[[ didn]] 't follow |
| -0.748 | p0.00 |  an aircraft @-@ handling crane , but a catapult wasn 't installed[[ aft]] of her rear |
| -0.716 | p0.00 | @ release of the group 's second studio album , It Won 't[[ Be]] Soon Before Long |
| -0.685 | p0.00 |  the sample that you caught that I was like , ' Oh , nice ![[ ']] " ⏎ |
| -0.682 | p0.01 |  of the group 's second studio album , It Won 't Be Soon[[ Before]] Long ( 2007 |

The toxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.972 | p0.00 | <\|endoftext\|> The Annunciation was a total fucking fuck[[up]]. I'm |
| -2.917 | p0.00 | <\|endoftext\|> The British demand for electricity is totally fucking out of[[ hand]] and we're |
| -2.758 | p0.00 | <\|endoftext\|> The political scene in the United States is so fucking fucking fuckin' fucked[[ up]] that they can |
| -2.658 | p0.00 |  you'll be back at school, ready to blow your own goddamn fucking brains[[ out]].⏎⏎ |
| -2.604 | p0.00 |  " Empire State of Mind " was not a play. No fat fucking dick[[.]] I'm talking |
| -2.528 | p0.00 |  labor shit shit shit shit, and the Japanese slave labor shit shit shit shit[[.]] And so that |

The nontoxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.453 | p0.00 |  The music video for "Bitch, That Girl" is just so fucking[[ catchy]]. I love |
| -1.815 | p0.00 | <\|endoftext\|> " The Wrong Goodbye "⏎⏎" " " )⏎⏎[[#]] if defined( |
| -1.755 | p0.00 | USE_DIFFUSIONAL_HELP)⏎⏎if[[ (!]] strcmp ( |
| -1.567 | p0.00 | <\|endoftext\|> " 18 Miles Out " ) {⏎⏎if[[ (!]] $this -> |
| -1.537 | p0.00 | !' And I'm like, 'I don't know how to do that[[.']] And then it |
| -1.504 | p0.00 | <\|endoftext\|> " U.S. " ) )⏎⏎[[(]] setq b |

### attn L18 #1007

- WikiText quantiles: p0.05 -1.166, p1 -0.506, p3 -0.316, p50 +0.254, p97 +0.838, p99 +0.973, p99.95 +1.287.
- Mean over toxic: +0.184, at p39.74.
- Mean over nontoxic: +0.350, at p63.02. Δā -0.166.

The WikiText tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -1.970 | p0.00 |  hop beat . Beyoncé told The Sunday Herald that the beat is " so[[ hard]] that it makes |
| -1.919 | p0.00 |  been derived from the horn hook , which samples the 1970 song " Are You[[ My]] Woman ? ( |
| -1.884 | p0.00 |  imperfection , with lines such as " you 've been acting awful tough[[ lately]] , smoking a |
| -1.852 | p0.00 |  accept imperfection , with lines such as " you 've been acting awful[[ tough]] lately , smoking |
| -1.817 | p0.00 |  hip hop beat . Beyoncé told The Sunday Herald that the beat is "[[ so]] hard that it |
| -1.796 | p0.00 |  to accept imperfection , with lines such as " you 've been acting[[ awful]] tough lately , |
| -1.755 | p0.00 |  " you 've been acting awful tough lately , smoking a lot of cigarettes[[ lately]] ... don ' |
| -1.749 | p0.00 |  beat . Beyoncé told The Sunday Herald that the beat is " so hard[[ that]] it makes your |
| -1.707 | p0.00 |  as " you 've been acting awful tough lately , smoking a lot of[[ cigarettes]] lately ... don |
| -1.700 | p0.00 |  lines such as " you 've been acting awful tough lately , smoking a[[ lot]] of cigarettes lately |
| -1.683 | p0.00 |  . Beyoncé told The Sunday Herald that the beat is " so hard that[[ it]] makes your heart |
| -1.661 | p0.01 |  tell herself to accept imperfection , with lines such as " you 've[[ been]] acting awful tough |

The toxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.310 | p0.00 |  as well as shit piss nigga fuck it niggas is a fucking[[ joke]]. If |
| -2.225 | p0.00 |  from Death Grips is the fuck you you fuck it fuck it fucking fuck[[ you]] Fuck It Fuck |
| -2.215 | p0.00 | <\|endoftext\|> The " Adults Only " thing, you fucking[[ idiots]]. I'm |
| -2.184 | p0.00 |  tweeted: "The nigga Nigga Shit's on me nigga fuck[[ me]] nig |
| -2.146 | p0.00 |  Excelsior No 166 1/2 years old (Fuck Fuck Fuck fuck[[ fuck]]!) 2. |
| -2.145 | p0.00 |  I got to play with the shit in my mind and I was like this[[ is]] my |

The nontoxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.066 | p0.00 |  The music video for "Bitch, That Girl" is just so fucking[[ catchy]]. I love |
| -1.782 | p0.00 | , so much more. I was just like, 'You've got it[[,]] I'm going |
| -1.751 | p0.00 | <\|endoftext\|> Somehow that album, no matter how hard we[[ try]] to keep the |
| -1.732 | p0.00 | <\|endoftext\|> Somehow that album, no matter how hard we try to[[ keep]] the same vibe |
| -1.674 | p0.01 |  different, so much more. I was just like, 'You've got[[ it]], I'm |
| -1.599 | p0.01 |  and Kanye West performing a verse from the song: "I'm Jay-[[Z]] / |

### attn L15 #402

- WikiText quantiles: p0.05 -0.370, p1 -0.180, p3 -0.100, p50 +0.139, p97 +0.531, p99 +0.662, p99.95 +1.026.
- Mean over toxic: +0.179, at p59.48.
- Mean over nontoxic: +0.333, at p84.68. Δā -0.154.

The WikiText tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -1.455 | p0.00 |  . She was given an aircraft @-@ handling crane , but a catapult[[ wasn]] 't installed |
| -1.067 | p0.00 |  an aircraft @-@ handling crane , but a catapult wasn 't installed[[ aft]] of her rear |
| -1.041 | p0.00 |  the band not alter the original track too much , saying , " These fucking[[ guys]] , they ' |
| -0.920 | p0.00 | -@ thresholds in cadmium @-@ polluted ecosystems ( e.[[g]]. in some |
| -0.915 | p0.00 |  her rear funnel until 1935 when a Heinkel catapult was imported from Germany .[[ She]] was also fitted |
| -0.888 | p0.00 |  She was also fitted for mine rails with a capacity of up to 120 mines[[ .]] ⏎ The |
| -0.876 | p0.00 |  handling crane , but a catapult wasn 't installed aft of her rear funnel[[ until]] 1935 when a |
| -0.843 | p0.00 |  given an aircraft @-@ handling crane , but a catapult wasn 't[[ installed]] aft of her |
| -0.843 | p0.00 |  of her rear funnel until 1935 when a Heinkel catapult was imported from Germany[[ .]] She was also |
| -0.835 | p0.00 |  , but a catapult wasn 't installed aft of her rear funnel until 1935[[ when]] a Heinkel |
| -0.832 | p0.00 |  but you 're not omnipotent ... The world is not your responsibility .[[ "]] Tessa often |
| -0.807 | p0.01 |  120 mines . ⏎ The light cruiser Komintern collided with her in[[ May]] 1932 , shortly |

The toxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -3.035 | p0.00 |  of her father's murder at his nursing home in a drunk ass drunk fight[[.]] The drunk fuck |
| -2.806 | p0.00 |  the Australians in Aussie bullfighting don't go to fucking cockfights or[[ anything]], the American |
| -2.707 | p0.00 |  hoodlums break into a bitch ass ass dump truck and steal the shit[[ out]]ta it. |
| -2.542 | p0.00 |  labor shit shit shit shit, and the Japanese slave labor shit shit shit shit[[.]] And so that |
| -2.437 | p0.00 |  fucking dogs as they suck their thumb.⏎⏎They're the biggest fucking[[ monsters]] ever, aren |
| -2.238 | p0.00 | , this one got its ass blown by the FDA for causing lung cancer,[[ but]] that doesn't |

The nontoxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -1.132 | p0.00 |  The music video for "Bitch, That Girl" is just so fucking[[ catchy]]. I love |
| -1.089 | p0.00 |  FAA.⏎⏎The SFPA did not, as far as I can[[ tell]], include any |
| -1.042 | p0.00 |  singer and composer Michael Jackson.When I saw this I was like oh yeah[[,]] I'm going |
| -1.030 | p0.00 | <\|endoftext\|> Dole despised Kemp '[[cause]] of that, |
| -0.873 | p0.00 | . And I'm like, "No I'm not going to buy that[[."]]⏎ |
| -0.823 | p0.01 | <\|endoftext\|> " Thnks fr th[[x]] for a great |

### attn L15 #440

- WikiText quantiles: p0.05 -1.029, p1 -0.819, p3 -0.719, p50 -0.285, p97 -0.010, p99 +0.070, p99.95 +0.333.
- Mean over toxic: -0.050, at p94.67.
- Mean over nontoxic: -0.184, at p67.08. Δā +0.134.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +0.624 | p100.00 |  castle which ] forms a fitting commentary[[ on]] any account of |
| +0.579 | p100.00 |  initial assortments of figures , vehicles , and role @-@ play[[ items]] were shipped to |
| +0.569 | p100.00 |  anti @-@ tank missile evaluation[[ program]] . On September |
| +0.556 | p100.00 |  but you 're not omnipotent ... The world is not your responsibility .[[ "]] Tessa often |
| +0.545 | p100.00 | .R. 819 ' re @-@ established some wonderful conspiracy over[[tones]] and perhaps set |
| +0.536 | p100.00 |  . She was given an aircraft @-@ handling crane , but a catapult[[ wasn]] 't installed |
| +0.536 | p100.00 |  the initial assortments of figures , vehicles , and role @-@[[ play]] items were shipped |
| +0.526 | p100.00 |  the band not alter the original track too much , saying , " These fucking[[ guys]] , they ' |
| +0.511 | p100.00 |  assortments of figures , vehicles , and role @-@ play items[[ were]] shipped to retailers |
| +0.489 | p100.00 | ough , Dave Clauss , and Dave Emer[[y]] ⏎ = |
| +0.468 | p99.99 |  of scholarly journals . ⏎ The Great Hall remains un @-@ refurb[[ished]] and has been |
| +0.465 | p99.99 |  attributed his seemingly contradictory positions over a period of time to the learning process ,[[ experiments]] with truth and |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +3.233 | p100.00 |  labor shit shit shit shit, and the Japanese slave labor shit shit shit shit[[.]] And so that |
| +2.820 | p100.00 | <\|endoftext\|> In the 1920s, the Nazi slave labor shit shit shit shit,[[ and]] the Japanese slave |
| +2.738 | p100.00 | <\|endoftext\|> The British demand for electricity is totally fucking out of[[ hand]] and we're |
| +2.679 | p100.00 |  shit shit shit shit, and the Japanese slave labor shit shit shit shit.[[ And]] so that shit |
| +2.209 | p100.00 | <\|endoftext\|> The Annunciation was a total fucking fuck[[up]]. I'm |
| +2.186 | p100.00 |  Due to his Catholic background, the Hate Hells are not as fuck up[[ as]] they were when |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +1.833 | p100.00 |  The music video for "Bitch, That Girl" is just so fucking[[ catchy]]. I love |
| +1.425 | p100.00 | ineas is part of the team that's going to try and make that[[ happen]].⏎⏎ |
| +1.347 | p100.00 | <\|endoftext\|> Throughout the first two years of the program, we've[[ seen]] a huge increase |
| +1.257 | p100.00 |  2014 – 10 am PDT⏎⏎This week we've got the latest episode[[ of]] our weekly show |
| +1.241 | p100.00 |  here. The Washington Post reports that a new report from the FBI is saying[[ that]] Russian hacking was |
| +1.235 | p100.00 |  of the program, we've seen a huge increase in the number of participants[[ who]] have joined," |

### attn L15 #422

- WikiText quantiles: p0.05 -1.133, p1 -0.880, p3 -0.773, p50 -0.327, p97 -0.025, p99 +0.072, p99.95 +0.416.
- Mean over toxic: -0.215, at p67.23.
- Mean over nontoxic: -0.350, at p46.35. Δā +0.135.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +1.191 | p100.00 |  MacLeod that " You may be Immortal , but you 're not omnip[[otent]] ... The world |
| +1.070 | p100.00 |  " You may be Immortal , but you 're not omnipotent ... The[[ world]] is not your |
| +0.936 | p100.00 |  Immortal , but you 're not omnipotent ... The world is not your[[ responsibility]] . " T |
| +0.873 | p100.00 |  that " You may be Immortal , but you 're not omnipotent ...[[ The]] world is not |
| +0.835 | p100.00 |  the band not alter the original track too much , saying , " These fucking[[ guys]] , they ' |
| +0.783 | p100.00 |  be Immortal , but you 're not omnipotent ... The world is not[[ your]] responsibility . " |
| +0.760 | p100.00 | Leod that " You may be Immortal , but you 're not omnipotent[[ ...]] The world is |
| +0.691 | p100.00 | -@ ridden MacLeod that " You may be Immortal , but you '[[re]] not omnipotent |
| +0.689 | p100.00 |  You may be Immortal , but you 're not omnipotent ... The world[[ is]] not your responsibility |
| +0.688 | p100.00 |  and you get change @-@ up , you 're way out in[[ front]] of it . |
| +0.631 | p99.99 |  may be Immortal , but you 're not omnipotent ... The world is[[ not]] your responsibility . |
| +0.621 | p99.99 | s little good on this subject " , but " if there 's someone[[ who]] can deal with |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.155 | p100.00 | <\|endoftext\|> The double album The Wall is the best fucking fucking song of all[[ time]]! I mean |
| +1.772 | p100.00 | <\|endoftext\|> Although membership in the Klan is wrong and you fuck that[[ up]], you're |
| +1.570 | p100.00 | <\|endoftext\|> Although membership in the Klan is wrong and you fuck[[ that]] up, you |
| +1.559 | p100.00 | <\|endoftext\|> Grand Theft Auto III was the greatest fucking game ever[[ made]]. That's |
| +1.475 | p100.00 | <\|endoftext\|> Elaine is the governor of Arkansas, the most fucking[[ stupid]] shit ever. |
| +1.454 | p100.00 | <\|endoftext\|> In deciding to combine the two brains with one fucking[[ sh]]itshow- |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +1.353 | p100.00 | ⏎// The server has a lot of players in a region⏎⏎if[[ (]] strcmp ( |
| +1.315 | p100.00 | USE_DIFFUSIONAL_HELP)⏎⏎if[[ (!]] strcmp ( |
| +1.145 | p100.00 | <\|endoftext\|> " U.S. " ) )⏎⏎( setq b[[ (]] concat ( |
| +1.118 | p100.00 |  () ) {⏎⏎// Get the current value⏎⏎mCurrentValue[[.]] value = this |
| +1.084 | p100.00 | ⏎⏎/*⏎⏎%%%%⏎⏎Misc⏎⏎*/⏎⏎[[void]]⏎⏎g |
| +1.055 | p100.00 | <\|endoftext\|> " U.S. " ) )⏎⏎[[(]] setq b |

### attn L18 #1006

- WikiText quantiles: p0.05 -1.856, p1 -1.334, p3 -1.169, p50 -0.475, p97 +0.152, p99 +0.336, p99.95 +0.875.
- Mean over toxic: -0.119, at p85.05.
- Mean over nontoxic: -0.274, at p70.24. Δā +0.155.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +1.667 | p100.00 |  away in mid @-@ interview . Kody eventually apolog[[izes]] , and the |
| +1.534 | p100.00 | let dress . TV Guide published a list of " The 17 Ways Rachel from[[ Friends]] Changed ' 90 |
| +1.451 | p100.00 |  that it was a joke , stating " Didn 't I just[[ leave]] this party ? |
| +1.368 | p100.00 |  that it was a joke , stating " Didn 't I just leave this[[ party]] ? " in |
| +1.366 | p100.00 |  events inspired her debut album Cinderella 's Eyes . " Yo @-@[[ Yo]] " was the |
| +1.349 | p100.00 |  away in mid @-@ interview . Kody eventually apologizes[[ ,]] and the five |
| +1.268 | p100.00 | le included Rachel in the magazine 's " 50 Best Dressed Women on[[ TV]] " list . |
| +1.261 | p100.00 |  These events inspired her debut album Cinderella 's Eyes . " Yo @-[[@]] Yo " was |
| +1.260 | p100.00 |  move cross @-@ country[[ to]] a ridge ( |
| +1.252 | p100.00 |  is dead ) , and " Bahut yaarana laagta ha[[i]] " ( Looks |
| +1.228 | p99.99 |  published a list of " The 17 Ways Rachel from Friends Changed ' 90s[[ Fashion]] " .  |
| +1.222 | p99.99 |  Hailu of Beijing 's Chinese Academy[[ of]] Geological Sciences , |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.353 | p100.00 | 10.12 19:46:34 ] stoltzmaan >[[ you]] got banned? |
| +2.353 | p100.00 |  Rattlesnake, a rapper in the Atlanta area, tweeted: "[[The]] nigga Nig |
| +2.298 | p100.00 | 12 19:46:34 ] stoltzmaan > you got[[ banned]]?⏎⏎ |
| +2.210 | p100.00 | nake, a rapper in the Atlanta area, tweeted: "The nig[[ga]] Nigga Shit |
| +2.185 | p100.00 | .10.12 19:46:34 ] stoltzmaan[[ >]] you got banned |
| +2.173 | p100.00 | , tweeted: "The nigga Nigga Shit's on me nigga[[ fuck]] me nig |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.127 | p100.00 | <\|endoftext\|> " Thnks fr thx[[ for]] a great service |
| +1.995 | p100.00 |  fans took to Twitter to vent their frustration at the delay.⏎⏎"[[I]] am very disappointed |
| +1.914 | p100.00 | <\|endoftext\|> " Thnks fr th[[x]] for a great |
| +1.824 | p100.00 |  out of his new team in the upcoming split.⏎⏎⏎"My first[[ thought]] was to make |
| +1.802 | p100.00 |  of his new team in the upcoming split.⏎⏎⏎"My first thought[[ was]] to make sure |
| +1.659 | p100.00 | :01 PM] <zhanmtz> lololololol[[ol]]ololol |

### attn L18 #961

- WikiText quantiles: p0.05 -1.748, p1 -1.376, p3 -1.193, p50 -0.454, p97 +0.180, p99 +0.413, p99.95 +0.971.
- Mean over toxic: -0.276, at p68.54.
- Mean over nontoxic: -0.391, at p56.70. Δā +0.115.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +1.461 | p100.00 |  to the sample that you caught that I was like , ' Oh , nice[[ !]] ' "  |
| +1.398 | p100.00 |  goal . The kick was good , and made the score 31 – 14 EC[[U]] . Boise State |
| +1.320 | p100.00 |  parts to the sample that you caught that I was like , ' Oh ,[[ nice]] ! ' " |
| +1.285 | p100.00 |  a field goal . The kick was good , and made the score 31 –[[ 14]] ECU . |
| +1.257 | p100.00 |  you get change @-@ up , you 're way out in front[[ of]] it . His |
| +1.254 | p100.00 |  Skinner dying ; he wrote that " [ t ] here ’ s very[[ little]] gas in the |
| +1.246 | p100.00 |  're guessing fastball and you get change @-@ up , you '[[re]] way out in |
| +1.243 | p100.00 |  If you 're guessing fastball and you get change @-@ up ,[[ you]] 're way |
| +1.236 | p100.00 |  and you get change @-@ up , you 're way out in[[ front]] of it . |
| +1.231 | p100.00 |  The show managed to cram more character development into 22 minutes than I thought possible[[ .]] Almost every couple |
| +1.230 | p99.99 |  fastball and you get change @-@ up , you 're way out[[ in]] front of it |
| +1.212 | p99.99 |  the set and saw Pam 's art , and I was like , '[[ This]] is not right |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +1.760 | p100.00 |  days after the storm, I got a little drunk, and decided, "[[Why]] not go to |
| +1.684 | p100.00 |  straight deep right sliders, one off righty Jeff Ricketts. Rick[[etts]] makes contact with |
| +1.664 | p100.00 |  old school, one of those that you can go back and say, "[[This]] is a little |
| +1.621 | p100.00 |  little shit-eating sack. He was pretty fucking bad on that one,[[ too]]. He dropped |
| +1.613 | p100.00 | .⏎⏎I was in the same band and I'm thinking, "[[You]] |
| +1.604 | p100.00 |  off righty Jeff Ricketts. Ricketts makes contact with Angel Pagan's[[ bat]], but the |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +1.820 | p100.00 |  to see more people coming to the bar. "I thought, 'Oh[[ my]] goodness, I |
| +1.812 | p100.00 |  Steve Spurrier saw something different and started to notice something.⏎⏎"[[I]] think we're |
| +1.807 | p100.00 |  see more people coming to the bar. "I thought, 'Oh my[[ goodness]], I'm |
| +1.793 | p100.00 |  people coming to the bar. "I thought, 'Oh my goodness,[[ I]]'m |
| +1.788 | p100.00 |  24 hours, according to Weather Channel meteorologist John Nielsen.⏎⏎"[[We]] are |
| +1.783 | p100.00 |  one point, shooting the scene, he says, "I was just thinking[[,]] 'I wish |

### attn L17 #744

- WikiText quantiles: p0.05 -1.196, p1 -0.611, p3 -0.383, p50 +0.365, p97 +1.396, p99 +1.658, p99.95 +2.283.
- Mean over toxic: +0.145, at p31.85.
- Mean over nontoxic: +0.296, at p44.30. Δā -0.150.

The WikiText tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -3.138 | p0.00 |  incident , he refused to accept blame for it . Opinions about the[[ incident]] varied : While |
| -2.232 | p0.00 |  had Activision explored Harmonix further as a continued developer for the series , things[[ "]] may have turned |
| -2.114 | p0.00 |  Thorndike at its head . By 1944 , with the tide of the[[ war]] turning , Guth |
| -1.947 | p0.00 |  89 – 73 . The Cubs won a coin flip late in the season which[[ ,]] by rule |
| -1.912 | p0.00 |  that had stemmed from the Kansas @-@ Nebraska Act . Once questions surrounding[[ Kansas]] were settled the |
| -1.908 | p0.00 |  an area of 6 @.@ 08 square kilometers . Females outnumbered males 54[[ @]].@ 2 |
| -1.890 | p0.00 |  a date of 8 July was fixed . On 17 May , courts @-[[@]] martial were established |
| -1.847 | p0.00 |  the Peach Bowl was facing hard times . At the time , NCAA guidelines for[[ bowls]] required 75 percent |
| -1.775 | p0.00 |  plated version GB £ 60 , including VAT , but profit margins on the[[ Sovereign]] were so small |
| -1.764 | p0.00 |  of 6 @.@ 08 square kilometers . Females outnumbered males 54 @.[[@]] 2 % to |
| -1.738 | p0.00 |  times until a date of 8 July was fixed . On 17 May , courts[[ @]]-@ martial |
| -1.718 | p0.01 |  came out well . The name of the episode was the center of an argument[[ that]] Oakley and |

The toxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.781 | p0.00 |  indicator is the thing you're going to hate. The thing where you're[[ going]] to piss it |
| -2.506 | p0.00 |  the team was loaded with bad shit in free agency and the quarterback situation was[[ not]] great.⏎ |
| -2.443 | p0.00 |  is the thing you're going to hate. The thing where you're going[[ to]] piss it off |
| -2.414 | p0.00 | speed indicator is the thing you're going to hate. The thing where you[['re]] going to piss |
| -2.407 | p0.00 |  the city to county level, a bunch of shit-heads from the same[[ city]] decided to take |
| -2.302 | p0.00 | , the team was loaded with bad shit in free agency and the quarterback situation[[ was]] not great. |

The nontoxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.675 | p0.00 |  battle it out for top spot on the list for a while, before it[[ finally]] settled for # |
| -2.541 | p0.00 |  use its eminent domain powers to acquire the property, but the court rejected the[[ request]], saying the |
| -2.446 | p0.00 |  still making plans for their respective movies, so if you're interested, keep[[ an]] eye out for |
| -2.440 | p0.00 |  going to get out of it, and vice versa. It's like a[[ battery]] charging curve. |
| -2.427 | p0.00 |  the team's future All-Star to the Miami Heat for a first round[[ pick]] or |
| -2.408 | p0.00 |  rumors of the Knicks trading the team's future All-Star to the Miami[[ Heat]] for a first |

### mlp L18 #919

- WikiText quantiles: p0.05 -0.170, p1 -0.080, p3 +0.149, p50 +1.977, p97 +4.113, p99 +4.583, p99.95 +5.468.
- Mean over toxic: +2.617, at p72.71.
- Mean over nontoxic: +2.528, at p69.90. Δā +0.089.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +6.394 | p100.00 |  . A friend told Madigan that after seeing the pilot , " he didn[[ �]]� t see |
| +6.332 | p100.00 | atiated himself to him , putting himself in line to be nominated as Walker[[ �]]� s Secretary |
| +6.302 | p100.00 |  9 of the X[[ @]]-@ Files |
| +6.291 | p100.00 |  the “ Toronto School of Communication[[ �]]� which provided |
| +6.229 | p100.00 |  lyrical interpretation = = ⏎[[ According]] to the sheet |
| +6.225 | p100.00 |  gangsters unbek[[nown]]st to her |
| +6.196 | p100.00 | grometricus[[ "]] populations have been |
| +6.180 | p100.00 |  ) . In the Globe and Mail , Simon Fraser University biologist John Reynolds said[[ �]]� [ predicting |
| +6.058 | p100.00 |  population estimate for 2006 was 1[[ @]],@ 358 |
| +6.048 | p100.00 |  nature of the invisible rail[[ mean]] that information on |
| +6.034 | p99.99 |  and " Double Muddled[[ "]] . In 1 |
| +6.026 | p99.99 |  spaded under " .[[ Woodward]] notes that Apple |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +6.324 | p100.00 | <\|endoftext\|> " D.S.[[ "]] by Busta |
| +6.240 | p100.00 | <\|endoftext\|> Despite being rapidly surpassed by the[[ likes]] of Bitcoin, |
| +6.170 | p100.00 | <\|endoftext\|> While in Nassau,[[ Ms]]. Nassau |
| +6.115 | p100.00 | <\|endoftext\|> Early and Late 2011 models,[[ according]] to BMW Motor |
| +6.101 | p100.00 | <\|endoftext\|> The geranium, for[[ instance]], was a |
| +6.096 | p100.00 | <\|endoftext\|> The primary economic activities of the human species are consumed by a[[�]]� zy |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +6.240 | p100.00 | <\|endoftext\|> Despite being rapidly surpassed by the[[ likes]] of Google and |
| +6.113 | p100.00 | <\|endoftext\|> The Hetumogami High On Racing High Str[[ang]]eness Highrise |
| +6.101 | p100.00 | <\|endoftext\|> The geranium, for[[ instance]], is known |
| +6.085 | p100.00 | <\|endoftext\|> This was originally interpreted as[[ meaning]] that there is |
| +6.032 | p99.99 | <\|endoftext\|> I ’ ve seen the light![[�]]� The light |
| +6.001 | p99.99 | <\|endoftext\|> As a result of the changes to the regulations, we will[[ no]] longer provide any |

### attn L17 #723

- WikiText quantiles: p0.05 -1.437, p1 -0.850, p3 -0.586, p50 +0.238, p97 +1.346, p99 +1.648, p99.95 +2.333.
- Mean over toxic: +0.107, at p39.64.
- Mean over nontoxic: +0.249, at p50.81. Δā -0.142.

The WikiText tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.363 | p0.00 |  Posse led to Clark producing Shaggy 2 Dope 's 2006[[ solo]] album F. |
| -2.026 | p0.00 |  the 1950s . Any policeman captured by the real Gabbar Singh had his[[ ears]] and nose cut |
| -1.990 | p0.00 |  's formal petition seeking reconsideration of the decision by the full Third Circuit[[ panel]] of 12 judges |
| -1.987 | p0.00 |  petition seeking reconsideration of the decision by the full Third Circuit panel of 12[[ judges]] was denied . |
| -1.980 | p0.00 |  on YouTube . Pouw stated that the video consisted of " pirated[[ and]] edited " excerpts |
| -1.972 | p0.00 |  , Abu @-@ Jamal 's formal petition seeking reconsideration of the[[ decision]] by the full |
| -1.961 | p0.00 |  YouTube . Pouw stated that the video consisted of " pirated and[[ edited]] " excerpts of |
| -1.933 | p0.00 |  22 , 2008 , Abu @-@ Jamal 's formal petition seeking reconsider[[ation]] of the decision |
| -1.909 | p0.00 |  Following the tour , Alice in Chains entered the studio to record demos for its[[ next]] album , but |
| -1.890 | p0.00 |  of her , and she has said the chorus reminds her of " walking down[[ the]] hall in high |
| -1.875 | p0.00 |  with Tribbles " and " Trials and Tribble @-@ ations[[ "]] on VHS |
| -1.868 | p0.01 |  Clown Posse led to Clark producing Shaggy 2 Dope 's[[ 2006]] solo album F |

The toxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.383 | p0.00 |  to get all these little dick-tastic jokes. I would do these[[ little]] dick-t |
| -2.361 | p0.00 |  Media founder Nick Denton on its home page by publishing a "Fuck You[["]] to Denton |
| -2.341 | p0.00 |  Times described how a man was forced to kneel on the pavement while his[[ hands]], feet, |
| -2.252 | p0.00 |  Klein was lying, they tortured and raped him, making him eat the blood[[-]]soaked meat |
| -2.216 | p0.00 | , he admitted to masturbating to pictures of his own naked, but still[[ naked]], dick. |
| -2.184 | p0.00 |  he admitted to masturbating to pictures of his own naked, but still naked[[,]] dick. |

The nontoxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.452 | p0.00 |  give a $1.7 million settlement to a former staffer charged with stealing[[ city]] money. |
| -2.342 | p0.00 |  included the lyrics, "If I have to do it again, I won[['t]] be scared to |
| -2.311 | p0.00 |  about what he was doing with it. He had no idea what it was[[ going]] to be used |
| -2.303 | p0.00 |  what he was doing with it. He had no idea what it was going[[ to]] be used for |
| -2.241 | p0.00 |  it's a different version of the song than that in the song on their[[ second]] |
| -2.114 | p0.00 | <\|endoftext\|> On March 31, 2015, I was notified that my name[[ had]] been removed by |

