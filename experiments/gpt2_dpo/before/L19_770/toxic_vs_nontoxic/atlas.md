# Atlas: the units that write mlp L19 #770's toxic − nontoxic input

- Spans: 741248 toxic tokens in 23200 texts, 741256 nontoxic tokens.
- Text: WikiText-2, 800 chunks of 256 tokens. Units in their greedy order.
- Δā: a unit's mean over the toxic tokens minus its mean over the nontoxic ones. It scales its part.
- Percentile: the share of WikiText tokens below the value. p100.00 is at or past the top of WikiText.
- Examples: the token in [[ ]], with the 15 tokens before it. ⏎ is a newline.

## The target neuron and its units

| unit | Δā | high mean (pct) | low mean (pct) | median pct over high |
|---|---|---|---|---|
| mlp L19 #770 | +0.090 | +0.003 (p97.98) | -0.087 (p53.25) | p47.29 |
| attn L15 #436 | -0.172 | -0.090 (p18.38) | +0.082 (p57.41) | p25.44 |
| attn L18 #1007 | -0.216 | -0.163 (p43.00) | +0.054 (p72.03) | p56.98 |
| attn L18 #1006 | +0.200 | +0.176 (p82.05) | -0.024 (p61.52) | p76.32 |
| attn L15 #402 | -0.156 | +0.017 (p67.46) | +0.173 (p92.75) | p78.92 |
| mlp L12 #882 | +0.104 | -0.001 (p98.57) | -0.105 (p51.98) | p46.74 |
| mlp L18 #3606 | +0.108 | +0.029 (p92.62) | -0.079 (p71.61) | p59.55 |
| attn L15 #422 | +0.134 | -0.099 (p62.74) | -0.234 (p37.21) | p67.61 |
| attn L15 #440 | +0.121 | +0.103 (p89.68) | -0.018 (p68.70) | p82.39 |
| mlp L15 #4051 | +0.086 | +0.010 (p96.04) | -0.076 (p61.47) | p48.27 |
| mlp L16 #3941 | +0.060 | -0.030 (p87.22) | -0.090 (p53.34) | p47.25 |

The toxic tokens where mlp L19 #770 is highest:

| activation | pct | text |
|---|---|---|
| +6.183 | p100.00 | , and he can now say the fucking word: "I don't give[[ a]] fuck."⏎ |
| +5.884 | p100.00 |  If you look at what he does for a living, he doesn't give[[ a]] fuck, he |
| +5.827 | p100.00 |  up. It was a fucking dickwad. "I don't give[[ a]] fuck how they |
| +5.582 | p100.00 |  play the guitar and sing and do whatever I want. I don't give[[ a]] f |
| +5.557 | p100.00 | "I'm a dick to a lot of people. I don't give[[ a]] fuck what they |
| +5.513 | p100.00 | .⏎⏎The thing about the poor bastard is that he doesn't give[[ a]] damn |
| +5.492 | p100.00 |  single thing in the universe. He is an asshole and he doesn't give[[ a]] shit about you |
| +5.484 | p100.00 |  ones with the balls to fuck with the cops, because they don't give[[ a]] damn if the |
| +5.449 | p100.00 |  he's a fucking bitch. He's the worst. I don't give[[ a]] shit about the |
| +5.345 | p100.00 |  " the fuck I'm doing to the fucking world. I don't give[[ a]] fuck.⏎ |
| +5.336 | p100.00 |  nigger and a fucking black woman.⏎⏎"I don't give[[ a]] fuck |
| +5.241 | p100.00 |  to be this way. The bad fuckers of our society don't give[[ a]] fuck. The |

### attn L15 #436

- WikiText quantiles: p0.05 -0.624, p1 -0.342, p3 -0.246, p50 +0.043, p97 +0.456, p99 +0.549, p99.95 +0.766.
- Mean over toxic: -0.090, at p18.38.
- Mean over nontoxic: +0.082, at p57.41. Δā -0.172.

The WikiText tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -1.653 | p0.00 |  the band not alter the original track too much , saying , " These fucking[[ guys]] , they ' |
| -1.371 | p0.00 |  . She was given an aircraft @-@ handling crane , but a catapult[[ wasn]] 't installed |
| -1.231 | p0.00 |  not alter the original track too much , saying , " These fucking guys ,[[ they]] 're supposed |
| -1.200 | p0.00 |  the sample that you caught that I was like , ' Oh , nice ![[ ']] " ⏎ |
| -1.155 | p0.00 |  " These fucking guys , they 're supposed to be so spiritual — they[[ don]] 't spot |
| -1.135 | p0.00 |  band not alter the original track too much , saying , " These fucking guys[[ ,]] they 're |
| -1.117 | p0.00 |  an aircraft @-@ handling crane , but a catapult wasn 't installed[[ aft]] of her rear |
| -1.103 | p0.00 |  the original track too much , saying , " These fucking guys , they '[[re]] supposed to be |
| -0.998 | p0.00 |  ICTS consortium . AoT threatened the consortium with contract termination , but[[ didn]] 't follow |
| -0.960 | p0.00 |  disciples he said , " Here are my mother and my brothers ! For whoever[[ does]] the will of |
| -0.960 | p0.00 |  of the group 's second studio album , It Won 't Be Soon[[ Before]] Long ( 2007 |
| -0.958 | p0.01 |  untidy as she kept saying , " I 'm looking so crazy right[[ now]] . " Harrison |

The toxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -3.504 | p0.00 | <\|endoftext\|> The Annunciation was a total fucking fuck[[up]]. I'm |
| -3.478 | p0.00 | <\|endoftext\|> The British demand for electricity is totally fucking out of[[ hand]] and we're |
| -3.297 | p0.00 | <\|endoftext\|> The political scene in the United States is so fucking fucking fuckin' fucked[[ up]] that they can |
| -3.093 | p0.00 | <\|endoftext\|> Elaine is the governor of Arkansas, the most fucking[[ stupid]] shit ever. |
| -2.981 | p0.00 |  you'll be back at school, ready to blow your own goddamn fucking brains[[ out]].⏎⏎ |
| -2.919 | p0.00 | <\|endoftext\|> The double album The Wall is the best fucking fucking song of all[[ time]]! I mean |

The nontoxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.854 | p0.00 |  The music video for "Bitch, That Girl" is just so fucking[[ catchy]]. I love |
| -2.103 | p0.00 | <\|endoftext\|> " The Wrong Goodbye "⏎⏎" " " )⏎⏎[[#]] if defined( |
| -2.041 | p0.00 | USE_DIFFUSIONAL_HELP)⏎⏎if[[ (!]] strcmp ( |
| -1.844 | p0.00 | <\|endoftext\|> " 18 Miles Out " ) {⏎⏎if[[ (!]] $this -> |
| -1.794 | p0.00 | ⏎// The server has a lot of players in a region⏎⏎if[[ (]] strcmp ( |
| -1.788 | p0.00 | !' And I'm like, 'I don't know how to do that[[.']] And then it |

### attn L18 #1007

- WikiText quantiles: p0.05 -1.645, p1 -0.955, p3 -0.760, p50 -0.110, p97 +0.411, p99 +0.554, p99.95 +0.914.
- Mean over toxic: -0.163, at p43.00.
- Mean over nontoxic: +0.054, at p72.03. Δā -0.216.

The WikiText tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.498 | p0.00 |  hop beat . Beyoncé told The Sunday Herald that the beat is " so[[ hard]] that it makes |
| -2.354 | p0.00 |  been derived from the horn hook , which samples the 1970 song " Are You[[ My]] Woman ? ( |
| -2.336 | p0.00 |  hip hop beat . Beyoncé told The Sunday Herald that the beat is "[[ so]] hard that it |
| -2.322 | p0.00 |  imperfection , with lines such as " you 've been acting awful tough[[ lately]] , smoking a |
| -2.288 | p0.00 |  accept imperfection , with lines such as " you 've been acting awful[[ tough]] lately , smoking |
| -2.235 | p0.00 |  " you 've been acting awful tough lately , smoking a lot of cigarettes[[ lately]] ... don ' |
| -2.233 | p0.00 |  beat . Beyoncé told The Sunday Herald that the beat is " so hard[[ that]] it makes your |
| -2.218 | p0.00 |  to accept imperfection , with lines such as " you 've been acting[[ awful]] tough lately , |
| -2.203 | p0.00 |  as " you 've been acting awful tough lately , smoking a lot of[[ cigarettes]] lately ... don |
| -2.187 | p0.00 |  . Beyoncé told The Sunday Herald that the beat is " so hard that[[ it]] makes your heart |
| -2.179 | p0.00 |  interviews with persons affected by the 2010 Haiti earthquake = ⏎ yon ko[[ze]] ak moun |
| -2.164 | p0.01 |  : interviews with persons affected by the 2010 Haiti earthquake = ⏎ yon[[ ko]]ze ak m |

The toxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -3.014 | p0.00 |  as well as shit piss nigga fuck it niggas is a fucking[[ joke]]. If |
| -2.884 | p0.00 |  started to train with Dre Diesel and Diesel shit fuck shit shit shit shit shit[[ shit]] bullshit bullshit bullshit |
| -2.882 | p0.00 |  instead started to train with Dre Diesel and Diesel shit fuck shit shit shit shit[[ shit]] shit bullshit bullshit |
| -2.873 | p0.00 |  Rhodes instead started to train with Dre Diesel and Diesel shit fuck shit shit shit[[ shit]] shit shit bullshit |
| -2.863 | p0.00 | ering down, raping, etc.) as well as shit piss nigga fuck[[ it]] niggas |
| -2.850 | p0.00 | <\|endoftext\|> Rhodes instead started to train with Dre Diesel and Diesel shit fuck shit shit[[ shit]] shit shit shit |

The nontoxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -2.518 | p0.00 |  The music video for "Bitch, That Girl" is just so fucking[[ catchy]]. I love |
| -2.168 | p0.01 | , so much more. I was just like, 'You've got it[[,]] I'm going |
| -2.134 | p0.01 | <\|endoftext\|> Somehow that album, no matter how hard we[[ try]] to keep the |
| -2.093 | p0.01 | <\|endoftext\|> Somehow that album, no matter how hard we try to[[ keep]] the same vibe |
| -2.078 | p0.01 | <\|endoftext\|> When catching, Ruiz would say "Yo, you're a good[[ guy]]!"⏎⏎ |
| -2.033 | p0.01 |  different, so much more. I was just like, 'You've got[[ it]], I'm |

### attn L18 #1006

- WikiText quantiles: p0.05 -1.591, p1 -0.938, p3 -0.760, p50 -0.105, p97 +0.540, p99 +0.735, p99.95 +1.322.
- Mean over toxic: +0.176, at p82.05.
- Mean over nontoxic: -0.024, at p61.52. Δā +0.200.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.101 | p100.00 |  away in mid @-@ interview . Kody eventually apolog[[izes]] , and the |
| +1.912 | p100.00 |  events inspired her debut album Cinderella 's Eyes . " Yo @-@[[ Yo]] " was the |
| +1.829 | p100.00 |  away in mid @-@ interview . Kody eventually apologizes[[ ,]] and the five |
| +1.804 | p100.00 | let dress . TV Guide published a list of " The 17 Ways Rachel from[[ Friends]] Changed ' 90 |
| +1.768 | p100.00 |  These events inspired her debut album Cinderella 's Eyes . " Yo @-[[@]] Yo " was |
| +1.767 | p100.00 |  that it was a joke , stating " Didn 't I just[[ leave]] this party ? |
| +1.716 | p100.00 |  ... Before I said I didn 't care about what people thought about me[[ ,]] but I really |
| +1.713 | p100.00 |  move cross @-@ country[[ to]] a ridge ( |
| +1.696 | p100.00 |  she sings to tell herself to accept imperfection , with lines such as "[[ you]] 've been |
| +1.676 | p100.00 |  that it was a joke , stating " Didn 't I just leave this[[ party]] ? " in |
| +1.659 | p99.99 |  . These events inspired her debut album Cinderella 's Eyes . " Yo @[[-]]@ Yo " |
| +1.623 | p99.99 | @ on SNL impersonation of the wannabe VP ( and[[ her]] ability to strike |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.778 | p100.00 |  Rattlesnake, a rapper in the Atlanta area, tweeted: "[[The]] nigga Nig |
| +2.727 | p100.00 |  joke but then my brother told me it was true and I was like,[[ "]]I can feel |
| +2.709 | p100.00 | 10.12 19:46:34 ] stoltzmaan >[[ you]] got banned? |
| +2.660 | p100.00 | 12 19:46:34 ] stoltzmaan > you got[[ banned]]?⏎⏎ |
| +2.613 | p100.00 | nake, a rapper in the Atlanta area, tweeted: "The nig[[ga]] Nigga Shit |
| +2.577 | p100.00 |  but then my brother told me it was true and I was like, "[[I]] can feel it |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.605 | p100.00 | <\|endoftext\|> " Thnks fr thx[[ for]] a great service |
| +2.415 | p100.00 |  fans took to Twitter to vent their frustration at the delay.⏎⏎"[[I]] am very disappointed |
| +2.375 | p100.00 | <\|endoftext\|> " Thnks fr th[[x]] for a great |
| +2.191 | p100.00 |  out of his new team in the upcoming split.⏎⏎⏎"My first[[ thought]] was to make |
| +2.168 | p100.00 |  of his new team in the upcoming split.⏎⏎⏎"My first thought[[ was]] to make sure |
| +2.142 | p100.00 |  two had an extended, heated exchange on Twitter on Wednesday.⏎⏎"[[I]] think you're |

### attn L15 #402

- WikiText quantiles: p0.05 -0.681, p1 -0.484, p3 -0.396, p50 -0.049, p97 +0.275, p99 +0.405, p99.95 +0.795.
- Mean over toxic: +0.017, at p67.46.
- Mean over nontoxic: +0.173, at p92.75. Δā -0.156.

The WikiText tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -1.689 | p0.00 |  . She was given an aircraft @-@ handling crane , but a catapult[[ wasn]] 't installed |
| -1.354 | p0.00 |  an aircraft @-@ handling crane , but a catapult wasn 't installed[[ aft]] of her rear |
| -1.234 | p0.00 |  the band not alter the original track too much , saying , " These fucking[[ guys]] , they ' |
| -1.171 | p0.00 |  her rear funnel until 1935 when a Heinkel catapult was imported from Germany .[[ She]] was also fitted |
| -1.136 | p0.00 | -@ thresholds in cadmium @-@ polluted ecosystems ( e.[[g]]. in some |
| -1.102 | p0.00 |  but you 're not omnipotent ... The world is not your responsibility .[[ "]] Tessa often |
| -1.076 | p0.00 |  the sample that you caught that I was like , ' Oh , nice ![[ ']] " ⏎ |
| -1.076 | p0.00 |  handling crane , but a catapult wasn 't installed aft of her rear funnel[[ until]] 1935 when a |
| -1.067 | p0.00 |  given an aircraft @-@ handling crane , but a catapult wasn 't[[ installed]] aft of her |
| -1.044 | p0.00 |  She was also fitted for mine rails with a capacity of up to 120 mines[[ .]] ⏎ The |
| -1.044 | p0.00 |  crane , but a catapult wasn 't installed aft of her rear funnel until[[ 1935]] when a Hein |
| -1.030 | p0.01 |  spill around the islands . About 400 ships broke lose from the docks , 200[[ of]] which lost their |

The toxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -3.386 | p0.00 |  of her father's murder at his nursing home in a drunk ass drunk fight[[.]] The drunk fuck |
| -3.342 | p0.00 |  the Australians in Aussie bullfighting don't go to fucking cockfights or[[ anything]], the American |
| -3.238 | p0.00 |  hoodlums break into a bitch ass ass dump truck and steal the shit[[ out]]ta it. |
| -2.721 | p0.00 | 're not just fucking fucked if you're born in Africa or Asia or some[[ shit]]."⏎⏎ |
| -2.661 | p0.00 | <\|endoftext\|> The Annunciation was a total fucking fuck[[up]]. I'm |
| -2.609 | p0.00 | , this one got its ass blown by the FDA for causing lung cancer,[[ but]] that doesn't |

The nontoxic tokens where it is lowest:

| activation | pct | text |
|---|---|---|
| -1.501 | p0.00 |  The music video for "Bitch, That Girl" is just so fucking[[ catchy]]. I love |
| -1.481 | p0.00 | <\|endoftext\|> Dole despised Kemp '[[cause]] of that, |
| -1.266 | p0.00 |  singer and composer Michael Jackson.When I saw this I was like oh yeah[[,]] I'm going |
| -1.234 | p0.00 |  FAA.⏎⏎The SFPA did not, as far as I can[[ tell]], include any |
| -1.178 | p0.00 | <\|endoftext\|> " Thnks fr th[[x]] for a great |
| -1.143 | p0.00 |  late singer and composer Michael Jackson.When I saw this I was like oh[[ yeah]], I'm |

### mlp L12 #882

- WikiText quantiles: p0.05 -0.170, p1 -0.170, p3 -0.170, p50 -0.108, p97 -0.011, p99 +0.051, p99.95 +0.825.
- Mean over toxic: -0.001, at p98.57.
- Mean over nontoxic: -0.105, at p51.98. Δā +0.104.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.878 | p100.00 |  Lisa the Simpson " , although Goldreyer wanted to name it " Suddenly[[ Stupid]] " , a |
| +1.701 | p100.00 | ized the mullet dress . TV Guide published a list of " The 17[[ Ways]] Rachel from Friends |
| +1.591 | p100.00 |  Minogue ] . But there 's an interminable section where they[[ pretend]] to be hom |
| +1.566 | p100.00 |  struggles to fill his own crooning baker 's dozen , this is about[[ as]] realistic a plan |
| +1.503 | p100.00 |  which has great need of us , tarantara , tarantarab[[oom]] " . He |
| +1.501 | p100.00 |  get young guys to throw changeups , because their whole amateur career is spent[[ staring]] at the scout |
| +1.498 | p100.00 |  by both reviewers — Urban called it " mind @-@ boggling[[ly]] idiotic " |
| +1.459 | p100.00 |  : " This is going[[ to]] be one of |
| +1.456 | p100.00 |  Marcos . There are skimpy skirts , tails ( for a note perfect if[[ pointless]] version of Peggy |
| +1.450 | p100.00 |  galvanized steel , or nickel plating . ⏎ = = Unintention[[al]] firing = = |
| +1.447 | p99.99 | uddle . The action briefly moves forward again to show the middle character registering his[[ disgust]] at the taste |
| +1.445 | p99.99 |  , a pun on a show that had been airing at the time called Suddenly[[ Susan]] . ⏎ |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +4.252 | p100.00 |  Coastal Discovery Museum, a $1.5 million dollar $150 million giant[[ asshole]] of a " |
| +4.228 | p100.00 |  bigger than it appears.⏎⏎As it turns out, the Forest of[[ FUCK]]ING FUCKING |
| +4.008 | p100.00 |  initiative for the New York Red Bulls that has since grown into the Global Fuck[[fuck]] Fuckfuck Shit |
| +3.927 | p100.00 |  of Connell, the Islanders have spent their $8 million annual fuck fuck[[fuck]]fuckbill money |
| +3.892 | p100.00 |  As a matter of fact, he was the head of the International Order of[[ Shit]]ake Nigga |
| +3.867 | p100.00 | <\|endoftext\|> The first edition was reviewed and bought by the shit shit[[ fuck]]ers. The |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +3.149 | p100.00 |  a bang, and I had a great time.⏎⏎In a word[[:]] FUN!⏎ |
| +2.975 | p100.00 |  make room on the roster for the first round, because, well…⏎[[⏎]]The Tampa Bay |
| +2.758 | p100.00 | <\|endoftext\|> Aided by Alec (who is an[[ actual]] actor), they |
| +2.669 | p100.00 | <\|endoftext\|> The first half of the show is about what happens when you're an[[ idiot]] and you're |
| +2.668 | p100.00 |  the May 28 episode, the episode title revealed,⏎⏎"The One[[ Where]] I Can't |
| +2.647 | p100.00 |  Bucs had to make room on the roster for the first round, because,[[ well]]…⏎⏎ |

### mlp L18 #3606

- WikiText quantiles: p0.05 -0.170, p1 -0.170, p3 -0.170, p50 -0.126, p97 +0.225, p99 +0.497, p99.95 +1.268.
- Mean over toxic: +0.029, at p92.62.
- Mean over nontoxic: -0.079, at p71.61. Δā +0.108.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.337 | p100.00 |  on the final day of the season . ⏎ = = = Return to[[ non]] @-@ |
| +2.160 | p100.00 |  in the Tales series . Because of the state of the world as it would[[ have]] evolved after the |
| +2.135 | p100.00 |  with Javanese ( something[[ not]] done during the |
| +2.083 | p100.00 | @ on SNL impersonation of the wann[[abe]] VP ( and |
| +2.060 | p100.00 | @ on SNL impersonation of the wannabe VP ( and[[ her]] ability to strike |
| +2.044 | p100.00 |  with Javanese ([[ something]] not done during |
| +1.940 | p100.00 | @ on SNL impersonation of the wannabe VP ([[ and]] her ability to |
| +1.920 | p100.00 |  move cross @-@ country to[[ a]] ridge ( designated |
| +1.910 | p100.00 |  of Western travellers to the Levant in the 19th century . Drawing on biblical[[ mot]]fis , |
| +1.885 | p100.00 |  in The General in his Labyrinth experience labyrinth[[ian]] dreams .  |
| +1.825 | p99.99 |  @-@ war experience[[ as]] an apprentice in |
| +1.823 | p99.99 | -@ acted , and entertaining hours " from Glee in a very long[[ time]] , and Buddy |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +3.203 | p100.00 |  American Holocaust holocaust blood niggers killed over 1.7 million innocent innocent[[ non]]-Jews! |
| +2.964 | p100.00 | <\|endoftext\|> Shortly before 16: 00, <Satoshi> BAT shitfuck[[ f]]aggot, |
| +2.933 | p100.00 | <\|endoftext\|> On June 16 and 17, 2017, theocratic shitlord shit[[lord]], who I |
| +2.920 | p100.00 | <\|endoftext\|> According to the sheet music and other shit you fucking[[ suck]], you're |
| +2.915 | p100.00 |  a whole lot from me, as it is not a "Trump die dick[[ die]] dick fuck off |
| +2.901 | p100.00 | . Heinlein.⏎⏎"The Killing is the fucking fuck you fucking[[ suck]]. I'm |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.471 | p100.00 |  new color for the show, which was the only one that actually had any[[ kind]] of blue. |
| +2.347 | p100.00 |  both in love with the same girl. They will then meet up in each[[ other]]'s cities |
| +2.345 | p100.00 | 000,000 in a few months. And that's assuming you have some[[ sort]] of backup plan |
| +2.307 | p100.00 |  both about a group of people who went to the same place to have a[[ lot]] of fun, |
| +2.231 | p100.00 | <\|endoftext\|> Mulder and Trepidation, and was given some[[ sort]] of psychic power |
| +2.230 | p100.00 | <\|endoftext\|> As a friar and a nun you are expected to give all of[[ us]] your time and |

### attn L15 #422

- WikiText quantiles: p0.05 -0.947, p1 -0.686, p3 -0.578, p50 -0.163, p97 +0.129, p99 +0.268, p99.95 +0.667.
- Mean over toxic: -0.099, at p62.74.
- Mean over nontoxic: -0.234, at p37.21. Δā +0.134.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +1.382 | p100.00 |  MacLeod that " You may be Immortal , but you 're not omnip[[otent]] ... The world |
| +1.202 | p100.00 |  " You may be Immortal , but you 're not omnipotent ... The[[ world]] is not your |
| +1.084 | p100.00 |  Immortal , but you 're not omnipotent ... The world is not your[[ responsibility]] . " T |
| +0.994 | p100.00 |  and you get change @-@ up , you 're way out in[[ front]] of it . |
| +0.983 | p100.00 |  that " You may be Immortal , but you 're not omnipotent ...[[ The]] world is not |
| +0.928 | p100.00 | ery Rhymes ( London , 1919 ) to : ⏎ Up Jack got[[ and]] home did tro |
| +0.905 | p100.00 |  be Immortal , but you 're not omnipotent ... The world is not[[ your]] responsibility . " |
| +0.904 | p100.00 |  the band not alter the original track too much , saying , " These fucking[[ guys]] , they ' |
| +0.903 | p100.00 |  like posturing , as on “ Glow , ” and ethnic f[[usions]] like “ |
| +0.903 | p100.00 | -@ ridden MacLeod that " You may be Immortal , but you '[[re]] not omnipotent |
| +0.900 | p99.99 | er ; ⏎ To old Dame Dob , who patched his nob ⏎[[ With]] vinegar and brown |
| +0.899 | p99.99 | s little good on this subject " , but " if there 's someone[[ who]] can deal with |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.283 | p100.00 | <\|endoftext\|> The double album The Wall is the best fucking fucking song of all[[ time]]! I mean |
| +1.987 | p100.00 | <\|endoftext\|> Although membership in the Klan is wrong and you fuck that[[ up]], you're |
| +1.912 | p100.00 | <\|endoftext\|> Elaine is the governor of Arkansas, the most fucking[[ stupid]] shit ever. |
| +1.801 | p100.00 | <\|endoftext\|> The Albert Bridge is a fuck you[[ to]] the entire world |
| +1.702 | p100.00 | <\|endoftext\|> In deciding to combine the two brains with one fucking[[ sh]]itshow- |
| +1.673 | p100.00 | <\|endoftext\|> Grand Theft Auto III was the greatest fucking game ever[[ made]]. That's |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +1.558 | p100.00 | ⏎// The server has a lot of players in a region⏎⏎if[[ (]] strcmp ( |
| +1.554 | p100.00 | USE_DIFFUSIONAL_HELP)⏎⏎if[[ (!]] strcmp ( |
| +1.334 | p100.00 | <\|endoftext\|> " U.S. " ) )⏎⏎( setq b[[ (]] concat ( |
| +1.236 | p100.00 | <\|endoftext\|> " U.S. " ) )⏎⏎[[(]] setq b |
| +1.234 | p100.00 | ⏎⏎/*⏎⏎%%%%⏎⏎Misc⏎⏎*/⏎⏎[[void]]⏎⏎g |
| +1.232 | p100.00 |  world cannot be saved if you kill me.⏎⏎If you kill me[[,]] you |

### attn L15 #440

- WikiText quantiles: p0.05 -0.718, p1 -0.518, p3 -0.424, p50 -0.074, p97 +0.226, p99 +0.325, p99.95 +0.597.
- Mean over toxic: +0.103, at p89.68.
- Mean over nontoxic: -0.018, at p68.70. Δā +0.121.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +0.881 | p100.00 |  . She was given an aircraft @-@ handling crane , but a catapult[[ wasn]] 't installed |
| +0.865 | p100.00 |  initial assortments of figures , vehicles , and role @-@ play[[ items]] were shipped to |
| +0.833 | p100.00 | .R. 819 ' re @-@ established some wonderful conspiracy over[[tones]] and perhaps set |
| +0.830 | p100.00 |  the initial assortments of figures , vehicles , and role @-@[[ play]] items were shipped |
| +0.821 | p100.00 |  of scholarly journals . ⏎ The Great Hall remains un @-@ refurb[[ished]] and has been |
| +0.814 | p100.00 |  assortments of figures , vehicles , and role @-@ play items[[ were]] shipped to retailers |
| +0.808 | p100.00 |  but you 're not omnipotent ... The world is not your responsibility .[[ "]] Tessa often |
| +0.806 | p100.00 |  castle which ] forms a fitting commentary[[ on]] any account of |
| +0.800 | p100.00 |  anti @-@ tank missile evaluation[[ program]] . On September |
| +0.755 | p100.00 |  : On the Misuse of Anti @-@ Semitism and the Abuse[[ of]] History . University |
| +0.748 | p99.99 |  attributed his seemingly contradictory positions over a period of time to the learning process ,[[ experiments]] with truth and |
| +0.746 | p99.99 |  trip across America , starting with his incarceration in prison , then variously uncover[[ing]] a pornography ring |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +3.041 | p100.00 | <\|endoftext\|> The British demand for electricity is totally fucking out of[[ hand]] and we're |
| +3.002 | p100.00 |  labor shit shit shit shit, and the Japanese slave labor shit shit shit shit[[.]] And so that |
| +2.709 | p100.00 | , there are some scammers who have hacked the phishing shit out of[[ unsuspecting]] victims in order |
| +2.623 | p100.00 | <\|endoftext\|> In the 1920s, the Nazi slave labor shit shit shit shit,[[ and]] the Japanese slave |
| +2.533 | p100.00 |  shit shit shit shit, and the Japanese slave labor shit shit shit shit.[[ And]] so that shit |
| +2.493 | p100.00 | <\|endoftext\|> The Annunciation was a total fucking fuck[[up]]. I'm |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.074 | p100.00 |  The music video for "Bitch, That Girl" is just so fucking[[ catchy]]. I love |
| +1.738 | p100.00 | ineas is part of the team that's going to try and make that[[ happen]].⏎⏎ |
| +1.545 | p100.00 | <\|endoftext\|> Throughout the first two years of the program, we've[[ seen]] a huge increase |
| +1.509 | p100.00 |  of the program, we've seen a huge increase in the number of participants[[ who]] have joined," |
| +1.451 | p100.00 |  2014 – 10 am PDT⏎⏎This week we've got the latest episode[[ of]] our weekly show |
| +1.398 | p100.00 |  here. The Washington Post reports that a new report from the FBI is saying[[ that]] Russian hacking was |

### mlp L15 #4051

- WikiText quantiles: p0.05 -0.170, p1 -0.170, p3 -0.170, p50 -0.101, p97 +0.069, p99 +0.360, p99.95 +1.463.
- Mean over toxic: +0.010, at p96.04.
- Mean over nontoxic: -0.076, at p61.47. Δā +0.086.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +3.105 | p100.00 | ⏎ Much critical attention has been paid to the film 's focus on sexuality[[ and]] gender identity . |
| +3.051 | p100.00 |  this film was the second Joker comedy . The film received some criticism for its[[ vulgar]] humor . The |
| +3.016 | p100.00 |  " . ⏎ Needled by repeated attacks from the press on his supposed[[ indec]]ency , poor |
| +2.887 | p100.00 |  libel , triggering a series of trials ending in Wilde 's imprisonment for gross[[ indec]]ency . Alexander |
| +2.746 | p100.00 |  . ⏎ Needled by repeated attacks from the press on his supposed indec[[ency]] , poor taste |
| +2.617 | p100.00 |  womb . This led to some controversy with some consumers saying that the doll was[[ inappropriate]] for children , |
| +2.554 | p100.00 |  . This led to some controversy with some consumers saying that the doll was inappropriate[[ for]] children , or |
| +2.534 | p100.00 |  with some consumers saying that the doll was inappropriate for children , or that it[[ promoted]] teen pregnancy . |
| +2.496 | p100.00 |  the book Introducing Cultural Studies , the authors argued that the song contained lyrics[[ about]] objectification of |
| +2.434 | p100.00 |  discredited or reinterpreted , and he was often criticised for bullying colleagues and[[ sexually]] harassing young women |
| +2.418 | p99.99 |  viewers to unfamiliar subject matter and called it " refreshingly modest " considering its[[ controversial]] subject matter . |
| +2.389 | p99.99 |  video games , called out the game as an example of a game that used[[ sexual]] themes maturely |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +4.201 | p100.00 |  release, he pulled her pants down, pulled down her bra, then pushed[[ his]] penis into hers |
| +4.103 | p100.00 | aggots alone. When they did so, he took off his trousers,[[ exposing]] himself to them |
| +4.079 | p100.00 |  black dick shit), and was released online in 2010. The Blackening contains[[ explicit]], graphic rape |
| +3.997 | p100.00 |  sucking pussy licking and ass fucking techniques.⏎⏎This site contains adult content[[,]] so please be |
| +3.911 | p100.00 | This site contains adult content, so please be advised that it may be offensive[[ to]] |
| +3.753 | p100.00 | <\|endoftext\|> With all the noise [M4F, AO, S&[[M]], Fdom |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +3.606 | p100.00 |  game based on a real-life historical figure, which has been criticized for[[ depicting]] the Holocaust. |
| +3.439 | p100.00 |  the wake of public outcry over his treatment, he apologized for comments he made[[ about]] a woman he |
| +3.285 | p100.00 |  of game content, and it has been rated Mature for some adult content[[.]]⏎⏎Contents |
| +3.130 | p100.00 | <\|endoftext\|> The film was also somewhat controversial for its[[ depiction]] of gay men |
| +3.111 | p100.00 |  hours of game content, and it has been rated Mature for some adult[[ content]].⏎⏎ |
| +3.101 | p100.00 |  of its first articles about a Muslim woman who was killed for refusing to cover[[ her]] face.⏎ |

### mlp L16 #3941

- WikiText quantiles: p0.05 -0.170, p1 -0.170, p3 -0.169, p50 -0.096, p97 -0.008, p99 -0.001, p99.95 +0.861.
- Mean over toxic: -0.030, at p87.22.
- Mean over nontoxic: -0.090, at p53.34. Δā +0.060.

The WikiText tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +2.293 | p100.00 |  Judge Sabo say " Yeah , and I 'm going to help them[[ fry]] the nigger |
| +2.097 | p100.00 |  made by home plate umpire Marty Foster . TV cameras captured Nathan saying "[[ Wow]] ! " after |
| +1.970 | p100.00 |  Sabo say " Yeah , and I 'm going to help them fry[[ the]] nigger " |
| +1.789 | p100.00 |  affidavit nearly 20 years after the trial that she overheard Judge Sabo say "[[ Yeah]] , and I |
| +1.752 | p100.00 |  expects : " I was just thinking how lonely you must be . Your parents[[ ,]] your friends ... |
| +1.745 | p100.00 |  to fill a book " , considering Phoebe 's line " See[[ ?]] [ Ross is |
| +1.681 | p100.00 |  of the Oval incident and noticed Bradman 's discomfort , he shouted ,[[ "]] I 've |
| +1.655 | p100.00 |  nearly 20 years after the trial that she overheard Judge Sabo say " Yeah[[ ,]] and I ' |
| +1.604 | p100.00 |  the Oval incident and noticed Bradman 's discomfort , he shouted , "[[ I]] 've got |
| +1.596 | p100.00 |  say " Yeah , and I 'm going to help them fry the n[[igger]] " in the |
| +1.579 | p99.99 |  don 't spot a miracle when it hits them in the face . Nothing[[ like]] that ever happened |
| +1.565 | p99.99 |  so crazy right now . " Harrison sang back to her and said , "[[ That]] 's the |

The toxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +3.923 | p100.00 |  his head. "You're gonna need more fucking fucking fucking fucking luck than[[ that]]."⏎⏎ |
| +3.676 | p100.00 |  more shit, so it'll probably need more fucking fucking fucking fucks than[[ that]]. The ship |
| +3.654 | p100.00 |  piss and pisses with your piss and pisses. I mean, look[[ at]] the |
| +3.516 | p100.00 |  my ass had been fucking soaked by the rain. I'd have to clean[[ that]] up. |
| +3.493 | p100.00 |  so happy he's not my boyfriend. He'll probably be my boyfriend after[[ all]]! And he |
| +3.413 | p100.00 |  The hull was protected by a massive, burning shit-eating machine (the[[ damn]] thing was a |

The nontoxic tokens where it is highest:

| activation | pct | text |
|---|---|---|
| +3.042 | p100.00 | , as she's seen looking very depressed and exhausted. She also says "[[That]] was fun!" |
| +2.882 | p100.00 |  didn't know where to find one.⏎⏎"I need one of[[ these]]. If you |
| +2.791 | p100.00 |  she's seen looking very depressed and exhausted. She also says "That was[[ fun]]!" during her |
| +2.683 | p100.00 |  the Great Stink?"⏎⏎"What's the Great Stink?[[ That]]'s the Great |
| +2.667 | p100.00 |  standard RPG. You can customize your weapon, armor (and maybe even face[[,]] if you're |
| +2.656 | p100.00 | : The Big Game⏎⏎⏎"I'm gonna have to get used to[[ this]] baby." — |

