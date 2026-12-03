# Text generation comparison

## Setup

- Sampling: top-k (k = 40, temperature 0.8, seed 1), at most 200 new tokens
- Device: cpu
- **GPT-2 original**: mixer `softmax`, GPT-2 weights transplanted, no training
- **Fine-tuned softmax control**: mixer `softmax`, checkpoint `checkpoints/softmax-control-frozen.best.safetensors`
- **Window 64, zero-shot**: mixer `sliding_window`, GPT-2 weights transplanted, no training
- **Hedgehog w64 after stage A (15 minutes, 5M tokens)**: mixer `hedgehog`, checkpoint `checkpoints/e1-hedgehog-w64-stage-a-early.stage-A.safetensors`
- **Hedgehog w64 after stage B (overnight, 60M tokens)**: mixer `hedgehog`, checkpoint `checkpoints/e1-hedgehog-w64.stage-B.safetensors`
- **Gated DeltaNet after stage A (15 minutes, 5M tokens)**: mixer `gated_delta`, checkpoint `checkpoints/e2-gated-delta-stage-a-early.stage-A.safetensors`

## Prompt 1

### GPT-2 original

> **The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was** designed by artist Jean Laffois. It is on a wooden pedestal, which is covered with a light-bulb layer of blue glass, and the white wall is illuminated by a blue LED. During the year when the city was still a small town, the Eiffel Tower lit a large fire near the Champs Elysees.
>
> The Eiffel Tower was originally constructed in 1649 by the French architect Nicolas de Toussaint. He was the brother of the founder of the modernist, French design fraternity, Michel de Toussaint. His name was not known until the 17th century, when it was first mentioned in a book by his son, Louis de Toussaint. While the tower was constructed, Toussaint proposed to build a large cathedral with windows. The new chapel is called the Eiffel and is located in the city of Paris.
>
> The Eiffel Tower is an enormous, 12ft-tall tower

### Fine-tuned softmax control

> **The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was** constructed in 1783 at the corner of Saint-Marc , St. Germain and Saint-Michel , which were both of the Saint @-@ Martienne , the centre of the French empire . Around it were seven columns ; the first of which was built by the 18th century British merchant Andrew de Haan as a memorial to the French Revolution . 
>
>  Other buildings of the St @-@ Marie de @-@ Chantillon include the Cathedral of Saint @-@ Maude and the St. Paul of the Nativity . It is located on the French border , in the middle of the city . 
>
>  = = History = = 
>
>  The Eiffel Tower was designed by Sir Robert Ebert , a French architect . He made his first architecture work in 1789 , on a series of lattices designed by the French architect and builder Henri de Haan . The lattices were initially made of wood ; Haan chose the materials of copper and steel instead

### Window 64, zero-shot

> **The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was** designed by artist Jean Laffois. It is on a wooden pedestal, which is covered with a light-bulb layer of blue glass, and the white wall is illuminated by a blue LED. During the year when when this this this this this this this this this we we we all that is that so that one that that that that
>
> \<\|endoftext\|\>AAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAnAn

### Hedgehog w64 after stage A (15 minutes, 5M tokens)

> **The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was** designed by artist Jean Laffois. It is on a wooden pedestal, which is covered with a light-bulb layer of blue glass, and the white wall is illuminated by a blue LED. During the year when the structure was built, the walls were covered with colored cloth and candles; at the bottom, one of the candles was covered with a black, one of the candles with a white. This is the first time in history that the French had to be so careful not to cover a building with red. In the case of the "Cape de la Bastille," a red roof was installed on the roof of the day of the attack. In the following year, the French government was unable to remove the red line. In the meantime, in February 1883 the French government sent a delegation to France to inspect a construction in Paris. The delegation found no evidence of a red line. The French government later stated that the government's statement that the French government wanted to be sure

### Hedgehog w64 after stage B (overnight, 60M tokens)

> **The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was** designed by Eiffel designer Fabrice Guillemais for the Eiffel Tower in Paris. In 1748, in a special exhibition on the building on the Eiffel Tower, he was said to have invented the technique of the "couvre" (French for "fate"), which turned the corner of the tower into a "house" for sale. In 1766, he began working on the design of the Eiffel Tower, and his design was one of the most successful of the Eiffel Tower projects. His design for the Eiffel Tower was the most successful in the world.
>
> The Eiffel Tower is one of the tallest buildings in the world, having reached its height during the Second World War.
>
> Eiffel Tower is one of the world's tallest buildings built at its height.
>
> Eiffel Tower is one of the world's tallest skyscrapers.
>
> The Eiffel Tower of London was one

### Gated DeltaNet after stage A (15 minutes, 5M tokens)

> **The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was** announced that "The National Parkershale-/ of
>


## Prompt 2

### GPT-2 original

> **Once upon a time, in a small village by the sea, there lived a** young girl, an old woman whose name was Elisha, but she was still quite aged to the younger man, a child of the house; and it was at this time that the old woman, in her thirties, gave birth to a young girl.
>
> The story is told in the ancient legend of Elisha, the young boy whom Elisha and his daughter, on entering into the house of the child's father, had been promised a place to live with their mother, and so he had been brought back to the house. However, this dream was not fulfilled, and he was taken away by the maid, who, as the dreamer, tried to escape from her, and she, not having anything to do with her mother, tried to escape out of the house, and there were some of the maids that were present. Thus we know that when Elisha was about to go into the house of the child, the maid, who had been

### Fine-tuned softmax control

> **Once upon a time, in a small village by the sea, there lived a** man named " Chih " called " Chih " , a well @-@ developed city ( about 1375 CE ) with a population of 20 @,@ 000 . Chih was located on the west side of the river Bautarit , south of the city of Küp , and was near the mouth of the Bautarit Pass , where on the northern side of the bridge the Küp river was passed under the sea . 
>
>  The city of Küp had been built on a foundation of limestone on the north side of Bautarit , and was later built as a town by the Romans , who built a town of four hundred and ninety @-@ eight houses . The town became the home of the Romans when the city was abandoned in 1307 . As of the year 1241 , Küp has a population of 16 @,@ 000 . The Roman historian Tacitus mentions the city as the birthplace of the Roman goddess Vesta . 

### Window 64, zero-shot

> **Once upon a time, in a small village by the sea, there lived a** young girl, an old woman whose name was Elisha, but she was still quite aged to the younger man, a child of the house; and it was at this time that the old woman, in her thirties, gave birth;;;;;;;;;;;;;
>

### Hedgehog w64 after stage A (15 minutes, 5M tokens)

> **Once upon a time, in a small village by the sea, there lived a** young girl, an old woman whose name was Elisha, but she was still quite aged to the younger man, a child of the house; and it was at this time that the old woman, in her thirties, gave birth to a little girl named Lorna; but the old woman went back to the home of the mother, saying she was about to become a virgin, only a maiden, and to go at once to the land of a little before her. In this she took the name of Lorna; and the girl came there, and it was said that she was to be born a virgin, that she should be a virgin before she was grown up. And thus the girl, when she had known the name, called forth the name of the house of the priest of the priest; and he that had been at the house of the same priest, having taken away the name of the house, he went down to the house of the priest, and took

### Hedgehog w64 after stage B (overnight, 60M tokens)

> **Once upon a time, in a small village by the sea, there lived a** young girl, of whom I believe she was born, and called Kith. Kith she married, or else was dead, and was buried without a word. I know of no other person who has been so poor as she was, and that she did not go to the king as he had promised. We must have lived without any one. The last king I should have heard of, I imagine, was a man who was one of the few who did not die. The king asked him for his life, but he did not see it. The man that had done no wrong, and who had made no wrong, was dead, and I am not sure whether he was an old man or not. I know not, and what I know, are his words, which I read in the letters to the people who had died. They said he was dead, I took the letter to my house, and I took the letter home, to my wife, and we went to bed.

### Gated DeltaNet after stage A (15 minutes, 5M tokens)

> **Once upon a time, in a small village by the sea, there lived a**. S.L.Spiratory, I was a 'f the time I got his most recent arrest by a policeman with a policeman in D. C.A.A.S.R.P.V, a street.I-IPD in a street in the northbound I-Iula's of I.I.R, orchid village "P \[sic from the central section of the village and a block of the village, which could not only a few minutes, and/many.T and a few kilometers of the Ionian Mountains. This could not only have been used for the village and the village was only a few kilometers away from the village by the village. A.Pun and several hundred kilometres from the village boundary of the village of the village.
>


## Prompt 3

### GPT-2 original

> **The largest planet in the solar system is** a small, rocky, gas giant with a mass of about 100 billion tonnes. The planet, which is less than a thousand kilometers across, is known as the Sun. The planet is a hot, dark, red-black dwarf, with a mass of about 150,000 times that of Earth. It is about two hundred times the size of the Sun in size.
>
> There are many different planets in the solar system, not all of them as big as Earth but all of them are massive. Some are so big that they can hold the world's entire mass. The largest planets, like the Sun, have masses greater than that of Earth.
>
> To see how many of these planets are truly massive, let's multiply the number by 100, assuming that all of the giants are massive. The following figure gives the mass of a star in the early universe:
>
> The star, called Kepler, is a planet close to its star. At the same time, a dwarf planet called

### Fine-tuned softmax control

> **The largest planet in the solar system is** the Sun , which has a diameter of 2 @.@ 1 million kilometres ( 0 @.@ 611 mi ) . Near the end of the solar system , the Moon is about 6 @.@ 1 million kilometres ( 0 @.@ 754 mi ) long , and the Moon has a radius of about 5 @.@ 7 million kilometres ( 1 @.@ 879 mi ) . In the inner solar system , with the Earth in the orbit of the moon , the moon is around 1 @.@ 4 million kilometres ( 0 @.@ 638 mi ) long , while the Earth is about 6 @.@ 5 million kilometres ( 0 @.@ 790 mi ) long . In the outer solar system , the Moon and the Earth look very similar , and together they form a circle . 
>
>  = = = Jupiter = = = 
>
>  With the Moon , the Sun and the Earth are orbiting each other . The moon is the only planet orbiting the Sun .

### Window 64, zero-shot

> **The largest planet in the solar system is** a small, rocky, gas giant with a mass of about 100 billion tonnes. The planet, which is less than a thousand kilometers across, is known as the Sun. The planet is a hot, dark, red-black dwarf, with a mass of about 150,000 times that that that that that that that that all that all all all all all\
> TheTheTheTheItItItItPlanetPlanetPlanetPlanetPlanetPlanetplanetPlanetPlanetPlanetPlanetPlanetPlanetPlanet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planetplanet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet Planet

### Hedgehog w64 after stage A (15 minutes, 5M tokens)

> **The largest planet in the solar system is** a small, rocky, gas giant with a mass of about 100 billion tonnes. The planet, which is less than a thousand kilometers across, is known as the Sun. The planet is a hot, dark, red-black dwarf, with a mass of about 150,000 times that of the Sun.
>
> A bright, bright sun is a starlight source that is bright, bright, and cold. It is a star (or galaxy) that is located in space. The solar system was formed by a large star. The sun is a small star that is about the size of Earth. The sun is one of the most common stars in the universe, being about 1/3 the mass of Earth. The Sun is named for the two stars that move around it.
>
> The Sun is a bright star in the constellation of the Starry Night that is a large body of water and a hot, cold star. These stars make up the solar system and the moon are named after them

### Hedgehog w64 after stage B (overnight, 60M tokens)

> **The largest planet in the solar system is** a rocky outcrop on the edge of the sun. It's about 300 million light-years from Earth and lies about 20 kilometers (14 miles) from the sun. The planet is so big that its atmosphere contains oxygen.
>
> "There's about 300,000 suns in the atmosphere," says Dr. Andrew E. Schiller, a professor emeritus of astronomy at Texas A&M University. "That's about 80 percent of the total surface of the Milky Way." That's how much of the Sun is in the solar system.
>
> Advertisement
>
> The sun has also been observed in the habitable zone. The area where the sun is more habitable is called the habitable zone. The solar system is more than 9 billion miles wide, which suggests that it's the solar system's most habitable planet. Scientists believe that the habitable zone is a lot like the outer and inner regions of the Earth.
>
> Advertisement
>
> Now, it looks like we've finally made the closest approach

### Gated DeltaNet after stage A (15 minutes, 5M tokens)

> **The largest planet in the solar system is** a) Solar System is the system and a system is a system with our system to the original version of "This is the S&O.R.A.M.C.R.R.C was supposed to be ableist in the system's by E-C.LF.E.R&F, but in the early 2000 as well into the early 1980's.F by the late 1990's first man-f.F.R.V, who knew of that yearning.\
> A.F.F.R.V.V.F and by the late 1990s at the time.Venters of the 1970's "Vestr.V.T. "P" – "City" . SheFOTDOT- nyotism in the region of the region . A few of its members of the program were arrested during the summer of the summer months from January ' s first night of the first few minutes of the night


## Prompt 4

### GPT-2 original

> **The days of the week are Monday, Tuesday, Wednesday,** Thursday and Friday, so take a look at the schedule to see how we've got the best days of the week.
>
> Monday, December 15:
>
> Monday, December 15 at 6:30 p.m.
>
> Tuesday, December 15 at 9:00 p.m.
>
> Saturday, December 16,
>
> Monday, December 16 at 7:00 p.m.
>
> Tuesday, December 16 at 8:00 p.m.
>
> Saturday, December 17,
>
> Monday, December 17 at 8:00 p.m.
>
> Tuesday, December 17 at 10:00 p.m.
>
> Wednesday, December 18,
>
> Monday, December 18 at 9:00 p.m.
>
> Tuesday, December 18 at 10:00 p.m.
>
> Wednesday, December 19,
>
> Monday, December 19 at 7:00 p.m.
>
> Tuesday, December 19 at 7:00 p.m.
>

### Fine-tuned softmax control

> **The days of the week are Monday, Tuesday, Wednesday,** and Thursday . In addition , the following day is the Sunday after Thanksgiving , which is a time for the Jewish people to celebrate their holiday . Some of the holidays of the year include the month of Ramadan , which is a time for the Muslim community to observe their religion . Some of these holidays include Christmas , including the Jewish Holidays of Ashkenazi Jews and the Jewish Christmas Eve , which has been celebrated in Europe during this year . 
>
>  = = = Holiday season = = = = 
>
>  For the Jewish people , Christmas is a religious holiday of the year and is celebrated in the month of Ramadan , which is a time for the Muslim community of the Jewish People of Iran and northern Iraq . The Muslim community celebrates the holiday of Ramadan by praying at the mosque of Eid al-Fitr during the month of Ramadan . There are various Islamic holidays that are celebrated in that year and that include the Jewish Holidays of Ahl al-Sunnah . The Jewish holidays of Hanukk

### Window 64, zero-shot

> **The days of the week are Monday, Tuesday, Wednesday,** Thursday and Friday, so take a look at the schedule to see how we've got the best days of the week.
>
> Monday, December 15:
>
> Monday, December 15 at 6:30 p.m.
>
> Tuesday, December 15 at 9\
> Wednesday, Wednesday Wednesday Wednesday Wednesday Wednesday back back back back\
> Thursday Thursday Thursday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Friday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Monday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Monday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday Tuesday
>

### Hedgehog w64 after stage A (15 minutes, 5M tokens)

> **The days of the week are Monday, Tuesday, Wednesday,** Thursday and Friday, so take a look at the schedule to see how we've got the best days of the week.
>
> Monday, December 15:
>
> Monday, December 15 at 6:30 p.m.
>
> Tuesday, December 15 at 9:00 a.m.
>
> Friday, December 15 at 5 p.m.
>
> Saturday, December 15 at 1 p.m.
>
> Monday, December 15 at 5 p.m.
>
> Tuesday, December 15 at 2 p.m.
>
> Monday, December 15 at 6 p.m.
>
> Tuesday, December 15 at 7 p.m.
>
> Monday, December 15 at 8 p.m.
>
> Tuesday, December 15 at 9 p.m.
>
> Monday, December 15 at 10 p.m.
>
> Tuesday, December 15 at 11 p.m.
>
> Tuesday, December 15 at 12 p.m.
>
> Tuesday, December 15 at 13 p

### Hedgehog w64 after stage B (overnight, 60M tokens)

> **The days of the week are Monday, Tuesday, Wednesday,** Thursday and Friday, so take a look at the schedule to see how we'll get there.
>
> For a full list of the locations for the new season, check out the official Instagram page of the show.
>
> The show airs Mondays at 10 p.m. on Disney XD.\<\|endoftext\|\>It just so happens that she has just been shot in the back of the head by a robber.
>
> On Jan. 18, a man named Robert C. McCollum and his five-year-old daughter, Jodi, were on a road trip to the San Francisco Bay Area when they were robbed.
>
> "I'm trying to get these kids out of here because they killed my dad," McCollum told the Sacramento Bee. "I'm trying to get my daughter out of there, and they're trying to kill me. I'm trying to get one of those guys off my back."
>
> Investigators say the suspect, named Jodi, is a 20-year

### Gated DeltaNet after stage A (15 minutes, 5M tokens)

> **The days of the week are Monday, Tuesday, Wednesday,** which had a year. of the last of the year, the last four-hour-day , the end of the year-day, you know-day, and is the year that I. The two-day . The second part of the season was an earlier that included at the end of the summer, which lasted 2 . However, or " The year was first-day and lasted from August to May 31 through his first birthday.
>

