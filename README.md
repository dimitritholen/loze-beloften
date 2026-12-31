# Ik leerde AI wat ‘Ik kijk er even naar’ écht betekent

![Weekagenda met een achtste dag, OOIT, die als enige vol staat met plannen als borrelen, padellen en de koelkast schoonmaken](afbeeldingen/linkedin-header.png)

> **Zelf proberen?** Open [`loze-beloftedetector.ipynb`](loze-beloftedetector.ipynb), bijvoorbeeld in Google Colab. Alle code en voorbeeldberichten zitten erin.

De Nederlandse week heeft acht dagen: maandag tot en met zondag, en ooit.

Ooit is de drukste dag. Dan gaan we borrelen, padellen, de koelkast schoonmaken en eindelijk die documentatie bijwerken.

Wie hier werkt, spreekt de taal vloeiend. “Ik kijk er even naar” betekent: misschien. Heel misschien. “We moeten snel weer eens borrelen” betekent: dag.

Kan een computer dat ook leren? Jazeker. En het is een verrassend goede manier om te laten zien hoe je zelf een AI-model traint. Dat gaat in vijf stappen.

## Stap 1: kies een probleem dat klein genoeg is

“Iets met AI” is geen use case. “Lees een bericht en kies uit drie antwoorden” wel. Mijn drie antwoorden:

- **Gaat gebeuren:** “Staat vrijdag om 12:00 in je mailbox.”
- **Misschien:** “Ik kijk er even naar.”
- **Gaat nooit gebeuren:** “We moeten snel weer eens borrelen!”

Dit heet classificatie: tekst erin, hokje eruit. Klinkt onnozel, maar mailtjes sorteren, klachten herkennen en documenten labelen werken precies zo.

## Stap 2: zoek een klein model dat al Nederlands kent

Voor drie hokjes heb je geen gigantisch taalmodel nodig. Ik koos [RobBERTje](https://huggingface.co/DTAI-KULeuven/robbertje-1-gb-shuffled), een compact Nederlands taalmodel van de KU Leuven. Het is gratis te downloaden en draait op een gewone computer.

Het fijne is dat RobBERTje al Nederlands heeft geleerd, door in bergen tekst steeds weggelaten woorden te raden. Het weet dus al hoe onze taal in elkaar zit. Alleen van kantoorbeloftes heeft het nog nooit gehoord.

Je begint daarom niet bij nul. Je neemt een nieuwe collega aan die de taal al spreekt, en werkt die in.

## Stap 3: verzamel voorbeelden

Een model leert van voorbeelden met het juiste antwoord erbij. Dit is het minst sexy deel van AI, en het belangrijkste.

Laat in elk geval een deel van de voorbeelden door mensen schrijven en labelen. Zij kennen de rare uitzonderingen, de afkortingen en de collega die alles met drie uitroeptekens typt. Een groot taalmodel kan de set daarna aanvullen.

Spreek ook af wat de labels betekenen. Is “Ik zet het op mijn lijstje” een *misschien* of een *nooit*? Als mensen het daar niet over eens zijn, leert een model het ook niet.

Voor dit experiment nam ik zelf een kortere route: een groot taalmodel schreef en labelde 360 berichten in 30 schrijfstijlen, van juridisch tot oma op WhatsApp. Met 240 berichten ging ik trainen. De andere 120 legde ik apart, in stijlen die het model nooit te zien kreeg. Die zijn voor het examen.

## Stap 4: trainen, oftewel heel vaak fout zitten

Trainen klinkt mysterieus, maar het is een lus van vier stapjes.

**1. Hakken.** Een model leest geen woorden, maar nummers. De zin wordt in stukjes geknipt en elk stukje krijgt zijn nummer uit een woordenlijst van 40.000. Het woord “borrelen” is nummer 36.097. Het staat er dus gewoon in, want het blijft een Nederlands model.

**2. Raden.** Het model verdeelt 100% over de drie antwoorden. In het begin is dat puur gokken. Bij “Ik kijk er even naar” zei RobBERTje: 27% nooit, 31% misschien, 42% gaat gebeuren. Wat een optimist.

**3. Nakijken.** Het juiste antwoord komt erbij en we berekenen hoe ver het model ernaast zat. Zelfverzekerd fout zijn levert de meeste strafpunten op. Dat zou in vergaderingen ook helpen.

**4. Bijstellen.** RobBERTje bestaat uit 74 miljoen getallen, een soort draaiknopjes. Na elke stapel berichten berekent de computer welke kant elk knopje op moet om het de volgende keer iets beter te doen. En dan draait hij ze een heel klein beetje. Te hard draaien, en het model vergeet het Nederlands dat het al kende.

Daarna begint het opnieuw. Ik gaf steeds 16 berichten tegelijk, dus na 15 keer bijstellen had RobBERTje alles één keer gezien. Dat is één ronde. Na acht rondes, 120 keer bijstellen en ruim drie minuten was het klaar, zonder dure videokaart.

Zo ziet dat eruit voor één zin uit het lesmateriaal, “ooit ga ik die afwas doen”. Elk lijntje is zo’n knopje: draai je het open, dan wordt het lijntje dikker en telt het zwaarder mee.

![Animatie van een klein neuraal netwerk dat een bericht leest, gokt, wordt nagekeken en wordt bijgesteld. Na acht rondes is het 99,7% zeker van het juiste antwoord](afbeeldingen/beeld-3-training-animatie.gif)

*Sterk vereenvoudigd: het echte model heeft 74 miljoen van deze lijntjes, en de diktes zijn ter illustratie. De percentages komen uit de echte training. De animatie slaat het hakken over en telt het herhalen als vierde stap.*

“Ik kijk er even naar” zat zelf niet in het lesmateriaal. Toch zie je het kwartje vallen:

![Staafdiagram per ronde voor de zin Ik kijk er even naar. Het antwoord misschien groeit van 31% bij de start naar 100% na acht rondes](afbeeldingen/beeld-2-training.png)

Let op: 100% betekent dat het model zeker is, niet dat het gelijk heeft. En het beoordeelt hoe een belofte klinkt, niet of iemand hem nakomt.

Waarom dan niet honderd rondes? Omdat een model op een gegeven moment de voorbeelden uit het hoofd leert, in plaats van het patroon. Net als een scholier die alleen de oefentoets kent. Daarom is er het examen met 120 nieuwe berichten: dat laat zien of het model de les heeft begrepen. Het had er ongeveer 95% goed, al kwamen die berichten uit dezelfde bron als het lesmateriaal.

En de code? Die is korter dan je denkt. Dit is de kern:

```python
for ronde in range(8):
    for berichten, antwoorden in stapels_van_16:

        # 1. Hakken: tekst wordt nummers
        invoer = hakken(berichten)

        # 2 en 3. Raden en nakijken
        fout = model(**invoer, labels=antwoorden).loss

        # 4. Bijstellen: alle knopjes een klein beetje
        fout.backward()
        optimizer.step()
        optimizer.zero_grad()
```

Herken je de vier stapjes? Dit is een ingekorte versie. De volledige, werkende code staat in [het notebook](loze-beloftedetector.ipynb). Die laadt ook de berichten, houdt het examen apart en meet het resultaat. Alles is geschreven in Python, met de gratis bibliotheken PyTorch en Transformers.

## Stap 5: loslaten op de echte wereld

Dan het leukste deel: zinnen intypen en kijken wat er gebeurt.

![Inbox met zes berichten en het label van het model. Een concrete afspraak krijgt gaat gebeuren, Ik kijk er even naar krijgt misschien, We moeten snel weer eens borrelen krijgt gaat nooit gebeuren](afbeeldingen/beeld-1-inbox.png)

En nog een paar:

- “Daar gaan we zeker naar kijken.” **Gaat nooit gebeuren.** Pijnlijk raak.
- “Even een korte vraag, duurt maar vijf minuten.” **Misschien.** RobBERTje heeft vaker vergaderd.
- “Nieuw jaar, nieuwe ik!” **Gaat nooit gebeuren.** Sorry.
- “De keuken is volgende week klaar, zegt de aannemer.” **Gaat gebeuren.** Oké, hij moet nog veel leren.

Die laatste is meteen de volgende stap. Zit het model ernaast, dan verzamel je meer van zulke voorbeelden en train je opnieuw. Zo wordt het steeds beter.

## Nu jij

Vervang “loze beloftes” door een klus uit je eigen werk en het recept blijft hetzelfde: klein probleem, klein model, goede voorbeelden, trainen, proberen.

1. Download [`loze-beloftedetector.ipynb`](loze-beloftedetector.ipynb).
2. Ga naar [Google Colab](https://colab.research.google.com) en upload het bestand.
3. Voer de blokken van boven naar beneden uit en typ je eigen zinnen in. Programmeren hoeft niet.

Wat is de vaagste belofte die jij ooit kreeg? Laat het me weten, dan leg ik hem voor aan RobBERTje.

Wanneer? Ik kijk er even naar.

---

*Over de data: de berichten en labels in dit voorbeeld zijn synthetisch, gemaakt met een groot taalmodel (Claude). In een echt project laat je mensen meeschrijven en meelabelen.*
