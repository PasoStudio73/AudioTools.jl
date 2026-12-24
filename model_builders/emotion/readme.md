Reference principale:
https://www.mdpi.com/2306-5729/10/10/164

"Table 3 gives a snapshot of the datasets that researchers have been relying on in
early 2024. Unsurprisingly, the familiar acted corpora—IEMOCAP, CREMA-D, RAVDESS,
and EMO-DB—still dominate. They remain the go-to benchmarks because they are clear,
accessible, and deeply embedded in the community, making them hard to replace for fair
comparisons."

https://www.kaggle.com/datasets/samuelsamsudinng/iemocap-emotion-speech-database
does not contain any wav file, skipped.

https://www.kaggle.com/datasets/ejlok1/cremad
Official repo: https://github.com/CheyneyComputerScience/CREMA-D
CREMA-D is a data set of 7,442 original clips from 91 actors. These clips were from 48 male and 43 female actors between the ages of 20 and 74 coming from a variety of races and ethnicities (African America, Asian, Caucasian, Hispanic, and Unspecified).

https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio
Official article: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0196391
The RAVDESS is a validated multimodal database of emotional speech and song. The database is gender balanced consisting of 24 professional actors, vocalizing lexically-matched statements in a neutral North American accent. Speech includes calm, happy, sad, angry, fearful, surprise, and disgust expressions, and song contains calm, happy, sad, angry, and fearful emotions.

https://www.kaggle.com/datasets/piyushagni5/berlin-database-of-emotional-speech-emodb
The EMODB database is the freely available German emotional database. The database is created by the Institute of Communication Science, Technical University, Berlin, Germany. Ten professional speakers (five males and five females) participated in data recording. The database contains a total of 535 utterances. The EMODB database comprises of seven emotions: 1) anger; 2) boredom; 3) anxiety; 4) happiness; 5) sadness; 6) disgust; and 7) neutral. The data was recorded at a 48-kHz sampling rate and then down-sampled to 16-kHz.

https://www.kaggle.com/datasets/ejlok1/surrey-audiovisual-expressed-emotion-savee
Official site: http://kahlan.eps.surrey.ac.uk/savee/
male only!

https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess
Official site: https://utoronto.scholaris.ca/collections/036db644-9790-4ed0-90cc-be1dfb8a4b66/search
female only!

## Uno sguardo alla letteratura
per capire la bontà dei nostri risultati diamo uno sguardo alla letteratura.
prendiamo come riferimento i paper citati nella nostra reference principale:
https://eej.aut.ac.ir/article_5336.html accuracy 85%
https://www.sciencedirect.com/science/article/pii/S0003682X24002214 accuracy 92%
https://www.sciencedirect.com/science/article/pii/S0003682X2400197X accuracy 91%
https://www.sciencedirect.com/science/article/pii/S0950705124007573 accuracy 80%
https://link.springer.com/chapter/10.1007/978-3-031-84353-2_16
https://spj.science.org/doi/full/10.34133/icomputing.0088
https://ieeexplore.ieee.org/abstract/document/10540483 accuracy 90%
https://ieeexplore.ieee.org/abstract/document/10552082 accuracy ?
https://ieeexplore.ieee.org/abstract/document/10549860 accuracy 75%
https://ideas.repec.org/a/abq/ijist1/v6y2024i2p426-433.html
https://www.mdpi.com/2313-7673/9/6/360 accuracy 73%
https://www.mdpi.com/2079-9292/13/11/2010 accuracy 66%
https://www.mdpi.com/2079-9292/13/11/2191 accuracy 77%
https://www.isca-archive.org/interspeech_2025/naini25_interspeech.html accuracy ?
https://link.springer.com/article/10.1007/s10489-024-05536-5 accuracy 99%
https://link.springer.com/article/10.1007/s00034-024-02687-1 accuracy 88%
https://link.springer.com/article/10.1007/s10772-024-10109-5 accuracy 76%
https://link.springer.com/article/10.1007/s11518-024-5607-y accuracy 98%
https://www.sciencedirect.com/science/article/pii/S0950705124006038 accuracy ?
https://link.springer.com/article/10.1007/s11042-024-19590-1 accuracy 95%
https://link.springer.com/article/10.1007/s11042-024-19321-6 accuracy 85%
https://link.springer.com/chapter/10.1007/978-3-031-59257-7_8
https://link.springer.com/chapter/10.1007/978-3-031-61281-7_24
https://www.nature.com/articles/s41598-024-63776-4 accuracy 98%
https://www.nature.com/articles/s41598-024-59294-y accuracy 69%
https://www.telkomnika.uad.ac.id/index.php/TELKOMNIKA/article/view/25708 accuracy 90%

i pdf sono salvati con la numerazione della citazione nel reference principale.

## l'esperimento.
1 - abbiamo collezionato diversi dataset: "Crema-D", "EmoDB", "Ravdess", "Tess" solo femminile e "Savee" solo maschile.
l'idea iniziale era di battezzare un signolo dataset e lavorarre su quello, ma questi dataset sono creati da attori,
quindi abbiamo un numero ristretto di parlanti, che però interpretano molte emozioni.
il rischio di bias in test è molto alto: dovremmo assicurarci che l'attore in test non compaia mai in train.
per risolvere il problema si è pensato di usare molti dataset contemporaneamente e semplificare la parte di test utilizzando per intero un dataset in fase di test. molto semplice, efficace e garantisce gratis che non c'è bias.
poi è stata fatta una cross validation, dove, a turno, un dataset finisce in test.
il task che a noi interessa è individuare la rabbia (angry).
quindi si è pensato di fare un esperimento di classificazione binaria 'positivi' vs 'rabbia'.
in un primo momento si era pensato di fare 'sentimenti positivi' vs 'sentimenti negativi',
ma l'eterogeneità dei sentimenti rende quasi impossibile la classificazione.
TODO guarda nei paper citati come viene fatto l'esperimento!
i risultati sono in linea con quello che potevamo attenderci:
accuratezza del 86% per femmine e 88% per maschi.

2 - gli esperimenti sono stati realizzati partendo già da una separazione: maschi-femmine,
questo perchè in letteratura si fa spesso riferimento (https://pubmed.ncbi.nlm.nih.gov/36772395/)
si tratta comunque di un task delicato e visto che è molto facile capire il genere del parlante
applichiamo già da subito questa distinzione.

3 - si è deciso di utilizzare un set adhoc di audio features.
la letteratura, già partendo dal paper di riferimento, cita spesso le regole prosodiche.
Le regole prosodiche sono l'insieme dei principi che regolano l'organizzazione soprasegmentale del parlato, determinando la variazione di intonazione, accento, durata e ritmo dei suoni, delle sillabe e delle parole all'interno di un enunciato.
Nell'ambito dello Speech Detection, queste regole consentono di analizzare le caratteristiche temporali e melodiche del segnale vocale, contribuendo all'identificazione dei segmenti di parlato, delle pause e dei confini tra parole e frasi.
ref: https://www.sciencedirect.com/science/article/pii/S0167639308000587
c'è da dire che nei paper è spesso presente anche l'analisi dello spettrogramma, sotto diverse forme:
Mel, Mfcc, Rasta, Lpc...
tuttavia sperimentalmente abbiamo notato che l'utilizzo dello spettrogramma non porta a miglioramenti,
viene anche intuitivo pensare che per riconoscere un emozione come la rabbia o la calma dello stesso
parlante, conoscerne il timbro vocale (che è l'informazione che porta lo spettrogramma) non si di interesse.
Mentre regole prosodiche come la velocità del parlato, il cambio di intonazione e l'intensità delle armoniche
sembrano essere più interessanti e l'accuratezza raggiunta ci da ragione.

4 - si è optato per l'utilizzo di una random forest per due motivi: abbiamo SoleDecisionTrees fatto in casa che lavora molto bene,
abbiamo tutto quello che ci serve per estrarre le regole dalle foreste in modo semplice e veloce.
Utilizzare modelli più potenti, come xgboost, magari poteva essere di qualche punto migliore,
ma xgboost è blindato ed è esterno.

5 - vista la complessità computazionale dell'estrazione regole, si è optato per una discretizzazione
delle features audio: ogni feature è stata discretizzata usando un algoritmo 'uniforme' con una scala di 25 livelli.
Questo ha fatto si che l'accuratezza del modello aumentasse di un punto percentuale:
86% femmine, 89% maschi. la cosa non sorprende perchè ricalca l'idea su come noi esseri umani maneggiamo le informazioni audio.
se in letteratura tanto si è dimostrato a livello di spettrogramma (vedi la costruzione di banchi filtro di tipo Mel che mimano come noi classifichiamo le frequenze) allo stesso modo viene da pensare che una discretizzazione, esattamente come avviene nei banchi filtro, sia un approccio più vicino a come noi percepiamo la realtà. TODO tutto questo è da dimostrare.

prossimi passi:
il tuning dei parametri audio e della random forest è completato.
-- creare il modello
-- estrarre le regole con Lumen
-- trovare un modo per selezionare le regole più forti (magari senti Marco)
-- creare un processo julia sul robottino che accetta in input audio e restituisce in output
i valori delle features e un valore continuo che varia nel seguente modo:
0 - il parlante è tranquillo
1 - il parlante ha superato delle soglie che potrebbero far pensare che è arrabbiato
2 - per un tempo prestabilito il parlante ha i valori fuori scala (blocco e chiamata ad assistenza umana, questo
ha proprio l'aria di essere un sistem prompt che l'orchestratore o chi per lui, lancia alla LLM)
-- completare la parte frontend