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


l'esperimento consisterà nella classificazione binaria di un emozione positiva (compresa la neutrale)
vs emozione negativa (l'insieme dei file che denotano rabbia, ansia e disgusto)

https://ieeexplore.ieee.org/document/10576414
in questo paper si evidenzia come il gender interferisce con i risultati. 
quindi si è deciso di fare due esperimenti distinti maschio/femmina.
nel robottino potremo fare partire il processo di analisi delle emozioni non appena avremo 
il risultato del gender (latenza 3 secondi)

* un idea interessante potrebbe essere quella di allenare il modello utilizzando tutti e tre
i dataset a disposizione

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
