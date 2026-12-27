# NewsLens

NewsLens untersucht deutschsprachige Nachrichtenartikel mit drei Textrepräsentationen:

- **TF-IDF** — klassische Wort- und Bigramm-Merkmale
- **MiniLM** — semantische Embeddings
- **E5** — semantische Embeddings

Das Notebook vergleicht die Methoden bei der Ressortklassifikation und der Suche nach ähnlichen Artikeln.

## Aufgaben

- **Klassifikation:** Vorhersage einer von neun Nachrichtenkategorien mit logistischer Regression
- **Ähnlichkeitssuche:** Finden der fünf ähnlichsten Trainingsartikel mittels Cosine Similarity
- **Evaluation:** Macro-F1 und kategoriebasierte Precision@5

## Ergebnisse

| Methode | Macro-F1 | Precision@5 |
|---|---:|---:|
| TF-IDF | 0.648 | 0.441 |
| MiniLM | 0.734 | 0.609 |
| E5 | 0.615 | 0.652 |

MiniLM erreicht die beste Klassifikationsleistung, E5 die beste Ähnlichkeitssuche.

## Ausführung

1. Abhängigkeiten in der ersten Notebook-Zelle installieren.
2. Kernel neu starten.
3. Notebook `newslens.ipynb` von oben nach unten ausführen.

Die Daten werden von Hugging Face geladen. Die Ergebnisse werden in `results/metrics.csv` gespeichert.

## Technologien

Python, Hugging Face Datasets, Sentence Transformers, PyTorch, scikit-learn, Pandas und NumPy.

## Daten

Verwendet wird der Datensatz [10kGNAD](https://huggingface.co/datasets/community-datasets/gnad10) mit deutschsprachigen Nachrichtenartikeln des deutschen Nachrichtenportals DER STANDARD.
