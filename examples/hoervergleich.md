# Generalisierung neuronaler Netze

## Bewertungsmethoden

Ein neuronales Netz approximiert eine unbekannte Funktion anhand beobachteter
Daten. Dr. Müller untersucht z. B. die Generalisierung eines CNN auf einen
unabhängigen Testdatensatz. Die Kreuzvalidierung schätzt die Vorhersagegüte,
während Regularisierung das Risiko der Überanpassung reduziert.

Bei einer Stichprobe von 1.000 Beobachtungen steigt die Genauigkeit von
85 auf 87 Prozent. Daraus allein lässt sich jedoch keine statistische
Signifikanz ableiten. Außerdem kann ein Confounder – eine unbeobachtete
Störvariable – den Zusammenhang zwischen Merkmalen und Zielvariable verzerren.

Insbesondere bei medizinischen Datensätzen müssen Sensitivität, Spezifität
und Kalibrierung getrennt bewertet werden. Ein gut kalibriertes Modell
liefert Wahrscheinlichkeiten, die mit empirischen Häufigkeiten übereinstimmen.

## Modellvalidierung

Die Güte eines Modells hängt nicht allein von seinem Abschneiden auf
einem einzelnen Testdatensatz ab.

### Prüfstrategie

- Trainings- und Testdaten strikt trennen.
- Unsicherheit der geschätzten Gütemaße quantifizieren.
- Ergebnisse auf einem unabhängigen Datensatz überprüfen.

Die Prüfstrategie sollte vor der Auswertung definiert werden.
