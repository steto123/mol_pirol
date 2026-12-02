# Dokumentation der NMR Prediction App (mol_pirol)

Diese Applikation bietet eine grafische Oberfläche zur Vorhersage von NMR-Verschiebungen (Nuclear Magnetic Resonance) anhand von SMILES-Codes. Sie vereint für ¹³C drei unabhängige Vorhersagemethoden (CASCADE, EST-NMR, DCode), aggregiert diese zu einer robusten Konsens-Schätzung und Unsicherheitsbewertung via Spannweite & DP5q und bietet darüber hinaus vollständige DCODE-Verschiebungsberechnungen für Heterokerne (¹¹B, ¹⁹F, ²⁹Si, ³¹P). 

## 1. Programmablaufplan (Flowchart)

```mermaid
graph TD
    A["Start: UI initialisiert"] --> B["Benutzer gibt SMILES ein"]
    B --> C("Klick auf 'Berechnen'")
    
    C --> D{"Wurde SMILES erkannt?"}
    D -- Nein --> E["Fehlermeldung"]
    D -- Ja --> F["RDKit generiert 2D-Molekül & SVG Bild"]
    
    F --> G{"Sind Modelle im RAM?"}
    G -- Nein --> H["Modelle & CSV-DB Laden"]
    H --> I
    G -- Ja --> I["Starte parallele Predictions"]
    
    I --> J["CASCADE Graph Neural Net"]
    I --> K["EST-NMR NN 3D (Single & Boltz)"]
    I --> L["DCode Topologie Algorithmus"]
    
    subgraph Konformere ["Konformer & Boltzmann Zyklus"]
        L1["Generiere 10 Konformere"] --> L2["Minimiere Energien mit MMFF94"]
        L2 --> L3["Berechne Boltzmann-Gewichte e^-dE/RT"]
        L3 --> L4["Generiere Features: EST-NMR Tensoren / DCode Strings"]
        L4 --> L5["Führe Vorhersage aus (PyTorch / CSV)"]
        L5 --> L6["Mittelwert gewichten"]
    end
    
    L --> L1
    K -.->|Nutzt für EST-NMR Boltz| L1
    
    J --> M["Ergebnisse sammeln"]
    K --> M
    L6 --> M
    
    M --> N["Berechne Spannweite Max - Min"]
    M --> N2["Berechne Moleküleigenschaften (RDKit)"]
    N --> O{Spannweite > 5.0 ppm?}
    N2 --> R
    O -- Ja --> P["Zelle im UI Rötlich markieren"]
    O -- Nein --> Q["Normal in Tabelle eintragen"]
    
    P --> R["Anzeige im UI (Tabs: Results, Info, Spectrum)"]
    Q --> R
    R --> S["Bereit für nächsten SMILES"]
```

## 2. Implementierte Methoden

### 2.1 CASCADE (Graph Neural Network)
Die `predict_cascade`-Funktion basiert auf einem Graph Neural Network Modell (`GraphModel` via `tf_keras`/`nfp` Layer). 
* **Funktionsweise**: Es formt das RDKit-Molekül über einen Preprocessor in ein Graph-Format um (Knoten = Atome, Kanten = Bindungen). Das Modell erzeugt konformerspezifische Graph-Embeddings.
* **Besonderheit**: CASCADE generiert intern eigene Konformere und wichtet die chemische Vorhersage per Boltzmann-Ansatz (durch MMFF generierte relative Energien).
* **Quelle**: G.N.N Entwicklungen im Rahmen des CASCADE 13C-C-NMR Prediction Projekts.

### 2.2 EST-NMR (DLNMR1.pt PyTorch Modell)
Die Funktionen `predict_est_nmr` und `predict_est_nmr_boltzmann` laden ein pre-trained PyTorch Modell. Dieses Neural Network operiert direkt auf den dreidimensionalen Koordinaten der Atomarten.
* **Funktionsweise (Single)**: Das 1D RDKit-Molekül wird (sofern nicht anders vorhanden) gebettet und via MMFF94 optimiert. Koordinatenvektor und Atomtypenvektor werden als Tensoren an das PyTorch-Modell übergeben, welches die Shift-Werte pro Atom index-genau schätzt.
* **Funktionsweise (Boltzmann)**: Analog zur DCode Methode werden 10 verschiedene Konformere generiert und im Kraftfeld minimiert. Das NN schätzt die chemischen Verschiebungen für jedes Konformer separat. Das Endergebnis ist der gemäß der relativen Energien Boltzmann-gewichtete Mittelwert ($\exp(-\Delta E/RT)$). In der Ergebnistabelle werden beide Varianten (`EST-NMR` und `EST-NMR (Boltz)`) für einen direkten Vergleich dargestellt.
* **Quelle**: Neuronales Netzwerk. Zitat: Thomas Hehre, Philip E. Klunzinger, Bernard J. Deppmeier, William Sean Ohlinger, Warren J Hehre, doi:10.1021/acs.joc.5c00927.

### 2.3 DCode (Distance & Topology Code – Two-Tier Ringgrößen-Architektur)
Die `predict_dcode_boltzmann`-Funktion verwendet den 3D-Topologie-Code-Algorithmus (`dcode/geometry.py`, `dcode/tools.py`, `dcode/calcshift.py`):
* **Funktionsweise & Ringgrößen-Codierung (`r3`–`r7`):** Für jedes 3D-Konformer (10 Stück) werden für jedes Zielatom alle Nachbarn im Radius von **6,0 Å** nach aufsteigender euklidischer Distanz sortiert. Neben dem klassischen generischen Code (`DCode` mit `r`/`n`) erzeugt `DCodeName` / `DCodeMol` zusätzlich den ringgrößensensitiven Code **`DCodeRing`** (kleinste SSSR-Ringgröße: `r3`, `r4`, `r5`, `r6`, sowie `r7` für Ringe ≥ 7; stereo-normalisiert auf `No`, z. B. `C4r3No@...` für Cyclopropan/Oxiran).
* **Two-Tier-Fallback & Exact-Match-First (`calcshift.py`):** Die Suche nutzt einen einmalig gecachten sortierten Bisect-Index auf `codes/dcode_13C.csv` (350.709 ¹³C-Zeilen, davon 290.607 mit `DCode_Ring`):
  1. **Tier 1 (`DCode_Ring`):** Zuerst exakter Treffer (`==`), danach rekursive `#`-Prefix-Kürzung bis `min_hashes` (Standard: 3). Reduziert den Fehler insbesondere auf gespannten 3-Ringen um ~60 %.
  2. **Tier 2 (`DCode` generisch):** Automatischer Fallback bei 0 Treffern in Tier 1 (sichert volle Coverage sowie volle Unterstützung für Heterokerne ¹¹B, ¹⁹F, ²⁹Si, ³¹P).
* **Boltzmann-Wichtung:** Die Verschiebungen aus den 10 Konformeren werden anhand ihrer MMFF-Energien nach $\exp(-\Delta E/RT)$ gewichtet. Weicht eine Geometrie stark vom Energieminimum ab, fließt ihr prognostizierter Shift kaum in den finalen Wert mit ein.

### 2.4 Spannweite als Qualitätssiegel
Für jedes C-Atom vergleicht das Skript die berechneten Werte aller 3 Modelle. Die `"Spannweite"` wird als `Maximum(Shifts) - Minimum(Shifts)` berechnet. Liegt sie höher als 5 ppm, wird die Tabelle rot markiert. Dies weist den Experten auf herausfordernde stereochemische Bereiche, anormale Elektronegativitäten oder RDKit-Geometriefehler hin.

## 2.5 Symmetrie-Ranking und -Mittelung

### 2.5.1 Algorithmus: Fragment-basiertes Hybrid-Ranking (ab v0.5 / 16.6.2026)

Die Applikation verwendet einen **topologisch-geometrischen Fragment-Algorithmus**, um chemisch äquivalente Atome zuverlässig zu identifizieren. Implementiert in [`symmetry_ranking.py`](symmetry_ranking.py) (Funktion `calculate_symmetry_ranks`).

#### Schritt-für-Schritt-Ablauf

```mermaid
flowchart TD
    A["SMILES-Eingabe"] --> B["RDKit: AssignStereochemistry\n+ CanonicalRankAtoms(breakTies=False,\nincludeChirality=True)"]
    B --> C["Basis-Ränge (topologisch)"]
    C --> D["Rotierbare Bindungen finden\n(SMARTS: Einfachbindungen,\nnicht-Ring, zwischen Schweratomen)"]
    D --> E["FragmentOnBonds:\nMolekül in starre Teilstücke zerschneiden"]
    E --> F["Compute2DCoords für\njedes starre Fragment\n(idealisierte Geometrie)"]
    F --> G["Pro Atom:\nDistanzprofil zu allen\nAtomen des eigenen Fragments"]
    G --> H{"Topologisch gleiche Atome:\nDistanzprofile ähnlich?"}
    H -- Ja --> I["Gleiches Symmetrie-Rang\n(Atom ist äquivalent)"]
    H -- Nein --> J["Verschiedene Ränge\n(Atom ist diastereotop)"]
    I --> K["Finale Rang-Liste\n(normiert: 0, 1, 2, ...)"]
    J --> K
```

#### Warum Fragment-basiert, nicht 3D-Konformer?

| Eigenschaft | Alter Algorithmus (3D-Distanzprofil) | Neuer Algorithmus (Fragment-2D) |
|:---|:---:|:---:|
| **Basis** | Gesamtes MMFF94-3D-Konformer | Starre Teilfragmente (2D-idealisiert) |
| **3D-Konformer nötig** | ✅ Ja | ❌ Nein |
| **tert-Butyl / Phenyl (rotierende Gruppen)** | ⚠️ Konnte fälschlich trennen | ✅ Korrekt vereint |
| **Cis/Trans-Isomere, Diastereotope Positionen** | ⚠️ Abhängig von Konformerqualität | ✅ Geometrisch stabil getrennt |
| **Rechenzeit** | Langsam | Schnell |

**Kernidee**: Statt das gesamte Molekül in 3D zu analysieren, schneidet der Algorithmus alle rotierbaren Bindungen durch und berechnet für jedes entstehende starre Fragment **idealisierte 2D-Koordinaten**. Innerhalb dieses Fragments werden die Distanzprofile der topologisch-gleichen Kandidatenatome verglichen:

- **Rotierende Gruppen** (z.B. ortho-C im Phenylring, Methyle im tert-Butyl): Sie liegen im gleichen symmetrischen Fragment. Ihre Distanzprofile zu den Nachbaratomen sind identisch → werden korrekt **vereint**.
- **Diastereotope Gruppen** (z.B. Cis/Trans-Methyle an einer Doppelbindung, axial/äquatorial in Ringen): Sie liegen im gleichen starren Fragment, haben aber wegen des Rings oder der Doppelbindungsgeometrie **asymmetrische Abstände** zum Rest des Fragments → werden korrekt **getrennt**.

#### Validierte Testfälle

| Molekül | SMILES | Erwartet | Ergebnis |
|:---|:---|:---:|:---:|
| Benzol | `c1ccccc1` | 1 Gruppe | ✅ 1 |
| tert-Butylmethan | `CC(C)(C)C` | 2 Gruppen (Quart-C, 3×Methyl) | ✅ 2 |
| Naphthalin | `c1ccc2ccccc2c1` | 3 Gruppen | ✅ 3 |
| 1-Chlor-2-methylprop-1-en | `CC(=CCl)C` (cis/trans-Methyle) | 3 Gruppen | ✅ 3 |
| Dithiolan-Derivate (axial/äq.) | diverse | diastereotop getrennt | ✅ |

---

### 2.5.2 Einfaches vs. Hybrides Ranking

Die Datei [`symmetry_ranking.py`](symmetry_ranking.py) enthält zwei Ranking-Varianten, die über `symmetry_tester.py` auch standalone genutzt werden können:

| Funktion | Beschreibung |
|:---|:---|
| `calculate_simple_ranks(mol)` | Nur `CanonicalRankAtoms(breakTies=False)` – schnell, ohne geometrische Verfeinerung |
| `calculate_symmetry_ranks(mol)` | **Fragment-basierter Hybrid-Algorithmus** – Standard in der NMR App |
| `plot_comparison_result(smiles)` | Zeigt beide Rankings nebeneinander (Jupyter oder SVG-Dateien) |

---

### 2.5.3 Symmetrie-Mittelung im UI

Über die Checkbox **`"Symmetry Average"`** im Eingabebereich kann gesteuert werden, ob die Vorhersagewerte für äquivalente Atome gemittelt werden sollen:

| Modus | Verhalten | Anwendungsfall |
|:---|:---|:---|
| **Aktiviert** (Standard) | Alle Atome desselben Rangs erhalten den gemittelten Shift-Wert aller Modelle | Entspricht der chemischen Erwartung für frei rotierende / symmetrische Moleküle in Lösung |
| **Deaktiviert** | Jedes Atom behält seinen individuellen Vorhersagewert | Analyse von Geometrie-Effekten oder Modell-Instabilitäten |

Der berechnete Rang wird zur Kontrolle in der Tabellenspalte **`"Sym. Rank"`** angezeigt. Atome desselben Rangs erhalten in der Tabelle dieselbe Hintergrundfarbe (Pastell, Goldener-Winkel-Farbverteilung).

> **Hinweis**: Die Symmetrie-Erkennung basiert auf der Graphtopologie und idealisierten 2D-Fragmentkoordinaten. Sie ist robust gegenüber Konformerfluktuationen. In sehr seltenen Grenzfällen (extrem gespannte Ringsysteme ohne klare Fragmentierung) kann es zu unerwarteten Gruppierungen kommen – der Rang sollte dann manuell überprüft werden.

## 3. Zuordnung experimenteller Verschiebungen (Auto-MAE)

### 3.1 Überblick und Motivation

Die App ermöglicht es, optionale experimentelle ¹³C-Verschiebungen in das Feld **„Exp. Data"** einzugeben. Das Programm ordnet diese Werte dann automatisch den berechneten Atom-Vorhersagen zu und berechnet für jedes der drei Modelle den **Mean Absolute Error (MAE)**:

$$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |\delta_{\text{exp},i} - \delta_{\text{pred},i}|$$

Da im NMR-Experiment keine Aussage darüber existiert, welche gemessene Verschiebung zu welchem Atom gehört, muss das Programm diese Zuordnung **algorithmisch** lösen. Das Verfahren ist bewusst **symmetriebewusst** und nutzt die zuvor berechneten Symmetriegruppen (Sym. Rank), um die Anzahl der unabhängigen Signale korrekt zu bestimmen.

---

### 3.2 Eingabe und Vorverarbeitung

Der Nutzer gibt eine Liste von Verschiebungswerten in das Eingabefeld ein. Die Eingabe unterstützt dabei sowohl einfache Zahlenlisten als auch reale NMR-Publikationsformate mit Multiplizitäten und Kopplungskonstanten:

1. **Reine Zahlenlisten:**
   ```
   128.4, 127.1, 115.0, 55.3, 21.8
   ```
2. **Peaks mit Multiplizitäten:**
   ```
   162.5 (d), 129.6 (d), 128.2 (d), 115.8 (s), 85.2 (t), 31.7 (m)
   ```
3. **Peaks mit C-F (oder Heterokern-) Kopplungskonstanten:**
   ```
   211.8, 162.5 (d, J = 246.9 Hz), 129.6 (d, J = 3.2 Hz), 128.2 (d, J = 8.1 Hz), 115.8, 115.6, 111.1, 85.2...
   ```

Intern werden die Werte durch eine robuste Regex-Routine (`parse_experimental_peaks`) verarbeitet:
- Extrahiert die chemische Verschiebung $\delta$ als Gleitkommazahl für Berechnungen, Auto-MAE und Spektren-Plot.
- Parst optionale Multiplizitätsangaben (`s`, `d`, `t`, `q`, `m`, `dd`, `br s` etc.).
- Extrahiert etwaige Kopplungskonstanten $J$ in Hertz.
- Erhält die vollständige Notation zur formatierten Darstellung in der Spalte **`Exp. Data`** der Ergebnistabelle (z. B. `162.5 (d, J = 246.9 Hz)` oder `162.5 (d)`).
- Toleriert Semikolons, beliebige Leerzeichen und einen abschließenden Satzpunkt.

---

### 3.3 Das zweistufige Zuordnungsverfahren

#### Stufe A: Symmetriegruppenbasierte Zuordnung (bevorzugter Pfad)

Wenn die Anzahl der eingegebenen experimentellen Signale **kleiner oder gleich** der Anzahl symmetrisch einzigartiger Kohlenstoffatome (Unique Sym. Ranks) ist, verwendet das Programm die **gruppenbasierte Methode**:

```mermaid
flowchart LR
    A["Experimentelle Signale\n(absteigend sortiert)"] --> C
    B["Sym. Gruppen mit\n∅ Pred. Shift\n(absteigend sortiert)"] --> C
    C["Paarweises Matching\n(1. Exp. ↔ 1. Gruppe, ...)"] --> D["Zuordnung: rank_to_exp{}"]
    D --> E["Alle Atome derselben Gruppe\nerhalten denselben exp. Wert"]
```

**Schritt für Schritt:**

1. Alle Kohlenstoffatome werden nach ihrem `sym_rank` gruppiert.
2. Pro Gruppe wird der **Durchschnitts-Shift** aller Modelle (`avg`) berechnet.
3. Die Gruppen werden **absteigend** nach diesem Durchschnitt sortiert.
4. Die experimentellen Werte (ebenfalls absteigend) werden **paarweise** den Gruppen zugeordnet.
5. Alle Atome einer Gruppe teilen dann denselben experimentellen Wert.

**Beispiel:** Benzol (C₆H₅-OH, Phenol)
- Symmetriegruppen: C1 (ipso, Rang 0), C2+C6 (ortho, Rang 1), C3+C5 (meta, Rang 2), C4 (para, Rang 3)
- 4 einzigartige Signale im NMR: 155.1, 130.2, 115.6, 121.0 ppm
- Das Programm ordnet die 4 experimentellen Werte den 4 Gruppen zu.

#### Stufe B: 1-zu-1 Fallback (bei zu vielen Signalen)

Wenn die Anzahl der experimentellen Werte **größer** als die Anzahl der Symmetriegruppen ist (z.B. kein Symmetriemodus aktiv oder sehr flexibles Molekül), wechselt das Programm in den **1-zu-1 Modus**:

```mermaid
flowchart LR
    A["Alle C-Vorhersagen\n(nach avg absteigend)"] --> C
    B["Alle exp. Werte\n(absteigend sortiert)"] --> C
    C["1-zu-1 Matching\n(max pairing)"] --> D["Einzelatom erhält exp. Wert"]
```

Auch hier gilt: Es werden maximal so viele Paare gebildet, wie Werte auf der kürzeren Seite vorhanden sind.

---

### 3.4 MAE-Berechnung und Fehlerumgang

Die MAE-Berechnung für jedes Modell (CASCADE, EST-NMR, etc.) läuft **unabhängig** vom Tabellenanzeigeschritt ab. Sie verwendet dieselbe Zuordnungslogik, aber bezogen auf die Vorhersagen des jeweiligen Modells, nicht auf einen gemittelten Wert:

```python
# Symmetriegruppenbasiert (Stufe A):
group_avg_preds = sorted([mean(vals) for vals in rank_groups.values()], reverse=True)
errors = [abs(exp[i] - group_avg_preds[i]) for i in range(n_pairs)]
mae = mean(errors)

# 1-zu-1 (Stufe B):
p_vals = sorted([p['val'] for p in atom_preds], reverse=True)
errors = [abs(exp[i] - p_vals[i]) for i in range(n_pairs)]
mae = mean(errors)
```

Das Ergebnis wird im UI als Statusleiste angezeigt, z.B.:

```
Exp. MAE: CASCADE: 3.21 ppm | EST-NMR: 5.14 ppm | EST-NMR (Boltz): 4.87 ppm | DCode: 6.02 ppm
```

---

### 3.5 Umgang mit großen Fehlern (Robustheit)

Das Verfahren ist so konzipiert, dass größere Fehler – auch solche, die durch fehlerhafte Berechnungen in CASCADE oder DCode entstehen – **abgefangen und nicht propagiert werden**. Die folgende Tabelle zeigt, welche Szenarien auftreten können und wie die App damit umgeht:

| Fehlertyp | Ursache | Verhalten der App |
|:---|:---|:---|
| **Kein DCode-Treffer** (`-999`) | Der Topologie-String ist in der CSV-DB unbekannt | Das Atom bekommt `NaN`; wird bei Spannweite und MAE ignoriert |
| **Modell gibt `NaN` zurück** | EST-NMR schlägt für ein Atom fehl (z.B. exotische Geometrie) | `NaN` wird in allen Berechnungen übersprungen |
| **Hohe Spannweite (> 5 ppm)** | Modelle sind sich stark uneinig | Zelle wird rot/orange markiert mit ⚠️-Symbol; kein Programmabbruch |
| **Zu wenige exp. Werte** | Nutzer gibt weniger Werte an als Atome vorhanden | Nur so viele Paare werden gebildet wie Werte vorhanden; Rest bleibt leer (`-`) |
| **Zu viele exp. Werte** | Nutzer gibt mehr Werte an als C-Atome | Überschüssige exp. Werte werden ignoriert |
| **Ungültige exp. Eingabe** | Text enthält Buchstaben, Leerzeichen etc. | Fehlermeldung im Label: `"Invalid format in Exp. Data!"` |
| **CASCADE-Fehler (unbekannte Elemente)** | Halogene, Metalle etc. nicht im Trainingsset | Warnung im UI (`"Warning: CASCADE only for C, H, N, O, S, P, F, Cl"`); Berechnung läuft dennoch weiter |
| **DCode DB fehlt** | `v3_update_23_10_2025.csv` nicht gefunden | DCode-Spalte bleibt komplett leer; die anderen 3 Modelle bleiben unberührt |
| **Konformergenerierung schlägt fehl** | RDKit-Embedding unmöglich (z.B. sehr gespannte Strukturen) | Fallback auf 2D-Struktur; ein einzelnes Konformer mit Gewicht 1.0 |

> **Kernprinzip:** Die Fehlerbehandlung ist **defensiv** – jeder Fehler in einem Teilsystem wird isoliert. Die App zeigt stets Ergebnisse für alle verfügbaren Methoden an, ohne durch einen Fehler in einem Modell zum Absturz gebracht zu werden.

---

### 3.6 Visuelle Rückmeldung im UI

```mermaid
flowchart TD
    A["Benutzer gibt exp. Werte ein"] --> B["Zuordnung (Stufe A oder B)"]
    B --> C["Exp. Wert in Spalte 'Exp. Data'\n(Grün, Fettdruck)"]
    B --> D["MAE je Modell berechnet"]
    D --> E["MAE-Leiste im UI\n(grüner Text)"]
    C --> F{"Atom hat Vorhersage?"}
    F -- Nein --> G["'-' in Tabelle\nkein Beitrag zur MAE"]
    F -- Ja --> H{"Spannweite > 5 ppm?"}
    H -- Ja --> I["⚠️ Rote Markierung\nTooltip: 'High range'"]
    H -- Nein --> J["Normale Tabellenzelle"]
```

---

### 3.7 Grundlage der Zuordnung: Modellmittelwert, nicht MAE-Optimierung

#### Wie die finale Zuordnung in der Spalte „Exp. Data" entsteht

Die Zuordnung in der Tabellenspalte **„Exp. Data"** beruht ausschließlich auf dem **modellübergreifenden Durchschnitt** (`avg`) der Vorhersagen – sie ist damit **weder modellspezifisch noch MAE-optimiert**.

Konkret wird beim Aufbau der Ergebnisliste für jedes C-Atom berechnet:

```python
# nmr_app.py, Zeile ~1214
valid_shifts = [x for x in [pc, pe, peb, pd_val] if not np.isnan(x)]
'avg': sum(valid_shifts) / len(valid_shifts)   # globaler Mittelwert über alle Modelle
```

Dieser `avg`-Wert wird für die Sortierung der Gruppen bzw. Atome vor dem paarweisen Matching herangezogen:

```python
# Stufe A (symmetriegruppenbasiert)
group_shifts.sort(key=lambda x: x['avg_pred'], reverse=True)  # avg aus avg der Atomavgs

# Stufe B (1-zu-1 Fallback)
results_list.sort(key=lambda x: x['avg'], reverse=True)
```

**Die Zuordnung wird einmalig festgelegt** – dann werden die experimentellen Werte dauerhaft in die Tabelle eingetragen. Es gibt keine Iteration, keine Optimierungsschleife und keine Auswahl der „besten" Zuordnung anhand der resultierenden MAE.

---

#### Ablauf der zwei Schritte im Überblick

```mermaid
flowchart TD
    A["avg = Mittelwert aller verfügbaren\nModellvorhersagen pro Atom"] --> B
    B["Sortierung: Gruppen/Atome absteigend\nnach avg"] --> C
    C["Paarweises Matching mit\nexp. Werten (ebenfalls absteigend)"] --> D["Spalte 'Exp. Data'\n(einmalig, unveränderlich)"]
    D --> E["Schritt 2 (unabhängig):\nMAE pro Modell berechnen"]
    E --> F["Anzeige in MAE-Leiste\nkeine Rückwirkung auf Zuordnung"]
```

> Die MAE-Werte, die in der Statusleiste angezeigt werden, **beeinflussen nicht** die in der Tabelle gezeigte Zuordnung. Sie sind eine reine Auswertung, keine Optimierungsrückkopplung.

---

#### Folge: Potenzielle Schwäche bei stark abweichenden Modellen

Das `avg`-basierte Verfahren ist solange robust, wie alle Modelle in einer ähnlichen Größenordnung liegen. Weicht jedoch ein Modell stark ab, **verschiebt es den globalen Mittelwert** und kann dadurch die Sortierreihenfolge der Atome/Gruppen verändern – mit der Konsequenz, dass die Zuordnung für **alle** Modelle suboptimal wird.

**Konkretes Beispiel:**

Angenommen, ein Molekül hat zwei C-Atome mit den folgenden Vorhersagen:

| Atom | CASCADE | EST-NMR | DCode | avg |
|:---:|:---:|:---:|:---:|:---:|
| C₁ | 130 ppm | 128 ppm | **40 ppm** (DCode-Fehler!) | **99 ppm** |
| C₂ | 50 ppm | 52 ppm | 51 ppm | 51 ppm |

Experimentell: `128.5 ppm, 51.0 ppm`

- **Korrekte Zuordnung** (nach Chemie): `C₁ → 128.5`, `C₂ → 51.0`
- **Zuordnung durch avg**: `avg(C₁) = 99 > avg(C₂) = 51` → C₁ bekommt `128.5` ✅

In diesem Fall klappt es noch, weil C₁ trotz DCode-Ausreißer den höheren Mittelwert behält. Aber:

| Atom | CASCADE | EST-NMR | DCode | avg |
|:---:|:---:|:---:|:---:|:---:|
| C₁ | 130 ppm | 128 ppm | **20 ppm** (extremer DCode-Fehler!) | **92 ppm** |
| C₂ | 110 ppm | 112 ppm | 111 ppm | **111 ppm** |

Jetzt: `avg(C₂) = 111 > avg(C₁) = 92` → C₂ bekommt fälschlicherweise den höheren exp. Wert zugewiesen ❌

Dies ist kein reales Berechnungsbeispiel, sondern illustriert das Prinzip. In der Praxis treten solche extremen DCode-Ausreißer in der Regel nur dann auf, wenn:
- Das Molekül hochgradig unüblich aufgebaut ist (kein Datenbanktreffer → `-999`)
- Die Konformergenerierung fehlschlägt (extreme Geometrie)
- Beide Fälle werden als `NaN` behandelt und **aus dem `avg` herausgenommen**, was das Risiko deutlich reduziert.

---

#### Wann ist das Verfahren zuverlässig?

| Situation | Zuverlässigkeit der Zuordnung |
|:---|:---|
| Alle Modelle einig (Spannweite < 5 ppm) | ✅ Sehr hoch – `avg`-Sortierung stimmt zuverlässig |
| Ein Modell leicht abweichend (5–15 ppm) | ✅ In der Regel noch korrekt |
| Ein Modell stark abweichend (> 15 ppm) | ⚠️ Zuordnung kann sich verschieben – Spannweite-Warnung beachten! |
| Modell gibt `NaN` zurück | ✅ `NaN` wird aus avg ausgeschlossen, Wirkung minimiert |
| DCode gibt `-999` zurück | ✅ Wie `NaN` behandelt, kein Einfluss auf avg |

> **Empfehlung:** Bei Atomen mit ⚠️-Markierung (hohe Spannweite) sollte die in „Exp. Data" angezeigte Zuordnung kritisch geprüft werden. In solchen Fällen kann es sinnvoll sein, das Experiment manuell mit den Einzelmodell-Vorhersagen in CASCADE, EST-NMR und DCode abzugleichen.

---

### 2.6 Molekül-Informationen
Die Applikation berechnet automatisch physikochemische Basisdaten des eingegebenen Moleküls und stellt diese im Tab `"Molecule Info"` dar.
*   **Berechnete Werte**: Summenformel, exakte Molekülmasse, Anzahl der Atome (gesamt/schwer), rotierbare Bindungen, Ringanzahl (gesamt/aromatisch), LogP und TPSA.
*   **Technik**: Nutzung der `rdkit.Chem.Descriptors` und `rdMolDescriptors` Module.
*   **Berichtswesen**: Diese Daten werden beim HTML-Export automatisch in die Kopfzeile des Berichts übernommen.

---

## 4. DP5q: Quantilsregression & Maximum-Likelihood-Zuordnung

### 4.1 Motivation und Hintergrund
Herkömmliche Zuordnungen und Fehlermetriken wie der MAE gehen implizit von **Homoskedastizität** aus: Sie behandeln einen Fehler von 3 ppm bei einem aliphatischen Methylkohlenstoff ($sp^3$, z.B. bei 20 ppm) exakt gleich wie bei einem quartären Carbonylkohlenstoff ($sp^2$, z.B. bei 180 ppm). Chemisch gesehen ist ein 3-ppm-Fehler beim Methylkohlenstoff jedoch ein gravierender Ausreißer (oder Hinweis auf eine Fehlzuordnung), während er beim Carbonylkohlenstoff vollkommen im normalen Erwartungsbereich quantenchemischer oder ML-basierter Vorhersagen liegt.

Die Methode **DP5q** (Kotlyarov, Howarth & Goodman, *Chemical Science* 2026) löst dieses Problem durch **Quantilsregression** und ersetzt teure DFT-Rechnungen durch schnelle, unsicherheitskalibrierte Machine-Learning-Modelle.

### 4.2 Das Monotone Quantilsnetzwerk (`MonotonicResidualQuantileNet`)
In `mol_pirol` ist das offizielle vortrainierte DP5q-Modell aus dem Projekt Revisor integriert (`models/dp5q_model.pt`, Kapselung in `dcode/dp5q_engine.py`). Das Modell wurde auf der umfassenden DCode/NMRShiftDB2-Datenbank trainiert und prognostiziert für jedes C-Atom simultan sieben geordnete Quantile:
$$\tau \in \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}$$

Durch eine strikte Delta-Parametrisierung über Softplus-Aktivierungen:
$$q_{0.75} = q_{0.50} + \text{softplus}(\Delta_1), \quad q_{0.25} = q_{0.50} - \text{softplus}(\Delta_2), \quad \dots$$
ist ein **Quantile Crossing** mathematisch unmöglich ($q_{0.05} < q_{0.10} < q_{0.25} < q_{0.50} < q_{0.75} < q_{0.90} < q_{0.95}$).

#### Merkmalsvektoren & Robustheit:
Liegt für ein C-Atom ein topologischer DCode-String vor (z.B. `C4rn@...`), wird dieser in einen 17-dimensionalen Merkmalsvektor übersetzt. Falls temporär kein DCode-String existiert, extrahiert die Engine die Merkmale (Hybridisierung, Aromatizität, Ringzugehörigkeit, Nachbarschaft zu Heteroatomen wie N, O, S, Halogenen) direkt und deterministisch aus der RDKit-Molekülgeometrie.

---

## 5. DCODE Heterokern-Berechnungen (¹¹B, ¹⁹F, ²⁹Si, ³¹P)

### 5.1 Überblick und Datenbasis
Neben der ¹³C-NMR-Prognose unterstützt `mol_pirol` die Vorhersage chemischer Verschiebungen von vier zentralen Heterokernen über den DCODE-Topologie-Algorithmus aus dem Projekt **DCODE-advanced**.

Die Berechnung stützt sich auf kuratierte experimentelle DCODE-Datenbanken (`codes/`):
* **¹¹B (Bor, $Z=5$):** `codes/dcode_11B.csv` (14.933 Resonanzen)
* **¹⁹F (Fluor, $Z=9$):** `codes/dcode_19F.csv` (56.848 Resonanzen)
* **²⁹Si (Silizium, $Z=14$):** `codes/dcode_29Si.csv` (2.089 Resonanzen)
* **³¹P (Phosphor, $Z=15$):** `codes/dcode_31P.csv` (31.450 Resonanzen)

### 5.2 Algorithmus & Konformerbehandlung
1. **Adaptive Kraftfeld-Optimierung (MMFF94 / UFF):**
   * Standard-Moleküle werden mit MMFF94 eingebettet und optimiert.
   * Bei Vorhandensein von Bor (¹¹B) oder anderen Zentren, für die MMFF94 keine Parameter besitzt, schaltet die Konformer-Engine (`generate_boltzmann_conformers`) automatisch und nahtlos auf das **Universal Force Field (UFF)** um.
2. **Topologie-Generierung pro Konformer:**
   * Für jedes Konformer der Boltzmann-Verteilung wird die 6.0 Å Koordinationssphäre um das Heteroatom berechnet (`DCodeMol(single_conf_m, sorte=atomic_num)`).
   * Wasserstoffatome bleiben für die exakte Sphärenberechnung erhalten.
3. **Progressives Hash-Trimming (`calcshift`):**
   * Exakte Übereinstimmung des DCode-Strings in der jeweiligen Kerndatenbank.
   * Bei weniger Treffern wird der String iterativ an den Trennzeichen (`#`) gekürzt, bis mindestens `min_hashes` (Standard: 3) erreicht sind.
   * Für große Trefferzahlen (> 50) erfolgt eine statistische Ausreißerbereinigung ($Z$-Score $\le 3\sigma$) und die Ermittlung von Median, 10 % getrimmter Mittelwert, Spannweite und Standardabweichung.
4. **Boltzmann-Gewichtung & Symmetrie-Mittelung:**
   * Die Verschiebungen aller Konformere werden anhand ihrer relativen Energien $\exp(-\Delta E / RT)$ gewichtet gemittelt.
   * Bei aktiver Symmetrie-Mittelung (`use_symmetry=True`) fließen die Symmetriegruppen (Sym. Rank) auch in die Heterokern-Verschiebungen ein.

### 5.3 Tabellendarstellung im GUI: Reiter "Heteronuclei (DCODE)"
Befinden sich Heteroatome im Molekül, füllt die Anwendung den Reiter **`Heteronuclei (DCODE)`**:

| Spalte | Beschreibung |
|:---|:---|
| **`Atom Index`** | RDKit 0-basierter Index des Heteroatoms. |
| **`Element`** | Kernbezeichnung (z.B. `11B`, `19F`, `29Si`, `31P`). |
| **`Sym. Rank`** | Topologisch-geometrischer Symmetrierang mit einheitlicher Pastell-Farbcodierung. |
| **`DCODE Shift (ppm)`** | Boltzmann-gewichtete chemische Verschiebung. |
| **`Hits`** | Anzahl gefundener experimenteller Datenbanktreffer auf der erreichten Kürzungsstufe. |
| **`Span (ppm)`** | Spannweite der experimentellen Shift-Werte innerhalb des Treffer-Clusters. |
| **`StdDev`** | Standardabweichung der experimentellen Treffer. |
| **`DCode String`** | Vollständiger 6.0 Å Topologie-Code des Heteroatoms (mit Tooltip bei Mouseover). |

* **Interaktives Highlighting:** Durch Anklicken einer Tabellenzeile im Heteronuklei-Reiter wird das entsprechende Heteroatom (sowie alle dazu äquivalenten Atome) sowohl im interaktiven **2D-SVG-View** als auch im **3D-WebEngine-Viewer** hervorgehoben.


#### Berücksichtigung der Modelluneinigkeit (Spannweite):
Die vorhergesagten Konfidenzbänder passen sich dynamisch an:
* Weichen die Modelle stark voneinander ab ($\text{Spannweite} > 5.0\text{ ppm}$), weiten sich die Konfidenzbänder physikalisch plausibel auf.
* Stimmen alle Modelle eng überein ($\text{Spannweite} < 1.0\text{ ppm}$), sind die Intervalle schmal und präzise.

### 4.3 Symmetriebewusstes Maximum-Likelihood-Matching (Ungarischer Algorithmus)
Statt der bisherigen einfachen Rangfolgen-Sortierung (die bei nah beieinanderliegenden Signalen anfällig für Vertauschungen ist) ermittelt die Applikation die Zuordnung über den **Ungarischen Algorithmus (Kuhn-Munkres)** (`scipy.optimize.linear_sum_assignment`).

Dazu wird eine Kostenmatrix $C_{ij} = -\ln p(\delta_{\text{exp}, j} | \text{Atom}_i) + C_{\text{C-F}}$ minimiert, wobei $p$ die aus den Quantilen abgeleitete Wahrscheinlichkeitsdichte darstellt:
1. Liegt $\delta_{\text{exp}}$ im 50%-Kern $[q_{0.25}, q_{0.75}]$, sind die basalen statistischen Kosten minimal.
2. Liegt $\delta_{\text{exp}}$ im 90%-Konfidenzband $[q_{0.05}, q_{0.95}]$, sind die Kosten gering bis moderat.
3. Liegt $\delta_{\text{exp}}$ außerhalb des 90%-Bandes, steigen die Kosten quadratisch bzw. linear mit dem Abstand stark an.
4. Symmetriegruppen (Atome mit gleichem `sym_rank`) werden dabei als geschlossene Einheit optimal gematcht.

#### Berücksichtigung experimenteller C-F Kopplungskonstanten ($C_{\text{C-F}}$):
Befindet sich im Molekül ein oder mehrere Fluoratome, wird der topologische Bindungsabstand $d(\text{C}, \text{F})$ über den molekularen Konnektivitätsgraphen ermittelt. Sind im Eingabestring $J$-Kopplungskonstanten hinterlegt, steuern diese die Zuordnung physikalisch plausibel:
- **$^1J(\text{C,F}) \ge 150\text{ Hz}$** $\rightarrow$ Eindeutig 1 Bindung ($d=1$ zum F, z. B. Fluor-Aromat C-F). Bei Zuordnung zu anderen C-Kernen erfolgt eine massive Penalisierung.
- **$^2J(\text{C,F}) \approx 15 - 50\text{ Hz}$** $\rightarrow$ 2 Bindungen ($d=2$, *ortho*).
- **$^3J(\text{C,F}) \approx 3 - 15\text{ Hz}$** $\rightarrow$ 2 bis 3 Bindungen ($d=2, 3$, *meta*).
- **$^4J(\text{C,F}) \approx 0.5 - 3\text{ Hz}$** $\rightarrow$ 3 bis 4 Bindungen ($d=3, 4$, *para*).
- **Reine Multiplizitäten (z. B. `162.5 (d)`):** Werden formatiert angezeigt und für die MAE-Berechnung genutzt; das Matching profitiert in diesem Fall von der quantilsbasierten chemischen Verschiebung.

### 4.4 Ampelsystem & Tabellendarstellung
Die Ergebnistabelle bietet dem Anwender eine unmittelbare visuelle Qualitätskontrolle:

| Spalte | Anzeige | Bedeutung |
|:---|:---:|:---|
| **`Exp. Data`** | `128.4` (Farbe) | Zugeordneter experimenteller Messwert. Bei Ausreißern mit ⚠️ markiert. |
| **`90% CI`** | `[126.8 - 130.2]` | Das theoretisch erwartete 90%-Konfidenzintervall $[q_{0.05}, q_{0.95}]$ für dieses Atom. |
| **`DP5q Fit`** | 🟢 `98%` | **Optimal:** Liegt im inneren 50%-Kern $[q_{0.25}, q_{0.75}]$. |
| | 🟡 `76%` | **Plausibel:** Liegt im 90%-Band, normale statistische Streuung. |
| | 🔴 `14%` | **Ausreißer:** Außerhalb des 90%-Bandes. Verdacht auf Fehlzuordnung oder Isomer! |

### 4.5 Globaler DP5q Confidence Score
In der Statusleiste unterhalb der Tabelle wird neben den modellbezogenen MAE-Werten der globale Vertrauenswert angezeigt:
```
Exp. MAE: CASCADE: 1.82 ppm | EST-NMR: 2.10 ppm | DCode: 1.74 ppm  ||  DP5q Confidence: 94.2% (Very High)
```
* **$\ge 85\%$ (Very High):** Exzellente strukturelle und spektrale Übereinstimmung.
* **$70 - 84\%$ (Plausible):** Gute Übereinstimmung, plausible Struktur.
* **$50 - 69\%$ (Moderate):** Zweifelhafte Zuordnungen vorhanden; einzelne Peaks prüfen.
* **$< 50\%$ (Low / Suspicious):** Signifikante Abweichungen; wahrscheinliche Fehlzuordnung oder falsches Isomer.

### 4.6 Spektren-Viewer (`matplotlib`-Tab)
* Um die vorhergesagten Peaks werden transparente **blaue Konfidenzbänder** (90%-CI) gezeichnet.
* Eingegebene experimentelle Peaks werden als **grüne gepunktete Linien** direkt im Spektrum eingeblendet, sodass Diskrepanzen oder Übereinstimmungen auf einen Blick visuell erfassbar sind.
