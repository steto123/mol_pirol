# Release Notes - NMR 13C Prediction App

## Version 0.7 (2026-12-02)

### Ringgrößen-kodierter DCode (`r3`–`r7` / `n`), Two-Tier Fallback & Exact-Match-First

* **Ringgrößen-Deskriptor (`dcode/geometry.py`, `dcode/tools.py`)**:
    * Neue Funktion `compute_min_ring_sizes(mol)` berechnet für jedes Ringatom die kleinste SSSR-Ringgröße, gedeckelt bei 7 (`r3`, `r4`, `r5`, `r6`, `r7` für Ringe ≥ 7; `n` für azyklische Atome).
    * Parallele Atom-Properties `DCodeNameRing` und `DCodeRing` (stereo-normalisiert auf `No`) neben den bestehenden generischen Properties `DCodeName` / `DCode` — 100 % abwärtskompatibel zu bestehenden DP5q-Modellen und Heterokern-Datenbanken (`11B`, `19F`, `29Si`, `31P`).
* **Two-Tier Fallback & Exact-Match-First (`dcode/calcshift.py`, `nmr_app.py`)**:
    * **Tier 1 (`DCode_Ring`)**: Primäre Suche mit Ringgrößen-Informationen trennt gespannte Kleinringe (Cyclopropane, Epoxide, Aziridine, Vierringe) sauber von 5-/6-Ringen.
    * **Tier 2 (`DCode`)**: Automatischer Fallback auf generische `r`/`n`-Deskriptoren bei 0 Treffern in Tier 1 — 100 % Erhalt der Abdeckung (99,57 % auf NMRShiftDB2 LCO).
    * **Exact-Match-First**: Bei voller Stringlänge werden exakte Treffer vor Präfix-Treffern bevorzugt; zusätzlich beschleunigte gecachte `bisect`-Indizes.
* **Aktualisierte ¹³C-DCode-Datenbank (`codes/dcode_13C.csv`)**:
    * 350.709 ¹³C-Referenzeinträge aus NMRShiftDB2, davon **290.607 Einträge (82,86 %)** mit ringgrößen-kodiertem `DCode_Ring` angereichert.
    * Benchmark-Verbesserungen: **−67,6 % MAE bei 3-Ringen** (9,60 → 3,11 ppm), **−11,1 % optMAE / −26,0 % RMSE** auf NP-MRD UNSEEN Track 2, **0,80 ppm MAE** auf DELTA50 FullDB (93,2 % ≤ 2 ppm).
* **Dokumentation**:
    * `README.md` und `Documentation.md` um das Two-Tier Ringgrößen-Verfahren und aktuelle Benchmarks ergänzt.

---

## Version 0.6 (2026-10-03)

### DP5q: Quantilsregression & Symmetriebewusstes Maximum-Likelihood-Matching

* **Monotone Residual-Quantilsregression** (`dcode/dp5q_engine.py`, `models/dp5q_model.pt`):
    * Kompaktes PyTorch-Netzwerk (17 KB), trainiert auf 100.000 echten Kohlenstoff-Verschiebungen aus der DCode/NMRShiftDB2-Datenbank (`codes/v3_update_25_06_2026.csv`).
    * Erfasst die chemische Heteroskedastizität (aliphatische vs. aromatische/Carbonyl-Kohlenstoffe) und prognostiziert für jedes Atom simultan 7 geordnete Quantile ($\tau \in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]$) mit mathematischer Non-Crossing-Garantie.
    * Dynamische Unsicherheitsanpassung über die Modell-Spannweite.
* **Optimales Ungarisches Zuordnungsverfahren (Kuhn-Munkres)**:
    * Ersetzt starres Rangordnungs-Matching durch symmetriebewusstes Maximum-Likelihood-Matching (`scipy.optimize.linear_sum_assignment`).
    * Verhindert Signalvertauschungen bei eng beieinanderliegenden Peaks.
* **Erweiterte UI-Tabelle (10 Spalten)**:
    * **`90% CI`**: Direktes Ablesen des erwarteten $90\%$-Konfidenzintervalls $[q_{0.05}, q_{0.95}]$ für jedes Atom (auch vor Eingabe experimenteller Daten).
    * **`DP5q Fit`**: Prozentualer atomarer Fit mit intuitivem Ampelsystem (🟢 Optimal im 50%-Kern, 🟡 Plausibel im 90%-Band, 🔴 Ausreißer außerhalb des 90%-Bandes).
    * **`Exp. Data`**: Angepasste Farbkodierung mit Warn-Icon `⚠️` bei Ausreißern.
* **Globaler DP5q Confidence Score**:
    * Anzeige in der Statusleiste: z.B. `Exp. MAE: ... || DP5q Confidence: 94.2% (Very High)`.
* **Spektren-Viewer (`matplotlib`)**:
    * Visuelle Einblendung transparenter 90%-Konfidenzbänder um die berechneten Peaks und grüne gepunktete Linien für experimentelle Messwerte.
* **Report-Export**:
    * CSV- und HTML-Export vollständig auf 10 Spalten inklusive CI und Fit erweitert.

---

## Version 0.5 (2026-06-17)

### Symmetrie-Ranking: Grundlegend überarbeiteter Algorithmus

* **Neuer Fragment-basierter Hybrid-Algorithmus** (`symmetry_ranking.py`, `nmr_app.py`, `symmetry_tester.py`):
    * **Vorher**: Der Algorithmus analysierte Distanzprofile über das gesamte MMFF94-3D-Konformer. Das führte bei rotierenden Gruppen (tert-Butyl, Phenyl) zu fehlerhafter Trennung und war konformerabhängig.
    * **Jetzt**: Das Molekül wird an allen rotierbaren Bindungen in starre Teilfragmente zerschnitten. Pro Fragment werden **idealisierte 2D-Koordinaten** berechnet und die Distanzprofile innerhalb des Fragments verglichen. Dadurch:
        * Rotierende, homotope Gruppen (Phenyl, tert-Butyl) → **korrekt vereint** ✅
        * Cis/Trans-Isomere, diastereotope axiale/äquatoriale Positionen → **korrekt getrennt** ✅
        * Kein 3D-Konformer mehr nötig → **schneller** ✅
    * Validiert mit Benzol (1 Gruppe), tert-Butylmethan (2), Naphthalin (3), Cis/Trans-Methylen-Systemen.

### Dokumentation

* **`Documentation.md` Abschnitt 2.5** vollständig neu geschrieben: Detaillierter Flowchart, Algorithmus-Vergleichstabelle (alt vs. neu), Testfall-Tabelle, Beschreibung der UI-Optionen.

### Packaging & Distribution

* **`FULL_REBUILD_INSTALLER.bat`** grundlegend überarbeitet:
    * Prüft Icons (`app_icon.ico`, `app_icon.png`) vor dem Start.
    * Prüft alle Pflichtdateien (inkl. `symmetry_ranking.py`, `symmetry_tester.py`).
    * Prüft Inno Setup 6 Installation.
    * Zeigt nach Erfolg die erstellte EXE mit Dateigröße an.
* **`build_installer.iss`** auf Version `0.5` aktualisiert:
    * `symmetry_ranking.py` und `symmetry_tester.py` neu hinzugefügt.
    * `Start_Symmetry_Tester.bat` wird mitinstalliert.
    * Beide Icon-Dateien (`app_icon.ico`, `app_icon.png`) explizit eingebunden.
    * Der Installer selbst trägt jetzt das App-Icon (`SetupIconFile=app_icon.ico`).
    * Startmenü-Eintrag für den Symmetry Tester hinzugefügt.
    * `UninstallDisplayIcon` gesetzt.

---

## Version 0.4 (2026-05-05)


### Bug Fixes
* **Dark Mode Table Readability**: Fixed poor contrast in the Results table when Dark Mode was active. The symmetry-rank background colors are now consistently light-toned (HSV `v=0.88–0.95`) in both light and dark mode, and all table cell text is now explicitly set to black (`Qt.black`). This eliminates the previous issue of white text on light-pastel backgrounds. The Exp. Data column retains its dark-green color (`#1e7e34`).

### Documentation
* **New Section — Experimental Data Assignment (Auto-MAE)**: Added a comprehensive new section (§3) to `Documentation.md` explaining the two-stage assignment algorithm (symmetry-group-based vs. 1-to-1 fallback), the role of the cross-model average (`avg`) as the sort key, the independence of the MAE calculation from the assignment, and a detailed analysis of when the procedure may produce suboptimal assignments under high model disagreement (§3.7).

### Packaging & Distribution
* **Version number corrected**: `build_installer.iss` now reflects version `0.4` (previously incorrectly set to `1.0`).
* **Documentation files included in installer**: `README.md`, `Documentation.md`, `RELEASE_NOTES.md`, and `INSTALL_DE_EN.md` are now bundled into the Inno Setup installer.
* **`cleanup_before_package.bat` fixed**: Removed blocking `pause` that prevented automated full-rebuild runs.

### Other
* **README.md overhauled**: Complete rewrite with Badges, method comparison table, full installation instructions (Portable + From Source), directory structure diagram, usage guide, and properly formatted citations with DOI links.

---

## Version 0.3 (2026-04-24)

### New Experimental Feature
* **Hybrid Symmetry Averaging**: Introduced a sophisticated atom-ranking algorithm that improves chemical consistency in predictions.
    * **3D Refinement**: Unlike standard topological ranking, this algorithm analyzes the 3D geometry (distance sets) to distinguish between cis/trans isomers and axial/equatorial positions.
    * **Tolerant Grouping**: Uses a 0.4 Å spatial tolerance to ensure that rotating groups (like phenyl rings or methyl groups) are still correctly identified as equivalent despite minor conformational fluctuations.
    * **User Control**: A new "Symmetry Average" checkbox in the UI allows users to toggle this behavior. When enabled, it averages the predictions of all models across equivalent atoms.

## Version 0.2 (2026-04-16)

### Localization / Translations
* **English GUI**: All user interface elements including buttons, input fields, labels, and table headers ("Atom Index", "CASCADE", "EST-NMR", "DCode", "Range") have been translated to English.
* **System Messages**: Console outputs, error dialogs, and internal status updates are now completely in English.

### New Features & Enhancements
* **Boltzmann Weighting for EST-NMR**: Analogous to the DCode topology algorithm, the EST-NMR prediction engine now utilizes a full Boltzmann-weighting approach. The algorithm optionally generates 10 conformers, minimizes their energies via the MMFF94 force field, and aggregates the PyTorch predictions into a final Boltzmann-weighted result. The UI table now displays both `EST-NMR` (Single) and `EST-NMR (Boltz)` side-by-side.
* **Interactive 2D Molecule View**: Upgraded the static molecule image to a dynamic, interactive canvas. Users can now zoom in/out with the mouse wheel and pan the structure by clicking and dragging.
* **Simulated Analytical Spectrum**: Added an interactive "Spectrum" tab powered by matplotlib that synthesizes a 1D 13C-NMR spectrum diagram. Peak picking allows users to click directly on graphical Lorentzian peaks to highlight the corresponding carbon atoms in the table and viewer.
* **Auto-Assignment & Experimental Validation**: Shipped an "Exp. Data" input field. The application processes user-supplied laboratory peaks and performs automatic assignment via a **Consensus-Ranking Algorithm** (it averages the predictions across CASCADE, EST-NMR and DCode to rank the carbon atoms, and iteratively assigns the sorted experimental values to them). It renders a dedicated Mean Absolute Error (MAE) benchmarking metric for the models directly into the UI.
* **Smart Session Caching**: An intelligently managed 'History' dropdown caches entire calculated chemical structures and their tensors into RAM during a session. Reviewing previous predictive molecules happens instantaneously without invoking recalculations.
* **Responsive Background Calculus**: Reprogrammed execution to operate non-blockingly. Deep learning logic now natively functions out of `QThread` workers, allowing the UI to remain entirely responsive and providing granular progress feedback.
* **Offline Ketcher Tool**: Packaged EPAM's [Ketcher](https://github.com/epam/ketcher) engine directly into the QtWebEngine. The GUI now features a "🖌 Draw" button enabling full drawing and automated SMILES code conversion without relying on any external internet access.
* **Report Export Capabilities**: Introduced an "Export Report" function. Users can export their analysis into an off-line CSV file or dump a highly-formatted, standalone HTML report stringing together the drawn 2D atomic SVG, smiles, metadata, and numerical results.
* **True 3D Conformer Visualization**: Integrated a toggleable "3D View" mode. Checking the box switches the 2D view to a fully interactive 3D model (using `3Dmol.js`), allowing users to freely rotate, zoom, and inspect the calculated 3D conformer directly in the app. *(Requires `PyQtWebEngine`)*.
* **CASCADE Element Warning**: Implemented a dynamic warning label below the results table. The warning ("Warning: CASCADE is only trained for elements C, H, N, O, S, P, F, Cl.") automatically appears if the inputted molecule contains any unsupported elements, safeguarding users against potentially inaccurate CASCADE model predictions.
* **Status Bar Integration**: Added a status bar at the bottom of the application window. It provides real-time, non-intrusive feedback regarding the application's current state (e.g., "Ready", "Calculation running...", "Calculation finished.").
* **Seamless Model Loading**: The initial delay caused by loading ML models (which originally triggered an interruptive pop-up dialog requiring the user to click "OK") has been moved to the new status bar.

### UX Improvements
* **Cleaner Tables**: The redundant consecutive row numbering (vertical table header) has been hidden from the output table to provide a cleaner and more focused layout.
