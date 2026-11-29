# MESA for Windows: bygg og signert installasjonsfil

Status 29. november 2026. Windows-motstykket til `devtools/MAC_BUILD.md`. Hele utgivelsesløpet (versjonsstempel, zip, Zenodo, GitHub) står i `devtools/docs/release_procedure.md`; dette dokumentet dekker bare veien fra kildekode til signert installasjonsfil.

## Kort fortalt

- **Tre kommandoer:** logg inn i Azure, bygg med signering, lag installasjonsfilen. Til sammen om lag 20 minutter.
- **Programmet og dataene ligger i hver sin mappe.** Bygg, installasjon, oppgradering og avinstallering rører bare programmet. Se neste avsnitt før du endrer noe i `devtools/mesa.iss`.
- **Prøvd 26. og 29. november 2026:** et helt bygg signert mot Azure Artifact Signing, og en signert installasjonsfil laget av det.
- **Bygget starter programmene selv** (fra 29. november), usett, og feiler hvis ett av dem ikke kommer opp.
- **Ikke prøvd:** ingen har kjørt installasjonsfilen. Installasjon, oppgradering og avinstallering er skrevet etter planen i A5 (`plans_oversight/plans.md`), ikke sett på en maskin.

## Mappene, og hva som aldri må blandes

Det er to mapper hos brukeren, og de har hver sin jobb:

| | Installasjonsmappen (programmet) | Datamappen (arbeidsmappen) |
| --- | --- | --- |
| Hvor | `%LocalAppData%\Programs\MESA` | Brukeren velger ved første start. Forslaget er `Dokumenter\MESA`, eller `MESA` i hjemmemappen når Dokumenter synkroniseres av OneDrive eller lignende |
| Innhold | `mesa.exe`, `tools\` (de fem hjelperne), `_internal\` (biblioteker og maler), `READ ME FIRST.txt`, `LICENSE.txt`, `licenses\`, `unins000.exe` | `config.ini`, `input\`, `output\`, `qgis\`, `docs\`, `system_resources\`, `log.txt`, `.mesa_workspace.json` |
| Hvem skriver | Bare installasjonsprogrammet | MESA og brukeren |
| Oppgradering | `_internal\` og `tools\` slettes og legges inn på nytt | Røres ikke av installasjonsprogrammet |
| Avinstallering | Fjernes | Blir liggende |

Tre ting følger av dette:

1. **Ingenting brukeren legger i installasjonsmappen, blir lest.** Data hører hjemme i `input\` i datamappen. Derfor ligger malene (`config.ini`, `input\`, `qgis\`, `docs\`) inne i `_internal\` og ikke ved siden av `mesa.exe`: en `input`-mappe ved siden av programmet så ut som stedet å legge data.
2. **Installasjonsprogrammet får aldri slette noe utenfor `{app}`.** `[InstallDelete]` og `[UninstallDelete]` i `mesa.iss` nevner bare `{app}\_internal` og `{app}\tools`. Legg aldri til en linje som peker på Dokumenter, `%APPDATA%` eller hele `{app}`: en bruker kan ha valgt en installasjonsmappe med andre filer i.
3. **MESA finner datamappen gjennom en peker utenfor begge mappene:** `%APPDATA%\MESA\workspace.txt`. Den blir liggende ved avinstallering, slik at en ny installasjon finner de samme dataene.

Ved første start kopierer MESA malene fra `_internal\` inn i datamappen, og bare det som mangler der. Åpnes en datamappe som sist ble brukt med en annen versjon, spør MESA om brukeren vil fortsette med dataene eller begynne med et tomt prosjekt. Det er programmet som gjør dette, ikke installasjonsprogrammet.

På byggemaskinen er det to mapper til, og de skal heller ikke forveksles med de to over:

| Mappe | Hva den er |
| --- | --- |
| `D:\code\mesa` (kildemappen) | Koden. Fra kildekode er dette også datamappen, så `input\`, `output\` og `config.ini` her er utviklerens egne. De kommer ikke med i bygget: `config.ini`, skjelettet i `input\` og `qgis\` hentes fra git (`HEAD`), ikke fra mappen |
| `D:\dist\mesa` (distribusjonsmappen) | Det ferdige bygget, og det installasjonsfilen pakkes fra. **Tømmes hver gang et bygg starter.** `verify_distribution()` stopper bygget hvis prosjektdata har kommet med |

`D:\build` er PyInstallers arbeidsmappe og kan slettes når som helst.

## Engangsoppsett på byggemaskinen

| Hva | Hvordan |
| --- | --- |
| Python 3.14.10 eller nyere | `pymanager install --update 3.14`. Bygget tar med seg tolken det kjøres med, og stopper på en eldre. Oppdateringen gjelder alle prosjekter på maskinen som bruker Python 3.14 |
| Byggemiljøet `.venv_compile` | `devtools\setup_venvs.bat` (leser `requirements_compile_win.txt`). Kjøres igjen hver gang en versjon i kravfilene er endret; bygget stopper ellers. Fjerner også `PySide6` og `PySide6_Addons`, som MESA ikke bruker lenger, og installerer Qt-grunnpakken på nytt |
| Azure CLI | `winget install -e --id Microsoft.AzureCLI` |
| Artifact Signing Client Tools (dlib og signtool) | `winget install -e --id Microsoft.Azure.ArtifactSigningClientTools` |
| .NET 8 runtime, x64 | Kreves av dlib-en. Sjekk med `dotnet --list-runtimes` |
| Inno Setup 6 | `winget install -e --id JRSoftware.InnoSetup` |
| `secrets\signing.ini` | Endepunkt, kontonavn og profilnavn. Formatet står øverst i `devtools\sign_win.py` |

På Azure-siden må kontoen ha en aktiv sertifikatprofil av typen Public Trust, og brukeren som signerer må ha rollen Artifact Signing Certificate Profile Signer. Eierrollen på abonnementet er ikke det samme.

## Fremgangsmåten

Alle kommandoene kjøres fra `D:\code\mesa`.

### 1. Logg inn og sjekk at signereren svarer

```powershell
az login --tenant <tenant-id>
.\.venv_compile\Scripts\python.exe devtools\sign_win.py --check
```

Tenant-id står som kommentar i `secrets\signing.ini`. `--check` signerer én kastefil og tar fire sekunder. Gjør dette dagen før en utgivelse: svarer ikke tjenesten, er det bedre å vite det da.

### 2. Bygg med signering

Sjekk først at ingenting kjører fra `D:\dist\mesa`. Skal bygget ha et nytt versjonsnummer, må `config.ini` med det nye `mesa_version` være committet først, siden bygget leser den fra git.

```powershell
$env:MESA_BUILD_MAIN = '1'; $env:MESA_BUILD_HELPERS = '1'; $env:MESA_BUILD_CLEAN = '1'
$env:MESA_BUILD_PARALLEL = '4'
$env:MESA_SIGN = '1'
.\.venv_compile\Scripts\python.exe devtools\build_all.py
```

Det må være `.venv_compile`. `.venv` har ikke PyInstaller, og en start med feil tolk tømmer likevel `D:\dist\mesa`.

Bygget tok 10 minutter og 28 sekunder. Signeringen er siste steg, etter `verify_distribution()`: `mesa.exe` og de fem hjelperne i `tools\`, 33 sekunder. Uten `MESA_SIGN` bygges alt som før, usignert.

`MESA_SIGN=all` signerer i tillegg alle `exe`, `dll` og `pyd` som ikke har signatur fra før (237 av 798 filer i 5.7.1-bygget). Det er ikke kjørt mot Azure.

Et ferdig bygg kan signeres uten å bygges på nytt: `devtools\sign_win.py D:\dist\mesa`. Filer som alt har signatur, røres ikke, så kommandoen kan gjentas.

### 3. Kontroller bygget

Bygget slutter med å starte alle seks programmene på et eget skrivebord som aldri vises (`devtools\smoke_start.py`): de fire med vindu må få opp vinduet sitt uten feilboks, de to andre må svare på `--help`, og distribusjonsmappen må være uendret etterpå. Det tar om lag to minutter. Feiler noe, avslutter bygget med feil. Prøven kan kjøres alene mot et ferdig bygg:

```powershell
.\.venv_compile\Scripts\python.exe devtools\smoke_start.py D:\dist\mesa
```

`MESA_SMOKE=0` hopper over den, og delbygg (`MESA_HELPERS`, `MESA_BUILD_MAIN=0`) kjører den ikke. Den viser at programmene starter, ikke at de virker.

Så signaturene og versjonen:

```powershell
Get-ChildItem D:\dist\mesa\*.exe, D:\dist\mesa\tools\*.exe | Get-AuthenticodeSignature | Format-Table Status, Path
Select-String D:\dist\mesa\_internal\config.ini -Pattern 'mesa_version'
```

Alle seks skal ha status `Valid`, og versjonen skal være den du venter. Start så `D:\dist\mesa\mesa.exe` og se at versjonen i tittellinjen stemmer. Den røyktesten bør et menneske gjøre, og før installasjonsfilen lages: det er dette bygget som pakkes.

### 4. Lag installasjonsfilen

```powershell
.\.venv_compile\Scripts\python.exe devtools\build_installer.py --sign
```

Resultatet er `D:\dist\MESA-<versjon>-setup.exe`. Det tok 8 minutter og 17 sekunder og ga 1,36 GB (zip-filen av 5.7.1 var 1,50 GB).

Skriptet gjør dette:

1. Leser versjonen fra `D:\dist\mesa\_internal\config.ini`, altså den bygget faktisk har, og stopper hvis `LICENSE.txt` mangler.
2. Stopper hvis `mesa.exe` eller en hjelper mangler signatur. Et signert installasjonsprogram rundt usignerte programfiler flytter bare advarselen fra installasjonen til første start.
3. Kjører Inno Setup med `devtools\mesa.iss`, som pakker hele `D:\dist\mesa` uendret. Oppsettet må bevares: `mesa.exe` finner hjelperne i `tools\` ved siden av seg.
4. Lar Inno Setup signere avinstallasjonsprogrammet og installasjonsfilen gjennom samme signerer som bygget.

Med `MESA_SIGN` satt i terminalen er `--sign` standard. `--no-sign` gir en usignert fil, og `--fast` bruker lett komprimering. Begge er for utprøving av skriptet, ikke for utlevering.

### 5. Kontroller installasjonsfilen

```powershell
Get-AuthenticodeSignature D:\dist\MESA-<versjon>-setup.exe | Format-List Status, SignerCertificate
```

Status skal være `Valid`. Den egentlige prøven er å installere på en maskin uten MESA og uten utviklermiljø:

1. Kjør installasjonsfilen og noter hva Windows sier. Med gyldig signatur skal SmartScreen ikke melde ukjent utgiver.
2. Start MESA fra Start-menyen, velg datamappe, og kjør Process på en gjenopprettet datapakke.
3. Installer samme eller en nyere versjon over. Datamappen skal være urørt, og MESA skal finne den igjen.
4. Avinstaller. `%LocalAppData%\Programs\MESA` skal være borte, og datamappen og `%APPDATA%\MESA\workspace.txt` skal ligge igjen.

Ingen av de fire punktene er gjort ennå.

## Hva installasjonsprogrammet gjør hos brukeren

- **Installerer per bruker,** uten administratorrettigheter, i `%LocalAppData%\Programs\MESA`.
- **Viser lisensen** (GPL-3.0). `LICENSE.txt` og mappen `licenses\` følger med bygget og havner i installasjonsmappen.
- **Lager snarvei** i Start-menyen, og på skrivebordet hvis brukeren krysser av.
- **Erstatter forrige versjon.** `AppId` i `mesa.iss` er fast og må aldri endres: det er den som gjør at en ny versjon oppgraderer den gamle og ikke legger seg ved siden av.
- **Lager ingen datamappe.** Det gjør MESA selv ved første start.

## Når noe går galt

| Du ser | Årsak og løsning |
| --- | --- |
| `az login` sier «No subscriptions found» og nevner AADSTS50076 | Katalogen krever tofaktor. Logg inn med `--tenant <tenant-id>` |
| `az` finnes ikke i terminalen | Terminalen er eldre enn installasjonen av Azure CLI. `sign_win.py` finner `az` selv; for `az login` bruk `C:\Program Files\Microsoft SDKs\Azure\CLI2\wbin\az.cmd` eller en ny terminal |
| Signeringen feiler med «AzureCliCredential authentication failed» | Ikke logget inn, eller innloggingen er utløpt. Kjør steg 1 på nytt |
| Signeringen feiler med 403 | Brukeren mangler rollen Artifact Signing Certificate Profile Signer |
| `build_installer.py` sier at exe-filer mangler signatur | Bygget ble kjørt uten `MESA_SIGN`. Kjør `devtools\sign_win.py D:\dist\mesa` |
| `build_installer.py` finner ikke `ISCC.exe` | Inno Setup 6 er ikke installert |
| Bygget stopper med «This Python environment is not the one to build from» | Meldingen sier hva: for gammel Python, en pakke som skal bort, eller en annen versjon enn i kravfilen. Oppdater Python om det trengs, og kjør `devtools\setup_venvs.bat` |

## Verdt å vite

- **Sertifikatet varer tre dager,** og Azure fornyer det selv. Signaturen gjelder videre fordi hver fil tidsstemples, så tidsstempelet kan ikke slås av for Azure.
- **Signaturen endrer filen.** Signer før en zip-fil eller installasjonsfil lages, ellers stemmer ikke kontrollsummene.
- **De fem hjelperne er én-fil-programmer** som pakker ut usignerte biblioteker når de starter. Smart App Control kan stoppe det selv om exe-filen er signert. Det er ikke prøvd, og `MESA_SIGN=all` løser det ikke, siden bibliotekene ligger inne i exe-filen.
- **Installasjonsfilen lages ikke av `build_all.py`.** Den er et eget steg til prøveinstallasjonen er gjort.
- **Tk er utelatt fra alle programmene.** Python 3.14.10 har Tcl/Tk 9, som PyInstaller ikke får med seg, og et bygg med Tk starter ikke (learning.md «A build that cannot start»). MESA bruker ikke Tk; ikke legg inn igjen en import som drar det med.
- **Lisenstekstene samles ved hvert bygg** av `devtools\third_party_licenses.py`. Varsler bygget «No license text for», legg teksten i `devtools\license_texts\` og før pakken inn i skriptet.

## Dette skal aldri inn i repoet

`secrets\signing.ini`, tenant-id, og alt annet under `secrets\`. Mappen er gitignorert, og `build_all.py` kopierer den ikke.
