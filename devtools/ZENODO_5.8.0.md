# Zenodo-post 5.8.0: ferdig tekst

Opprett posten som **New version** av den nyeste publiserte versjonen (5.7.1, record-id `23481060`, konsept-DOI `10.5281/zenodo.10775727`), ikke som en ny post. `zenodo_release.py` gjør dette selv. Stegene står i `devtools/docs/release_procedure.md`.

Skrivestil som i tidligere poster: flytende prosa, ingen overskrifter, punktlister eller kodeformatering, og ikke-teknisk. Teksten har ingen tankestreker.

## Tittel

> MESA 5.8.0: Mapping Environmentally Sensitive Assets (compiled Windows and macOS builds)

Tittelen **må** inneholde `5.8.0`. `github_release_from_zenodo.py` utleder GitHub-taggen fra den.

## Metadata

Skrives av `zenodo_release.py`.

| Felt | Verdi |
|---|---|
| Resource type | Software |
| Version | 5.8.0 |
| Creator | Larsen, Ragnvald. Norwegian Environment Agency. ORCID `0000-0002-4184-5224` |
| License | GNU General Public License v3.0 or later (`gpl-3.0-or-later`) |
| Community | `mesatool` |
| Language | English (`eng`) |
| Keywords | environmental sensitivity; oil spill preparedness; pollution response; environmental management; GIS; geospatial analysis; QGIS; sensitivity mapping; marine spatial planning |
| Related identifiers | *Is supplement to* → https://github.com/ragnvald/mesa · *Is documented by* → https://github.com/ragnvald/mesa/wiki · *References* → https://doi.org/10.5281/zenodo.21744272 · *References* → https://doi.org/10.5281/zenodo.21744039 |

## Filer

- `MESA-5.8.0-setup.exe` (Windows 11, 64-bit, installasjonsprogram, signert). Fra 5.8.0 publiseres Windows bare som installasjonsprogram, uten zip.
- `MESA_580_macos_2026_11_29.dmg` (macOS 15 eller nyere, Apple Silicon, signert og notarisert)

IKKE PUBLISER ENNÅ. Windows-installeren er ikke lastet opp, og ingen har prøvd noen av filene for hånd.

Mac-filen ligger i utkastet. Det som gjenstår, kjøres fra Windows, og **må** ha `--keep-previous`, ellers fjernes Mac-filen fra utkastet:

    zenodo_release.py 5.8.0 --setup D:\dist\MESA-5.8.0-setup.exe --keep-previous

`MESA_580_macos_2026_11_29.dmg`: 303 231 380 byte, MD5 `d4c26ca432212f774cce6f350d53a8ab`. Bygget 2026-11-29 kl. 22:11 fra `c32b3f8`, signert med Developer ID, godkjent av Apple (innsending `efcf2465-a048-4994-abe3-862323cc30d7`) og stemplet. Den pakkede appen kjørte prosesseringen i standard og annen datamappe, skrev den detaljerte rapporten og åpnet vinduene som ble prøvd. Ikke prøvd på macOS 15, og ingen har installert den for hånd.

`MESA-5.8.0-setup.exe`: 912 397 216 byte, MD5 `ca7ae4aad094dfe39a7d8a83605fce8a`. Pakket 2026-11-29 kl. 21:05 med `build_installer.py --sign` av bygget fra kl. 20:59 (5 620 filer, `mesa_version = 5.8.0`, uten `secrets` og uten `log.txt`, med `LICENSE.txt` og `licenses/`). `mesa.exe` og de fem hjelperne er signert, og alle seks startet i den usette startprøven. Installasjonsfilen har gyldig og tidsstemplet signatur fra RAGNVALD LARSENS TJENESTER. Ingen har prøvd å installere den.

BYGGCOMMIT: Windows fra `20f45b8cb8cbd9602c63834dca54ab4dc2b9b741`, macOS fra `c32b3f8`. Programfilene (`mesa.py`, `code/`, `system_resources/`, `docs/`, `qgis/`, `config.ini`) er like i de to; forskjellen er Mac-byggeskriptet, en test og tekster. GitHub-taggen kan settes på `c32b3f8`.

## Publisert

Ikke publisert ennå. Utkastet er record-id `24640428` (DOI `10.5281/zenodo.24640428` reservert), ny versjon av `23481060`. 2026-11-29 om kvelden ble Mac-filen lastet opp, tittel og beskrivelse skrevet på nytt, og zip-filen og installeren fra bygget kl. 02:27 slettet. Utkastet inneholder nå bare Mac-filen. Se det på https://zenodo.org/uploads/24640428 . Record-id-en er ført inn i `RELEASE_NOTES_5.8.0.md`; slettes utkastet og lages på nytt, må den byttes ut der og her. Wikien viser fortsatt 5.7.1 som gjeldende nedlasting og må oppdateres etter publisering.

## Beskrivelse (lim inn som den er)

This record provides compiled builds of MESA 5.8.0 for Windows and macOS: an installer for Windows 11, and a disk image for Macs with Apple Silicon. MESA is a desktop workflow for preparing, processing and publishing spatial sensitivity analyses using the MESA method. The MESA 5 line replaces all earlier MESA versions. We are sorry that there is no Linux edition.

MESA 5.8.0 adds a Windows installer, signed like the program itself. It installs for your own user account without administrator rights, and a later version replaces the program while your data folder is left as it is. From this version the installer is the only Windows download.

Results can now be handed on in two new ways. A three-dimensional web map of the sensitivity mosaic opens by double-click in a web browser and needs neither MESA nor an internet connection. An export for ArcGIS Pro writes a file geodatabase with map and scene files; it is a first version, written from Esri's published file specification and not yet opened in ArcGIS, and reports on how it works are welcome. The three-dimensional views in the QGIS project are easier to read, with matt lighting and taller columns.

The release closes security weaknesses in earlier versions, in the map windows and in libraries MESA is built with, and users of earlier versions are asked to upgrade. A newer projection library computes the corridors around lines more accurately, so line results differ slightly from earlier versions; tables for areas and cells are unchanged. It also corrects five faults: the window for comparing study areas stays open, the map preview in the atlas editor shows its background map again, the Exit button in Special focus asks about unsaved edits again, large windows no longer open outside the screen, and the columns in the QGIS three-dimensional views keep their tops in QGIS 4.4.

The download is only the program. The first time you start MESA it asks where to keep your data, and it proposes a folder outside OneDrive or similar services when your Documents folder is synchronised. When you upgrade, MESA asks whether to continue with your existing data or to start with an empty project. In the second case your old data is set aside under a new name, and nothing is deleted.

MESA is delivered without project data. Nine demonstration projects are published as two separate records. Four synthetic projects, at https://doi.org/10.5281/zenodo.21744039, are small and are the right first choice. Five projects built from open data for sites in Uganda, Kenya and Ghana are at https://doi.org/10.5281/zenodo.21744272. Each record includes a guide. A package holds input data only: after restoring it under Manage data you import the assets, load the parameters, build the mosaic and run Process. Everything runs locally on your own machine, without a server.

MESA can optionally connect to an AI service to draft descriptions and report text. This is switched off by default, and nothing leaves the machine unless it is deliberately configured and enabled.

MESA runs on Windows 11 and on Macs with Apple Silicon and macOS 15 or newer, with macOS 27 recommended, and benefits from at least 16 GB of memory and 8 processor cores. On Windows, run the installer and start MESA from the Start menu; the file READ ME FIRST.txt in the program folder explains where your data is kept. On a Mac, open the disk image and drag MESA to the Applications folder; the app is signed and notarised by Apple. The first time MESA starts it asks where to keep your data.

MESA is copyright 2023 to 2026 Ragnvald Larsen. It is free software under the GNU General Public License, version 3 or later, and comes with no warranty. The source code is at https://github.com/ragnvald/mesa, and the license texts of the libraries MESA is built with are included with the program.

For method background, workflow details and the full list of changes, see the MESA project wiki: https://github.com/ragnvald/mesa/wiki
