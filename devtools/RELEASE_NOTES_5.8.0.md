MESA 5.8.0, for Windows and macOS, adds a Windows installer, two new ways of handing on the results, and a round of security updates. **If you use an earlier version, please upgrade.**

### Where can I find it?

- [Zenodo record](https://doi.org/10.5281/zenodo.24640428): `MESA-5.8.0-setup.exe`, the installer for Windows 11, 64-bit, and a disk image (`.dmg`) for macOS 15 or newer on Apple Silicon. The macOS app is signed and notarised by Apple. The Windows installer and programs are digitally signed.
- [All versions, and the reference to cite](https://doi.org/10.5281/zenodo.10775727)
- [MESA project wiki](https://github.com/ragnvald/mesa/wiki), with the full [changelog](https://github.com/ragnvald/mesa/wiki/Mesa-changelog-overview)

MESA is built for Windows and macOS. On a Mac it needs macOS 15 or newer, and we recommend macOS 27. We are sorry that there is no Linux edition.

### Demonstration data

The download contains no project data. Nine demonstration packages are published as two records of their own, each with a guide:

- [Synthetic test data](https://doi.org/10.5281/zenodo.21744039): four small projects. The right first choice.
- [Open data from Uganda, Kenya and Ghana](https://doi.org/10.5281/zenodo.21744272): five projects.

## New

### A Windows installer

`MESA-5.8.0-setup.exe` installs MESA for your own user account, without administrator rights, in `%LocalAppData%\Programs\MESA`, with a Start menu shortcut. A later installer replaces the program. Your data folder is not touched, neither by an upgrade nor by uninstalling. From this version the installer is the only Windows download; there is no zip archive.

### A 3D web map you can hand on

The QGIS stage now writes `output/distributable_map`. Double-click `view.html` and the sensitivity mosaic opens as a 3D map in a web browser, without MESA, QGIS or an internet connection. Share the whole folder.

### An export for ArcGIS Pro (first version)

The same stage writes `output/arcgis`: a file geodatabase with the results, a map file and two 3D scene files. It was written from Esri's published file specification and **has not been opened in ArcGIS**. If you try it, [tell us how it went](https://github.com/ragnvald/mesa/issues).

## Security

MESA 5.8.0 closes security weaknesses in earlier versions, in the map windows and in libraries MESA is built with. Text from project data is always shown as text, Python and the GIS and image libraries are newer, a web engine MESA did not use is no longer included, and pictures such as map tiles are read only as PNG or JPEG. Treat a data package received from others with the same care as any other file from outside.

## Changes

- **Line results differ slightly.** A newer projection library computes the corridors around lines more accurately. In our test their areas came out 0.07 to 0.17 percent larger and the number of segments changed a little. The new figures are the correct ones. Tables for areas and cells were the same as before.
- The 3D views in the QGIS project have matt lighting and columns three times as high.
- A data folder kept from an earlier version receives the settings newer versions have added to `config.ini`. Your own values are kept.
- The license is stated in the program (About tab), in the program folder (`LICENSE.txt`) and in the user guide, and the license texts of the libraries MESA is built with come along in the `licenses` folder.
- The About tab has a **What's new** box with a short list of the changes.

## Fixes

- **Compare study areas** stays open. In earlier versions the window could close as soon as it had opened.
- The map preview in the atlas editor shows OpenStreetMap again, in place of tiles saying that access is blocked.
- Exit in **Special focus** asks about unsaved edits again. In 5.7.0 and 5.7.1 it closed without asking.
- Large windows, such as the report window, can no longer open outside every screen on computers with several screens.
- Columns in the generated QGIS 3D views keep their tops in QGIS 4.4.

## Upgrading

On Windows, run the installer and start MESA from the Start menu. If you used MESA from an unzipped folder, you can delete that folder once you have checked that your project opens. Versions before 5.6 kept the data in that folder, so move it to your data folder first. On macOS, open the disk image and drag MESA to the Applications folder, replacing the earlier version. Your data folder is used as it is. MESA asks whether to continue with the existing data, since it was last used with another version: answer that you continue. Run Process with the QGIS stage ticked to get the web map, the ArcGIS export and the new 3D views, and the Lines stage if you want line results that match this version.

## License

Copyright (C) 2023-2026 Ragnvald Larsen. MESA is free software under the GNU General Public License, version 3 or later, and comes with no warranty.
