"""Check a generated qgis/mesa_results.qgz against the QGIS it runs in.

Run it with the Python of the QGIS you want to verify (3.44 LTR, 4.x), or paste it
into that QGIS's Python console:

    python check_qgis_project.py qgis/mesa_results.qgz [--verbose]

It reports: the project reads, no layer built from tbl_flat is invalid, QGIS keeps every
3D rule, no 3D material is transparent, every saved 3D view resolves its layers, and
QGIS logged no warnings while loading. Exit code 1 on any failure.
See learning.md "Transparent 3D materials lose their roofs".
"""
from __future__ import annotations

import os
import sys
import zipfile
import xml.etree.ElementTree as ET


def check(path: str, verbose: bool = False) -> bool:
    from qgis.core import Qgis, QgsApplication, QgsProject, QgsReadWriteContext
    from qgis.PyQt.QtXml import QDomDocument

    global _app
    own_app = QgsApplication.instance() is None
    if own_app:
        QgsApplication.setPrefixPath(os.environ.get("QGIS_PREFIX_PATH", ""), True)
        _app = QgsApplication([], False)
        _app.initQgis()
    import qgis._3d as q3d
    if own_app:  # inside the QGIS GUI the 3D registries are already initialised
        q3d.Qgs3D.initialize()

    messages: list[tuple] = []
    QgsApplication.messageLog().messageReceived.connect(
        lambda message, tag, level: messages.append((level, tag, message)))

    print(f"QGIS {Qgis.version()} — {path}")
    failures: list[str] = []
    project = QgsProject()
    if not project.read(path):
        print("FAIL: the project did not read:", project.error())
        return False

    layers = list(project.mapLayers().values())
    bad = [l.name() for l in layers if not l.isValid() and "tbl_flat" in l.source()]
    print(f"layers: {len(layers)}; invalid tbl_flat layers: {len(bad)}")
    if bad:
        failures.append(f"invalid tbl_flat layers: {bad[:3]}")

    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read(next(n for n in z.namelist() if n.endswith(".qgs"))))
    wanted_rules = sum(len(layer.findall("./renderer-3d//rule"))
                       for layer in root.findall("./projectlayers/maplayer"))
    rules = transparent = renderers = 0
    for layer in layers:
        renderer = layer.renderer3D() if hasattr(layer, "renderer3D") else None
        if renderer is None:
            continue
        renderers += 1
        doc = QDomDocument()
        element = doc.createElement("renderer-3d")
        renderer.writeXml(element, QgsReadWriteContext())
        rules += element.elementsByTagName("rule").count()
        materials = element.elementsByTagName("material")
        transparent += sum(float(materials.at(i).toElement().attribute("opacity", "1")) != 1.0
                           for i in range(materials.count()))
    print(f"3D renderers: {renderers}; rules kept: {rules} of {wanted_rules}; "
          f"transparent materials: {transparent}")
    if rules != wanted_rules:
        failures.append("QGIS dropped some 3D rules")
    if transparent:
        failures.append("transparent 3D materials (opacity != 1)")

    unresolved = 0
    views = root.findall("./mapViewDocks3D/view")
    for view in views:
        settings = q3d.Qgs3DMapSettings()
        doc = QDomDocument()
        doc.setContent(ET.tostring(view.find("qgis3d"), encoding="unicode"))
        settings.readXml(doc.documentElement(), QgsReadWriteContext())
        settings.resolveReferences(project)
        wanted = {l.get("id") for l in view.findall("./qgis3d/terrain/layers/layer")}
        if wanted != {l.id() for l in settings.layers()}:
            unresolved += 1
    print(f"3D views: {len(views)}; views with unresolved layers: {unresolved}")
    if unresolved:
        failures.append(f"{unresolved} 3D view(s) lost layers")

    # Other seed layers warn when their data is not built yet; only the generated ones count.
    levels = (Qgis.MessageLevel.Warning, Qgis.MessageLevel.Critical)
    warnings = [m for m in messages if m[0] in levels]
    ours = [m for m in warnings if any(k in m[2] for k in ("tbl_flat", "3D", "renderer", "mesa_results"))]
    print(f"QGIS log entries while loading: {len(messages)}; warnings: {len(warnings)}, "
          f"of which about the generated layers: {len(ours)}")
    for level, tag, message in (messages if verbose else ours)[:15]:
        print(f"  [{tag}] {message[:200]}")
    if ours:
        failures.append("QGIS warned about the generated layers")

    print("OK" if not failures else "FAILED: " + "; ".join(failures))
    return not failures


_app = None  # set when this script started QGIS itself

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    passed = check(args[0], "--verbose" in sys.argv)
    if _app is not None:  # only after check() returned, so its QGIS objects are gone
        _app.exitQgis()
    sys.exit(0 if passed else 1)
