"""Step 4. Writing the fragments to an ELAN file (.eaf)."""

import os
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

TIERS = ("transcription", "gloss", "translation", "comment")
SCHEMA = "http://www.w3.org/2001/XMLSchema-instance"
CONSTRAINTS = {  # ELAN puts these four lines into every file
    "Time_Subdivision": "Time subdivision of parent annotation's time interval, no time gaps allowed within this interval",
    "Symbolic_Subdivision": "Symbolic subdivision of a parent annotation. Annotations refering to the same parent are ordered",
    "Symbolic_Association": "1-1 association with a parent annotation",
    "Included_In": "Time alignable annotations within the parent annotation's time interval, gaps are allowed",
}


def write_eaf(path, fragments, media=None, tiers=TIERS):
    """Save fragments to an ELAN file.

    path       where to save
    fragments  objects with .start, .end (seconds) and .text
    media      the recording: ELAN will open it together with the file
    tiers      the first tier gets the text, the others stay empty for a linguist to fill in
    """
    path = Path(path)
    ET.register_namespace("xsi", SCHEMA)
    root = ET.Element("ANNOTATION_DOCUMENT", {
        "AUTHOR": "", "DATE": datetime.now().astimezone().isoformat(timespec="seconds"), "FORMAT": "3.0", "VERSION": "3.0",
        f"{{{SCHEMA}}}noNamespaceSchemaLocation": "http://www.mpi.nl/tools/elan/EAFv3.0.xsd"})
    header = ET.SubElement(root, "HEADER", MEDIA_FILE="", TIME_UNITS="milliseconds")
    if media is not None:
        ET.SubElement(header, "MEDIA_DESCRIPTOR", _links(Path(media), path))
    ET.SubElement(header, "PROPERTY", NAME="lastUsedAnnotationId").text = str(len(fragments))

    times = ET.SubElement(root, "TIME_ORDER")
    for name in tiers:
        tier = ET.SubElement(root, "TIER", LINGUISTIC_TYPE_REF="default-lt", TIER_ID=name)
        if name != tiers[0]:
            continue
        for i, fragment in enumerate(sorted(fragments, key=lambda f: f.start), 1):
            slots = f"ts{2 * i - 1}", f"ts{2 * i}"
            for slot, seconds in zip(slots, (fragment.start, fragment.end)):
                ET.SubElement(times, "TIME_SLOT", TIME_SLOT_ID=slot, TIME_VALUE=str(round(1000 * seconds)))
            annotation = ET.SubElement(ET.SubElement(tier, "ANNOTATION"), "ALIGNABLE_ANNOTATION",
                                       ANNOTATION_ID=f"a{i}", TIME_SLOT_REF1=slots[0], TIME_SLOT_REF2=slots[1])
            ET.SubElement(annotation, "ANNOTATION_VALUE").text = fragment.text

    ET.SubElement(root, "LINGUISTIC_TYPE", GRAPHIC_REFERENCES="false", LINGUISTIC_TYPE_ID="default-lt", TIME_ALIGNABLE="true")
    for name, description in CONSTRAINTS.items():
        ET.SubElement(root, "CONSTRAINT", DESCRIPTION=description, STEREOTYPE=name)
    ET.indent(root, "    ")
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)


def _links(media, eaf):
    """ELAN looks for the recording by the full path first, then by the path relative to the .eaf file."""
    media, folder = media.resolve(), eaf.resolve().parent
    links = {
        "MEDIA_URL": "file:///" + media.as_posix().lstrip("/"),
        "MIME_TYPE": "audio/x-wav" if media.suffix.lower() == ".wav" else "audio/*",
    }
    try:
        relative = Path(os.path.relpath(media, folder)).as_posix()
        links["RELATIVE_MEDIA_URL"] = relative if relative.startswith("../") else "./" + relative
    except ValueError:  # Windows: the files are on different drives
        pass
    return links
