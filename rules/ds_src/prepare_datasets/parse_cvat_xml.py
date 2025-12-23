import xml.etree.ElementTree as ET
from pathlib import Path

def parse_cvat_xml(xml_path):
    """
    Trả về dict:
    {
        "image_0001.jpg": [
            {"label": "product_package", "xtl":..., "ytl":..., ...},
            ...
        ]
    }
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    all_labels = {}

    for image_tag in root.iter("image"):
        name = image_tag.attrib["name"]
        width = float(image_tag.attrib["width"])
        height = float(image_tag.attrib["height"])

        boxes = []
        for box in image_tag.iter("box"):
            boxes.append({
                "label": box.attrib["label"],
                "xtl": float(box.attrib["xtl"]),
                "ytl": float(box.attrib["ytl"]),
                "xbr": float(box.attrib["xbr"]),
                "ybr": float(box.attrib["ybr"]),
                "width": width,
                "height": height
            })

        all_labels[name] = boxes

    return all_labels