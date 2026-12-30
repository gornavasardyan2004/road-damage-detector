import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_prep import parse_voc_xml, split_names, voc_box_to_yolo


def test_voc_box_to_yolo_center_and_size():
    # Box covering the middle half of a 100x200 image.
    x_center, y_center, width, height = voc_box_to_yolo(25, 50, 75, 150, 100, 200)
    assert (x_center, y_center, width, height) == (0.5, 0.5, 0.5, 0.5)


def test_parse_voc_xml_maps_classes_and_skips_unknown(tmp_path):
    xml = tmp_path / "sample.xml"
    xml.write_text(
        """<annotation>
  <size><width>100</width><height>100</height></size>
  <object>
    <name>D40</name>
    <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>50</ymax></bndbox>
  </object>
  <object>
    <name>unknown_thing</name>
    <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax></bndbox>
  </object>
</annotation>
"""
    )
    width, height, objects = parse_voc_xml(xml)
    assert (width, height) == (100, 100)
    assert objects == [(3, (0.2, 0.3, 0.2, 0.4))]


def test_split_names_is_reproducible_and_disjoint():
    names = [f"img_{i:03d}" for i in range(100)]
    first = split_names(names)
    second = split_names(names)
    assert first == second
    assert len(first["train"]) == 70
    assert len(first["val"]) == 15
    assert len(first["test"]) == 15
    assert not (set(first["train"]) & set(first["val"]))
    assert not (set(first["train"]) & set(first["test"]))
