"""Check an extracted robot asset release using the Python standard library."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import unquote
import xml.etree.ElementTree as ET


def resource(base, reference, root):
    path = (base / unquote(reference)).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or external resource: {reference}")
    return path


def verify(folder):
    folder = folder.resolve()
    catalog = json.loads((folder / "catalog.json").read_text())
    for entry in catalog["models"]:
        urdf = resource(folder, entry["entrypoint"], folder)
        root = ET.parse(urdf).getroot()
        links = [node.attrib["name"] for node in root.findall("link")]
        if len(set(links)) != len(links) or len(links) != entry["links"]:
            raise ValueError(f"Invalid link inventory in {urdf}")
        children = set()
        graph = {link: [] for link in links}
        joints = root.findall("joint")
        if len(joints) != entry["joints"] or len({j.attrib["name"] for j in joints}) != len(joints):
            raise ValueError(f"Invalid joint inventory in {urdf}")
        for joint in joints:
            parent = joint.find("parent").attrib["link"]
            child = joint.find("child").attrib["link"]
            if child not in graph or child in children:
                raise ValueError(f"Invalid child {child} in {urdf}")
            children.add(child)
            graph[parent].append(child)
        roots = set(links) - children
        if len(roots) != 1:
            raise ValueError(f"Expected one root in {urdf}")
        visited = set()
        stack = list(roots)
        while stack:
            link = stack.pop()
            if link in visited:
                raise ValueError(f"Cycle in {urdf}")
            visited.add(link)
            stack.extend(graph[link])
        if visited != set(links):
            raise ValueError(f"Disconnected tree in {urdf}")
        for ref in root.findall(".//*[@filename]"):
            path = resource(urdf.parent, ref.attrib["filename"], urdf.parent)
            if path.suffix.lower() == ".dae":
                for image in ET.parse(path).findall(".//{*}library_images/{*}image/{*}init_from"):
                    resource(path.parent, image.text.strip(), urdf.parent)
        for name, expected in entry["files"].items():
            path = resource(urdf.parent, name, urdf.parent)
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {path}")
    return len(catalog["models"])


if __name__ == "__main__":
    print(f"Verified {verify(Path(sys.argv[1]))} robot descriptions")
